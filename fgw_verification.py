"""
Decomposed Structural Verification via Fused Gromov-Wasserstein (FGW).

Implements Section 3.2 of the IsoGraph paper:
  1. Build semantic cost matrix  C  (bbox IoU + type consistency)
  2. Build adjacency matrices   A_l, A_g
  3. Solve FGW optimal transport  T*  via POT library
  4. Decompose into three orthogonal scores:
       S_node  — node alignment
       S_edge  — edge topology
       S_order — reading-order consistency (Kendall tau)
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import ot  # POT — Python Optimal Transport
except ImportError:
    ot = None  # type: ignore

try:
    from scipy.stats import kendalltau
except ImportError:
    kendalltau = None  # type: ignore


# ============================================================================
# Result container
# ============================================================================

@dataclass
class FGWResult:
    """Output of a full FGW verification run."""
    S_node: float = 0.0
    S_edge: float = 0.0
    S_order: float = 0.0
    T_star: Optional[np.ndarray] = None
    node_cost_matrix: Optional[np.ndarray] = None

    S_edge_spatial: float = 0.0

    matched_pairs: List[Tuple[str, str, float]] = field(default_factory=list)
    missing_oracle_nodes: List[str] = field(default_factory=list)
    extra_local_nodes: List[str] = field(default_factory=list)
    misaligned_edges: List[Dict[str, Any]] = field(default_factory=list)
    inverted_order_pairs: List[Tuple[str, str]] = field(default_factory=list)
    detected_hallucination_types: List[str] = field(default_factory=list)

    @property
    def composite_score(self) -> float:
        return (self.S_node + self.S_edge + self.S_order) / 3.0

    @property
    def structural_hallucination_rate(self) -> float:
        """SHR = 1 - composite_score  (higher = worse)."""
        return 1.0 - self.composite_score


# ============================================================================
# Building blocks
# ============================================================================

def _bbox_from_polygon(polygon: List[float]) -> Tuple[float, float, float, float]:
    xs = polygon[0::2]
    ys = polygon[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def _iou(box_a: Tuple, box_b: Tuple) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max((box_a[2] - box_a[0]) * (box_a[3] - box_a[1]), 1e-6)
    area_b = max((box_b[2] - box_b[0]) * (box_b[3] - box_b[1]), 1e-6)
    return inter / (area_a + area_b - inter + 1e-8)


def _node_to_bbox(n: Dict) -> Tuple[float, float, float, float]:
    """Extract axis-aligned bbox from a node dict (polygon or bbox)."""
    poly = n.get("polygon")
    if poly and len(poly) >= 8:
        return _bbox_from_polygon(poly[:8])
    bbox = n.get("bbox")
    if bbox and len(bbox) == 4:
        return tuple(bbox)  # type: ignore[return-value]
    if poly and len(poly) == 4:
        return tuple(poly)  # type: ignore[return-value]
    return (0.0, 0.0, 1.0, 1.0)


def _try_torchvision_iou(
    l_boxes: List[Tuple], g_boxes: List[Tuple],
) -> Optional[np.ndarray]:
    """Batch IoU via torchvision if available, else None."""
    try:
        import torch
        from torchvision.ops import box_iou
        lt = torch.tensor(l_boxes, dtype=torch.float32)
        gt = torch.tensor(g_boxes, dtype=torch.float32)
        return box_iou(lt, gt).numpy()
    except Exception:
        return None


def _get_color(n: Dict) -> str:
    attrs = n.get("attributes")
    if isinstance(attrs, dict):
        return attrs.get("color", "")
    return ""


def build_semantic_cost_matrix(
    local_nodes: List[Dict],
    oracle_nodes: List[Dict],
    iou_weight: float = 0.6,
    type_weight: float = 0.25,
    color_weight: float = 0.15,
) -> np.ndarray:
    """Semantic cost matrix C ∈ R^{n_l × n_g}.

    Cost = (1 - IoU) * iou_weight
         + type_mismatch * type_weight
         + color_mismatch * color_weight

    Uses ``torchvision.ops.box_iou`` for batch computation when
    available, otherwise falls back to a pure-numpy loop.
    """
    n_l = len(local_nodes)
    n_g = len(oracle_nodes)

    l_boxes = [_node_to_bbox(n) for n in local_nodes]
    g_boxes = [_node_to_bbox(n) for n in oracle_nodes]

    iou_matrix = _try_torchvision_iou(l_boxes, g_boxes)
    if iou_matrix is None:
        iou_matrix = np.zeros((n_l, n_g), dtype=np.float64)
        for i in range(n_l):
            for j in range(n_g):
                iou_matrix[i, j] = _iou(l_boxes[i], g_boxes[j])

    type_matrix = np.zeros((n_l, n_g), dtype=np.float64)
    color_matrix = np.zeros((n_l, n_g), dtype=np.float64)
    l_types = [n.get("type", "UNKNOWN") for n in local_nodes]
    g_types = [n.get("type", "UNKNOWN") for n in oracle_nodes]
    l_colors = [_get_color(n) for n in local_nodes]
    g_colors = [_get_color(n) for n in oracle_nodes]
    for i in range(n_l):
        for j in range(n_g):
            if l_types[i] != g_types[j]:
                type_matrix[i, j] = 1.0
            if l_colors[i] and g_colors[j] and l_colors[i] != g_colors[j]:
                color_matrix[i, j] = 1.0

    C = ((1.0 - iou_matrix) * iou_weight
         + type_matrix * type_weight
         + color_matrix * color_weight)
    return C.astype(np.float64)


TEMPORAL_EDGE_TYPES = {"READS_AFTER", "INVERTS", "REPLACES"}
SPATIAL_EDGE_TYPES = {"ANNOTATES", "DESCRIBES", "OVERLAPS"}

NON_READING_NODE_TYPES = {"SEAL", "PUNCTUATION", "IMAGE_REGION", "EDIT_MARK"}


def build_adjacency_matrix(
    nodes: List[Dict],
    edges: List[Dict],
    edge_types: Optional[set] = None,
) -> np.ndarray:
    """Square adjacency matrix A ∈ {0,1}^{n×n} from edges.

    Args:
        edge_types: If given, only edges whose ``type`` is in this set
            are encoded.  ``None`` encodes all edges.  Use
            ``TEMPORAL_EDGE_TYPES`` or ``SPATIAL_EDGE_TYPES`` to
            separate the two orthogonal channels.
    """
    id_to_idx = {n.get("node_id", f"n{i}"): i for i, n in enumerate(nodes)}
    n = len(nodes)
    A = np.zeros((n, n), dtype=np.float64)
    for e in edges:
        if edge_types is not None and e.get("type") not in edge_types:
            continue
        si = id_to_idx.get(e.get("source"))
        ti = id_to_idx.get(e.get("target"))
        if si is not None and ti is not None:
            A[si, ti] = 1.0
    return A


# ============================================================================
# FGW solver
# ============================================================================

def compute_fgw_transport(
    C: np.ndarray,
    A_local: np.ndarray,
    A_oracle: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Compute FGW optimal transport plan T* using the POT library.

    Falls back to a Sinkhorn approximation if POT is unavailable.

    Args:
        C: Semantic cost matrix (n_l, n_g).
        A_local: Local adjacency matrix (n_l, n_l).
        A_oracle: Oracle adjacency matrix (n_g, n_g).
        alpha: Trade-off between Wasserstein (0) and Gromov-Wasserstein (1).

    Returns:
        T_star: Optimal transport plan (n_l, n_g).
    """
    n_l, n_g = C.shape
    p = np.ones(n_l, dtype=np.float64) / n_l
    q = np.ones(n_g, dtype=np.float64) / n_g

    if ot is not None:
        try:
            T_star = ot.gromov.fused_gromov_wasserstein(
                M=C, C1=A_local, C2=A_oracle,
                p=p, q=q, alpha=alpha, log=False,
            )
            return T_star
        except Exception:
            pass

    # Fallback: Sinkhorn on the semantic cost only
    T = np.outer(p, q)
    reg = 0.1
    K = np.exp(-C / reg)
    for _ in range(50):
        T = K * T
        row_sum = T.sum(axis=1, keepdims=True)
        row_sum = np.maximum(row_sum, 1e-10)
        T = T / row_sum * p[:, None]
        col_sum = T.sum(axis=0, keepdims=True)
        col_sum = np.maximum(col_sum, 1e-10)
        T = T / col_sum * q[None, :]
    return T


# ============================================================================
# Decomposed scores
# ============================================================================

def compute_node_score(
    C: np.ndarray,
    T_star: np.ndarray,
    lambda_n: float = 1.0,
) -> float:
    """S_node = exp(-lambda_n * sum(C_ij * T*_ij))"""
    cost = float(np.sum(C * T_star))
    return math.exp(-lambda_n * cost)


def compute_edge_score(
    A_local: np.ndarray,
    A_oracle: np.ndarray,
    T_star: np.ndarray,
    lambda_e: float = 1.0,
) -> float:
    """S_edge = exp(-lambda_e * GW_distortion).

    GW distortion = sum_{i,j,i',j'} |A_l[i,i'] - A_g[j,j']|^2 * T*[i,j] * T*[i',j']

    Fully vectorised using broadcasting:
        diff  [i,i',j,j'] = (A_l[i,i'] - A_g[j,j'])^2
        weight[i,i',j,j'] = T*[i,j] * T*[i',j']
    """
    n_l = A_local.shape[0]
    n_g = A_oracle.shape[0]

    if n_l <= 50 and n_g <= 50:
        diff = (A_local[:, :, None, None] - A_oracle[None, None, :, :]) ** 2
        weight = T_star[:, None, :, None] * T_star[None, :, None, :]
        distortion = float(np.sum(diff * weight))
    else:
        distortion = 0.0
        for i in range(n_l):
            for ip in range(n_l):
                T_prod = np.outer(T_star[i, :], T_star[ip, :])
                diff_sq = (A_local[i, ip] - A_oracle) ** 2
                distortion += float(np.sum(diff_sq * T_prod))
    return math.exp(-lambda_e * distortion)


def compute_order_score(
    local_nodes: List[Dict],
    oracle_nodes: List[Dict],
    local_edges: List[Dict],
    oracle_edges: List[Dict],
    T_star: np.ndarray,
) -> Tuple[float, List[Tuple[str, str]]]:
    """Reading-order consistency S_order via Kendall tau.

    Only nodes that participate in the READS_AFTER chain are included.
    SEAL, PUNCTUATION, IMAGE_REGION and EDIT_MARK nodes are explicitly
    excluded — they are visual overlays, not part of the logical reading
    sequence (PPT Slide 32).

    Returns:
        (S_order, inverted_pairs)
    """
    def _reading_order(nodes, edges):
        """Topological sort over READS_AFTER edges, excluding non-reading nodes."""
        skip = {n.get("node_id", "") for n in nodes
                if n.get("type") in NON_READING_NODE_TYPES}

        adj: Dict[str, List[str]] = defaultdict(list)
        in_deg: Dict[str, int] = {}
        for n in nodes:
            nid = n.get("node_id", "")
            if nid not in skip:
                in_deg[nid] = 0
        for e in edges:
            if e.get("type") != "READS_AFTER":
                continue
            src, tgt = e.get("source", ""), e.get("target", "")
            if src in in_deg and tgt in in_deg:
                adj[src].append(tgt)
                in_deg[tgt] += 1

        queue = [k for k, v in in_deg.items() if v == 0]
        order: List[str] = []
        while queue:
            nid = queue.pop(0)
            order.append(nid)
            for t in adj[nid]:
                in_deg[t] -= 1
                if in_deg[t] == 0:
                    queue.append(t)
        for nid in in_deg:
            if nid not in order:
                order.append(nid)
        return order, skip

    l_order, l_skip = _reading_order(local_nodes, local_edges)
    g_order, g_skip = _reading_order(oracle_nodes, oracle_edges)

    l_ids = [n.get("node_id", "") for n in local_nodes]
    g_ids = [n.get("node_id", "") for n in oracle_nodes]
    l_rank = {nid: idx for idx, nid in enumerate(l_order)}
    g_rank = {nid: idx for idx, nid in enumerate(g_order)}

    n_l = len(local_nodes)
    ranks_l: List[int] = []
    ranks_g: List[int] = []
    pair_ids: List[Tuple[str, str]] = []

    for i in range(n_l):
        lid = l_ids[i]
        if lid in l_skip:
            continue
        j = int(np.argmax(T_star[i, :]))
        gid = g_ids[j] if j < len(g_ids) else ""
        if gid in g_skip:
            continue
        if lid in l_rank and gid in g_rank:
            ranks_l.append(l_rank[lid])
            ranks_g.append(g_rank[gid])
            pair_ids.append((lid, gid))

    inverted: List[Tuple[str, str]] = []
    if len(ranks_l) >= 2:
        if kendalltau is not None:
            tau_val, _ = kendalltau(ranks_l, ranks_g)
            if math.isnan(tau_val):
                tau_val = 0.0
        else:
            concordant = discordant = 0
            n = len(ranks_l)
            for i in range(n):
                for j_idx in range(i + 1, n):
                    if (ranks_l[i] - ranks_l[j_idx]) * (ranks_g[i] - ranks_g[j_idx]) > 0:
                        concordant += 1
                    elif (ranks_l[i] - ranks_l[j_idx]) * (ranks_g[i] - ranks_g[j_idx]) < 0:
                        discordant += 1
                        inverted.append((pair_ids[i][0], pair_ids[j_idx][0]))
            total = concordant + discordant
            tau_val = (concordant - discordant) / max(total, 1)

        S_order = max(0.0, tau_val)
    else:
        S_order = 1.0

    return S_order, inverted


# ============================================================================
# High-level verifier
# ============================================================================

class FGWVerifier:
    """Full FGW verification pipeline.

    Usage::

        verifier = FGWVerifier(alpha=0.5)
        result = verifier.verify(local_graph_dict, oracle_graph_dict)
        print(result.S_node, result.S_edge, result.S_order)
    """

    def __init__(
        self,
        alpha: float = 0.5,
        lambda_n: float = 1.0,
        lambda_e: float = 1.0,
        iou_weight: float = 0.7,
        type_weight: float = 0.3,
    ):
        self.alpha = alpha
        self.lambda_n = lambda_n
        self.lambda_e = lambda_e
        self.iou_weight = iou_weight
        self.type_weight = type_weight

    def verify(
        self,
        local_graph: Dict[str, Any],
        oracle_graph: Dict[str, Any],
    ) -> FGWResult:
        local_nodes = local_graph.get("nodes", [])
        oracle_nodes = oracle_graph.get("nodes", [])
        local_edges = local_graph.get("edges", [])
        oracle_edges = oracle_graph.get("edges", [])

        if not local_nodes or not oracle_nodes:
            return FGWResult(
                S_node=0.0,
                S_edge=0.0,
                S_order=0.0,
                missing_oracle_nodes=[n.get("node_id", "") for n in oracle_nodes],
            )

        C = build_semantic_cost_matrix(
            local_nodes, oracle_nodes,
            iou_weight=self.iou_weight,
            type_weight=self.type_weight,
        )
        A_l_temp = build_adjacency_matrix(local_nodes, local_edges,
                                          edge_types=TEMPORAL_EDGE_TYPES)
        A_g_temp = build_adjacency_matrix(oracle_nodes, oracle_edges,
                                          edge_types=TEMPORAL_EDGE_TYPES)

        T_star = compute_fgw_transport(C, A_l_temp, A_g_temp, alpha=self.alpha)

        S_node = compute_node_score(C, T_star, self.lambda_n)
        S_edge = compute_edge_score(A_l_temp, A_g_temp, T_star, self.lambda_e)
        S_order, inverted = compute_order_score(
            local_nodes, oracle_nodes,
            local_edges, oracle_edges, T_star,
        )

        # F4: Spatial edge channel (ANNOTATES / OVERLAPS / DESCRIBES)
        A_l_spat = build_adjacency_matrix(local_nodes, local_edges,
                                          edge_types=SPATIAL_EDGE_TYPES)
        A_g_spat = build_adjacency_matrix(oracle_nodes, oracle_edges,
                                          edge_types=SPATIAL_EDGE_TYPES)
        S_edge_spatial = compute_edge_score(A_l_spat, A_g_spat, T_star,
                                            self.lambda_e)

        matched, missing, extra, misaligned = self._extract_diagnostics(
            local_nodes, oracle_nodes, local_edges, oracle_edges, T_star, C,
        )

        hallucination_types = self._classify_hallucination_types(
            local_nodes, oracle_nodes, local_edges, oracle_edges, misaligned,
        )

        return FGWResult(
            S_node=S_node,
            S_edge=S_edge,
            S_edge_spatial=S_edge_spatial,
            S_order=S_order,
            T_star=T_star,
            node_cost_matrix=C,
            matched_pairs=matched,
            missing_oracle_nodes=missing,
            extra_local_nodes=extra,
            misaligned_edges=misaligned,
            inverted_order_pairs=inverted,
            detected_hallucination_types=hallucination_types,
        )

    def _extract_diagnostics(
        self,
        local_nodes, oracle_nodes, local_edges, oracle_edges, T_star, C,
    ):
        n_l, n_g = T_star.shape
        l_ids = [n.get("node_id", f"l{i}") for i, n in enumerate(local_nodes)]
        g_ids = [n.get("node_id", f"g{j}") for j, n in enumerate(oracle_nodes)]

        # Hard assignment: each local node -> best-matched oracle node
        matched: List[Tuple[str, str, float]] = []
        assigned_oracle: set = set()
        for i in range(n_l):
            j = int(np.argmax(T_star[i, :]))
            cost = float(C[i, j])
            matched.append((l_ids[i], g_ids[j], cost))
            assigned_oracle.add(j)

        missing = [g_ids[j] for j in range(n_g) if j not in assigned_oracle]
        extra: List[str] = []
        for i in range(n_l):
            j = int(np.argmax(T_star[i, :]))
            if C[i, j] > 0.8:
                extra.append(l_ids[i])

        # Edge misalignment
        oracle_edge_set = {
            (e.get("source"), e.get("target"), e.get("type"))
            for e in oracle_edges
        }
        local_edge_set = {
            (e.get("source"), e.get("target"), e.get("type"))
            for e in local_edges
        }
        misaligned: List[Dict[str, Any]] = []
        for oe in oracle_edge_set:
            if oe not in local_edge_set:
                misaligned.append({
                    "expected_source": oe[0],
                    "expected_target": oe[1],
                    "expected_type": oe[2],
                    "status": "missing_in_local",
                })
        for le in local_edge_set:
            if le not in oracle_edge_set:
                misaligned.append({
                    "actual_source": le[0],
                    "actual_target": le[1],
                    "actual_type": le[2],
                    "status": "spurious_in_local",
                })

        return matched, missing, extra, misaligned

    @staticmethod
    def _classify_hallucination_types(
        local_nodes, oracle_nodes, local_edges, oracle_edges, misaligned,
    ) -> List[str]:
        """Pattern-match misaligned edges to the 11 hallucination types."""
        types_found: List[str] = []
        l_type_map = {n.get("node_id"): n.get("type") for n in local_nodes}

        # --- SEAL_INTRUSION: SEAL node inside READS_AFTER chain ---
        seal_ids = {n.get("node_id") for n in local_nodes
                    if n.get("type") == "SEAL"}
        for e in local_edges:
            if e.get("type") == "READS_AFTER":
                if e.get("source") in seal_ids or e.get("target") in seal_ids:
                    if "SEAL_INTRUSION" not in types_found:
                        types_found.append("SEAL_INTRUSION")

        # --- ANNOTATION_MIXING: SIDE_MARGINALIA / ANNOTATION nodes
        #     chained via READS_AFTER instead of parallel ANNOTATES ---
        anno_types = {"SIDE_MARGINALIA", "ANNOTATION", "INTERLINEAR"}
        for e in local_edges:
            if e.get("type") == "READS_AFTER":
                src_t = l_type_map.get(e.get("source"))
                tgt_t = l_type_map.get(e.get("target"))
                if src_t in anno_types or tgt_t in anno_types:
                    if "ANNOTATION_MIXING" not in types_found:
                        types_found.append("ANNOTATION_MIXING")

        # --- INVERSION_IGNORED: oracle has INVERTS edges, local doesn't ---
        oracle_inverts = {(e.get("source"), e.get("target"))
                         for e in oracle_edges if e.get("type") == "INVERTS"}
        local_inverts = {(e.get("source"), e.get("target"))
                        for e in local_edges if e.get("type") == "INVERTS"}
        if oracle_inverts and not oracle_inverts & local_inverts:
            types_found.append("INVERSION_IGNORED")

        # --- ALTERATION_IGNORED: oracle has REPLACES edges, local doesn't ---
        oracle_replaces = {(e.get("source"), e.get("target"))
                          for e in oracle_edges if e.get("type") == "REPLACES"}
        local_replaces = {(e.get("source"), e.get("target"))
                         for e in local_edges if e.get("type") == "REPLACES"}
        if oracle_replaces and not oracle_replaces & local_replaces:
            types_found.append("ALTERATION_IGNORED")

        # --- PUNCTUATION_MISREAD: PUNCTUATION node in READS_AFTER chain ---
        punct_ids = {n.get("node_id") for n in local_nodes
                     if n.get("type") == "PUNCTUATION"}
        for e in local_edges:
            if e.get("type") == "READS_AFTER":
                if e.get("source") in punct_ids or e.get("target") in punct_ids:
                    if "PUNCTUATION_MISREAD" not in types_found:
                        types_found.append("PUNCTUATION_MISREAD")

        # --- ANNOTATES_MISDIRECTED: ANNOTATES edge exists but targets
        #     a different node than the oracle ---
        for m in misaligned:
            if (m.get("status") == "missing_in_local"
                    and m.get("expected_type") == "ANNOTATES"):
                if "MARGINALIA_MISALIGNMENT" not in types_found:
                    types_found.append("MARGINALIA_MISALIGNMENT")

        # --- COLOR_CONFUSION: nodes with different color attributes
        #     matched together (detected via attributes) ---
        for ln in local_nodes:
            l_color = (ln.get("attributes") or {}).get("color")
            if not l_color:
                continue
            for gn in oracle_nodes:
                g_color = (gn.get("attributes") or {}).get("color")
                if g_color and l_color != g_color:
                    if (ln.get("type") == gn.get("type")
                            and ln.get("node_id") == gn.get("node_id")):
                        if "COLOR_CONFUSION" not in types_found:
                            types_found.append("COLOR_CONFUSION")

        return types_found
