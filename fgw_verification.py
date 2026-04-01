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

    matched_pairs: List[Tuple[str, str, float]] = field(default_factory=list)
    missing_oracle_nodes: List[str] = field(default_factory=list)
    extra_local_nodes: List[str] = field(default_factory=list)
    misaligned_edges: List[Dict[str, Any]] = field(default_factory=list)
    inverted_order_pairs: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def composite_score(self) -> float:
        return (self.S_node + self.S_edge + self.S_order) / 3.0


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


def build_semantic_cost_matrix(
    local_nodes: List[Dict],
    oracle_nodes: List[Dict],
    iou_weight: float = 0.7,
    type_weight: float = 0.3,
) -> np.ndarray:
    """Semantic cost matrix C ∈ R^{n_l × n_g}.

    Cost = (1 - IoU) * iou_weight  +  type_mismatch * type_weight
    """
    n_l = len(local_nodes)
    n_g = len(oracle_nodes)
    C = np.zeros((n_l, n_g), dtype=np.float64)

    for i, ln in enumerate(local_nodes):
        l_poly = ln.get("polygon", [0, 0, 1, 0, 1, 1, 0, 1])
        l_bbox = _bbox_from_polygon(l_poly)
        l_type = ln.get("type", "UNKNOWN")
        for j, gn in enumerate(oracle_nodes):
            g_poly = gn.get("polygon", [0, 0, 1, 0, 1, 1, 0, 1])
            g_bbox = _bbox_from_polygon(g_poly)
            g_type = gn.get("type", "UNKNOWN")
            iou_val = _iou(l_bbox, g_bbox)
            type_mismatch = 0.0 if l_type == g_type else 1.0
            C[i, j] = (1.0 - iou_val) * iou_weight + type_mismatch * type_weight
    return C


def build_adjacency_matrix(
    nodes: List[Dict],
    edges: List[Dict],
) -> np.ndarray:
    """Square adjacency matrix A ∈ {0,1}^{n×n} from edges."""
    id_to_idx = {n.get("node_id", f"n{i}"): i for i, n in enumerate(nodes)}
    n = len(nodes)
    A = np.zeros((n, n), dtype=np.float64)
    for e in edges:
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

    Vectorised as:  distortion = sum_{i,i'} (A_l[i,i'] - A_g)^2  ⊙  (T[i,:] ⊗ T[i',:])
    where ⊗ is the outer product.
    """
    n_l, n_g = T_star.shape
    distortion = 0.0
    for i in range(n_l):
        for ip in range(n_l):
            T_prod = np.outer(T_star[i, :], T_star[ip, :])  # (n_g, n_g)
            diff_sq = (A_local[i, ip] - A_oracle) ** 2       # (n_g, n_g)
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

    Returns:
        (S_order, inverted_pairs) where inverted_pairs lists
        node-id pairs whose relative order disagrees.
    """
    def _topo_order(nodes, edges):
        adj: Dict[str, List[str]] = defaultdict(list)
        in_deg: Dict[str, int] = {n.get("node_id", ""): 0 for n in nodes}
        for e in edges:
            if e.get("type") == "READS_AFTER":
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
        for n in nodes:
            nid = n.get("node_id", "")
            if nid not in order:
                order.append(nid)
        return order

    l_order = _topo_order(local_nodes, local_edges)
    g_order = _topo_order(oracle_nodes, oracle_edges)

    # Extract hard assignments from T*
    n_l = len(local_nodes)
    matched_pairs: List[Tuple[int, int]] = []
    for i in range(n_l):
        j = int(np.argmax(T_star[i, :]))
        matched_pairs.append((i, j))

    l_ids = [n.get("node_id", "") for n in local_nodes]
    g_ids = [n.get("node_id", "") for n in oracle_nodes]
    l_rank = {nid: idx for idx, nid in enumerate(l_order)}
    g_rank = {nid: idx for idx, nid in enumerate(g_order)}

    ranks_l: List[int] = []
    ranks_g: List[int] = []
    for li, gi in matched_pairs:
        lid = l_ids[li] if li < len(l_ids) else ""
        gid = g_ids[gi] if gi < len(g_ids) else ""
        ranks_l.append(l_rank.get(lid, li))
        ranks_g.append(g_rank.get(gid, gi))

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
                for j in range(i + 1, n):
                    if (ranks_l[i] - ranks_l[j]) * (ranks_g[i] - ranks_g[j]) > 0:
                        concordant += 1
                    elif (ranks_l[i] - ranks_l[j]) * (ranks_g[i] - ranks_g[j]) < 0:
                        discordant += 1
                        li_id = l_ids[matched_pairs[i][0]] if matched_pairs[i][0] < len(l_ids) else "?"
                        lj_id = l_ids[matched_pairs[j][0]] if matched_pairs[j][0] < len(l_ids) else "?"
                        inverted.append((li_id, lj_id))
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
        A_l = build_adjacency_matrix(local_nodes, local_edges)
        A_g = build_adjacency_matrix(oracle_nodes, oracle_edges)

        T_star = compute_fgw_transport(C, A_l, A_g, alpha=self.alpha)

        S_node = compute_node_score(C, T_star, self.lambda_n)
        S_edge = compute_edge_score(A_l, A_g, T_star, self.lambda_e)
        S_order, inverted = compute_order_score(
            local_nodes, oracle_nodes,
            local_edges, oracle_edges, T_star,
        )

        # Extract diagnostic information from T*
        matched, missing, extra, misaligned = self._extract_diagnostics(
            local_nodes, oracle_nodes, local_edges, oracle_edges, T_star, C,
        )

        return FGWResult(
            S_node=S_node,
            S_edge=S_edge,
            S_order=S_order,
            T_star=T_star,
            node_cost_matrix=C,
            matched_pairs=matched,
            missing_oracle_nodes=missing,
            extra_local_nodes=extra,
            misaligned_edges=misaligned,
            inverted_order_pairs=inverted,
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
