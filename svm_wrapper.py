"""
Small Visual Model (SVM) wrapper for IsoGraph VE-MDP.

Provides a unified interface for extracting local symbolic graphs Gl = (Vl, El)
from image patches.  Two backends:

- DummySVM: deterministic simulation from an oracle graph (dev / testing)
- ONNXLayoutSVM: ONNX-based LayoutLMv3 / YOLO / RT-DETR (production)
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .image_utils import polygon_to_bbox


# ============================================================================
# Data structures for SVM output
# ============================================================================

@dataclass
class LocalNode:
    node_id: str
    polygon: List[float]
    text: str = ""
    node_type: str = "UNKNOWN"
    confidence: float = 1.0


@dataclass
class LocalEdge:
    source: str
    target: str
    edge_type: str = "READS_AFTER"


@dataclass
class LocalGraph:
    """The local symbolic graph Gl extracted by the SVM."""
    nodes: List[LocalNode] = field(default_factory=list)
    edges: List[LocalEdge] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": [
                {
                    "node_id": n.node_id,
                    "polygon": n.polygon,
                    "text": n.text,
                    "type": n.node_type,
                    "confidence": round(n.confidence, 3),
                }
                for n in self.nodes
            ],
            "edges": [
                {"source": e.source, "target": e.target, "type": e.edge_type}
                for e in self.edges
            ],
        }

    def to_text(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


# ============================================================================
# Abstract base
# ============================================================================

class SVMBase(ABC):
    """Abstract interface that every SVM backend must implement."""

    @abstractmethod
    def extract(
        self,
        image_patch: Any = None,
        patch_bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> LocalGraph:
        """Run the SVM on *image_patch* and return a local graph."""
        ...


# ============================================================================
# DummySVM — oracle-based simulation
# ============================================================================

class DummySVM(SVMBase):
    """Simulates SVM extraction by returning a subset of the oracle graph.

    Selects oracle nodes whose bounding boxes overlap with the requested
    patch region, plus any edges between the selected nodes.
    """

    def __init__(self, oracle_graph: Optional[Dict[str, Any]] = None):
        self.oracle_nodes: List[Dict] = []
        self.oracle_edges: List[Dict] = []
        if oracle_graph:
            self.load_oracle(oracle_graph)

    def load_oracle(self, oracle_graph: Dict[str, Any]) -> None:
        self.oracle_nodes = oracle_graph.get("nodes", [])
        self.oracle_edges = oracle_graph.get("edges", [])

    def extract(
        self,
        image_patch: Any = None,
        patch_bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> LocalGraph:
        if not self.oracle_nodes:
            return LocalGraph()

        if patch_bbox is not None:
            selected = self._select_overlapping(patch_bbox)
        else:
            selected = self.oracle_nodes[:4]

        selected_ids = {n.get("node_id") for n in selected}
        nodes = [
            LocalNode(
                node_id=n["node_id"],
                polygon=n.get("polygon", [0] * 8),
                text=n.get("text", ""),
                node_type=n.get("type", "UNKNOWN"),
                confidence=round(0.90 + 0.01 * (idx % 10), 3),
            )
            for idx, n in enumerate(selected)
        ]
        edges = [
            LocalEdge(
                source=e["source"],
                target=e["target"],
                edge_type=e.get("type", "READS_AFTER"),
            )
            for e in self.oracle_edges
            if e.get("source") in selected_ids and e.get("target") in selected_ids
        ]
        return LocalGraph(nodes=nodes, edges=edges)

    def _select_overlapping(
        self,
        patch_bbox: Tuple[float, float, float, float],
    ) -> List[Dict]:
        px1, py1, px2, py2 = patch_bbox
        hits: List[Dict] = []
        for n in self.oracle_nodes:
            poly = n.get("polygon", [])
            if len(poly) < 8:
                continue
            nx1, ny1, nx2, ny2 = polygon_to_bbox(poly[:8])
            if nx2 > px1 and nx1 < px2 and ny2 > py1 and ny1 < py2:
                hits.append(n)
        return hits if hits else self.oracle_nodes[:2]


# ============================================================================
# ONNXLayoutSVM — production stub
# ============================================================================

def _infer_edges_by_spatial_rules(nodes: List[LocalNode]) -> List[LocalEdge]:
    """Rule-based edge generation from detected node bounding boxes.

    Uses spatial heuristics that reflect ancient-book layout conventions:
      - Vertically adjacent nodes of the same type → READS_AFTER
      - Small nodes spatially contained in larger text → ANNOTATES
      - Nodes whose bboxes overlap significantly → OVERLAPS
    """
    edges: List[LocalEdge] = []
    if len(nodes) < 2:
        return edges

    sorted_nodes = sorted(nodes, key=lambda n: (
        -min(n.polygon[0::2]) if len(n.polygon) >= 8 else 0,
        min(n.polygon[1::2]) if len(n.polygon) >= 8 else 0,
    ))

    text_types = {"MAIN_TEXT", "ADDED_TEXT", "HEADER"}
    anno_types = {"ANNOTATION", "SIDE_MARGINALIA", "INTERLINEAR", "PUNCTUATION"}

    for idx in range(len(sorted_nodes) - 1):
        cur, nxt = sorted_nodes[idx], sorted_nodes[idx + 1]
        if cur.node_type in text_types and nxt.node_type in text_types:
            edges.append(LocalEdge(cur.node_id, nxt.node_id, "READS_AFTER"))

    for n in sorted_nodes:
        if n.node_type not in anno_types:
            continue
        best_anchor, best_dist = None, float("inf")
        n_cx = sum(n.polygon[0::2]) / 4 if len(n.polygon) >= 8 else 0
        n_cy = sum(n.polygon[1::2]) / 4 if len(n.polygon) >= 8 else 0
        for m in sorted_nodes:
            if m.node_id == n.node_id or m.node_type not in text_types:
                continue
            m_cx = sum(m.polygon[0::2]) / 4 if len(m.polygon) >= 8 else 0
            m_cy = sum(m.polygon[1::2]) / 4 if len(m.polygon) >= 8 else 0
            d = abs(n_cx - m_cx) + abs(n_cy - m_cy)
            if d < best_dist:
                best_dist = d
                best_anchor = m
        if best_anchor is not None:
            edges.append(LocalEdge(n.node_id, best_anchor.node_id, "ANNOTATES"))

    overlay_types = {"SEAL", "EDIT_MARK"}
    for a in sorted_nodes:
        if a.node_type not in overlay_types:
            continue
        for b in sorted_nodes:
            if b.node_id == a.node_id:
                continue
            if len(a.polygon) < 8 or len(b.polygon) < 8:
                continue
            a_bbox = polygon_to_bbox(a.polygon[:8])
            b_bbox = polygon_to_bbox(b.polygon[:8])
            ix1 = max(a_bbox[0], b_bbox[0])
            iy1 = max(a_bbox[1], b_bbox[1])
            ix2 = min(a_bbox[2], b_bbox[2])
            iy2 = min(a_bbox[3], b_bbox[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter > 0:
                edges.append(LocalEdge(a.node_id, b.node_id, "OVERLAPS"))

    # EDIT_MARK special edges: INVERTS and REPLACES
    for n in sorted_nodes:
        if n.node_type != "EDIT_MARK":
            continue
        n_cx = sum(n.polygon[0::2]) / 4 if len(n.polygon) >= 8 else 0
        n_cy = sum(n.polygon[1::2]) / 4 if len(n.polygon) >= 8 else 0
        neighbors = []
        for m in sorted_nodes:
            if m.node_id == n.node_id or m.node_type not in text_types:
                continue
            m_cx = sum(m.polygon[0::2]) / 4 if len(m.polygon) >= 8 else 0
            m_cy = sum(m.polygon[1::2]) / 4 if len(m.polygon) >= 8 else 0
            d = abs(n_cx - m_cx) + abs(n_cy - m_cy)
            neighbors.append((d, m))
        neighbors.sort(key=lambda x: x[0])

        n_area = 0
        if len(n.polygon) >= 8:
            nb = polygon_to_bbox(n.polygon[:8])
            n_area = (nb[2] - nb[0]) * (nb[3] - nb[1])

        if n_area < 400 and len(neighbors) >= 2:
            # Small mark between two text nodes → likely inversion mark (勾乙)
            edges.append(LocalEdge(n.node_id, neighbors[0][1].node_id, "INVERTS"))
        elif len(neighbors) >= 1:
            # Larger mark overlapping text → likely alteration (涂改/墨钉)
            edges.append(LocalEdge(n.node_id, neighbors[0][1].node_id, "REPLACES"))

    return edges


class ONNXLayoutSVM(SVMBase):
    """ONNX-based document-layout SVM (YOLO / RT-DETR / LayoutLMv3).

    Loads an ONNX object-detection model, runs inference on the image
    patch, and converts detections into a ``LocalGraph`` with edges
    generated by the spatial rule engine.

    The model is expected to output:
      - boxes: [N, 4]  (x1, y1, x2, y2 in pixel coords)
      - scores: [N]
      - labels: [N]     (integer class ids)
    """

    LABEL_MAP: Dict[int, str] = {
        0: "MAIN_TEXT",
        1: "ANNOTATION",
        2: "SIDE_MARGINALIA",
        3: "SEAL",
        4: "EDIT_MARK",
        5: "PUNCTUATION",
        6: "IMAGE_REGION",
        7: "ADDED_TEXT",
        8: "HEADER",
        9: "INTERLINEAR",
    }

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        conf_threshold: float = 0.35,
        input_size: Tuple[int, int] = (640, 640),
    ):
        self.model_path = model_path
        self.device = device
        self.conf_threshold = conf_threshold
        self.input_size = input_size
        self._session = None

    def _load_model(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("onnxruntime required: pip install onnxruntime-gpu")
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.device == "cuda"
            else ["CPUExecutionProvider"]
        )
        self._session = ort.InferenceSession(self.model_path, providers=providers)

    def _preprocess(self, image_patch: Any) -> Any:
        """Resize image to model input size and convert to NCHW float32."""
        import numpy as _np
        try:
            from PIL import Image as _Image
        except ImportError:
            raise ImportError("Pillow required for ONNX SVM preprocessing")

        if hasattr(image_patch, "resize"):
            img = image_patch.resize(self.input_size)
        else:
            img = _Image.fromarray(image_patch).resize(self.input_size)

        arr = _np.array(img, dtype=_np.float32) / 255.0
        if arr.ndim == 2:
            arr = _np.stack([arr] * 3, axis=-1)
        return arr.transpose(2, 0, 1)[None, ...]  # (1, 3, H, W)

    def extract(
        self,
        image_patch: Any = None,
        patch_bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> LocalGraph:
        if image_patch is None:
            raise ValueError("ONNXLayoutSVM requires an actual image patch")

        if self._session is None:
            self._load_model()

        input_tensor = self._preprocess(image_patch)
        input_name = self._session.get_inputs()[0].name
        outputs = self._session.run(None, {input_name: input_tensor})

        boxes = outputs[0][0]   # (N, 4)
        scores = outputs[1][0]  # (N,)
        labels = outputs[2][0]  # (N,)

        scale_x = 1000.0 / self.input_size[0]
        scale_y = 1000.0 / self.input_size[1]

        nodes: List[LocalNode] = []
        for i in range(len(scores)):
            if scores[i] < self.conf_threshold:
                continue
            x1, y1, x2, y2 = boxes[i]
            x1, y1 = x1 * scale_x, y1 * scale_y
            x2, y2 = x2 * scale_x, y2 * scale_y
            label_id = int(labels[i])
            node_type = self.LABEL_MAP.get(label_id, "UNKNOWN")
            polygon = [x1, y1, x2, y1, x2, y2, x1, y2]
            nodes.append(LocalNode(
                node_id=f"det_{i}",
                polygon=[round(c, 1) for c in polygon],
                text="",
                node_type=node_type,
                confidence=round(float(scores[i]), 3),
            ))

        edges = _infer_edges_by_spatial_rules(nodes)
        return LocalGraph(nodes=nodes, edges=edges)
