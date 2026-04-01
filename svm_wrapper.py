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

class ONNXLayoutSVM(SVMBase):
    """ONNX-based document-layout SVM (LayoutLMv3 / YOLO / RT-DETR).

    To be implemented when ONNX model weights are available.
    The interface is intentionally kept identical to DummySVM so that
    IsoGraphEnvironment can switch backends via config.
    """

    def __init__(self, model_path: str, device: str = "cpu"):
        self.model_path = model_path
        self.device = device
        self._session = None

    def _load_model(self) -> None:
        try:
            import onnxruntime as ort
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if self.device == "cuda"
                else ["CPUExecutionProvider"]
            )
            self._session = ort.InferenceSession(self.model_path, providers=providers)
        except ImportError:
            raise ImportError("onnxruntime required: pip install onnxruntime-gpu")

    def extract(
        self,
        image_patch: Any = None,
        patch_bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> LocalGraph:
        if self._session is None:
            self._load_model()
        raise NotImplementedError(
            "ONNXLayoutSVM.extract() requires model weights. "
            "Use DummySVM for development."
        )
