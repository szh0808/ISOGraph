"""
IsoGraph Environment — Role C Production Implementation.

Drop-in replacement for A's DummyEnvironment.  Integrates:
  - image_utils   (Zoom action → crop & resize)
  - svm_wrapper   (Call_SVM → local symbolic graph Gl)
  - fgw_verification (FGW optimal transport → T*, S_node, S_edge, S_order)
  - dgr_generator (Diagnostic Graph Report → natural-language feedback)

Interface contract with A's ActionInterceptor:
  env.step(action_str)  →  ActionResult(action_type, action_params, feedback)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

from .image_utils import crop_and_resize, describe_patch, polygon_to_bbox
from .svm_wrapper import DummySVM, SVMBase, LocalGraph
from .fgw_verification import FGWVerifier, FGWResult
from .dgr_generator import DGRGenerator, DGRConfig
from .graph_schema import load_oracle_graph, ImageDataSchema

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore


# ============================================================================
# Re-export A-compatible types so that A can import from here
# ============================================================================

class ActionType(Enum):
    ZOOM = "zoom"
    CALL_SVM = "call_svm"
    UNKNOWN = "unknown"


@dataclass
class ActionResult:
    action_type: ActionType
    action_params: dict
    feedback: str
    is_terminal: bool = False


# ============================================================================
# Main environment class
# ============================================================================

class IsoGraphEnvironment:
    """Production VE-MDP environment for IsoGraph.

    Replaces ``DummyEnvironment`` from A's codebase with real:
      * image cropping (Zoom)
      * SVM-based layout extraction (Call_SVM)
      * FGW verification + DGR report generation

    Args:
        oracle_graph_path: Path to the oracle graph JSON validated by
            ``graph_schema.ImageDataSchema``.
        image_path: Optional path to the source image.  When ``None``,
            Zoom returns a textual description instead of a real crop.
        svm_backend: ``"dummy"`` uses oracle-based simulation;
            ``"onnx"`` will load an ONNX SVM model.
        svm_model_path: Required when ``svm_backend="onnx"``.
        fgw_alpha: Wasserstein / GW trade-off for FGW.
        dgr_config: Custom DGR thresholds (tau_n, tau_e, tau_o).
        device: ``"cpu"`` or ``"cuda"``.
    """

    def __init__(
        self,
        oracle_graph_path: Optional[str] = None,
        image_path: Optional[str] = None,
        svm_backend: str = "dummy",
        svm_model_path: Optional[str] = None,
        fgw_alpha: float = 0.5,
        dgr_config: Optional[DGRConfig] = None,
        device: str = "cpu",
    ):
        self.device = device

        # ---- Load and validate oracle graph ----
        self.image_data: Optional[ImageDataSchema] = None
        self.oracle_graph: Dict[str, Any] = {"nodes": [], "edges": []}
        self.image_id = "unknown"
        self.scenario = "unknown"
        self.img_width = 1000
        self.img_height = 1000

        if oracle_graph_path:
            self._load_oracle(oracle_graph_path)

        # ---- Image ----
        self.image: Optional[Any] = None
        if image_path and Image is not None:
            try:
                self.image = Image.open(image_path).convert("RGB")
            except Exception:
                self.image = None

        # ---- SVM ----
        self.svm: SVMBase
        if svm_backend == "onnx" and svm_model_path:
            from .svm_wrapper import ONNXLayoutSVM
            self.svm = ONNXLayoutSVM(svm_model_path, device=device)
        else:
            self.svm = DummySVM(oracle_graph=self.oracle_graph)

        # ---- Accumulated local evidence ----
        self._accumulated_local: LocalGraph = LocalGraph()

        # ---- VE-MDP internal state: last zoom patch (I_local) ----
        self._last_patch: Optional[Any] = None
        self._last_patch_bbox: Optional[tuple] = None

        # ---- Verifier & DGR ----
        self.fgw_verifier = FGWVerifier(alpha=fgw_alpha)
        self.dgr_generator = DGRGenerator(config=dgr_config or DGRConfig())

        # ---- Action parsing patterns ----
        self._zoom_re = re.compile(
            r"<zoom>\s*\[([\d.\s,]+)\]\s*</zoom>", re.IGNORECASE
        )
        self._svm_re = re.compile(r"<call_svm>", re.IGNORECASE)

    # ------------------------------------------------------------------
    # Oracle loading
    # ------------------------------------------------------------------

    def _load_oracle(self, path: str) -> None:
        try:
            self.image_data = load_oracle_graph(path)
            og = self.image_data.oracle_graph
            self.oracle_graph = {
                "nodes": [n.model_dump(mode="json") for n in og.nodes],
                "edges": [e.model_dump(mode="json") for e in og.edges],
            }
            self.image_id = self.image_data.image_id
            self.scenario = self.image_data.adversarial_scenario
            self.img_width = self.image_data.metadata.width
            self.img_height = self.image_data.metadata.height
        except Exception:
            # Fallback: try raw JSON without Pydantic validation
            try:
                with open(path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self.oracle_graph = raw.get("oracle_graph", raw)
                self.image_id = raw.get("image_id", "unknown")
                self.scenario = raw.get("adversarial_scenario", "unknown")
                meta = raw.get("metadata", {})
                self.img_width = meta.get("width", 1000)
                self.img_height = meta.get("height", 1000)
            except Exception:
                pass

    # ==================================================================
    # Member C Interface: step_zoom
    # ==================================================================

    def step_zoom(self, polygon: List[float]) -> str:
        """Zoom into a region of the image.

        Caches the cropped patch internally as ``I_local(t)`` so that
        a subsequent ``step_svm()`` call can consume it — this forms the
        Navigate → Extract closed loop described in the VE-MDP paper.
        """
        if len(polygon) < 4:
            return "[VE-MDP Zoom] ERROR: need at least 4 coordinates."

        bbox = polygon_to_bbox(polygon[:8] if len(polygon) >= 8 else polygon)
        self._last_patch_bbox = bbox

        if self.image is not None:
            try:
                patch = crop_and_resize(
                    self.image, polygon,
                    target_size=(448, 448),
                    coord_range=max(self.img_width, self.img_height),
                )
                self._last_patch = patch
                w = int(bbox[2] - bbox[0])
                h = int(bbox[3] - bbox[1])
                return (
                    f"[VE-MDP Zoom] Cropped region "
                    f"bbox=({bbox[0]:.0f},{bbox[1]:.0f},{bbox[2]:.0f},{bbox[3]:.0f}), "
                    f"patch size {w}x{h} pixels, resized to 448x448. "
                    f"Local patch ready for SVM analysis."
                )
            except Exception as exc:
                self._last_patch = None
                return f"[VE-MDP Zoom] Crop failed: {exc}"
        else:
            self._last_patch = None
            return describe_patch(
                polygon,
                image_width=self.img_width,
                image_height=self.img_height,
            )

    # ==================================================================
    # Member C Interface: step_svm
    # ==================================================================

    def step_svm(self, image_patch: Any = None) -> str:
        """Invoke the SVM and return a serialized local graph Gl.

        Uses the most recent ``step_zoom`` patch (``I_local``) when
        *image_patch* is not explicitly provided.
        """
        patch = image_patch if image_patch is not None else self._last_patch
        bbox = self._last_patch_bbox

        try:
            local_graph = self.svm.extract(image_patch=patch, patch_bbox=bbox)
        except NotImplementedError:
            local_graph = DummySVM(self.oracle_graph).extract(patch_bbox=bbox)
        except Exception as exc:
            return f"[VE-MDP SVM] Extraction failed: {exc}"

        # Accumulate evidence
        self._merge_evidence(local_graph)

        graph_text = local_graph.to_text()
        return f"[VE-MDP SVM] Extracted local graph Gl:\n{graph_text}"

    def _merge_evidence(self, new_graph: LocalGraph) -> None:
        existing_ids = {n.node_id for n in self._accumulated_local.nodes}
        for n in new_graph.nodes:
            if n.node_id not in existing_ids:
                self._accumulated_local.nodes.append(n)
                existing_ids.add(n.node_id)
        existing_edges = {
            (e.source, e.target, e.edge_type)
            for e in self._accumulated_local.edges
        }
        for e in new_graph.edges:
            key = (e.source, e.target, e.edge_type)
            if key not in existing_edges:
                self._accumulated_local.edges.append(e)
                existing_edges.add(key)

    # ==================================================================
    # Member C Interface: get_dgr_feedback
    # ==================================================================

    def get_dgr_feedback(self, trajectory: Any = None) -> str:
        """Run FGW verification and return a DGR report.

        Args:
            trajectory: If provided and has a ``local_graph`` attribute,
                use that graph.  Otherwise use accumulated evidence.
        """
        local_dict: Dict[str, Any]
        if trajectory is not None and hasattr(trajectory, "local_graph"):
            local_dict = trajectory.local_graph
        elif self._accumulated_local.nodes:
            local_dict = self._accumulated_local.to_dict()
        else:
            local_dict = self._default_local_graph()

        if not self.oracle_graph.get("nodes"):
            return "[System Diagnostic Report]: Oracle graph not loaded."

        result: FGWResult = self.fgw_verifier.verify(local_dict, self.oracle_graph)
        return self.dgr_generator.generate(
            result,
            image_id=self.image_id,
            scenario=self.scenario,
        )

    def _default_local_graph(self) -> Dict[str, Any]:
        """Fallback when no evidence has been accumulated."""
        nodes = self.oracle_graph.get("nodes", [])[:3]
        return {
            "nodes": [
                {
                    "node_id": n.get("node_id", ""),
                    "polygon": n.get("polygon", [0] * 8),
                    "text": n.get("text", ""),
                    "type": n.get("type", "UNKNOWN"),
                }
                for n in nodes
            ],
            "edges": [
                {"source": nodes[0].get("node_id", ""), "target": nodes[1].get("node_id", ""), "type": "READS_AFTER"}
            ] if len(nodes) >= 2 else [],
        }

    # ==================================================================
    # step() — top-level dispatch (A's ActionInterceptor calls this)
    # ==================================================================

    def step(self, action: str) -> ActionResult:
        """Parse an action string and dispatch to the appropriate handler.

        Compatible with A's ``DummyEnvironment.step()`` signature.
        """
        # Zoom
        m = self._zoom_re.search(action)
        if m:
            coords_str = m.group(1)
            try:
                coords = [float(x.strip()) for x in coords_str.split(",") if x.strip()]
            except ValueError:
                coords = []
            if len(coords) >= 4:
                polygon = coords[:8] if len(coords) >= 8 else coords[:4] + [0, 0, 0, 0]
                feedback = self.step_zoom(polygon)
                return ActionResult(
                    action_type=ActionType.ZOOM,
                    action_params={"polygon": coords},
                    feedback=feedback,
                )

        # Call SVM
        if self._svm_re.search(action):
            feedback = self.step_svm()
            return ActionResult(
                action_type=ActionType.CALL_SVM,
                action_params={},
                feedback=feedback,
            )

        # Unknown
        return ActionResult(
            action_type=ActionType.UNKNOWN,
            action_params={},
            feedback="",
        )

    # ------------------------------------------------------------------
    # Housekeeping
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset accumulated evidence (start a new episode)."""
        self._accumulated_local = LocalGraph()
        self._last_patch = None
        self._last_patch_bbox = None
