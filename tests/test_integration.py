"""
End-to-end integration tests for Role C.

Exercises the full pipeline:
  Oracle JSON → Pydantic validation → SVM (dummy) → FGW → DGR → step()
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from C.graph_schema import load_oracle_graph, ImageDataSchema, NodeType, EdgeType
from C.isograph_env_c import IsoGraphEnvironment, ActionType, ActionResult
from C.fgw_verification import FGWVerifier
from C.svm_wrapper import DummySVM

DEMO_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "A", "SDPO", "global_oracle_graph_demo.json",
)


# -- Schema tests -----------------------------------------------------------

def test_schema_load():
    if not os.path.exists(DEMO_PATH):
        print("  SKIP  test_schema_load (demo file not found)")
        return
    data = load_oracle_graph(DEMO_PATH)
    assert isinstance(data, ImageDataSchema)
    assert data.image_id == "hongloumeng_jiaxu_001"
    assert len(data.oracle_graph.nodes) == 7
    assert len(data.oracle_graph.edges) == 6


def test_schema_node_types():
    if not os.path.exists(DEMO_PATH):
        return
    data = load_oracle_graph(DEMO_PATH)
    types = {n.type for n in data.oracle_graph.nodes}
    assert NodeType.MAIN_TEXT in types
    assert NodeType.SIDE_MARGINALIA in types


# -- Environment step tests -------------------------------------------------

def test_env_step_zoom():
    env = IsoGraphEnvironment(oracle_graph_path=DEMO_PATH)
    result = env.step("<zoom> [850, 100, 950, 100, 950, 500, 850, 500] </zoom>")
    assert result.action_type == ActionType.ZOOM
    assert "Zoom" in result.feedback or "Cropped" in result.feedback


def test_env_step_svm():
    env = IsoGraphEnvironment(oracle_graph_path=DEMO_PATH)
    result = env.step("<call_svm>")
    assert result.action_type == ActionType.CALL_SVM
    assert "SVM" in result.feedback
    assert "node_id" in result.feedback


def test_env_step_unknown():
    env = IsoGraphEnvironment(oracle_graph_path=DEMO_PATH)
    result = env.step("hello world")
    assert result.action_type == ActionType.UNKNOWN
    assert result.feedback == ""


def test_env_dgr_feedback():
    env = IsoGraphEnvironment(oracle_graph_path=DEMO_PATH)
    dgr = env.get_dgr_feedback()
    assert "System Diagnostic Report" in dgr
    assert "S_node" in dgr


# -- DummySVM tests ----------------------------------------------------------

def test_dummy_svm_extract():
    if not os.path.exists(DEMO_PATH):
        return
    with open(DEMO_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    oracle = data["oracle_graph"]
    svm = DummySVM(oracle_graph=oracle)
    lg = svm.extract(patch_bbox=(800, 400, 960, 700))
    assert len(lg.nodes) > 0
    text = lg.to_text()
    assert "node_id" in text


# -- Full pipeline test ------------------------------------------------------

def test_full_pipeline():
    """Simulate a full episode: zoom → svm → dgr."""
    if not os.path.exists(DEMO_PATH):
        return
    env = IsoGraphEnvironment(oracle_graph_path=DEMO_PATH)

    r1 = env.step("<zoom> [800, 400, 960, 400, 960, 700, 800, 700] </zoom>")
    assert r1.action_type == ActionType.ZOOM

    r2 = env.step("<call_svm>")
    assert r2.action_type == ActionType.CALL_SVM

    dgr = env.get_dgr_feedback()
    assert "S_node" in dgr
    assert "S_edge" in dgr
    assert "S_order" in dgr
    print(f"  DGR preview (first 200 chars): {dgr[:200]}...")


def test_reset():
    env = IsoGraphEnvironment(oracle_graph_path=DEMO_PATH)
    env.step("<call_svm>")
    env.reset()
    assert len(env._accumulated_local.nodes) == 0


# -- run --------------------------------------------------------------------

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  PASS  {name}")
            except Exception as exc:
                print(f"  FAIL  {name}: {exc}")
    print("Done.")
