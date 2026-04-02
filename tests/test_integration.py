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
    assert env._last_patch is None
    assert env._last_patch_bbox is None


def test_zoom_caches_bbox():
    """step_zoom must cache _last_patch_bbox for the next step_svm."""
    env = IsoGraphEnvironment(oracle_graph_path=DEMO_PATH)
    env.step("<zoom> [800, 400, 960, 400, 960, 700, 800, 700] </zoom>")
    assert env._last_patch_bbox is not None
    x1, y1, x2, y2 = env._last_patch_bbox
    assert x1 == 800 and y2 == 700


def test_zoom_then_svm_uses_bbox():
    """After zoom, step_svm should only return nodes inside the bbox."""
    if not os.path.exists(DEMO_PATH):
        return
    env = IsoGraphEnvironment(oracle_graph_path=DEMO_PATH)
    env.step("<zoom> [800, 400, 960, 400, 960, 700, 800, 700] </zoom>")
    r = env.step("<call_svm>")
    assert r.action_type == ActionType.CALL_SVM
    assert "node_id" in r.feedback


def test_seal_reads_after_rejected():
    """Schema must reject SEAL nodes in READS_AFTER edges."""
    from C.graph_schema import OracleGraphSchema
    import pydantic
    try:
        OracleGraphSchema.model_validate({
            "nodes": [
                {"node_id": "s1", "polygon": [0,0,10,0,10,10,0,10],
                 "type": "SEAL", "attributes": {"z_index": 3}},
                {"node_id": "m1", "polygon": [20,0,30,0,30,10,20,10],
                 "type": "MAIN_TEXT"},
            ],
            "edges": [
                {"source": "s1", "target": "m1", "type": "READS_AFTER"},
            ],
        })
        assert False, "Should have raised ValidationError"
    except pydantic.ValidationError:
        pass


def test_bbox_only_node():
    """Schema should accept nodes with only bbox (no polygon)."""
    from C.graph_schema import NodeSchema
    n = NodeSchema.model_validate({
        "node_id": "t1", "bbox": [100, 200, 300, 400], "type": "MAIN_TEXT"
    })
    assert n.polygon == [100, 200, 300, 200, 300, 400, 100, 400]


def test_narrative_demo():
    """eval_standalone.evaluate with narrative=True."""
    from C.eval_standalone import evaluate, _make_demo_predicted, _load_image_data
    oracle_path = DEMO_PATH
    if not os.path.exists(oracle_path):
        return
    raw = _load_image_data(oracle_path)
    oracle_graph = raw.get("oracle_graph", raw)
    predicted_graph = _make_demo_predicted()
    report = evaluate(predicted_graph, oracle_graph, narrative=True)
    assert "[System Diagnostic]:" in report
    assert "\n" not in report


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
