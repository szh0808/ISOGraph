"""Unit tests for dgr_generator module."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from C.fgw_verification import FGWResult, FGWVerifier
from C.dgr_generator import DGRGenerator, DGRConfig


def _make_result(s_node=0.9, s_edge=0.8, s_order=0.7, **kwargs) -> FGWResult:
    return FGWResult(
        S_node=s_node, S_edge=s_edge, S_order=s_order,
        matched_pairs=kwargs.get("matched", [("n1", "g1", 0.1)]),
        missing_oracle_nodes=kwargs.get("missing", []),
        extra_local_nodes=kwargs.get("extra", []),
        misaligned_edges=kwargs.get("misaligned", []),
        inverted_order_pairs=kwargs.get("inverted", []),
    )


def test_all_pass():
    gen = DGRGenerator()
    report = gen.generate(_make_result())
    assert "[OK] Semantic Entities" in report
    assert "[OK] Spatial Topology" in report
    assert "[OK] Reading Order" in report
    assert "All structural checks passed" in report


def test_node_failure():
    gen = DGRGenerator(DGRConfig(tau_node=0.95))
    r = _make_result(s_node=0.5, missing=["g_missing1"])
    report = gen.generate(r)
    assert "[!!] Semantic Entity Issue" in report
    assert "g_missing1" in report


def test_edge_failure():
    gen = DGRGenerator()
    r = _make_result(s_edge=0.3, misaligned=[
        {"expected_source": "A", "expected_target": "B", "expected_type": "ANNOTATES", "status": "missing_in_local"},
    ])
    report = gen.generate(r)
    assert "[!!] Spatial Topology Issue" in report
    assert "ANNOTATES" in report


def test_order_failure():
    gen = DGRGenerator()
    r = _make_result(s_order=0.2, inverted=[("n1", "n2")])
    report = gen.generate(r)
    assert "[!!] Sequential Logic Issue" in report
    assert "n1" in report and "n2" in report


def test_report_contains_scores():
    gen = DGRGenerator()
    report = gen.generate(_make_result(s_node=0.75, s_edge=0.55, s_order=0.42))
    assert "0.750" in report
    assert "0.550" in report
    assert "0.420" in report


def test_transport_summary():
    gen = DGRGenerator()
    r = _make_result(matched=[("local_1", "oracle_1", 0.15)])
    report = gen.generate(r)
    assert "local_1 -> oracle_1" in report
    assert "good" in report


# -- run --------------------------------------------------------------------

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  PASS  {name}")
            except Exception as exc:
                print(f"  FAIL  {name}: {exc}")
    print("Done.")
