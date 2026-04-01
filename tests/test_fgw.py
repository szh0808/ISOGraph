"""Unit tests for fgw_verification module."""

import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
from C.fgw_verification import (
    build_semantic_cost_matrix,
    build_adjacency_matrix,
    compute_fgw_transport,
    compute_node_score,
    compute_edge_score,
    compute_order_score,
    FGWVerifier,
)


# -- fixtures ---------------------------------------------------------------

ORACLE_NODES = [
    {"node_id": "n1", "polygon": [100, 100, 200, 100, 200, 300, 100, 300], "type": "MAIN_TEXT"},
    {"node_id": "n2", "polygon": [100, 300, 200, 300, 200, 500, 100, 500], "type": "MAIN_TEXT"},
    {"node_id": "n3", "polygon": [50, 300, 90, 300, 90, 400, 50, 400], "type": "SIDE_MARGINALIA"},
]
ORACLE_EDGES = [
    {"source": "n1", "target": "n2", "type": "READS_AFTER"},
    {"source": "n3", "target": "n2", "type": "ANNOTATES"},
]


def test_cost_matrix_shape():
    local = ORACLE_NODES[:2]
    C = build_semantic_cost_matrix(local, ORACLE_NODES)
    assert C.shape == (2, 3), f"Expected (2,3), got {C.shape}"


def test_cost_matrix_self_zero():
    """Matching a node to itself should give near-zero cost."""
    C = build_semantic_cost_matrix(ORACLE_NODES, ORACLE_NODES)
    for i in range(len(ORACLE_NODES)):
        assert C[i, i] < 0.01, f"Diagonal cost C[{i},{i}]={C[i,i]} should be ~0"


def test_adjacency_matrix():
    A = build_adjacency_matrix(ORACLE_NODES, ORACLE_EDGES)
    assert A.shape == (3, 3)
    assert A[0, 1] == 1.0, "n1 -> n2 edge missing"
    assert A[2, 1] == 1.0, "n3 -> n2 edge missing"
    assert A[1, 0] == 0.0, "reverse edge should not exist"


def test_transport_plan_sums():
    C = build_semantic_cost_matrix(ORACLE_NODES, ORACLE_NODES)
    A = build_adjacency_matrix(ORACLE_NODES, ORACLE_EDGES)
    T = compute_fgw_transport(C, A, A, alpha=0.5)
    assert T.shape == (3, 3)
    row_sums = T.sum(axis=1)
    for s in row_sums:
        assert abs(s - 1.0 / 3) < 0.05, f"Row sum {s} deviates from 1/n"


def test_perfect_scores():
    """Identical graphs should yield scores close to 1.0."""
    verifier = FGWVerifier(alpha=0.5)
    oracle = {"nodes": ORACLE_NODES, "edges": ORACLE_EDGES}
    result = verifier.verify(oracle, oracle)
    assert result.S_node > 0.9, f"S_node={result.S_node} too low for identical graphs"
    assert result.S_edge > 0.8, f"S_edge={result.S_edge} too low"
    assert result.S_order >= 0.5, f"S_order={result.S_order} too low"


def test_degraded_local_graph():
    """A local graph missing nodes and edges should have lower scores."""
    verifier = FGWVerifier()
    local = {
        "nodes": ORACLE_NODES[:1],
        "edges": [],
    }
    oracle = {"nodes": ORACLE_NODES, "edges": ORACLE_EDGES}
    result = verifier.verify(local, oracle)
    assert result.S_node < 0.95
    assert len(result.missing_oracle_nodes) > 0


def test_empty_local():
    verifier = FGWVerifier()
    result = verifier.verify({"nodes": [], "edges": []}, {"nodes": ORACLE_NODES, "edges": ORACLE_EDGES})
    assert result.S_node == 0.0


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
