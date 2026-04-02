#!/usr/bin/env python3
"""
Standalone evaluation script for IsoGraph Role C.

PPT首要任务: "写一个独立的评测脚本，输入一张真实的预测图和一张预言图，
必须能立刻弹出一句准确的DGR人话报错"

Usage:
    python -m C.eval_standalone \
        --predicted path/to/predicted_graph.json \
        --oracle    path/to/oracle_graph.json \
        [--image    path/to/source_image.png] \
        [--alpha    0.5] \
        [--tau_node 0.8] \
        [--tau_edge 0.7] \
        [--tau_order 0.6]

    # Or run the built-in demo with the oracle graph from A's repo:
    python -m C.eval_standalone --demo
"""

from __future__ import annotations

import argparse
import json
import sys
import os

# Allow running from the repo root  (python -m C.eval_standalone)
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from C.fgw_verification import FGWVerifier
from C.dgr_generator import DGRGenerator, DGRConfig


# ============================================================================
# Helpers
# ============================================================================

def _load_graph_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "oracle_graph" in data:
        return data["oracle_graph"]
    if "nodes" in data:
        return data
    raise ValueError(f"Cannot find 'oracle_graph' or 'nodes' key in {path}")


def _load_image_data(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def _make_demo_predicted() -> dict:
    """A predicted graph with deliberate errors for demo purposes."""
    return {
        "nodes": [
            {
                "node_id": "n_main1",
                "polygon": [850, 100, 950, 100, 950, 500, 850, 500],
                "text": "話說周瑞家的送了劉姥姥去後",
                "type": "MAIN_TEXT",
            },
            {
                "node_id": "n_main2",
                "polygon": [850, 500, 950, 500, 950, 900, 850, 900],
                "text": "便上來回王夫人話",
                "type": "MAIN_TEXT",
            },
            {
                "node_id": "n_side1",
                "polygon": [800, 500, 840, 500, 845, 600, 805, 600],
                "text": "不回鳳姐",
                "type": "SIDE_MARGINALIA",
            },
        ],
        "edges": [
            {"source": "n_main1", "target": "n_main2", "type": "READS_AFTER"},
            {"source": "n_main2", "target": "n_side1", "type": "READS_AFTER"},
        ],
    }


# ============================================================================
# Main
# ============================================================================

def evaluate(
    predicted_graph: dict,
    oracle_graph: dict,
    image_id: str = "unknown",
    scenario: str = "unknown",
    alpha: float = 0.5,
    tau_node: float = 0.8,
    tau_edge: float = 0.7,
    tau_order: float = 0.6,
    narrative: bool = False,
) -> str:
    """Run FGW verification + DGR generation and return the report text."""
    verifier = FGWVerifier(alpha=alpha)
    result = verifier.verify(predicted_graph, oracle_graph)

    cfg = DGRConfig(tau_node=tau_node, tau_edge=tau_edge, tau_order=tau_order,
                    narrative_mode=narrative)
    generator = DGRGenerator(config=cfg)
    report = generator.generate(result, image_id=image_id, scenario=scenario)
    return report


def evaluate_batch(
    pairs: list,
    alpha: float = 0.5,
    tau_node: float = 0.8,
    tau_edge: float = 0.7,
    tau_order: float = 0.6,
) -> dict:
    """Evaluate a list of (predicted, oracle, image_id, scenario) tuples.

    Returns summary statistics and per-sample scores.
    """
    verifier = FGWVerifier(alpha=alpha)
    cfg = DGRConfig(tau_node=tau_node, tau_edge=tau_edge, tau_order=tau_order)

    results = []
    for pred, orac, img_id, scen in pairs:
        r = verifier.verify(pred, orac)
        results.append({
            "image_id": img_id,
            "scenario": scen,
            "S_node": r.S_node,
            "S_edge": r.S_edge,
            "S_order": r.S_order,
            "SHR": r.structural_hallucination_rate,
        })

    if not results:
        return {"count": 0}

    import statistics
    s_nodes = [r["S_node"] for r in results]
    s_edges = [r["S_edge"] for r in results]
    s_orders = [r["S_order"] for r in results]
    shrs = [r["SHR"] for r in results]

    return {
        "count": len(results),
        "S_node_mean": statistics.mean(s_nodes),
        "S_edge_mean": statistics.mean(s_edges),
        "S_order_mean": statistics.mean(s_orders),
        "SHR_mean": statistics.mean(shrs),
        "SHR_std": statistics.stdev(shrs) if len(shrs) > 1 else 0.0,
        "per_sample": results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="IsoGraph standalone evaluation: predicted graph vs oracle graph"
    )
    parser.add_argument(
        "--predicted", type=str, default=None,
        help="Path to predicted graph JSON (nodes + edges)",
    )
    parser.add_argument(
        "--oracle", type=str, default=None,
        help="Path to oracle graph JSON (full ImageDataSchema or nodes + edges)",
    )
    parser.add_argument(
        "--batch_dir", type=str, default=None,
        help="Directory for batch eval: expects pred_*.json + oracle_*.json pairs",
    )
    parser.add_argument("--image", type=str, default=None, help="Source image (unused, for future)")
    parser.add_argument("--alpha", type=float, default=0.5, help="FGW alpha")
    parser.add_argument("--tau_node", type=float, default=0.8)
    parser.add_argument("--tau_edge", type=float, default=0.7)
    parser.add_argument("--tau_order", type=float, default=0.6)
    parser.add_argument("--narrative", action="store_true", help="Use narrative DGR style")
    parser.add_argument(
        "--demo", action="store_true",
        help="Run built-in demo with the oracle graph from A/SDPO/",
    )
    args = parser.parse_args()

    cfg_kw = dict(alpha=args.alpha, tau_node=args.tau_node,
                  tau_edge=args.tau_edge, tau_order=args.tau_order)

    # ---- batch mode ----
    if args.batch_dir:
        import glob as _glob
        pred_files = sorted(_glob.glob(os.path.join(args.batch_dir, "pred_*.json")))
        pairs = []
        for pf in pred_files:
            stem = os.path.basename(pf).replace("pred_", "oracle_")
            of = os.path.join(args.batch_dir, stem)
            if not os.path.exists(of):
                continue
            pred_g = _load_graph_json(pf)
            oraw = _load_image_data(of)
            orac_g = oraw.get("oracle_graph", oraw)
            pairs.append((pred_g, orac_g,
                          oraw.get("image_id", stem),
                          oraw.get("adversarial_scenario", "?")))
        summary = evaluate_batch(pairs, **cfg_kw)
        print("=" * 70)
        print(f"  Batch evaluation: {summary['count']} samples")
        print("=" * 70)
        if summary["count"]:
            print(f"  S_node  mean = {summary['S_node_mean']:.4f}")
            print(f"  S_edge  mean = {summary['S_edge_mean']:.4f}")
            print(f"  S_order mean = {summary['S_order_mean']:.4f}")
            print(f"  SHR     mean = {summary['SHR_mean']:.4f}  "
                  f"std = {summary['SHR_std']:.4f}")
        print("=" * 70)
        return

    # ---- single / demo mode ----
    if args.demo:
        oracle_path = os.path.join(
            _PARENT, "A", "SDPO", "global_oracle_graph_demo.json"
        )
        if not os.path.exists(oracle_path):
            print(f"ERROR: demo oracle graph not found at {oracle_path}", file=sys.stderr)
            sys.exit(1)
        raw = _load_image_data(oracle_path)
        oracle_graph = raw.get("oracle_graph", raw)
        image_id = raw.get("image_id", "demo")
        scenario = raw.get("adversarial_scenario", "demo")
        predicted_graph = _make_demo_predicted()
        print("=" * 70)
        print("  IsoGraph Role C — Standalone Evaluation (DEMO)")
        print("=" * 70)
    elif args.predicted and args.oracle:
        oracle_raw = _load_image_data(args.oracle)
        oracle_graph = oracle_raw.get("oracle_graph", oracle_raw)
        image_id = oracle_raw.get("image_id", "unknown")
        scenario = oracle_raw.get("adversarial_scenario", "unknown")
        predicted_graph = _load_graph_json(args.predicted)
        print("=" * 70)
        print("  IsoGraph Role C — Standalone Evaluation")
        print("=" * 70)
    else:
        parser.print_help()
        sys.exit(1)

    report = evaluate(
        predicted_graph, oracle_graph,
        image_id=image_id, scenario=scenario,
        narrative=args.narrative,
        **cfg_kw,
    )

    print()
    print(report)
    print()
    print("=" * 70)


if __name__ == "__main__":
    main()
