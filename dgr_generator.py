"""
Diagnostic Graph Report (DGR) Generator — Section 3.3

Zero-parameter deterministic mapping  Φ(Gl, Gg, T*, {S_node, S_edge, S_order})
that translates FGW verification metrics into a natural-language diagnostic
report.  The DGR is appended to the MLLM's context window for Self-Teacher
conditioning in SDPO.

Design:
  - Three critique channels triggered by thresholds (τ_n, τ_e, τ_o)
  - Each channel traces errors back to specific node / edge instances via T*
  - Output format compatible with A's  feedback_template:
        [DGR Diagnostic Report]: {feedback_raw}
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .fgw_verification import FGWResult


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class DGRConfig:
    tau_node: float = 0.8
    tau_edge: float = 0.7
    tau_order: float = 0.6

    high_cost_threshold: float = 0.6
    max_listed_errors: int = 5


# ============================================================================
# DGR Generator
# ============================================================================

class DGRGenerator:
    """Generates natural-language Diagnostic Graph Reports from FGW results."""

    def __init__(self, config: Optional[DGRConfig] = None):
        self.cfg = config or DGRConfig()

    def generate(
        self,
        result: FGWResult,
        image_id: str = "unknown",
        scenario: str = "unknown",
    ) -> str:
        lines: List[str] = []
        lines.append("[System Diagnostic Report]:")
        lines.append(f"Image: {image_id} | Scenario: {scenario}")
        lines.append(
            f"Scores: S_node={result.S_node:.3f}, "
            f"S_edge={result.S_edge:.3f}, "
            f"S_order={result.S_order:.3f}"
        )
        lines.append("")

        # ---------- Node alignment critique ----------
        lines.append(self._node_critique(result))

        # ---------- Edge topology critique ----------
        lines.append(self._edge_critique(result))

        # ---------- Reading order critique ----------
        lines.append(self._order_critique(result))

        lines.append("")

        # ---------- Action guidance ----------
        lines.append(self._action_guidance(result))

        # ---------- Transport plan summary ----------
        lines.append(self._transport_summary(result))

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Critique channels
    # ------------------------------------------------------------------

    def _node_critique(self, r: FGWResult) -> str:
        if r.S_node >= self.cfg.tau_node:
            return (
                f"[OK] Semantic Entities: Alignment is strong "
                f"(S_node={r.S_node:.3f} >= {self.cfg.tau_node})."
            )

        parts = [
            f"[!!] Semantic Entity Issue (S_node={r.S_node:.3f} < "
            f"tau_n={self.cfg.tau_node}):"
        ]

        if r.missing_oracle_nodes:
            missing = r.missing_oracle_nodes[: self.cfg.max_listed_errors]
            parts.append(
                f"  Missing oracle entities: {', '.join(missing)}."
            )

        if r.extra_local_nodes:
            extra = r.extra_local_nodes[: self.cfg.max_listed_errors]
            parts.append(
                f"  Hallucinated entities (no good oracle match): {', '.join(extra)}."
            )

        high_cost = [
            (lid, gid, c) for lid, gid, c in r.matched_pairs
            if c > self.cfg.high_cost_threshold
        ]
        if high_cost:
            for lid, gid, c in high_cost[: self.cfg.max_listed_errors]:
                parts.append(
                    f"  Weak match: local '{lid}' -> oracle '{gid}' "
                    f"(cost={c:.2f}). Check bounding box and type."
                )

        parts.append(
            "  Suggestion: Use <zoom> to isolate dense regions and "
            "<call_svm> to re-extract entities."
        )
        return "\n".join(parts)

    def _edge_critique(self, r: FGWResult) -> str:
        if r.S_edge >= self.cfg.tau_edge:
            return (
                f"[OK] Spatial Topology: Structure is correct "
                f"(S_edge={r.S_edge:.3f} >= {self.cfg.tau_edge})."
            )

        parts = [
            f"[!!] Spatial Topology Issue (S_edge={r.S_edge:.3f} < "
            f"tau_e={self.cfg.tau_edge}):"
        ]

        missing_edges = [
            e for e in r.misaligned_edges if e.get("status") == "missing_in_local"
        ]
        spurious_edges = [
            e for e in r.misaligned_edges if e.get("status") == "spurious_in_local"
        ]

        for e in missing_edges[: self.cfg.max_listed_errors]:
            src = e.get("expected_source", "?")
            tgt = e.get("expected_target", "?")
            etype = e.get("expected_type", "?")
            parts.append(
                f"  Missing edge: '{src}' --[{etype}]--> '{tgt}'. "
                f"This relationship exists in the oracle but was not captured."
            )

        for e in spurious_edges[: self.cfg.max_listed_errors]:
            src = e.get("actual_source", "?")
            tgt = e.get("actual_target", "?")
            etype = e.get("actual_type", "?")
            parts.append(
                f"  Spurious edge: '{src}' --[{etype}]--> '{tgt}'. "
                f"This relationship does not exist in the oracle graph."
            )

        if missing_edges:
            annotates_missing = [
                e for e in missing_edges
                if e.get("expected_type") == "ANNOTATES"
            ]
            if annotates_missing:
                parts.append(
                    "  Note: ANNOTATES edges connect marginalia/annotations "
                    "to their anchoring main-text nodes. The layout dictates "
                    "a parallel branching topology, not a linear chain."
                )

        parts.append(
            "  Suggestion: Re-examine the spatial containment and "
            "adjacency relationships between detected regions."
        )
        return "\n".join(parts)

    def _order_critique(self, r: FGWResult) -> str:
        if r.S_order >= self.cfg.tau_order:
            return (
                f"[OK] Reading Order: Sequence is consistent "
                f"(S_order={r.S_order:.3f} >= {self.cfg.tau_order})."
            )

        parts = [
            f"[!!] Sequential Logic Issue (S_order={r.S_order:.3f} < "
            f"tau_o={self.cfg.tau_order}):"
        ]
        parts.append(
            "  The reading order of matched nodes disagrees with the "
            "oracle traversal sequence (Kendall tau is low)."
        )

        if r.inverted_order_pairs:
            for a, b in r.inverted_order_pairs[: self.cfg.max_listed_errors]:
                parts.append(
                    f"  Order inversion: '{a}' and '{b}' appear in the "
                    f"wrong relative order compared to the oracle."
                )

        parts.append(
            "  Suggestion: Marginalia notes follow a parallel branching "
            "reading order, not a linear flattening of columns."
        )
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Summaries & guidance
    # ------------------------------------------------------------------

    def _action_guidance(self, r: FGWResult) -> str:
        failed: List[str] = []
        if r.S_node < self.cfg.tau_node:
            failed.append("entity recognition")
        if r.S_edge < self.cfg.tau_edge:
            failed.append("spatial topology")
        if r.S_order < self.cfg.tau_order:
            failed.append("reading order")

        if not failed:
            return (
                "All structural checks passed. The trajectory demonstrates "
                "correct spatial reasoning over the document layout."
            )
        return (
            f"Please revise the following structural aspects: "
            f"{', '.join(failed)}. "
            f"Use <zoom> to isolate dense regions and <call_svm> to "
            f"extract precise local symbolic graphs before reasoning "
            f"about reading order."
        )

    def _transport_summary(self, r: FGWResult) -> str:
        parts = ["[Transport Plan Summary]:"]
        for lid, gid, cost in r.matched_pairs:
            quality = "good" if cost < 0.3 else ("fair" if cost < 0.6 else "poor")
            parts.append(f"  {lid} -> {gid} (cost={cost:.2f}, {quality})")
        return "\n".join(parts)
