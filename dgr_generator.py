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
from typing import Dict, List, Optional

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
    narrative_mode: bool = False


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
        if self.cfg.narrative_mode:
            return self._generate_narrative(result, image_id, scenario)
        return self._generate_structured(result, image_id, scenario)

    # ------------------------------------------------------------------
    # Structured mode (original)
    # ------------------------------------------------------------------

    def _generate_structured(
        self,
        result: FGWResult,
        image_id: str,
        scenario: str,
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

        lines.append(self._node_critique(result))
        lines.append(self._edge_critique(result))
        if result.S_edge_spatial < self.cfg.tau_edge:
            lines.append(self._spatial_critique(result))
        lines.append(self._order_critique(result))

        if result.detected_hallucination_types:
            lines.append(self._hallucination_type_critique(result))

        lines.append("")
        lines.append(self._action_guidance(result))
        lines.append(self._transport_summary(result))

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Narrative mode — single flowing paragraph matching the paper's
    # DGR example (Slide 23 / Section 3.3)
    # ------------------------------------------------------------------

    def _generate_narrative(
        self,
        result: FGWResult,
        image_id: str,
        scenario: str,
    ) -> str:
        r = result
        parts: List[str] = []

        parts.append("[System Diagnostic]:")

        # ---- Node channel ----
        if r.S_node >= self.cfg.tau_node:
            parts.append(
                f"Semantic alignment is strong (S_node={r.S_node:.2f})."
            )
        else:
            missing_str = ""
            if r.missing_oracle_nodes:
                names = ", ".join(
                    f"'{n}'" for n in r.missing_oracle_nodes[:3]
                )
                missing_str = f" Missing entities: {names}."
            parts.append(
                f"Semantic alignment is poor (S_node={r.S_node:.2f}). "
                f"The local graph does not fully cover the oracle nodes."
                f"{missing_str}"
            )

        # ---- Edge channel ----
        if r.S_edge >= self.cfg.tau_edge:
            if r.S_node >= self.cfg.tau_node:
                pass  # nothing to add
            else:
                parts.append(
                    f"Spatial topology is acceptable "
                    f"(S_edge={r.S_edge:.2f})."
                )
        else:
            detail = self._narrative_edge_detail(r)
            parts.append(
                f"Spatial topology is distorted "
                f"(S_edge={r.S_edge:.2f}).{detail}"
            )

        # ---- Order channel ----
        if r.S_order < self.cfg.tau_order:
            inv_detail = ""
            if r.inverted_order_pairs:
                a, b = r.inverted_order_pairs[0]
                inv_detail = (
                    f" For instance, '{a}' and '{b}' appear in the "
                    f"wrong relative order."
                )
            parts.append(
                f"Consequently, the reading order is inconsistent "
                f"(Kendall tau={r.S_order:.2f}).{inv_detail}"
            )

        # ---- Guidance ----
        failed = []
        if r.S_node < self.cfg.tau_node:
            failed.append("entity recognition")
        if r.S_edge < self.cfg.tau_edge:
            failed.append("spatial topology")
        if r.S_order < self.cfg.tau_order:
            failed.append("reading order")

        if failed:
            parts.append(
                f"Please revise {', '.join(failed)} and reconstruct "
                f"the logical edges based on this feedback."
            )

        return " ".join(parts)

    def _narrative_edge_detail(self, r: FGWResult) -> str:
        missing = [
            e for e in r.misaligned_edges
            if e.get("status") == "missing_in_local"
        ]
        spurious = [
            e for e in r.misaligned_edges
            if e.get("status") == "spurious_in_local"
        ]
        parts: List[str] = []

        if spurious:
            e = spurious[0]
            src = e.get("actual_source", "?")
            tgt = e.get("actual_target", "?")
            etype = e.get("actual_type", "?")
            parts.append(
                f" Structural Error: You incorrectly connected "
                f"'{src}' to '{tgt}' with a {etype} edge."
            )

        if missing:
            e = missing[0]
            src = e.get("expected_source", "?")
            tgt = e.get("expected_target", "?")
            etype = e.get("expected_type", "?")
            if etype == "ANNOTATES":
                parts.append(
                    f" The layout dictates that '{src}' should "
                    f"ANNOTATE '{tgt}' via a parallel branching "
                    f"topology, not a linear chain."
                )
            else:
                parts.append(
                    f" Expected edge: '{src}' --[{etype}]--> '{tgt}' "
                    f"is missing."
                )

        return "".join(parts)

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

    def _spatial_critique(self, r: FGWResult) -> str:
        parts = [
            f"[!!] Spatial Relationship Issue (S_edge_spatial="
            f"{r.S_edge_spatial:.3f} < tau_e={self.cfg.tau_edge}):"
        ]
        annotates_issues = [
            e for e in r.misaligned_edges
            if e.get("expected_type") == "ANNOTATES"
            and e.get("status") == "missing_in_local"
        ]
        overlaps_issues = [
            e for e in r.misaligned_edges
            if e.get("expected_type") == "OVERLAPS"
            and e.get("status") == "missing_in_local"
        ]
        for e in annotates_issues[:self.cfg.max_listed_errors]:
            parts.append(
                f"  Missing ANNOTATES: '{e['expected_source']}' should "
                f"annotate '{e['expected_target']}' but the relationship "
                f"was not captured."
            )
        for e in overlaps_issues[:self.cfg.max_listed_errors]:
            parts.append(
                f"  Missing OVERLAPS: '{e['expected_source']}' visually "
                f"covers '{e['expected_target']}' but this was not detected."
            )
        return "\n".join(parts)

    _HALLUCINATION_TEMPLATES: Dict[str, str] = {
        "SEAL_INTRUSION": (
            "You incorrectly inserted a seal entity into the logical "
            "reading chain. Seals are z_index=3 visual overlays and "
            "must be skipped in READS_AFTER order."
        ),
        "ANNOTATION_MIXING": (
            "Marginalia/annotations were incorrectly chained into the "
            "main text via READS_AFTER. They should branch in parallel "
            "via ANNOTATES edges, not flatten into a linear sequence."
        ),
        "INVERSION_IGNORED": (
            "An inversion mark (勾乙) was detected in the oracle but "
            "the corresponding INVERTS edge is missing. The reading "
            "order of the affected segment should be reversed."
        ),
        "ALTERATION_IGNORED": (
            "An alteration mark (涂改/墨钉) was detected in the oracle "
            "but the REPLACES edge is missing. The struck-through text "
            "should not appear in the reading chain."
        ),
        "PUNCTUATION_MISREAD": (
            "Punctuation marks (句读圈点) were incorrectly inserted "
            "into the READS_AFTER chain. They are visual markers, not "
            "textual content."
        ),
        "MARGINALIA_MISALIGNMENT": (
            "An ANNOTATES edge is missing or misdirected. A marginalia "
            "note was not linked to its correct anchoring main-text "
            "node."
        ),
        "COLOR_CONFUSION": (
            "Nodes with different ink colors (e.g. red annotation vs "
            "black main text) were conflated. Color defines separate "
            "topological layers."
        ),
    }

    def _hallucination_type_critique(self, r: FGWResult) -> str:
        parts = ["[!!] Detected hallucination patterns:"]
        for ht in r.detected_hallucination_types:
            msg = self._HALLUCINATION_TEMPLATES.get(
                ht, f"  Hallucination type: {ht}"
            )
            parts.append(f"  [{ht}] {msg}")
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
