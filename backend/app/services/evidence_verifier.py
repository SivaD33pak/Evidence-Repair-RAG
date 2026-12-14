"""Phase 13 Evidence Verifier for before-vs-after retrieval repair verification.

Compares ``previous_evidence`` against ``repaired_evidence`` deterministically across
7 dimensions (relevance, question coverage, completeness, diversity, duplicate content,
supporting chunk availability, and contradictory evidence) using consistent assessment
scales. Never treats raw score increases or larger chunk counts alone as proof of
improvement, and never conflates online verification with offline labeled evaluation.
"""

from __future__ import annotations

from typing import Any

from backend.app.config import Settings, get_settings
from backend.app.schemas.evidence import EvidenceInspectionResult
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.schemas.verification import (
    VerificationDecision,
    VerificationOutcome,
    VerificationResult,
)
from backend.app.services.evidence_inspector import (
    DeterministicEvidenceAudit,
    EvidenceInspector,
    audit_evidence_chunks,
)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp a float into [low, high] rounded to 4 decimal places."""
    return round(max(low, min(high, float(value))), 4)


def _real_unique_ids(
    candidate_ids: list[str],
    chunks: list[RetrievalResult],
) -> list[str]:
    """Filter candidate_ids to unique real chunk_ids present in ``chunks``."""
    valid_ids = {c.chunk_id for c in chunks}
    kept: list[str] = []
    seen: set[str] = set()
    for cid in candidate_ids:
        if cid in valid_ids and cid not in seen:
            seen.add(cid)
            kept.append(cid)
    return kept


class EvidenceVerifier:
    """Deterministically verifies whether a repair genuinely improved evidence quality."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        evidence_inspector: EvidenceInspector | None = None,
    ) -> None:
        self.settings = get_settings() if settings is None else settings
        self._inspector = evidence_inspector or EvidenceInspector(
            min_relevance=self.settings.evidence_min_relevance,
            min_coverage=self.settings.evidence_min_coverage,
            min_completeness=self.settings.evidence_min_completeness,
            inspection_mode="heuristic",
        )

    def _align_inspections(
        self,
        query: str,
        previous_evidence: list[RetrievalResult],
        repaired_evidence: list[RetrievalResult],
        previous_inspection: EvidenceInspectionResult,
        repaired_inspection: EvidenceInspectionResult,
    ) -> tuple[EvidenceInspectionResult, EvidenceInspectionResult, bool, str]:
        """Ensure before and after inspections share the same assessment scale.

        If ``previous_inspection`` and ``repaired_inspection`` used different methods
        (for example, ``"combined"`` before repair and ``"heuristic"`` fallback after),
        both evidence lists are evaluated with the deterministic heuristic inspector so
        unrelated score scales are never compared directly.
        """
        if previous_inspection.inspection_method == repaired_inspection.inspection_method:
            return (
                previous_inspection,
                repaired_inspection,
                False,
                repaired_inspection.inspection_method,
            )

        norm_prev = self._inspector._inspect_heuristic(query, previous_evidence)
        norm_new = self._inspector._inspect_heuristic(query, repaired_evidence)
        return norm_prev, norm_new, True, "heuristic"

    def _compute_composite_delta(
        self,
        *,
        relevance_delta: float,
        coverage_delta: float,
        completeness_delta: float,
        diversity_delta: float,
        support_ratio_delta: float,
        added_duplicates: int,
        introduced_contradiction: bool,
    ) -> float:
        """Compute bounded 7-dimension composite improvement score."""
        raw = (
            0.35 * coverage_delta
            + 0.25 * completeness_delta
            + 0.15 * relevance_delta
            + 0.15 * diversity_delta
            + 0.10 * support_ratio_delta
        )
        if added_duplicates > 0:
            raw -= min(0.25, 0.08 * added_duplicates)
        if introduced_contradiction:
            raw -= 0.40
        return round(max(-1.0, min(1.0, raw)), 4)

    def verify_repair(
        self,
        query: str,
        previous_evidence: list[RetrievalResult],
        repaired_evidence: list[RetrievalResult],
        previous_inspection: EvidenceInspectionResult,
        repaired_inspection: EvidenceInspectionResult,
    ) -> VerificationResult:
        """Compare ``previous_evidence`` vs. ``repaired_evidence`` across 7 dimensions.

        Decision computation:
        1. ``"reject"`` (``improved=False``): triggered on any degradation (empty
           regression, newly introduced contradiction, total loss of supporting chunks,
           coverage/completeness regression, net loss of supporting chunks without
           coverage gain, duplicate-only inflation, or negative composite delta) OR
           when there is no meaningful change (e.g., identical chunks or higher raw
           retrieval scores/chunk count without new supporting evidence or coverage).
        2. ``"accept"`` (``improved=True``): evidence genuinely improved, the
           scale-aligned repaired inspection is sufficient (``is_sufficient=True``),
           and no contradictions exist in the repaired evidence.
        3. ``"continue"`` (``improved=True``): evidence genuinely improved across
           dimensions (e.g., resolved a missing aspect or added unique supporting
           chunks), but remains incomplete for final generation.
        """
        clean_query = query.strip() if query else ""
        if not clean_query:
            raise ValueError("Query must not be empty.")

        prev_insp, new_insp, method_normalized, method_used = self._align_inspections(
            clean_query,
            previous_evidence,
            repaired_evidence,
            previous_inspection,
            repaired_inspection,
        )

        prev_audit: DeterministicEvidenceAudit = audit_evidence_chunks(
            clean_query,
            previous_evidence,
            min_relevance=self.settings.evidence_min_relevance,
        )
        new_audit: DeterministicEvidenceAudit = audit_evidence_chunks(
            clean_query,
            repaired_evidence,
            min_relevance=self.settings.evidence_min_relevance,
        )

        # Dimension 6: Real supporting chunk availability (excluding hallucinated/non-existent IDs).
        prev_support_ids = _real_unique_ids(
            prev_insp.supporting_chunk_ids, previous_evidence
        )
        new_support_ids = _real_unique_ids(
            new_insp.supporting_chunk_ids, repaired_evidence
        )
        prev_support_set = set(prev_support_ids)
        new_support_set = set(new_support_ids)

        new_supporting_chunk_ids = [
            cid for cid in new_support_ids if cid not in prev_support_set
        ]
        removed_chunk_ids = [
            cid for cid in prev_support_ids if cid not in new_support_set
        ]
        prev_all_ids = {c.chunk_id for c in previous_evidence}
        new_all_ids = {c.chunk_id for c in repaired_evidence}
        dropped_candidate_chunk_ids = [
            c.chunk_id for c in previous_evidence if c.chunk_id not in new_all_ids
        ]
        added_candidate_chunk_ids = [
            c.chunk_id for c in repaired_evidence if c.chunk_id not in prev_all_ids
        ]

        # Dimensions 1-5 & 7
        prev_rel = _clamp(prev_insp.relevance_score)
        new_rel = _clamp(new_insp.relevance_score)
        rel_delta = round(new_rel - prev_rel, 4)

        prev_cov = _clamp(prev_insp.coverage_score)
        new_cov = _clamp(new_insp.coverage_score)
        cov_delta = round(new_cov - prev_cov, 4)

        prev_comp = _clamp(prev_insp.completeness_score)
        new_comp = _clamp(new_insp.completeness_score)
        comp_delta = round(new_comp - prev_comp, 4)

        prev_div = prev_audit.diversity_score
        new_div = new_audit.diversity_score
        div_delta = round(new_div - prev_div, 4)

        prev_dups = prev_audit.duplicate_count
        new_dups = new_audit.duplicate_count
        added_dups = max(0, new_dups - prev_dups)

        prev_contradictions = prev_insp.has_contradictions or prev_audit.has_contradictions
        new_contradictions = new_insp.has_contradictions or new_audit.has_contradictions
        introduced_contradiction = new_contradictions and not prev_contradictions

        prev_missing = set(prev_insp.missing_aspects)
        new_missing = set(new_insp.missing_aspects)
        resolved_aspects = sorted(prev_missing - new_missing)
        newly_missing_aspects = sorted(new_missing - prev_missing)

        denom = max(1, len(prev_support_set), len(new_support_set))
        support_ratio_delta = (len(new_support_set) - len(prev_support_set)) / denom

        improvement_score = self._compute_composite_delta(
            relevance_delta=rel_delta,
            coverage_delta=cov_delta,
            completeness_delta=comp_delta,
            diversity_delta=div_delta,
            support_ratio_delta=support_ratio_delta,
            added_duplicates=added_dups,
            introduced_contradiction=introduced_contradiction,
        )

        # Degradation checks (preserve prior valid evidence whenever triggered).
        empty_regression = bool(previous_evidence) and not repaired_evidence
        lost_all_support = bool(prev_support_set) and not new_support_set
        coverage_regression = cov_delta < -0.05
        completeness_regression = comp_delta < -0.05
        net_support_loss = (
            len(removed_chunk_ids) > len(new_supporting_chunk_ids)
            and cov_delta <= 0.0
            and comp_delta <= 0.0
        )
        duplicate_only_bloat = (
            added_dups > 0
            and not new_supporting_chunk_ids
            and not resolved_aspects
            and cov_delta <= 0.0
        )
        min_delta = self.settings.verification_min_improvement_delta

        is_degraded = (
            empty_regression
            or introduced_contradiction
            or lost_all_support
            or coverage_regression
            or completeness_regression
            or net_support_loss
            or duplicate_only_bloat
            or improvement_score < -min_delta
        )

        # Meaningful improvement checks (guarded against raw score / chunk count inflation).
        became_sufficient = (
            new_insp.is_sufficient
            and not prev_insp.is_sufficient
            and not new_contradictions
        )
        meaningful_coverage_gain = cov_delta >= 0.04 and comp_delta >= -0.02
        meaningful_completeness_gain = comp_delta >= 0.04 and cov_delta >= -0.02
        net_new_support_gain = (
            bool(new_supporting_chunk_ids)
            and len(new_support_set) > len(prev_support_set)
            and cov_delta >= -0.02
            and comp_delta >= -0.02
        )
        composite_gain = (
            improvement_score >= min_delta
            and (
                bool(resolved_aspects)
                or bool(new_supporting_chunk_ids)
                or cov_delta > 0.02
                or comp_delta > 0.02
                or (div_delta > 0.05 and len(new_support_set) >= len(prev_support_set))
            )
        )

        if is_degraded:
            improved = False
            outcome: VerificationOutcome = "degradation"
        elif (
            became_sufficient
            or meaningful_coverage_gain
            or meaningful_completeness_gain
            or net_new_support_gain
            or composite_gain
        ):
            improved = True
            outcome = "improvement"
        else:
            improved = False
            outcome = "no_meaningful_change"

        if improved and new_insp.is_sufficient and not new_contradictions:
            decision: VerificationDecision = "accept"
        elif improved:
            decision = "continue"
        else:
            decision = "reject"

        # Traceability for LLM-backed inspections (never claimed on pure heuristic runs).
        used_llm_inspection = (
            not method_normalized
            and method_used in ("llm", "combined")
            and not new_insp.fallback_used
        )
        model_name = new_insp.model_name if used_llm_inspection else None
        prompt_version = new_insp.prompt_version if used_llm_inspection else None
        verification_method = (
            "deterministic_with_llm_inspection" if used_llm_inspection else "deterministic"
        )

        explanation = self._build_explanation(
            decision=decision,
            outcome=outcome,
            improvement_score=improvement_score,
            prev_cov=prev_cov,
            new_cov=new_cov,
            prev_rel=prev_rel,
            new_rel=new_rel,
            new_supporting_chunk_ids=new_supporting_chunk_ids,
            removed_chunk_ids=removed_chunk_ids,
            added_dups=added_dups,
            introduced_contradiction=introduced_contradiction,
            empty_regression=empty_regression,
            method_normalized=method_normalized,
        )

        dimension_breakdown: dict[str, Any] = {
            "relevance": {"previous": prev_rel, "new": new_rel, "delta": rel_delta},
            "coverage": {
                "previous": prev_cov,
                "new": new_cov,
                "delta": cov_delta,
                "resolved_aspects": resolved_aspects,
                "newly_missing_aspects": newly_missing_aspects,
            },
            "completeness": {
                "previous": prev_comp,
                "new": new_comp,
                "delta": comp_delta,
            },
            "diversity": {
                "previous": prev_div,
                "new": new_div,
                "delta": div_delta,
                "previous_distinct_docs": prev_audit.distinct_document_count,
                "new_distinct_docs": new_audit.distinct_document_count,
            },
            "duplicates": {
                "previous_count": prev_dups,
                "new_count": new_dups,
                "added_duplicates": added_dups,
            },
            "supporting_chunks": {
                "previous_count": len(prev_support_set),
                "new_count": len(new_support_set),
                "added_supporting_ids": new_supporting_chunk_ids,
                "removed_supporting_ids": removed_chunk_ids,
                "added_candidate_ids": added_candidate_chunk_ids,
                "dropped_candidate_chunk_ids": dropped_candidate_chunk_ids,
            },
            "contradictions": {
                "previous": prev_contradictions,
                "new": new_contradictions,
                "introduced": introduced_contradiction,
                "notes": list(
                    dict.fromkeys([*new_insp.contradiction_notes, *new_audit.contradiction_notes])
                ),
            },
            "method_mismatch_normalized": method_normalized,
        }

        return VerificationResult(
            improved=improved,
            improvement_score=improvement_score,
            previous_coverage=prev_cov,
            new_coverage=new_cov,
            previous_relevance=prev_rel,
            new_relevance=new_rel,
            new_supporting_chunk_ids=new_supporting_chunk_ids,
            removed_chunk_ids=removed_chunk_ids,
            decision=decision,
            explanation=explanation,
            outcome=outcome,
            previous_completeness=prev_comp,
            new_completeness=new_comp,
            previous_diversity=prev_div,
            new_diversity=new_div,
            previous_duplicate_count=prev_dups,
            new_duplicate_count=new_dups,
            previous_has_contradictions=prev_contradictions,
            new_has_contradictions=new_contradictions,
            dimension_breakdown=dimension_breakdown,
            verification_method=verification_method,
            inspection_method_used=method_used,
            model_name=model_name,
            prompt_version=prompt_version,
            is_preliminary=False,
        )

    @staticmethod
    def _build_explanation(
        *,
        decision: VerificationDecision,
        outcome: VerificationOutcome,
        improvement_score: float,
        prev_cov: float,
        new_cov: float,
        prev_rel: float,
        new_rel: float,
        new_supporting_chunk_ids: list[str],
        removed_chunk_ids: list[str],
        added_dups: int,
        introduced_contradiction: bool,
        empty_regression: bool,
        method_normalized: bool,
    ) -> str:
        """Build a concise, auditable explanation of the verification decision."""
        scale_note = (
            " (normalized mismatched inspection scales to heuristic)"
            if method_normalized
            else ""
        )
        if decision == "accept":
            return (
                f"Verified {outcome} (score={improvement_score:+.3f}): evidence is now "
                f"sufficient (coverage {prev_cov:.2f} -> {new_cov:.2f}, relevance "
                f"{prev_rel:.2f} -> {new_rel:.2f}, +{len(new_supporting_chunk_ids)} "
                f"supporting chunk(s)){scale_note}."
            )
        if decision == "continue":
            return (
                f"Verified {outcome} (score={improvement_score:+.3f}): coverage "
                f"{prev_cov:.2f} -> {new_cov:.2f}, +{len(new_supporting_chunk_ids)} "
                f"supporting chunk(s), but evidence remains incomplete{scale_note}."
            )

        reasons: list[str] = []
        if empty_regression:
            reasons.append("repair returned empty evidence")
        if introduced_contradiction:
            reasons.append("repair introduced contradictory passages")
        if removed_chunk_ids:
            reasons.append(f"lost {len(removed_chunk_ids)} supporting chunk(s)")
        if added_dups:
            reasons.append(f"added {added_dups} duplicate/near-duplicate passage(s)")
        if not reasons:
            reasons.append("no meaningful improvement across 7 evidence dimensions")
        return (
            f"Verification rejected repair ({outcome}, score={improvement_score:+.3f}; "
            f"{'; '.join(reasons)}); preserving previous evidence{scale_note}."
        )


def verify_repair(
    query: str,
    previous_evidence: list[RetrievalResult],
    repaired_evidence: list[RetrievalResult],
    previous_inspection: EvidenceInspectionResult,
    repaired_inspection: EvidenceInspectionResult,
) -> VerificationResult:
    """Module-level Phase 13 entry point delegating to EvidenceVerifier."""
    return EvidenceVerifier().verify_repair(
        query=query,
        previous_evidence=previous_evidence,
        repaired_evidence=repaired_evidence,
        previous_inspection=previous_inspection,
        repaired_inspection=repaired_inspection,
    )
