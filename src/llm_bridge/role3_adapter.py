"""
Role 3 → Backend schema adapter.

Role 3's pipeline (run_mediassist_pipeline) returns shared.schemas.DiagnosticResponse,
which uses a different field shape than the Backend's public response model in
src.schemas.diagnosis. This module is the one place that knows about both —
everything else stays unaware of the contract gap.

Role 3 shape (shared.schemas)        Backend shape (src.schemas.diagnosis)
─────────────────────────────        ──────────────────────────────────────
DiagnosisItem.evidence: str          DiagnosisItem.evidence: List[EvidenceItem]
DiagnosisItem.source_section: str    EvidenceItem.source / chapter
(no icd10_code)                      DiagnosisItem.icd10_code: Optional[str]
recommended_tests: List[str]         (not in backend response — surfaced via
                                      diagnosis.py /generate endpoint instead)
pipeline_confidence: low|med|high    (not in backend response — preserved in
                                      `warning` text when low)
"""

from __future__ import annotations

from typing import List

from shared.schemas import DiagnosticResponse as Role3Response
from src.schemas.diagnosis import (
    DiagnosisItem as BackendDiagnosisItem,
    DiagnosticResponse as BackendResponse,
    EvidenceItem as BackendEvidenceItem,
)


def role3_to_backend(
    pipeline_response: Role3Response,
    *,
    retrieval_ms: int | None = None,
    llm_ms: int | None = None,
    total_ms: int | None = None,
) -> BackendResponse:
    """Convert a Role 3 pipeline response into the Backend's public schema."""
    backend_diagnoses: List[BackendDiagnosisItem] = []
    for item in pipeline_response.diagnoses:
        backend_diagnoses.append(
            BackendDiagnosisItem(
                rank=item.rank,
                condition=item.condition,
                # Role 3 allows probability=0; Backend requires >=1.
                probability=max(item.probability, 1),
                reasoning=item.reasoning,
                evidence=[
                    BackendEvidenceItem(
                        source=item.source_section or "Tanzania STG",
                        excerpt=item.evidence,
                        chapter=item.source_section,
                    )
                ],
            )
        )

    # Surface low pipeline_confidence as a visible warning so the frontend
    # can render the safety banner. Fallback responses always carry low.
    warning = None
    if pipeline_response.pipeline_confidence == "low":
        warning = (
            "Low pipeline confidence — the LLM output did not meet calibration "
            "thresholds. Treat as advisory only and perform manual clinical "
            "assessment."
        )

    return BackendResponse(
        diagnoses=backend_diagnoses,
        follow_up_questions=pipeline_response.follow_up_questions,
        retrieval_ms=retrieval_ms,
        llm_ms=llm_ms,
        total_ms=total_ms,
        warning=warning,
    )
