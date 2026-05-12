
from __future__ import annotations

import time
from typing import AsyncGenerator, List

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from role3.main import run_mediassist_pipeline
from role3.parser import FALLBACK_RESPONSE
from src.core.exceptions import EmptySymptomsError
from src.core.logger import logger
from src.llm_bridge.role3_adapter import role3_to_backend
from src.schemas.diagnosis import DiagnosisItem, DiagnosticResponse, EvidenceItem
from src.schemas.query import QueryRequest

router = APIRouter()


# Placeholder STG corpus used until Willard's retrieval pipeline (Role 2)
# is wired in. The Auditor in Role 3 verifies that LLM-quoted evidence
# appears in these chunks, so they must be real STG text — not lorem ipsum.
_STG_PLACEHOLDER_CHUNKS: List[str] = [
    "Tanzania STG 2017 — Chapter 3: Malaria. Uncomplicated malaria presents "
    "with fever, chills, headache, and malaise. Diagnosis must be confirmed "
    "parasitologically before treatment using mRDT or microscopy. First-line "
    "treatment for uncomplicated P. falciparum malaria is artemether-lumefantrine.",
    "Tanzania STG 2017 — Chapter 5: Bacterial Infections. Typhoid fever "
    "presents with high-grade fever, headache, abdominal discomfort, and "
    "relative bradycardia. Blood culture is the gold standard for diagnosis; "
    "Widal test has limited specificity in endemic areas.",
    "Tanzania STG 2017 — Chapter 8: Respiratory Infections. Viral upper "
    "respiratory tract infections (URTI) present with low-grade fever, "
    "headache, sore throat, and general malaise. Treatment is supportive; "
    "antibiotics are not indicated unless bacterial superinfection is suspected.",
]


def _retrieve_chunks(symptoms: str) -> List[str]:
    """
    Placeholder retriever.

    TODO (Role 2 — Willard): replace with the real ChromaDB + BM25 hybrid
    retrieval call. Signature must remain `(symptoms: str) -> List[str]`
    so that swapping the implementation is the only change needed.
    """
    return _STG_PLACEHOLDER_CHUNKS


def _build_stub_response(symptoms: str, total_ms: int) -> DiagnosticResponse:
    return DiagnosticResponse(
        diagnoses=[
            DiagnosisItem(
                rank=1,
                condition="Malaria (Plasmodium falciparum)",
                probability=75,
                reasoning=(
                    f"Symptoms '{symptoms}' are consistent with uncomplicated "
                    "malaria. Fever, chills, and headache are classic presentations "
                    "in a malaria-endemic region. Confirm with RDT or microscopy."
                ),
                evidence=[
                    EvidenceItem(
                        source="Tanzania STG 2017 — Chapter 3: Malaria",
                        excerpt=(
                            "Uncomplicated malaria presents with fever, chills, "
                            "headache, and malaise. Diagnosis must be confirmed "
                            "parasitologically before treatment."
                        ),
                        chapter="Chapter 3",
                        relevance_score=0.92,
                    )
                ],
                icd10_code="B50.9",
            ),
            DiagnosisItem(
                rank=2,
                condition="Typhoid Fever",
                probability=15,
                reasoning=(
                    "Sustained fever with headache may indicate enteric fever. "
                    "Consider Widal test or blood culture if malaria RDT is negative."
                ),
                evidence=[
                    EvidenceItem(
                        source="Tanzania STG 2017 — Chapter 5: Bacterial Infections",
                        excerpt=(
                            "Typhoid fever presents with high-grade fever, headache, "
                            "abdominal discomfort, and relative bradycardia."
                        ),
                        chapter="Chapter 5",
                        relevance_score=0.71,
                    )
                ],
                icd10_code="A01.0",
            ),
            DiagnosisItem(
                rank=3,
                condition="Viral Upper Respiratory Tract Infection",
                probability=10,
                reasoning=(
                    "Fever with headache may also represent a non-specific viral "
                    "illness. Exclude malaria and typhoid before settling on this."
                ),
                evidence=[
                    EvidenceItem(
                        source="Tanzania STG 2017 — Chapter 8: Respiratory Infections",
                        excerpt=(
                            "Viral URTI presents with low-grade fever, headache, "
                            "and general malaise. Treatment is supportive."
                        ),
                        chapter="Chapter 8",
                        relevance_score=0.55,
                    )
                ],
                icd10_code="J06.9",
            ),
        ],
        follow_up_questions=[
            "How many days has the fever been present?",
            "Has the patient travelled recently or is in a malaria-endemic area?",
            "Is there associated nausea, vomiting, or diarrhoea?",
            "Has the patient taken any antimalarials or antibiotics recently?",
        ],
        total_ms=total_ms,
        warning="⚠️ STUB RESPONSE — Real retrieval and LLM pipeline not yet connected (Stage 3).",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@router.post(
    "/query",
    response_model=DiagnosticResponse,
    summary="Analyse symptoms and return differential diagnoses",
    description=(
        "Accepts a symptom description and optional patient metadata. "
        "Returns a ranked list of differential diagnoses grounded in "
        "Tanzania Standard Treatment Guidelines (STG). "
        "**Stage 1**: returns a stub response. "
        "**Stage 3**: fully wired RAG + LLM pipeline."
    ),
)
async def query_diagnose(request: QueryRequest) -> DiagnosticResponse:
    t_start = time.perf_counter()

    if not request.symptoms.strip():
        raise EmptySymptomsError()

    logger.info(
        f"POST /query  symptoms_len={len(request.symptoms)}  "
        f"age={request.patient_age}  gender={request.gender}"
    )

    # ── Stage 3: real Role 3 pipeline ──────────────────────────────────────
    t_retrieval = time.perf_counter()
    chunks = _retrieve_chunks(request.symptoms)
    retrieval_ms = int((time.perf_counter() - t_retrieval) * 1000)

    t_llm = time.perf_counter()
    # The pipeline contracts to never raise, but provider construction
    # (missing OPENAI_API_KEY, etc.) can raise before its internal try/except
    # is reached. Catch broadly here so the backend always returns a
    # structured response — the patient-safety property holds at the API
    # boundary even if upstream contracts slip.
    try:
        pipeline_response = run_mediassist_pipeline(request.symptoms, chunks)
    except Exception as exc:
        logger.error(
            f"Role 3 pipeline raised {type(exc).__name__}: {exc} — "
            "returning FALLBACK_RESPONSE"
        )
        pipeline_response = FALLBACK_RESPONSE
    llm_ms = int((time.perf_counter() - t_llm) * 1000)

    total_ms = int((time.perf_counter() - t_start) * 1000)
    response = role3_to_backend(
        pipeline_response,
        retrieval_ms=retrieval_ms,
        llm_ms=llm_ms,
        total_ms=total_ms,
    )

    logger.info(
        f"POST /query  completed  retrieval_ms={retrieval_ms}  "
        f"llm_ms={llm_ms}  total_ms={total_ms}"
    )
    return response


@router.post(
    "/query/stream",
    summary="Streaming SSE diagnosis (token-by-token)",
    description=(
        "Returns a Server-Sent Events (SSE) stream of diagnosis tokens. "
        "Jesca's (Role 5) frontend uses this for progressive rendering. "
        "**Stage 1**: streams a single stub event. "
        "**Stage 3**: streams real LLM tokens."
    ),
)
async def query_stream(request: QueryRequest) -> StreamingResponse:
    if not request.symptoms.strip():
        raise EmptySymptomsError()

    async def _pipeline_stream() -> AsyncGenerator[str, None]:
        """
        Stream the Role 3 pipeline result as a single SSE event followed
        by [DONE]. Role 3's pipeline is not token-streaming; if Jesca's UI
        needs incremental rendering it should consume /query instead and
        progressively reveal locally.
        """
        t0 = time.perf_counter()
        chunks = _retrieve_chunks(request.symptoms)
        try:
            pipeline_response = run_mediassist_pipeline(request.symptoms, chunks)
        except Exception as exc:
            logger.error(
                f"Role 3 pipeline raised {type(exc).__name__}: {exc} — "
                "streaming FALLBACK_RESPONSE"
            )
            pipeline_response = FALLBACK_RESPONSE
        total_ms = int((time.perf_counter() - t0) * 1000)
        adapted = role3_to_backend(pipeline_response, total_ms=total_ms)
        yield f"data: {adapted.model_dump_json()}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        _pipeline_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )