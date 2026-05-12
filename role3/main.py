"""
MediAssist Role 3 — pipeline orchestrator.

This file composes every component built in Phases 2–5 into a single
function: run_mediassist_pipeline(). Benson's backend will import that
function and call it once per diagnostic request.

The complete pipeline, in execution order:

    symptoms + retrieved STG chunks (input)
            ↓
    1. Query Planner       — assemble_messages()
            ↓
    2. Token budget check  — count_tokens()
            ↓
    3. Provider health check
            ↓
    4. LLM generation      — provider.generate(messages)
            ↓
    5. Gatekeeper          — parse + Pydantic validation
            ↓
    6. Auditor             — grounding check vs retrieved chunks
            ↓
    7. Calibrator          — renormalise + clip probabilities
            ↓
    8. Strategist          — coherence check
            ↓
    clean DiagnosticResponse (output)

Failure handling: at every stage, a failure substitutes FALLBACK_RESPONSE.
Benson's backend always receives a structured DiagnosticResponse — never
None, never an unhandled exception. This is the patient-safety property.

Public API: run_mediassist_pipeline(symptoms, retrieved_chunks)
"""

from typing import List

from role3.calibration import calibrate_probabilities
from role3.factory import get_llm_provider
from role3.parser import FALLBACK_RESPONSE
from role3.token_counter import count_tokens
from role3.validation.auditor import audit_grounding
from role3.validation.gatekeeper import gatekeeper_check
from role3.validation.strategist import strategist_check
from shared.schemas import DiagnosisItem, DiagnosticResponse


# Maximum INPUT tokens before we fall back. Llama 3 8B has an 8,192-token
# context window. We reserve 1,000 tokens for the LLM's output (per the
# Stage 2.3 budget agreement with Willard) and leave ~190 tokens of safety
# margin, giving 7,000 as the practical input ceiling.
MAX_INPUT_TOKENS = 7000


# The system prompt — sets role, constrains reasoning to provided STG, and
# specifies the exact JSON schema. Without the schema in the prompt, even
# capable models produce minimal output that fails Gatekeeper validation.
SYSTEM_PROMPT = """You are a clinical decision support assistant for \
Tanzanian healthcare facilities.

Your task: receive patient symptoms and excerpts from the Tanzania \
Standard Treatment Guidelines (STG), then produce a structured \
differential diagnosis.

Rules:
- Reason ONLY from the provided STG excerpts. Do not use general medical \
knowledge from your training data.
- Every diagnosis MUST include a direct quote from the STG in its \
`evidence` field.
- Probabilities across all diagnoses must sum to approximately 100.
- List 1 to 5 diagnoses, ranked by likelihood (rank 1 = most likely).

Respond with ONLY valid JSON in this exact schema:

{
  "diagnoses": [
    {
      "rank": 1,
      "condition": "Disease name",
      "probability": 70,
      "reasoning": "Why these symptoms suggest this condition.",
      "evidence": "A direct quote from the STG.",
      "source_section": "Section name from the STG"
    }
  ],
  "follow_up_questions": ["Question 1", "Question 2"],
  "recommended_tests": ["Test 1", "Test 2"],
  "confidence_overall": "low" | "medium" | "high"
}

Do NOT include markdown code fences, explanations, or any text outside \
the JSON object."""


def assemble_messages(symptoms: str, guidelines_text: str) -> List[dict]:
    """
    Query Planner — build the chat messages array for one diagnostic call.

    Args:
        symptoms:        Free-text patient presentation supplied by the
                         doctor (forwarded by Benson's backend).
        guidelines_text: Retrieved STG passages already concatenated into
                         a single string for the prompt. The full list of
                         chunks (separately) goes to the Auditor for
                         grounding verification.

    Returns:
        A list of two message dicts (system + user) ready to be passed to
        provider.generate().
    """
    user_message = (
        f"Patient symptoms: {symptoms}\n\n"
        f"Relevant STG excerpts:\n{guidelines_text}\n\n"
        f"Provide a ranked differential diagnosis in the required JSON format."
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]


def _calibrate(response: DiagnosticResponse) -> DiagnosticResponse:
    """
    Return a new DiagnosticResponse with calibrated diagnoses.

    Internal helper — not exported. Returns a new object via model_copy()
    rather than mutating in place, so calibration is safe if the schema is
    ever frozen (ConfigDict(frozen=True)).
    """
    diagnosis_dicts = [diagnosis.model_dump() for diagnosis in response.diagnoses]
    calibrated_dicts = calibrate_probabilities(diagnosis_dicts)
    return response.model_copy(
        update={"diagnoses": [DiagnosisItem(**d) for d in calibrated_dicts]}
    )


def run_mediassist_pipeline(
    symptoms: str,
    retrieved_chunks: List[str],
) -> DiagnosticResponse:
    """
    Run the full MediAssist pipeline end-to-end.

    Args:
        symptoms:         Free-text patient presentation from the doctor.
        retrieved_chunks: STG passages from Willard's RAG pipeline. Each
                          entry is a raw guideline-text string. Used in
                          two places:
                            - joined into the LLM prompt
                            - passed to the Auditor for grounding checks

    Returns:
        A DiagnosticResponse — either the LLM's calibrated, validated
        output, or FALLBACK_RESPONSE if any stage of the pipeline failed.
        Never None, never raises.
    """
    # ─── Stage 1: Query Planner ─────────────────────────────────────────
    guidelines_text = "\n\n".join(retrieved_chunks)
    messages = assemble_messages(symptoms, guidelines_text)

    # ─── Stage 2: token budget check ────────────────────────────────────
    token_count = count_tokens(messages)
    if token_count > MAX_INPUT_TOKENS:
        print(
            f"[Pipeline] Token count {token_count} exceeds budget "
            f"{MAX_INPUT_TOKENS} — returning fallback."
        )
        return FALLBACK_RESPONSE

    # ─── Stage 3: provider health check ─────────────────────────────────
    provider = get_llm_provider()
    if not provider.health_check():
        print(
            f"[Pipeline] {provider.get_provider_name()} failed health check "
            f"— returning fallback."
        )
        return FALLBACK_RESPONSE

    # ─── Stage 4: LLM generation ────────────────────────────────────────
    print(
        f"[Pipeline] Sending {token_count} tokens to "
        f"{provider.get_provider_name()}..."
    )
    try:
        raw_text = provider.generate(messages)
    except Exception as exc:
        # generate() may raise on network errors, model-not-found, etc.
        # We catch broadly and fall back, mirroring health_check's contract.
        print(
            f"[Pipeline] {provider.get_provider_name()}.generate() raised "
            f"{type(exc).__name__}: {exc} — returning fallback."
        )
        return FALLBACK_RESPONSE

    # ─── Stage 5: Gatekeeper ────────────────────────────────────────────
    response = gatekeeper_check(raw_text)
    if response is None:
        return FALLBACK_RESPONSE

    # ─── Stage 6: Auditor ───────────────────────────────────────────────
    if not audit_grounding(response, retrieved_chunks):
        return FALLBACK_RESPONSE

    # ─── Stage 7: Calibration ───────────────────────────────────────────
    response = _calibrate(response)

    # ─── Stage 8: Strategist ────────────────────────────────────────────
    pipeline_confidence = strategist_check(response)
    if pipeline_confidence is None:
        return FALLBACK_RESPONSE

    return response.model_copy(update={"pipeline_confidence": pipeline_confidence})
