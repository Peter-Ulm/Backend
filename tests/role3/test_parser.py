"""
Tests for role3/parser.py.

Run from the project root:

    (.venv) PS C:\\Users\\USER\\Desktop\\MediassistRole_3> python -m tests.test_parser

Covers the five LLM failure modes from Stage 5.3 of the reference document:
    1. Markdown code fences (```json ... ```)
    2. Explanatory prose before the JSON
    3. Explanatory prose after the JSON
    4. Trailing commas in JSON
    5. Missing required fields (Pydantic validation failure)

Plus three integration checks:
    - Combined mess (all four syntactic issues at once).
    - parse_llm_response_safe never returns None (patient-safety property).
    - Failures write a forensic log file to ./logs/.

Style follows tests/test_schemas.py — plain functions with PASS/FAIL prints,
no pytest dependency.
"""

import json
from pathlib import Path

from role3.parser import (
    FALLBACK_RESPONSE,
    LOG_DIRECTORY,
    parse_llm_response,
    parse_llm_response_safe,
)
from shared.schemas import DiagnosticResponse


# A complete, valid LLM output that satisfies every schema constraint.
# We build it as a Python dict and serialize to JSON so the test file
# does not have to worry about manual escaping. Failure-mode tests start
# from this baseline and mutate one specific aspect.
VALID_JSON_DICT = {
    "diagnoses": [
        {
            "rank": 1,
            "condition": "Malaria",
            "probability": 70,
            "reasoning": "Fever, chills, and headache match the STG criteria for uncomplicated malaria.",
            "evidence": "The STG states fever with rigors is a cardinal sign of malaria.",
            "source_section": "Infectious Diseases - Malaria",
        },
        {
            "rank": 2,
            "condition": "Typhoid Fever",
            "probability": 20,
            "reasoning": "Prolonged fever with abdominal symptoms suggests enteric infection per STG.",
            "evidence": "The STG identifies prolonged fever and abdominal pain as typhoid markers.",
            "source_section": "Infectious Diseases - Typhoid",
        },
        {
            "rank": 3,
            "condition": "Dengue Fever",
            "probability": 10,
            "reasoning": "Dengue is endemic and presents with fever and headache, per STG differential.",
            "evidence": "The STG lists dengue as a differential for febrile illness with rash.",
            "source_section": "Infectious Diseases - Arboviral",
        },
    ],
    "follow_up_questions": [
        "Has the patient travelled recently?",
        "Has the patient been bitten by mosquitoes in the past two weeks?",
    ],
    "recommended_tests": [
        "mRDT for Malaria",
        "Full blood count",
        "Widal test",
    ],
    "confidence_overall": "high",
}

VALID_JSON = json.dumps(VALID_JSON_DICT)


# ----------------------------------------------------------------------------
# Baseline — confirms the test setup itself works before exercising failures
# ----------------------------------------------------------------------------

def test_happy_path_baseline() -> None:
    """Clean valid JSON parses into a DiagnosticResponse."""
    response = parse_llm_response(VALID_JSON)
    if response is None:
        print("FAIL  baseline — clean valid JSON did not parse")
        return
    assert response.confidence_overall == "high"
    assert len(response.diagnoses) == 3
    assert response.diagnoses[0].condition == "Malaria"
    print("PASS  baseline — clean valid JSON parses into DiagnosticResponse")


# ----------------------------------------------------------------------------
# Failure mode 1 — markdown code fences
# ----------------------------------------------------------------------------

def test_failure_1_markdown_fences() -> None:
    """JSON wrapped in ```json ... ``` parses correctly."""
    wrapped = f"```json\n{VALID_JSON}\n```"
    response = parse_llm_response(wrapped)
    if response is None:
        print("FAIL  mode 1 — markdown fences not stripped")
        return
    print("PASS  mode 1 — markdown fences stripped, JSON parsed")


# ----------------------------------------------------------------------------
# Failure mode 2 — explanatory prose BEFORE the JSON
# ----------------------------------------------------------------------------

def test_failure_2_prose_before() -> None:
    """JSON preceded by explanatory prose parses correctly."""
    with_prose = (
        f"Here is the diagnosis based on the patient's symptoms:\n\n{VALID_JSON}"
    )
    response = parse_llm_response(with_prose)
    if response is None:
        print("FAIL  mode 2 — prose preamble not stripped")
        return
    print("PASS  mode 2 — prose preamble stripped, JSON parsed")


# ----------------------------------------------------------------------------
# Failure mode 3 — explanatory prose AFTER the JSON
# ----------------------------------------------------------------------------

def test_failure_3_prose_after() -> None:
    """JSON followed by explanatory prose parses correctly."""
    with_suffix = f"{VALID_JSON}\n\nI hope this is helpful for clinical decision-making."
    response = parse_llm_response(with_suffix)
    if response is None:
        print("FAIL  mode 3 — prose suffix not stripped")
        return
    print("PASS  mode 3 — prose suffix stripped, JSON parsed")


# ----------------------------------------------------------------------------
# Failure mode 4 — trailing commas in JSON
# ----------------------------------------------------------------------------

def test_failure_4_trailing_commas() -> None:
    """JSON with a trailing comma still parses correctly after cleanup."""
    # VALID_JSON ends with the closing brace `}`. Slicing off that brace
    # and appending `,}` introduces a trailing comma in a guaranteed-
    # valid syntactic position (before the final closing brace).
    with_trailing = VALID_JSON[:-1] + ",}"
    response = parse_llm_response(with_trailing)
    if response is None:
        print("FAIL  mode 4 — trailing comma not removed")
        return
    print("PASS  mode 4 — trailing comma removed, JSON parsed")


# ----------------------------------------------------------------------------
# Failure mode 5 — missing required fields (Pydantic must REJECT)
# ----------------------------------------------------------------------------

def test_failure_5_missing_required_field() -> None:
    """Missing the `evidence` field returns None (parser correctly rejects)."""
    incomplete_dict = json.loads(VALID_JSON)
    # Remove a required field from one of the diagnoses.
    del incomplete_dict["diagnoses"][0]["evidence"]
    incomplete_json = json.dumps(incomplete_dict)
    response = parse_llm_response(incomplete_json)
    if response is not None:
        print("FAIL  mode 5 — missing required field was accepted")
        return
    print("PASS  mode 5 — missing required field correctly rejected")


# ----------------------------------------------------------------------------
# Combined mess — the realistic case (multiple issues at once)
# ----------------------------------------------------------------------------

def test_combined_mess_still_works() -> None:
    """All four syntactic failure modes at once still parse correctly."""
    json_with_trailing = VALID_JSON[:-1] + ",}"
    messy = (
        "Here is the diagnosis based on the patient's symptoms:\n\n"
        "```json\n"
        f"{json_with_trailing}\n"
        "```\n\n"
        "Hope this helps with the clinical assessment!"
    )
    response = parse_llm_response(messy)
    if response is None:
        print("FAIL  combined mess — parser could not recover")
        return
    print("PASS  combined mess — prose + fences + trailing comma all handled together")


# ----------------------------------------------------------------------------
# Patient-safety property — safe wrapper NEVER returns None
# ----------------------------------------------------------------------------

def test_safe_wrapper_never_returns_none() -> None:
    """parse_llm_response_safe always returns a DiagnosticResponse."""
    # Pass garbage that will fail every stage of the parser.
    garbage = "this is not JSON, not even close, just plain English words."
    result = parse_llm_response_safe(garbage)

    if not isinstance(result, DiagnosticResponse):
        print(
            f"FAIL  safe wrapper returned {type(result).__name__}, "
            "not DiagnosticResponse"
        )
        return

    # On garbage input we expect the FALLBACK_RESPONSE specifically.
    if result.diagnoses[0].condition != "Unable to generate diagnosis":
        print("FAIL  safe wrapper did not return FALLBACK_RESPONSE on garbage input")
        return

    print("PASS  parse_llm_response_safe always returns DiagnosticResponse (got fallback)")


# ----------------------------------------------------------------------------
# Forensic logging side-effect — every failure creates a log file
# ----------------------------------------------------------------------------

def test_failure_writes_forensic_log() -> None:
    """A parser failure creates a parse_failure_*.txt file under ./logs/."""
    log_dir = Path(LOG_DIRECTORY)
    # Count existing log files BEFORE triggering a new failure. Using a
    # before/after diff (rather than an absolute count) makes the test
    # robust to logs from previous runs.
    files_before = (
        list(log_dir.glob("parse_failure_*.txt")) if log_dir.exists() else []
    )

    # Trigger a guaranteed failure.
    parse_llm_response("definitely not json, not even slightly")

    files_after = list(log_dir.glob("parse_failure_*.txt"))

    if len(files_after) <= len(files_before):
        print(
            f"FAIL  forensic log not written "
            f"(before={len(files_before)}, after={len(files_after)})"
        )
        return
    print(f"PASS  forensic log written ({len(files_after)} total log file(s) on disk)")


# ----------------------------------------------------------------------------
# Schema contract — FALLBACK_RESPONSE must always satisfy the live schema
# ----------------------------------------------------------------------------

def test_fallback_response_is_valid() -> None:
    """FALLBACK_RESPONSE must always be a valid DiagnosticResponse.

    This test exists so that adding a new required field to the schema
    produces an immediate, clear failure here rather than a cryptic
    AttributeError somewhere in the pipeline at runtime.
    """
    if not isinstance(FALLBACK_RESPONSE, DiagnosticResponse):
        print(
            f"FAIL  FALLBACK_RESPONSE is {type(FALLBACK_RESPONSE).__name__}, "
            "not DiagnosticResponse"
        )
        return
    assert FALLBACK_RESPONSE.confidence_overall == "low"
    assert FALLBACK_RESPONSE.pipeline_confidence == "low"
    assert len(FALLBACK_RESPONSE.diagnoses) == 1
    print("PASS  FALLBACK_RESPONSE is a valid DiagnosticResponse")


# ----------------------------------------------------------------------------
# Test runner
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running role3/parser.py tests...\n")

    test_fallback_response_is_valid()
    test_happy_path_baseline()
    test_failure_1_markdown_fences()
    test_failure_2_prose_before()
    test_failure_3_prose_after()
    test_failure_4_trailing_commas()
    test_failure_5_missing_required_field()
    test_combined_mess_still_works()
    test_safe_wrapper_never_returns_none()
    test_failure_writes_forensic_log()

    print("\nAll parser tests complete.")
