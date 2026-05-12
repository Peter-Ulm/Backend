"""
Tests for shared/schemas.py.

Run from the project root with:

    (.venv) PS C:\\Users\\USER\\Desktop\\MediassistRole_3> python -m tests.test_schemas

The `-m` flag is important — it keeps the project root on Python's import path
so `from shared.schemas import ...` resolves correctly. Running the file
directly with `python tests/test_schemas.py` would fail with ImportError.

Tests covered:
    1. A well-formed LLM response parses into a DiagnosticResponse.
    2. A response missing a required field is rejected.
    3. A diagnosis with rank > 5 is rejected.
    4. Probabilities summing far from 100 are rejected.
    5. An out-of-set confidence_overall value is rejected.

Each test prints PASS or FAIL with a short explanation. We do not use pytest
yet — pytest is added in Phase 4 once we have several test files.
"""

import json

from pydantic import ValidationError

from shared.schemas import DiagnosticResponse


# A complete LLM output that passes every constraint. We use this as the
# baseline for negative tests by parsing it once and then mutating one field.
VALID_JSON = """
{
    "diagnoses": [
        {
            "rank": 1,
            "condition": "Malaria",
            "probability": 70,
            "reasoning": "Fever, chills, and headache match the STG criteria for uncomplicated malaria.",
            "evidence": "The STG states fever with rigors is a cardinal sign of malaria.",
            "source_section": "Infectious Diseases - Malaria"
        },
        {
            "rank": 2,
            "condition": "Typhoid Fever",
            "probability": 20,
            "reasoning": "Prolonged fever with abdominal symptoms suggests enteric infection per STG.",
            "evidence": "The STG identifies prolonged fever and abdominal pain as typhoid markers.",
            "source_section": "Infectious Diseases - Typhoid"
        },
        {
            "rank": 3,
            "condition": "Dengue Fever",
            "probability": 10,
            "reasoning": "Dengue is endemic and presents with fever and headache, per STG differential.",
            "evidence": "The STG lists dengue as a differential for febrile illness with rash.",
            "source_section": "Infectious Diseases - Arboviral"
        }
    ],
    "follow_up_questions": [
        "Has the patient travelled recently?",
        "Has the patient been bitten by mosquitoes in the past two weeks?"
    ],
    "recommended_tests": [
        "mRDT for Malaria",
        "Full blood count",
        "Widal test"
    ],
    "confidence_overall": "high"
}
"""


def test_valid_json_parses() -> None:
    """A well-formed LLM output parses into a DiagnosticResponse object."""
    data = json.loads(VALID_JSON)
    response = DiagnosticResponse(**data)

    # Spot-check that fields landed correctly. If any of these fail, Pydantic
    # is silently dropping data — which would be much more dangerous than
    # rejecting it loudly.
    assert response.confidence_overall == "high"
    assert len(response.diagnoses) == 3
    assert response.diagnoses[0].condition == "Malaria"
    assert response.diagnoses[0].probability == 70

    print("PASS  valid JSON parses into DiagnosticResponse with all fields intact")


def test_missing_required_field_rejected() -> None:
    """A response missing the 'evidence' field on a DiagnosisItem is rejected."""
    data = json.loads(VALID_JSON)
    del data["diagnoses"][0]["evidence"]

    try:
        DiagnosticResponse(**data)
        print("FAIL  missing 'evidence' field was accepted (expected rejection)")
    except ValidationError as exc:
        # exc.errors() returns a list of dicts — one per validation failure.
        # We print the first message so you can see what Pydantic actually says.
        first_error_msg = exc.errors()[0]["msg"]
        print(f"PASS  missing 'evidence' rejected — {first_error_msg}")


def test_rank_out_of_range_rejected() -> None:
    """A diagnosis with rank > 5 is rejected by the `le=5` Field constraint."""
    data = json.loads(VALID_JSON)
    data["diagnoses"][0]["rank"] = 9

    try:
        DiagnosticResponse(**data)
        print("FAIL  rank=9 was accepted (expected rejection)")
    except ValidationError as exc:
        first_error_msg = exc.errors()[0]["msg"]
        print(f"PASS  rank=9 rejected — {first_error_msg}")


def test_probabilities_not_summing_rejected() -> None:
    """Probabilities summing far from 100 are rejected by our @field_validator."""
    data = json.loads(VALID_JSON)
    # Originally 70 + 20 + 10 = 100. Crater the values so the sum is 50.
    data["diagnoses"][0]["probability"] = 20
    data["diagnoses"][1]["probability"] = 20
    data["diagnoses"][2]["probability"] = 10

    try:
        DiagnosticResponse(**data)
        print("FAIL  probabilities summing to 50 were accepted (expected rejection)")
    except ValidationError as exc:
        first_error_msg = exc.errors()[0]["msg"]
        print(f"PASS  probabilities sum=50 rejected — {first_error_msg}")


def test_invalid_literal_rejected() -> None:
    """A confidence_overall outside {'low','medium','high'} is rejected."""
    data = json.loads(VALID_JSON)
    data["confidence_overall"] = "medium-high"

    try:
        DiagnosticResponse(**data)
        print("FAIL  confidence='medium-high' was accepted (expected rejection)")
    except ValidationError as exc:
        first_error_msg = exc.errors()[0]["msg"]
        print(f"PASS  confidence='medium-high' rejected — {first_error_msg}")


if __name__ == "__main__":
    print("Running shared/schemas.py validation tests...\n")
    test_valid_json_parses()
    test_missing_required_field_rejected()
    test_rank_out_of_range_rejected()
    test_probabilities_not_summing_rejected()
    test_invalid_literal_rejected()
    print("\nAll tests complete.")
