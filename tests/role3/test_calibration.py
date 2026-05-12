"""
Tests for role3/calibration.py.

Run from the project root:

    (.venv) PS C:\\Users\\USER\\Desktop\\MediassistRole_3> python -m tests.test_calibration

Ten scenarios:
    1. Basic normalisation (input doesn't sum to 100).
    2. High-extreme clipping (100% input).
    3. Low-extreme clipping (0% input).
    4. All-zero input -> flat distribution.
    5. Empty list -> empty list.
    6. Single-diagnosis case.
    7. Idempotence on already-calibrated input.
    8. Sort by probability descending.
    9. Rank reassignment.
    10. The round_to_integers_summing_to_100 helper in isolation.

Style follows tests/test_parser.py and tests/test_schemas.py — plain
functions with PASS/FAIL prints, no pytest dependency.
"""

import numpy as np

from role3.calibration import (
    MAX_PROBABILITY,
    MIN_PROBABILITY,
    calibrate_probabilities,
    round_to_integers_summing_to_100,
)


# Tolerance above MAX_PROBABILITY allowed by the clip-then-renormalise
# trade-off documented in calibration.py's module docstring. The
# algorithm's first priority is sum=100; the bounds are approximate.
BOUND_DRIFT_TOLERANCE = 5


def _make(probabilities, ranks=None):
    """Helper: build a list of diagnosis dicts with given probabilities.

    Generates a `condition` and `rank` for each entry so the test can
    construct minimal valid input quickly. The `condition` is unique
    per index, useful for the sort/rank tests.
    """
    if ranks is None:
        ranks = list(range(1, len(probabilities) + 1))
    return [
        {
            "condition": f"Cond_{i}",
            "probability": prob,
            "rank": rank,
        }
        for i, (prob, rank) in enumerate(zip(probabilities, ranks))
    ]


# ----------------------------------------------------------------------------
# 1. Basic normalisation — input doesn't sum to 100
# ----------------------------------------------------------------------------

def test_basic_normalisation() -> None:
    """[80, 45, 30] sums to 155 -> renormalises to sum exactly 100."""
    diagnoses = _make([80, 45, 30])
    result = calibrate_probabilities(diagnoses)
    total = sum(d["probability"] for d in result)
    if total != 100:
        print(f"FAIL  basic — sum is {total}, expected 100")
        return
    print(f"PASS  basic -- [80,45,30] -> {[d['probability'] for d in result]}, sum=100")


# ----------------------------------------------------------------------------
# 2. High-extreme clipping — 100% must be brought down toward 95
# ----------------------------------------------------------------------------

def test_clipping_high_extreme() -> None:
    """100% input gets clipped near 95 (with documented renormalisation drift)."""
    diagnoses = _make([100, 0])
    result = calibrate_probabilities(diagnoses)
    top = result[0]["probability"]

    if top > MAX_PROBABILITY + BOUND_DRIFT_TOLERANCE:
        print(
            f"FAIL  high extreme — top {top} far above bound "
            f"{MAX_PROBABILITY} (tolerance {BOUND_DRIFT_TOLERANCE})"
        )
        return

    if sum(d["probability"] for d in result) != 100:
        print(f"FAIL  high extreme — sum != 100")
        return

    print(f"PASS  high extreme -- [100, 0] -> top={top} (<= {MAX_PROBABILITY} + drift)")


# ----------------------------------------------------------------------------
# 3. Low-extreme clipping — 0% must be brought up toward 2
# ----------------------------------------------------------------------------

def test_clipping_low_extreme() -> None:
    """0% input gets clipped up toward MIN_PROBABILITY."""
    diagnoses = _make([100, 0])
    result = calibrate_probabilities(diagnoses)
    bottom = min(d["probability"] for d in result)

    if bottom < MIN_PROBABILITY:
        print(f"FAIL  low extreme -- bottom is {bottom}, expected >= {MIN_PROBABILITY}")
        return

    print(f"PASS  low extreme -- bottom probability = {bottom} (>= {MIN_PROBABILITY})")


# ----------------------------------------------------------------------------
# 4. All-zero input — should become a flat distribution
# ----------------------------------------------------------------------------

def test_all_zeros_treated_as_flat() -> None:
    """Input of all zeros becomes a flat (equal) distribution."""
    diagnoses = _make([0, 0, 0])
    result = calibrate_probabilities(diagnoses)
    probs = [d["probability"] for d in result]

    if sum(probs) != 100:
        print(f"FAIL  all zeros — sum != 100, got {sum(probs)}")
        return

    # For a flat 3-way split, max - min should be ≤ 1 (only the rounding
    # remainder donation can create a single-point gap).
    if max(probs) - min(probs) > 1:
        print(f"FAIL  all zeros — distribution not flat: {probs}")
        return

    print(f"PASS  all zeros -> flat {probs}, sum=100")


# ----------------------------------------------------------------------------
# 5. Empty list — must not crash
# ----------------------------------------------------------------------------

def test_empty_list_returns_empty() -> None:
    """Empty input list returns an empty list (no exception)."""
    result = calibrate_probabilities([])
    if result != []:
        print(f"FAIL  empty — got {result}, expected []")
        return
    print("PASS  empty list returns []")


# ----------------------------------------------------------------------------
# 6. Single diagnosis — alone in the differential, gets 100%
# ----------------------------------------------------------------------------

def test_single_diagnosis() -> None:
    """A single diagnosis ends up at 100% with rank 1."""
    # Note: with only one item, the algorithm normalises to [100],
    # clips to [95], renormalises to [100], and rounds to 100. The
    # bound is violated by design — there is no other diagnosis to
    # share probability with. This is documented behaviour.
    diagnoses = _make([50])
    result = calibrate_probabilities(diagnoses)

    if result[0]["probability"] != 100:
        print(f"FAIL  single — got {result[0]['probability']}, expected 100")
        return

    if result[0]["rank"] != 1:
        print(f"FAIL  single — rank is {result[0]['rank']}, expected 1")
        return

    print("PASS  single diagnosis -> probability=100, rank=1")


# ----------------------------------------------------------------------------
# 7. Idempotence — already-calibrated input survives roughly unchanged
# ----------------------------------------------------------------------------

def test_idempotence_already_calibrated() -> None:
    """[70, 20, 10] is already valid — calibration leaves it nearly unchanged."""
    diagnoses = _make([70, 20, 10])
    result = calibrate_probabilities(diagnoses)
    probs = [d["probability"] for d in result]

    if sum(probs) != 100:
        print(f"FAIL  idempotence — sum is {sum(probs)}, expected 100")
        return

    # Each value should be within ±2 of the original — minor rounding drift
    # is acceptable; significant drift would mean the algorithm is doing
    # something other than what we asked for.
    expected = [70, 20, 10]
    for actual_val, expected_val in zip(probs, expected):
        if abs(actual_val - expected_val) > 2:
            print(f"FAIL  idempotence — drifted too far: {probs} vs {expected}")
            return

    print(f"PASS  idempotence -- [70, 20, 10] -> {probs} (<=2 drift per value)")


# ----------------------------------------------------------------------------
# 8. Sort by probability — input out of order, output in descending order
# ----------------------------------------------------------------------------

def test_sort_by_probability() -> None:
    """Out-of-order input gets sorted descending by probability."""
    diagnoses = _make([20, 50, 30])
    result = calibrate_probabilities(diagnoses)
    probs = [d["probability"] for d in result]

    if probs != sorted(probs, reverse=True):
        print(f"FAIL  sort — output not descending: {probs}")
        return

    print(f"PASS  sort descending -- input [20, 50, 30] -> output {probs}")


# ----------------------------------------------------------------------------
# 9. Rank reassignment — input ranks get overwritten with 1..N
# ----------------------------------------------------------------------------

def test_rank_reassignment() -> None:
    """Whatever ranks the LLM provided are replaced with sequential 1..N."""
    # Input ranks are deliberately wrong: [3, 1, 2]. After calibration
    # we expect ranks [1, 2, 3] regardless of input.
    diagnoses = _make([20, 50, 30], ranks=[3, 1, 2])
    result = calibrate_probabilities(diagnoses)
    ranks = [d["rank"] for d in result]

    if ranks != [1, 2, 3]:
        print(f"FAIL  ranks — got {ranks}, expected [1, 2, 3]")
        return

    print("PASS  ranks reassigned to [1, 2, 3]")


# ----------------------------------------------------------------------------
# 10. round_to_integers_summing_to_100 — direct test of the helper
# ----------------------------------------------------------------------------

def test_round_to_integers_helper() -> None:
    """The rounding helper ALWAYS produces integers summing to exactly 100."""
    test_cases = [
        np.array([33.4, 33.3, 33.3]),     # naive rounding would give 99
        np.array([51.6, 29.0, 19.4]),     # the basic-normalisation case
        np.array([99.5, 0.5]),            # extreme split
        np.array([50.0, 50.0]),           # exact halves
        np.array([100.0]),                 # single value
        np.array([25.0, 25.0, 25.0, 25.0]),  # exact quarters
    ]

    for values in test_cases:
        result = round_to_integers_summing_to_100(values)
        if sum(result) != 100:
            print(f"FAIL  round helper -- {values} -> {result}, sum={sum(result)}")
            return
        if len(result) != len(values):
            print(f"FAIL  round helper -- length changed: {len(values)} -> {len(result)}")
            return

    print(f"PASS  round_to_integers_summing_to_100 always sums to 100")


# ----------------------------------------------------------------------------
# Test runner
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running role3/calibration.py tests...\n")

    test_basic_normalisation()
    test_clipping_high_extreme()
    test_clipping_low_extreme()
    test_all_zeros_treated_as_flat()
    test_empty_list_returns_empty()
    test_single_diagnosis()
    test_idempotence_already_calibrated()
    test_sort_by_probability()
    test_rank_reassignment()
    test_round_to_integers_helper()

    print("\nAll calibration tests complete.")
