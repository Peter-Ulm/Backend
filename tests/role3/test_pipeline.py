"""
End-to-end pipeline test.

Run from the project root:

    (.venv) PS C:\\Users\\USER\\Desktop\\MediassistRole_3> python -m tests.test_pipeline

Sends realistic patient symptoms and mock Tanzania STG chunks through the
complete MediAssist pipeline and prints the result, including every
validation-node log message.

This test mocks two things we do not have yet:
    1. Patient symptoms — Benson's backend will provide them in production.
    2. Retrieved STG chunks — Willard's RAG pipeline will provide them.

This is a SLOW test — 30 to 90 seconds depending on the LLM and hardware.
It makes a real call to whichever provider .env has configured. Run
manually, not in a tight CI loop.
"""

from role3.main import run_mediassist_pipeline


# Mock symptoms — a realistic Tanzanian clinical presentation.
SYMPTOMS = (
    "Adult male, 34 years old, presenting with fever and chills for 3 days, "
    "accompanied by severe headache and rigors. Patient reports body aches "
    "and weakness. No recent travel outside Tanzania. No known mosquito bites."
)


# Mock STG chunks — three guideline excerpts in the style of the actual
# Tanzania Standard Treatment Guidelines. Hand-crafted so:
#   1. The LLM has real material to quote in its `evidence` field.
#   2. The Auditor's word-overlap algorithm has real terms to match.
RETRIEVED_CHUNKS = [
    """Malaria — Section 5.3
Malaria is endemic in most of mainland Tanzania. The cardinal clinical
features of uncomplicated falciparum malaria include fever (often with
rigors), headache, chills, sweating, myalgia, and general weakness.
The diagnosis must be confirmed by parasitological testing using a
malaria rapid diagnostic test (mRDT) or microscopy of a thick blood
smear before treatment is started. First-line treatment for
uncomplicated cases is artemether-lumefantrine. Severe malaria
requires intravenous artesunate and immediate referral.""",

    """Typhoid Fever — Section 5.7
Typhoid fever is caused by Salmonella enterica serovar Typhi. Clinical
features include prolonged fever (often stepwise rising over several
days), headache, abdominal pain, constipation or diarrhoea, and
relative bradycardia. Confirmatory testing should be performed with
blood culture during the first week of illness; stool culture becomes
useful later. The Widal test has limited diagnostic value due to
false positives in endemic regions. First-line antibiotic treatment is
ciprofloxacin or ceftriaxone.""",

    """Dengue Fever — Section 5.11
Dengue fever presents with sudden onset of high fever, severe headache,
retro-orbital pain, myalgia, arthralgia, and frequently a maculopapular
rash appearing on day 3-5. A small proportion of patients develop
dengue haemorrhagic fever with bleeding manifestations and plasma
leakage. Diagnosis relies on NS1 antigen testing in early disease and
IgM antibody testing later. Management is entirely supportive — there
is no specific antiviral treatment available.""",
]


def main() -> None:
    """Run the end-to-end test and print the result in human-readable form."""
    print("=" * 72)
    print("MediAssist Role 3 — end-to-end pipeline test")
    print("=" * 72)
    print()

    print("INPUT SYMPTOMS:")
    print(f"  {SYMPTOMS}")
    print()

    print(f"INPUT CHUNKS: {len(RETRIEVED_CHUNKS)} STG passages")
    for i, chunk in enumerate(RETRIEVED_CHUNKS, start=1):
        # First line of each chunk is the section heading — show that as preview
        first_line = chunk.strip().splitlines()[0]
        print(f"  [{i}] {first_line}")
    print()

    print("─" * 72)
    print("Pipeline log (this may take 30-90 seconds for an LLM call)...")
    print("─" * 72)
    print()

    response = run_mediassist_pipeline(SYMPTOMS, RETRIEVED_CHUNKS)

    print()
    print("─" * 72)
    print("FINAL DiagnosticResponse:")
    print("─" * 72)
    print()

    # Detect the fallback path so we can flag it loudly. Any time the
    # condition is the fallback string, every other field is also the
    # fallback's defaults.
    is_fallback = response.diagnoses[0].condition == "Unable to generate diagnosis"
    if is_fallback:
        print("  *** FALLBACK_RESPONSE returned ***")
        print("  Look at the [Pipeline] / [Gatekeeper] / [Auditor] / [Strategist]")
        print("  messages above to identify which stage rejected the response.")
        print()

    print(f"  confidence_overall:  {response.confidence_overall}")
    print()

    print(f"  Diagnoses ({len(response.diagnoses)} total):")
    for diagnosis in response.diagnoses:
        print(
            f"    [{diagnosis.rank}] {diagnosis.condition} "
            f"— {diagnosis.probability}%"
        )
        print(f"          reasoning: {diagnosis.reasoning}")
        print(f"          evidence:  {diagnosis.evidence}")
        print(f"          section:   {diagnosis.source_section}")
        print()

    print(f"  follow_up_questions:")
    for question in response.follow_up_questions:
        print(f"    - {question}")
    print()

    print(f"  recommended_tests:")
    for test in response.recommended_tests:
        print(f"    - {test}")
    print()

    # Sanity invariants — the values that should always be true after a
    # successful pipeline run.
    total_probability = sum(d.probability for d in response.diagnoses)
    print(f"  Total probability across diagnoses: {total_probability}")

    print()
    print("─" * 72)
    print("Pipeline test complete.")


if __name__ == "__main__":
    main()
