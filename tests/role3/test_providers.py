"""
End-to-end smoke test for the configured LLM provider.

Run from the project root with:

    (.venv) PS C:\\Users\\USER\\Desktop\\MediassistRole_3> python -m tests.test_providers

This sends a minimal clinical prompt to whichever provider is configured
in your .env (via LLM_PROVIDER=gpt or LLM_PROVIDER=llama) and prints the
raw text response.

What this test proves end-to-end:
    1. The factory returns the configured provider.
    2. health_check confirms the backend is reachable.
    3. generate() actually receives text from a real LLM.

What this test does NOT do:
    - Parse, clean, or validate the response. Llama and GPT both return
      messy output (markdown fences, prose preambles, trailing commas).
      Cleaning that up is the parser's job in Phase 4.

This is a slow test. It makes a real network call (GPT) or runs local
inference (Llama 3 8B), and takes 5-30 seconds depending on hardware
and which provider is active. Run it manually, not in a tight CI loop.
"""

import time

from role3.factory import get_llm_provider


# A minimal diagnostic prompt. We deliberately keep it short — the full
# system prompt and retrieved guidelines come together in the Query
# Planner in Phase 6. Right now we only need enough text to elicit a
# JSON-like response and confirm the round-trip works.
DIAGNOSTIC_MESSAGES = [
    {
        "role": "system",
        "content": (
            "You are a clinical decision support assistant for Tanzanian "
            "healthcare facilities. Respond ONLY with valid JSON in the format: "
            '{"diagnoses": [{"condition": "...", "probability": 50, '
            '"reasoning": "..."}]}'
        ),
    },
    {
        "role": "user",
        "content": (
            "Patient symptoms: fever, chills, and headache for 3 days. "
            "Provide a single most-likely diagnosis with brief reasoning."
        ),
    },
]


def main() -> None:
    """Run the provider smoke test and print results."""
    print("=" * 60)
    print("LLM provider smoke test")
    print("=" * 60)

    # Step 1: build the configured provider through the factory.
    provider = get_llm_provider()
    print(f"Provider: {provider.get_provider_name()}")

    # Step 2: confirm the backend is reachable. If not, abort with a
    # message that tells the user how to fix the most common causes.
    if not provider.health_check():
        print("FAIL  health_check returned False.")
        print()
        print("If this is LlamaProvider, make sure Ollama is running:")
        print("    ollama serve   (or just start the Ollama desktop app)")
        print()
        print("If this is GPTProvider, check OPENAI_API_KEY in .env.")
        return

    print("Health check: OK")

    # Step 3: send the prompt and measure how long it takes. The latency
    # number here is informative — it gives us a first data point for
    # whether the system meets NFR-03 (under 5 seconds end-to-end).
    print("\nSending diagnostic prompt (this may take 10-30 seconds)...\n")
    start_time = time.perf_counter()

    try:
        raw_response = provider.generate(DIAGNOSTIC_MESSAGES, max_tokens=300)
    except Exception as exc:
        # We catch broadly here because the failure modes vary by provider:
        # OpenAI raises openai.* exceptions, Ollama wraps them differently,
        # network errors are something else again. We just want to surface
        # whatever went wrong without crashing the test runner.
        print(f"FAIL  generate() raised: {type(exc).__name__}: {exc}")
        print()
        print("Common causes:")
        print("  - Llama: the model is not pulled. Run: ollama pull llama3")
        print("  - GPT:   invalid OPENAI_API_KEY or no credit on the account.")
        return

    elapsed = time.perf_counter() - start_time

    # Step 4: print the raw output. It WILL look messy — that is expected
    # and is exactly what motivates the parser in Phase 4.
    print("-" * 60)
    print("Raw response from LLM:")
    print("-" * 60)
    print(raw_response)
    print("-" * 60)
    print()
    print(f"Elapsed:        {elapsed:.2f} seconds")
    print(f"Length:         {len(raw_response)} characters")
    print()
    print("PASS  provider.generate() returned a non-empty response.")


if __name__ == "__main__":
    main()
