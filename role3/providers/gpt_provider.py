"""
OpenAI GPT-3.5 implementation of the LLMProvider interface.

This is the development backend used during Weeks 1-9 of the implementation
timeline. It's fast, reliable, and capable, but it sends patient symptoms
to OpenAI's servers — which is why for the production deployment in
Tanzanian healthcare facilities we switch to LlamaProvider, which keeps
patient data on-device.

Generation settings:
    model:       "gpt-3.5-turbo"  — the contract specified by the team.
    temperature: 0.0              — deterministic output for clinical reproducibility.
    max_tokens:  1000             — matches the output-budget reservation from Stage 2.3.

The two cost-relevant facts:
    - GPT-3.5-turbo: $0.0005 / 1K input tokens, $0.0015 / 1K output tokens.
    - A typical MediAssist call: ~$0.002.
"""

import os
from typing import List

from dotenv import load_dotenv
from openai import OpenAI

from role3.providers.base import LLMProvider


# Load environment variables from .env on import. load_dotenv is idempotent —
# calling it multiple times in one Python process is harmless and only reads
# the file once. We invoke it at module level so this provider works whether
# imported by the main pipeline or by a standalone test script.
load_dotenv()


class GPTProvider(LLMProvider):
    """
    OpenAI GPT-3.5 backend.

    Used for development and prototyping. Fulfils the LLMProvider contract
    so the rest of the pipeline can call generate() and health_check()
    without knowing OpenAI is the backend.
    """

    def __init__(self) -> None:
        """
        Initialise the OpenAI client.

        Reads the API key from OPENAI_API_KEY in your .env file. Raises
        a clear ValueError if the key is missing or still set to the
        placeholder from .env.example — the most common setup mistake.
        """
        api_key = os.getenv("OPENAI_API_KEY")

        # Guard against the most common beginner mistake: copying .env.example
        # to .env and forgetting to fill in the real key. We check both for
        # absence and for the placeholder string from .env.example.
        if not api_key or api_key.startswith("sk-replace"):
            raise ValueError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and "
                "fill in your real OpenAI key. Get a key at "
                "https://platform.openai.com/api-keys."
            )

        self.client = OpenAI(api_key=api_key)
        self.model = "gpt-3.5-turbo"

    def generate(self, messages: List[dict], max_tokens: int = 1000) -> str:
        """
        Send messages to GPT-3.5 and return the raw text reply.

        Uses temperature=0.0 for deterministic output (Stage 2.2 of the
        reference document). Identical input produces identical output —
        the consistency property that medical use cases require.

        Args:
            messages:   Chat messages assembled by the Query Planner.
            max_tokens: Hard ceiling on response length. Defaults to 1000,
                        matching the output budget Peter reserved with Willard.

        Returns:
            The model's raw text — possibly with markdown code fences,
            explanatory prose, or trailing commas. The parser cleans this up.
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.0,
            max_tokens=max_tokens,
        )

        # finish_reason == "length" means the model hit max_tokens and was
        # cut off mid-output. The reply is almost certainly invalid JSON
        # (missing closing braces, dangling string), and the parser in
        # Phase 4 will treat it as a failure. We print a warning here too
        # so the issue is visible immediately during development.
        if response.choices[0].finish_reason == "length":
            print(
                f"Warning: GPT response was cut off at max_tokens={max_tokens}. "
                "JSON is likely incomplete and will fail parsing."
            )

        return response.choices[0].message.content

    def health_check(self) -> bool:
        """
        Verify the OpenAI API is reachable and our key is valid.

        Sends a minimal one-token request as a probe. Cost per call is
        negligible (around $0.000003). Returns False on any error so the
        orchestrator can serve the fallback response without an exception
        propagating up.

        The bare `except Exception` is intentional. The base class contract
        says health_check MUST NOT raise — every failure mode (network
        timeout, auth error, rate limit, server outage) should resolve to
        False so the caller can decide what to do.
        """
        try:
            self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
            )
            return True
        except Exception:
            return False
