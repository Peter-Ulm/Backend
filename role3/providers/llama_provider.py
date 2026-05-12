"""
Local Llama 3 implementation of the LLMProvider interface, served via Ollama.

This is the production backend for MediAssist. Patient symptoms are processed
on-device — they never leave the hospital's hardware. Critical for clinical
data sovereignty in Tanzanian healthcare and for keeping the system working
when internet connectivity is unreliable.

The trick that makes this file so short:
    Ollama exposes an OpenAI-compatible REST API at /v1/.... It accepts the
    same request body and returns the same response format as OpenAI's API,
    so we can reuse the official OpenAI Python client by simply changing the
    base_url. The api_key field is required by the client but ignored by
    Ollama — passing the literal string "ollama" works fine.

Setup required to run this provider:
    1. Install Ollama from https://ollama.com (Windows installer available).
    2. Pull the Llama 3 8B model:    ollama pull llama3
    3. Verify the server is running: curl http://localhost:11434/api/tags
"""

import os
from typing import List

import requests
from dotenv import load_dotenv
from openai import OpenAI

from role3.providers.base import LLMProvider


# Load environment variables from .env on import. See gpt_provider.py for
# the rationale — keeps the provider usable from both the main pipeline and
# from standalone test scripts.
load_dotenv()


class LlamaProvider(LLMProvider):
    """
    Llama 3 8B backend served by Ollama on localhost.

    Reuses OpenAI's Python client by pointing it at Ollama's /v1 endpoint.
    The contract methods (generate, health_check) match GPTProvider's
    behaviour from the orchestrator's perspective — exactly the property
    that makes the provider swap a single-line change in .env.
    """

    def __init__(self, base_url: str = None) -> None:
        """
        Initialise the OpenAI client pointed at the local Ollama server.

        Args:
            base_url: The Ollama OpenAI-compatible endpoint. If None, reads
                      from the OLLAMA_BASE_URL environment variable, falling
                      back to the standard local default. Allowing an
                      argument override is useful for tests that spin up a
                      mock server on a different port.
        """
        # Resolve the base URL with three layers of fallback:
        #   1. explicit argument (used by tests)
        #   2. environment variable (used in production via .env)
        #   3. local default (used when nothing else is configured)
        resolved_base_url = (
            base_url
            or os.getenv("OLLAMA_BASE_URL")
            or "http://localhost:11434/v1"
        )

        # The api_key argument is mandatory in the OpenAI client constructor,
        # but Ollama does not validate it. Any non-empty string works. We use
        # "ollama" so it is obvious in tracebacks that this is a local call.
        self.client = OpenAI(base_url=resolved_base_url, api_key="ollama")

        # Model name is configurable via OLLAMA_MODEL in .env, defaulting to
        # "llama3" — the production target. Making this an env var (rather
        # than a hardcoded constant) means the same code can run against
        # different Ollama models without edits, which Phase 7 (model
        # comparison) needs anyway and which is more friendly to anyone
        # cloning this repo with a different model already pulled.
        self.model = os.getenv("OLLAMA_MODEL", "llama3")
        self.base_url = resolved_base_url

    def generate(self, messages: List[dict], max_tokens: int = 1000) -> str:
        """
        Send messages to local Llama 3 and return the raw text reply.

        Implementation is nearly identical to GPTProvider.generate() — the
        OpenAI client itself does not know it is talking to Ollama instead
        of OpenAI. Same temperature=0.0 (deterministic) and same max_tokens
        ceiling apply.
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.0,
            max_tokens=max_tokens,
        )

        # Same cutoff warning as GPTProvider — if Ollama hits max_tokens it
        # also returns finish_reason="length" through the OpenAI-compatible
        # endpoint, and the parser will reject the partial JSON downstream.
        if response.choices[0].finish_reason == "length":
            print(
                f"Warning: Llama response was cut off at max_tokens={max_tokens}. "
                "JSON is likely incomplete and will fail parsing."
            )

        return response.choices[0].message.content

    def health_check(self) -> bool:
        """
        Verify the local Ollama server is running and reachable.

        Sends an HTTP GET to Ollama's native /api/tags endpoint (the "list
        installed models" call). Lightweight — no model inference happens —
        and works even if the OpenAI-compatibility layer is not enabled.

        Returns:
            True  if /api/tags returns HTTP 200.
            False on connection refused, timeout, or any other failure.
        """
        # /api/tags is on Ollama's native namespace, NOT under /v1. Strip
        # the trailing /v1 from base_url to derive the server root.
        ollama_root = self.base_url.rsplit("/v1", 1)[0]
        health_url = f"{ollama_root}/api/tags"

        try:
            # 3-second timeout so the orchestrator does not hang for 30s
            # waiting for an unreachable server. Health checks should be fast.
            response = requests.get(health_url, timeout=3)
            return response.status_code == 200
        except Exception:
            # Same contract as GPTProvider.health_check — never raise.
            # Connection refused, DNS failure, timeout, anything: return False.
            return False
