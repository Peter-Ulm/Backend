"""
LLM provider factory.

This module exposes one function — get_llm_provider() — which reads the
LLM_PROVIDER environment variable and returns the matching concrete
provider, already constructed and ready to use.

This is the only place in the entire codebase that knows GPTProvider and
LlamaProvider exist. The orchestrator and every other downstream caller
only ever see the abstract LLMProvider interface. Switching from GPT to
Llama is therefore a one-character change in .env, with zero code changes
anywhere else:

    LLM_PROVIDER=gpt     →  development (calls OpenAI's hosted API)
    LLM_PROVIDER=llama   →  production  (local Ollama, no data leaves device)

This is the Factory pattern from Stage 6.3 of the reference document.
"""

import os

from dotenv import load_dotenv

from role3.providers.base import LLMProvider
from role3.providers.gpt_provider import GPTProvider
from role3.providers.llama_provider import LlamaProvider


# Load .env early so the os.getenv() call inside get_llm_provider() sees
# the configured value. load_dotenv is idempotent — already called in each
# provider module — but we call it explicitly here so the factory works
# even if it is the very first thing imported.
load_dotenv()


def get_llm_provider() -> LLMProvider:
    """
    Return the configured LLMProvider, already instantiated.

    Reads LLM_PROVIDER from the environment (loaded from .env). Defaults
    to "gpt" if the variable is unset, matching the reference document's
    recommended development setup.

    Returns:
        A concrete LLMProvider instance — either GPTProvider (if
        LLM_PROVIDER="gpt") or LlamaProvider (if LLM_PROVIDER="llama").

    Raises:
        ValueError: If LLM_PROVIDER is set to anything other than "gpt"
                    or "llama". Configuration mistakes should fail loudly
                    at pipeline startup rather than silently falling back
                    to a surprise default.
    """
    # Read the raw value first so we can include it in the error message
    # if it turns out to be unsupported. Tolerate cosmetic typos by
    # lowercasing and stripping whitespace before comparing.
    raw_value = os.getenv("LLM_PROVIDER", "gpt")
    provider_name = raw_value.lower().strip()

    # Accept both Role 3 and Backend vocabularies for the same env var so
    # both projects share a single .env without renaming. 'gpt'/'openai'
    # both select GPTProvider; 'llama'/'ollama' both select LlamaProvider
    # (which talks to an Ollama server).
    if provider_name in {"gpt", "openai"}:
        return GPTProvider()
    elif provider_name in {"llama", "ollama"}:
        return LlamaProvider()
    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER: '{raw_value}'. "
            "Set LLM_PROVIDER to 'openai' (or 'gpt') for hosted OpenAI, "
            "or 'ollama' (or 'llama') for local Ollama."
        )
