"""
Token counting utility for MediAssist.

LLMs have a hard maximum on input size (context window). Sending more than
that produces one of two failure modes:

    1. Hard rejection — API returns "context_length_exceeded".
    2. Silent truncation — the model sees only the first N tokens and
       produces a confused answer with no warning. This is the most
       dangerous failure mode in the system, because the output looks
       valid to a doctor but was generated from incomplete input.

To prevent both, the orchestrator (role3/main.py) calls count_tokens()
before every provider.generate() call. If the count exceeds our budget,
we return the fallback response instead of firing a doomed request.

Token budget negotiated with Willard (Stage 2.3 of the reference document):

    System prompt:        300 tokens (Peter)
    Retrieved guidelines: 4,000 tokens (Willard)
    Patient data:         500 tokens (shared)
    Output space:         1,000 tokens (Peter)
    -------------------------------------
    Total:                5,800 tokens (safely under Llama 3's 8,192 window)

The function below counts only the INPUT portion. Output space is reserved
separately by setting max_tokens on the LLM call itself.
"""

from typing import List

import tiktoken


# Each chat message is wrapped by the API in a small JSON envelope of the form
# {"role": "...", "content": "..."}. That envelope costs roughly four tokens
# regardless of content length. This figure comes from OpenAI's official
# "How to count tokens" cookbook. Naming it as a constant makes the formula
# self-documenting where it's used below.
_PER_MESSAGE_OVERHEAD_TOKENS = 4


def count_tokens(messages: List[dict], model: str = "gpt-3.5-turbo") -> int:
    """
    Count the total input tokens a list of chat messages will consume.

    Args:
        messages: List of message dicts in OpenAI chat format. Each dict must
                  contain at least a "content" key, e.g.:
                      {"role": "system", "content": "You are a..."}
        model:    Model name used to select the correct tokenizer. Different
                  models tokenize differently. Defaults to "gpt-3.5-turbo"
                  because it is the development model; the same count is used
                  as a close approximation for Llama 3 (see module docstring).

    Returns:
        Total token count including per-message metadata overhead. This is
        what the API will see as your input size — not what the API will
        charge you (charges are pricing-tier dependent), but what counts
        against the context window limit.

    Raises:
        KeyError: If any message dict is missing the "content" key. We do
                  NOT catch this — failing loudly here is better than silently
                  miscounting and overflowing the context window downstream.
    """
    encoder = tiktoken.encoding_for_model(model)

    total = 0
    for message in messages:
        # Add the fixed envelope cost first — paid once per message regardless
        # of how short or long the content is.
        total += _PER_MESSAGE_OVERHEAD_TOKENS

        # Then count the tokens inside the actual content string.
        total += len(encoder.encode(message["content"]))

    return total
