"""Client for any OpenAI-compatible chat API (Ollama, Groq, Gemini, OpenAI)."""
import httpx

from . import config


class LLMError(Exception):
    """The model could not be reached or gave no usable reply."""


def chat(system: str, user: str, max_tokens: int = config.LLM_MAX_TOKENS) -> str:
    # Reasoning models spend part of max_tokens on thinking, so they need more room and low effort.
    extra = {"reasoning_effort": config.LLM_REASONING_EFFORT} if config.LLM_REASONING_EFFORT else {}
    try:
        r = httpx.post(
            f"{config.LLM_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
            json={"model": config.LLM_MODEL, "temperature": 0, "max_tokens": max_tokens, **extra,
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            timeout=config.LLM_TIMEOUT,
        )
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
        raise LLMError(type(e).__name__) from e
    if not text or not text.strip():
        raise LLMError("empty reply")
    return text.strip()
