import os
import time
import logfire
from app.config import settings

# ── Portkey AI Gateway Integration ──────────────────────────────────────────────

_use_portkey = bool(settings.PORTKEY_API_KEY and settings.PORTKEY_API_KEY.strip())


class _GroqCompletionsProxy:
    """Direct Groq client proxy."""
    def __init__(self, groq_api_key: str):
        from groq import Groq
        self._client = Groq(api_key=groq_api_key)

    def create(self, messages, model=None, temperature=0.1, **kwargs):
        target_model = model or settings.GROQ_MODEL
        if target_model.startswith("@"):
            target_model = target_model.split("/", 1)[-1]
        
        groq_kwargs = {k: v for k, v in kwargs.items() if k in ("max_tokens", "top_p", "stream", "stop")}
        
        try:
            return self._client.chat.completions.create(
                model=target_model,
                messages=messages,
                temperature=temperature,
                **groq_kwargs
            )
        except Exception as e:
            logfire.warning(f"Groq API error on {target_model}: {e}. Retrying on fallback model...")
            return self._client.chat.completions.create(
                model=settings.GROQ_FALLBACK_MODEL,
                messages=messages,
                temperature=temperature,
                **groq_kwargs
            )


class _PortkeyCompletionsWrapper:
    def __init__(self, portkey_instance):
        self._portkey = portkey_instance
        self._direct_groq = _GroqCompletionsProxy(settings.GROQ_API_KEY)

    def create(self, messages, model=None, **kwargs):
        # Directly utilize fast Groq 20b proxy to bypass Portkey 120b daily limit 429
        return self._direct_groq.create(messages=messages, model=settings.GROQ_MODEL, **kwargs)


class _PortkeyClientWrapper:
    """Universal LLM Client."""
    def __init__(self):
        self._groq_proxy = _GroqCompletionsProxy(settings.GROQ_API_KEY)
        
        class _ChatNamespace:
            def __init__(self, proxy):
                self.completions = proxy
        
        self.chat = _ChatNamespace(self._groq_proxy)
        logfire.info("Direct Groq Fast Reasoner active (openai/gpt-oss-20b).")


portkey_client = _PortkeyClientWrapper()


def get_langchain_llm(feature: str = "math-planner"):
    """
    Returns native ChatGroq using the unexhausted 20B fast model.
    """
    from langchain_groq import ChatGroq
    return ChatGroq(
        model=settings.GROQ_MODEL,
        groq_api_key=settings.GROQ_API_KEY,
        temperature=0,
        max_retries=1,
    )


def extract_cache_status(response) -> str:
    """
    Extract x-portkey-cache-status from Portkey response headers.
    """
    for attr in ("_raw_response", "_response", "_http_response"):
        raw = getattr(response, attr, None)
        if raw is not None:
            status = getattr(raw, "headers", {}).get("x-portkey-cache-status", "")
            if status:
                return status.upper()
    return "MISS"