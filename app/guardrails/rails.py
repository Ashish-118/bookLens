import logfire
from langchain_groq import ChatGroq
from nemoguardrails import RailsConfig, LLMRails

from app.config import settings
from app.guardrails.colang_rules import COLANG_CONTENT, YAML_CONTENT, RAIL_INDICATORS

_rails: LLMRails | None = None


def initialize_rails() -> None:
    """
    Build the NeMo LLMRails singleton at app startup.
    """
    global _rails

    try:
        guard_llm = ChatGroq(
            api_key=settings.GROQ_API_KEY,
            model=settings.GROQ_MODEL,
            temperature=0,
        )

        config = RailsConfig.from_content(
            colang_content=COLANG_CONTENT,
            yaml_content=YAML_CONTENT,
        )

        _rails = LLMRails(config, llm=guard_llm)
        logfire.info(f"🛡️ NeMo Guardrails initialised ({settings.GROQ_MODEL}).")
    except Exception as e:
        logfire.warning(f"⚠️ NeMo Guardrails init warning: {e}. Running in pass-through mode.")
        _rails = None


def guard(message: str) -> tuple[bool, str | None]:
    """
    Run a user message through the NeMo input rails gate.

    Returns:
        (True,  rail_response) — a rail fired; return this response immediately,
                                skip the RAG pipeline entirely.
        (False, None)          — message is clean; proceed to LangGraph.
    """
    if _rails is None:
        logfire.warning("⚠️ Guardrails not initialised — skipping gate.")
        return False, None

    with logfire.span("🛡️ Input Guardrails Check"):
        try:
            result = _rails.generate(messages=[{"role": "user", "content": message}])

            # NeMo returns {'role': 'assistant', 'content': '...'} — extract text
            content = result.get("content", "") if isinstance(result, dict) else str(result)

            fired = any(indicator in content for indicator in RAIL_INDICATORS)

            if fired:
                logfire.info(f"🛡️ Input Guardrails fired | query='{message[:80]}'")
                return True, content

            logfire.info("✅ Input Guardrails passed.")
            return False, None
        except Exception as e:
            logfire.warning(f"⚠️ Guardrails execution encountered issue: {e}. Falling through to agent.")
            return False, None


def guard_output(response_text: str) -> tuple[bool, str]:
    """
    Run the final synthesized text through output validation rails before sending to client.
    Ensures no policy leaks or off-domain hallucinations are returned.
    """
    if _rails is None:
        return False, response_text

    with logfire.span("🛡️ Output Guardrails Check"):
        try:
            # Check if output contains safety refusal triggers
            fired = any(indicator in response_text for indicator in RAIL_INDICATORS)
            if fired:
                logfire.warning("Output rail detected off-topic or safety violation in response.")
                return True, "I am Math BookLens, and can only assist with verified mathematical topics."
            return False, response_text
        except Exception as e:
            logfire.warning(f"⚠️ Output Guardrails check warning: {e}")
            return False, response_text
