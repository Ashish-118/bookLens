import re
import logfire
from app.agents.state import AgentState


def formatter_node(state: AgentState):
    """
    Polishes and standardizes the mathematical answer:
    - Normalizes LaTeX delimiters to standard $ and $$.
    - Strips internal SymPy verification code blocks.
    - Appends verified proof badges or polite verification disclaimers.
    - Stores the clean response into conversation memory.
    """
    raw_answer = state.get("final_answer", "")
    sympy_res = state.get("sympy_result", {})
    query = state.get("current_query", "")
    is_verified = state.get("is_verified", False)

    with logfire.span("✨ Mathematical Formatting & Polish"):
        # 1. Strip internal ```python # SYMPY_VERIFY ... ``` block
        clean_answer = re.sub(
            r"```(?:python)?\s*#\s*SYMPY_VERIFY\s*.*?```",
            "",
            raw_answer,
            flags=re.DOTALL | re.IGNORECASE
        ).strip()

        # 2. Normalize LaTeX delimiters:
        # Replace \[ and \] with $$
        clean_answer = re.sub(r"\\\[\s*", "$$\n", clean_answer)
        clean_answer = re.sub(r"\s*\\\]", "\n$$", clean_answer)
        
        # Replace \( and \) with $
        clean_answer = re.sub(r"\\\(\s*", "$", clean_answer)
        clean_answer = re.sub(r"\s*\\\)", "$", clean_answer)

        # 3. Normalize \hat to \widehat for proper scaled mathematical caps on Greek & Latin symbols
        clean_answer = re.sub(r"\\hat\{([^}]+)\}", r"\\widehat{\1}", clean_answer)
        clean_answer = re.sub(r"\\hat\\([a-zA-Z]+)", r"\\widehat{\\\1}", clean_answer)

        # 4. Clean up any redundant multiple horizontal rules
        clean_answer = re.sub(r"\n\s*---\s*\n\s*---\s*\n", "\n\n---\n\n", clean_answer)

        # 4. Add verification badge or polite advisory
        if query not in ("OFF_TOPIC", "CONVERSATIONAL"):
            if sympy_res.get("status") == "PASSED" and is_verified:
                clean_answer += "\n\n---\n*✨ **Proof Status:** Verified & Numerically Sound (SymPy Exact Engine ✅)*"
            elif is_verified:
                clean_answer += "\n\n---\n*✨ **Proof Status:** Grounded & Logically Verified (Critic Gate ✅)*"
            else:
                logfire.warning("Response formatted with unverified advisory disclaimer.")
                clean_answer += (
                    "\n\n---\n> ⚠️ **Verification Advisory:** Math BookLens could not verify every intermediate "
                    "step of this derivation with 100% symbolic certainty against our reference textbooks. "
                    "Please cross-check the intermediate proof steps above."
                )

        plan = state.get("plan", []) + ["Formatter: KaTeX & Verified Badge Formatted ✨"]

        return {
            "final_answer": clean_answer,
            "status": "Mathematical response formatted and ready.",
            "plan": plan,
            "messages": [{"role": "assistant", "content": clean_answer}],
        }
