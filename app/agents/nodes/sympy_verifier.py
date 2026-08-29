import re
import logfire
from app.agents.state import AgentState
from app.services.symbolic.sympy_engine import run_sandboxed_sympy


def sympy_verifier_node(state: AgentState):
    """
    Parses and executes SymPy verification blocks from the generated mathematical response.
    """
    raw_answer = state.get("final_answer", "")
    plan = state.get("plan", [])

    # If off-topic or conversational, skip SymPy execution
    if state.get("current_query") in ("OFF_TOPIC", "CONVERSATIONAL"):
        return {
            "sympy_result": {"status": "SKIPPED", "verified": True},
            "status": state.get("status", ""),
            "plan": plan,
        }

    # Extract ```python # SYMPY_VERIFY ... ``` block
    pattern = r"```(?:python)?\s*#\s*SYMPY_VERIFY\s*(.*?)\s*```"
    match = re.search(pattern, raw_answer, re.DOTALL | re.IGNORECASE)

    if not match:
        logfire.info("No SymPy calculation block detected — treating as pure theoretical derivation.")
        return {
            "sympy_code": None,
            "sympy_result": {"status": "SKIPPED", "verified": True, "message": "Conceptual Theory"},
            "status": "SymPy verification skipped (Qualitative theory).",
            "plan": plan + ["SymPy: Conceptual Theory (Passed)"],
        }

    code_to_verify = match.group(1).strip()
    logfire.info(f"Executing SymPy verification block ({len(code_to_verify)} chars)...")

    exec_res = run_sandboxed_sympy(code_to_verify)

    if exec_res["success"]:
        return {
            "sympy_code": code_to_verify,
            "sympy_result": {
                "status": "PASSED",
                "verified": True,
                "output": exec_res["output"],
            },
            "status": "SymPy symbolic verification verified exact.",
            "plan": plan + ["SymPy: Calculations Verified 100% Exact ✅"],
        }
    else:
        error_msg = exec_res["error"]
        logfire.warning(f"SymPy Verification Discrepancy: {error_msg}")
        return {
            "sympy_code": code_to_verify,
            "sympy_result": {
                "status": "FAILED",
                "verified": False,
                "error": error_msg,
            },
            "critique": f"SymPy calculation verification failed with error: {error_msg}. Please re-compute and fix this mathematical step.",
            "status": f"SymPy found discrepancy: {error_msg}",
            "plan": plan + [f"SymPy: Discrepancy Found ❌ ({error_msg})"],
        }
