import sys
import io
import logfire
import concurrent.futures
from typing import Dict, Any, Optional

import sympy as sp
import numpy as np
import math


def _execute_code(code_str: str, timeout_sec: float = 2.5) -> Dict[str, Any]:
    """
    Executes Python/SymPy code in a controlled namespace.
    Captures standard output and handles assertion errors and syntax errors.
    """
    output_capture = io.StringIO()
    
    # Safe mathematical namespace
    safe_globals = {
        "__builtins__": {
            "__import__": __import__,
            "abs": abs,
            "all": all,
            "any": any,
            "bool": bool,
            "complex": complex,
            "dict": dict,
            "enumerate": enumerate,
            "filter": filter,
            "float": float,
            "int": int,
            "isinstance": isinstance,
            "len": len,
            "list": list,
            "map": map,
            "max": max,
            "min": min,
            "print": lambda *args, **kwargs: print(*args, file=output_capture, **kwargs),
            "range": range,
            "reversed": reversed,
            "round": round,
            "set": set,
            "slice": slice,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
            "AssertionError": AssertionError,
            "ValueError": ValueError,
            "TypeError": TypeError,
        },
        "sp": sp,
        "sympy": sp,
        "np": np,
        "math": math,
        # Common SymPy shortcuts
        "Symbol": sp.Symbol,
        "symbols": sp.symbols,
        "Matrix": sp.Matrix,
        "integrate": sp.integrate,
        "diff": sp.diff,
        "solve": sp.solve,
        "simplify": sp.simplify,
        "latex": sp.latex,
        "oo": sp.oo,
        "pi": sp.pi,
        "E": sp.E,
        "I": sp.I,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "exp": sp.exp,
        "log": sp.log,
        "sqrt": sp.sqrt,
    }

    try:
        # Compile code first to catch syntax errors cleanly
        compiled_code = compile(code_str, "<sympy_sandbox>", "exec")
        exec(compiled_code, safe_globals)
        captured = output_capture.getvalue().strip()
        return {
            "success": True,
            "output": captured or "Execution completed with 0 errors.",
            "error": None,
        }
    except AssertionError as e:
        msg = str(e) or "Mathematical assertion failed (equation LHS != RHS)."
        return {"success": False, "output": output_capture.getvalue().strip(), "error": f"AssertionError: {msg}"}
    except Exception as e:
        return {"success": False, "output": output_capture.getvalue().strip(), "error": f"{type(e).__name__}: {str(e)}"}


def run_sandboxed_sympy(code_str: str, timeout_sec: float = 3.0) -> Dict[str, Any]:
    """
    Runs SymPy code with a strict timeout using ThreadPoolExecutor.
    """
    with logfire.span("📐 SymPy Sandbox Execution"):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_execute_code, code_str, timeout_sec)
            try:
                result = future.result(timeout=timeout_sec)
                if result["success"]:
                    logfire.info("✅ SymPy mathematical verification succeeded.")
                else:
                    logfire.warning(f"❌ SymPy verification failed: {result['error']}")
                return result
            except concurrent.futures.TimeoutError:
                logfire.error("SymPy execution timed out.")
                return {
                    "success": False,
                    "output": "",
                    "error": f"TimeoutError: Execution exceeded {timeout_sec}s limit.",
                }
            except Exception as e:
                logfire.error(f"SymPy execution exception: {e}")
                return {
                    "success": False,
                    "output": "",
                    "error": f"SystemError: {str(e)}",
                }
