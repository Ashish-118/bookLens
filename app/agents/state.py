from typing import TypedDict, List, Annotated, Optional, Dict, Any
import operator


class AgentState(TypedDict):
    # Using Annotated with operator.add ensures that messages 
    # are appended to the history rather than replaced.
    messages: Annotated[List[dict], operator.add]
    current_query: str
    documents: List[str]
    plan: List[str]
    status: str
    final_answer: str
    # Verification & SymPy Execution fields
    sympy_code: Optional[str]
    sympy_result: Optional[Dict[str, Any]]
    critique: Optional[str]
    retry_count: int
    is_verified: bool
