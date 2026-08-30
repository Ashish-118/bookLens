from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from app.agents.state import AgentState
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.responder import generate_node
from app.agents.nodes.sympy_verifier import sympy_verifier_node
from app.agents.nodes.critic import critic_node
from app.agents.nodes.formatter import formatter_node


def off_topic_node(state: AgentState):
    """
    Zero-Token Short-Circuit Node:
    Immediately returns a static domain refusal without any LLM API or CAS invocation.
    """
    refusal_content = (
        "### 🛡️ Domain Restriction\n\n"
        "I am **Math BookLens**, an AI assistant dedicated strictly to mathematics, theorem proofs, "
        "formula derivations, calculus, linear algebra, discrete math, and probability theory.\n\n"
        "Please provide a mathematical problem or theorem to analyze."
    )
    return {
        "final_answer": refusal_content,
        "status": "Off-topic query refused (Math BookLens Guardrail)",
        "plan": state.get("plan", []) + ["Guardrail: Off-Topic Request Intercepted 🛡️"],
        "messages": [{"role": "assistant", "content": refusal_content}],
        "is_verified": True,
    }


# 1. Initialize the State Graph
workflow = StateGraph(AgentState)


# 2. Define the Nodes
workflow.add_node("planner", planner_node)
workflow.add_node("off_topic", off_topic_node)
workflow.add_node("retriever", retrieve_node)
workflow.add_node("responder", generate_node)
workflow.add_node("sympy_verifier", sympy_verifier_node)
workflow.add_node("critic_verifier", critic_node)
workflow.add_node("formatter", formatter_node)


# 3. Routing Functions
def route_planner(state: AgentState) -> str:
    """
    Routes based on the planner's query classification:
    - OFF_TOPIC -> Short-circuit directly to off_topic static node
    - CONVERSATIONAL -> Direct to Responder (bypasses vector DB)
    - Math search query -> Retriever
    """
    query = state.get("current_query", "")
    if query == "OFF_TOPIC":
        return "off_topic"
    if query == "CONVERSATIONAL":
        return "responder"
    return "retriever"


def route_responder(state: AgentState) -> str:
    """
    If conversational, skip verification and advance directly to formatter.
    If math derivation, pass through SymPy and Critic validation.
    """
    query = state.get("current_query", "")
    if query == "CONVERSATIONAL":
        return "formatter"
    return "sympy_verifier"


def route_critic(state: AgentState) -> str:
    """
    Evaluator-Optimizer Conditional Edge:
    - If unverified and retry_count < 2 -> Loop back to Responder with critique
    - If verified or max retries reached -> Proceed to Formatter
    """
    is_verified = state.get("is_verified", False)
    retry_count = state.get("retry_count", 0)

    if not is_verified and retry_count < 2:
        return "responder"
    return "formatter"


# 4. Set Entry Point and Edges
workflow.set_entry_point("planner")

# Conditional Edge: Planner -> (Off-Topic Short-Circuit OR Retriever OR Responder)
workflow.add_conditional_edges(
    "planner",
    route_planner,
    {
        "off_topic": "off_topic",
        "retriever": "retriever",
        "responder": "responder",
    }
)

# Off-topic goes directly to Formatter (bypassing all LLMs/tools)
workflow.add_edge("off_topic", "formatter")

# Retriever flows to Responder
workflow.add_edge("retriever", "responder")

# Conditional Edge: Responder -> (Formatter for Conversational OR SymPy for Math)
workflow.add_conditional_edges(
    "responder",
    route_responder,
    {
        "formatter": "formatter",
        "sympy_verifier": "sympy_verifier",
    }
)

workflow.add_edge("sympy_verifier", "critic_verifier")

# Conditional Edge: Critic Verifier -> (Self-Healing Loop to Responder OR Formatter)
workflow.add_conditional_edges(
    "critic_verifier",
    route_critic,
    {
        "responder": "responder",
        "formatter": "formatter",
    }
)

workflow.add_edge("formatter", END)


# --- PERSISTENT MEMORY ---
checkpointer = MemorySaver()

# 5. Compile the Graph
rag_agent = workflow.compile(checkpointer=checkpointer)
