from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from app.agents.state import AgentState
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.responder import generate_node
from app.agents.nodes.sympy_verifier import sympy_verifier_node
from app.agents.nodes.critic import critic_node
from app.agents.nodes.formatter import formatter_node


# 1. Initialize the State Graph
workflow = StateGraph(AgentState)


# 2. Define the Nodes
workflow.add_node("planner", planner_node)
workflow.add_node("retriever", retrieve_node)
workflow.add_node("responder", generate_node)
workflow.add_node("sympy_verifier", sympy_verifier_node)
workflow.add_node("critic_verifier", critic_node)
workflow.add_node("formatter", formatter_node)


# 3. Routing Functions
def route_planner(state: AgentState) -> str:
    """
    Routes based on the planner's query classification:
    - CONVERSATIONAL or OFF_TOPIC -> Direct to Responder (bypasses vector DB)
    - Math search query -> Retriever
    """
    query = state.get("current_query", "")
    if query in ("CONVERSATIONAL", "OFF_TOPIC"):
        return "responder"
    return "retriever"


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

# Conditional Edge: Planner -> (Retriever OR Responder)
workflow.add_conditional_edges(
    "planner",
    route_planner,
    {
        "retriever": "retriever",
        "responder": "responder",
    }
)

workflow.add_edge("retriever", "responder")
workflow.add_edge("responder", "sympy_verifier")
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
