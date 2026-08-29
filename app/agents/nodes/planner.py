import logfire
from app.agents.state import AgentState
from app.gateway import get_langchain_llm

# Portkey-backed LLM: fallback + cache + retry
llm = get_langchain_llm(feature="planner")


def planner_node(state: AgentState):
    """
    The Planner performs intent classification and determines if a mathematical
    search is needed, or if the request is conversational or off-topic.
    """
    history = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"

    user_message = state["messages"][-1]["content"] if state["messages"] else ""

    prompt = f"""
    You are the Intent Classifier & Query Planner for Math BookLens, a specialized Mathematical Reasoning Assistant.
    Analyze the conversation history and the latest user message.
    
    CONVERSATION HISTORY:
    {history}
    
    LATEST MESSAGE:
    "{user_message}"
    
    Classification Rules:
    1. If the message is completely UNRELATED to mathematics (e.g., questions about cars, vehicles, cooking, movies, weather, general trivia, politics, non-math programming, animals, geography), respond with 'OFF_TOPIC'.
    2. If the message is a simple greeting ('hi', 'hello', 'who are you') or a conversational follow-up referring to previous conversation history, respond with 'CONVERSATIONAL'.
    3. If the message is a mathematical problem, theorem, proof request, formula derivation, calculus, linear algebra, discrete math, or probability question, output ONLY a clean, refined mathematical search query.
    
    Output ONLY one of:
    - 'OFF_TOPIC'
    - 'CONVERSATIONAL'
    - <refined mathematical search query>
    """

    with logfire.span("🧠 Planner Decision"):
        decision = llm.invoke(prompt).content.strip()
        logfire.info(f"Math intent identified: {decision}")

    if "OFF_TOPIC" in decision:
        return {
            "current_query": "OFF_TOPIC",
            "status": "Off-topic question detected — redirecting to math domain...",
            "plan": ["Intent: Off-Topic", "Action: Refusal & Redirection"],
        }

    if "CONVERSATIONAL" in decision:
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"],
        }

    return {
        "current_query": decision,
        "status": f"Mathematical research needed. Searching for: {decision}",
        "plan": ["Intent: Mathematical Reasoning", f"Search Term: {decision}"],
    }
