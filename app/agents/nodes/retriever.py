import logfire
from app.agents.state import AgentState
from app.services.retrieval.qdrant_service import search_math_knowledge
from app.services.retrieval.ranking_service import rerank_documents


def retrieve_node(state: AgentState):
    """
    Performs 2-stage mathematical retrieval:
    1. Dense vector search in Qdrant for top 15 candidate math chunks.
    2. FlashRank local Cross-Encoder reranking to pick top 5 high-precision proofs/formulas.
    """
    query = state["current_query"]

    with logfire.span("🔍 Math Knowledge Retrieval", query=query):
        logfire.info(f"Searching Qdrant collection for math query: '{query}'")
        raw_results = search_math_knowledge(query, limit=15)
        logfire.info(f"Retrieved {len(raw_results)} math candidates from Qdrant.")

        # Extract formatted content strings (includes [Book Title | Page X])
        doc_contents = [doc["content"] for doc in raw_results]

        if not doc_contents:
            logfire.warning("No candidate math documents found in vector store.")
            return {
                "documents": [],
                "status": "No relevant mathematical context found in knowledge base.",
                "plan": state.get("plan", []) + ["Retriever: 0 candidates found"],
            }

        with logfire.span("⚖️ FlashRank Semantic Reranking"):
            reranked_contents = rerank_documents(query, doc_contents, top_n=5)
            logfire.info(f"Reranking complete. Kept top {len(reranked_contents)} relevant math passages.")

    return {
        "documents": reranked_contents,
        "status": f"Found {len(reranked_contents)} relevant mathematical passages.",
        "plan": state.get("plan", []) + [f"Retrieved {len(reranked_contents)} grounded math passages"],
    }
