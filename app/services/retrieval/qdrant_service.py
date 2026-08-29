import logfire
from typing import List, Dict, Any
from qdrant_client import QdrantClient

from app.config import settings
from app.services.retrieval.embedding import embed_query

# Initialize Qdrant Client
client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
    check_compatibility=False,
)


def search_math_knowledge(query: str, limit: int = 15) -> List[Dict[str, Any]]:
    """
    Performs high-precision vector search in the Math BookLens knowledge base.
    Extracts text, math_topic/book_title, page_start, page_end, and source metadata.
    """
    with logfire.span("Qdrant Math Vector Search", query=query, collection=settings.QDRANT_COLLECTION):
        try:
            query_vector = embed_query(query)

            # Check if collection exists before searching
            if not client.collection_exists(settings.QDRANT_COLLECTION):
                logfire.warning(f"Qdrant collection '{settings.QDRANT_COLLECTION}' does not exist yet.")
                return []

            response = client.query_points(
                collection_name=settings.QDRANT_COLLECTION,
                query=query_vector,
                limit=limit,
                with_payload=True,
            )

            results: List[Dict[str, Any]] = []
            for hit in response.points:
                payload = hit.payload or {}
                raw_text = payload.get("text", "")
                source = payload.get("source", "Math Document")
                book_title = payload.get("book_title", source.rsplit(".", 1)[0])
                page_start = payload.get("page_start", 1)
                page_end = payload.get("page_end", 1)
                chunk_index = payload.get("chunk_index", 1)

                page_str = f"p. {page_start}" if page_start == page_end else f"pp. {page_start}-{page_end}"
                citation_header = f"[{book_title} | {page_str}]"
                formatted_content = f"{citation_header}\n{raw_text}"

                results.append({
                    "content": formatted_content,
                    "raw_text": raw_text,
                    "source": source,
                    "book_title": book_title,
                    "page_start": page_start,
                    "page_end": page_end,
                    "chunk_index": chunk_index,
                    "score": hit.score,
                })

            logfire.info(f"Retrieved {len(results)} candidate math points from Qdrant.")
            return results

        except Exception as e:
            logfire.error(f"Qdrant Math Search Failed: {e}")
            return []


# Backward compatibility aliases
search_book_knowledge = search_math_knowledge
search_enterprise_knowledge = search_math_knowledge
