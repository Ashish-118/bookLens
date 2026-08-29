import re
import logfire
from typing import List, Dict, Any, Union


def _split_into_sentences(text: str) -> List[str]:
    """Split a long paragraph into sentences based on punctuation."""
    # Split on sentence boundaries (., !, ?) followed by whitespace or newline
    sentence_end = re.compile(r'(?<=[.!?])\s+')
    sentences = sentence_end.split(text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_paragraphs(
    text: str, 
    chunk_size: int = 1500, 
    chunk_overlap: int = 200
) -> List[str]:
    """
    Hierarchical chunker that splits by paragraphs (\n\n), 
    recursively splitting any oversized paragraphs by sentences,
    and enforcing overlap between chunks.
    """
    if not text or not text.strip():
        return []

    raw_paragraphs = text.split("\n\n")
    normalized_paragraphs: List[str] = []

    # Decompose oversized paragraphs into sentence groups
    for p in raw_paragraphs:
        p_clean = p.strip()
        if not p_clean:
            continue
        
        if len(p_clean) <= chunk_size:
            normalized_paragraphs.append(p_clean)
        else:
            # Paragraph exceeds bucket size — break down into sentences
            sentences = _split_into_sentences(p_clean)
            sub_chunk = ""
            for s in sentences:
                if len(sub_chunk) + len(s) + 1 <= chunk_size:
                    sub_chunk = f"{sub_chunk} {s}".strip()
                else:
                    if sub_chunk:
                        normalized_paragraphs.append(sub_chunk)
                    sub_chunk = s
            if sub_chunk:
                normalized_paragraphs.append(sub_chunk)

    # Pack paragraphs into chunks with overlap
    chunks: List[str] = []
    current_chunk = ""

    for p in normalized_paragraphs:
        if not current_chunk:
            current_chunk = p
        elif len(current_chunk) + len(p) + 2 <= chunk_size:
            current_chunk += f"\n\n{p}"
        else:
            chunks.append(current_chunk.strip())
            # Maintain overlap by carrying over the tail of current_chunk if needed
            if chunk_overlap > 0 and len(current_chunk) > chunk_overlap:
                overlap_text = current_chunk[-chunk_overlap:]
                # Try to find a clean break in the overlap text
                last_space = overlap_text.find(" ")
                if last_space != -1:
                    overlap_text = overlap_text[last_space:].strip()
                current_chunk = f"{overlap_text}\n\n{p}" if overlap_text else p
            else:
                current_chunk = p

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return [c for c in chunks if c.strip()]


def chunk_book_pages(
    pages: List[Dict[str, Any]], 
    chunk_size: int = 1500, 
    chunk_overlap: int = 200
) -> List[Dict[str, Any]]:
    """
    Page-aware hierarchical chunking.
    Processes pages sequentially, preserving exact page numbers for each generated chunk.
    
    Args:
        pages: List of {"page_number": int, "text": str}
        chunk_size: Target maximum characters per chunk (default: 1500)
        chunk_overlap: Target character overlap between consecutive chunks (default: 200)
        
    Returns:
        List of chunk objects with page_start, page_end, chunk_index, char_count, text
    """
    with logfire.span("Hierarchical Page Chunking", total_pages=len(pages)):
        if not pages:
            return []

        structured_chunks: List[Dict[str, Any]] = []
        chunk_idx = 1

        for page in pages:
            page_num = page.get("page_number", 1)
            page_text = page.get("text", "").strip()
            if not page_text:
                continue

            # Split page text hierarchically
            page_chunks = chunk_paragraphs(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

            for c in page_chunks:
                structured_chunks.append({
                    "chunk_index": chunk_idx,
                    "text": c,
                    "page_start": page_num,
                    "page_end": page_num,
                    "char_count": len(c),
                    "word_count": len(c.split()),
                })
                chunk_idx += 1

        logfire.info(f"Generated {len(structured_chunks)} page-grounded chunks across {len(pages)} pages.")
        return structured_chunks


def chunk_text(text: str, chunk_size: int = 1500, chunk_overlap: int = 200) -> List[str]:
    """
    Backward-compatible entry point for raw strings.
    """
    with logfire.span("Text Chunking", text_length=len(text)):
        chunks = chunk_paragraphs(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        logfire.info(f"Generated {len(chunks)} raw text chunks.")
        return chunks
