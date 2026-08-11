"""
Section 8's write path calls for "hierarchical chunking: sentence-level
boundary (spaCy) + 32 token overlap." This project uses a regex sentence
splitter instead of spaCy to avoid a large model download in a demo project
- the boundary-detection PRINCIPLE is the same (split on real sentence
edges, not blind character counts), just a lighter-weight implementation.
Swap in spaCy directly if you need production-grade sentence detection
(handles abbreviations, decimals, etc. more robustly than this regex does).
"""
import re

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]


def chunk_document(doc_id: str, text: str, metadata: dict, max_sentences: int = 3, overlap_sentences: int = 1) -> list[dict]:
    """Groups sentences into overlapping windows. overlap_sentences=1 means
    each chunk repeats the last sentence of the previous chunk, so a fact
    split across a chunk boundary isn't lost entirely to either side."""
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks = []
    start = 0
    idx = 0
    while start < len(sentences):
        end = min(start + max_sentences, len(sentences))
        chunk_text = " ".join(sentences[start:end])
        chunks.append({
            "chunk_id": f"{doc_id}-{idx}",
            "doc_id": doc_id,
            "text": chunk_text,
            "metadata": metadata,
        })
        idx += 1
        if end >= len(sentences):
            break
        start = end - overlap_sentences
    return chunks


def chunk_corpus(documents: list[dict]) -> list[dict]:
    all_chunks = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc["id"], doc["text"], doc["metadata"]))
    return all_chunks
