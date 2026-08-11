"""
Section 4: BM25 is the sparse half of hybrid search - good at exact-token
matches (error codes, IDs) where dense/semantic search is weak.
"""
import re

from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self._tokenized = [_tokenize(c["text"]) for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized)

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """Returns [(chunk_id, score), ...] sorted best-first."""
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(zip(self.chunks, scores), key=lambda x: x[1], reverse=True)
        return [(c["chunk_id"], float(s)) for c, s in ranked[:top_k]]
