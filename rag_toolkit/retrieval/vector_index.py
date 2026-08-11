"""
Section 4/8: the dense half of hybrid search. At the corpus size in this
demo, a Qdrant/pgvector cluster is massive overkill - this is a plain numpy
in-memory nearest-neighbor search standing in for what would be a real
vector database at 10M-document scale (Lecture 2's case study).
"""
import numpy as np

from ..embeddings import embed_document, embed_query


class VectorIndex:
    def __init__(self):
        self.chunk_ids: list[str] = []
        self._vectors: np.ndarray | None = None

    async def build(self, chunks: list[dict]) -> None:
        vectors = []
        for chunk in chunks:
            vec = await embed_document(chunk["text"])
            vectors.append(vec)
            self.chunk_ids.append(chunk["chunk_id"])
        self._vectors = np.array(vectors, dtype=np.float32)
        # normalize once at build time so search is a plain dot product
        norms = np.linalg.norm(self._vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._vectors = self._vectors / norms

    async def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """Returns [(chunk_id, cosine_similarity), ...] sorted best-first."""
        query_vec = np.array(await embed_query(query), dtype=np.float32)
        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm
        sims = self._vectors @ query_vec
        top_idx = np.argsort(-sims)[:top_k]
        return [(self.chunk_ids[i], float(sims[i])) for i in top_idx]

    async def search_by_vector(self, query_vec: list[float], top_k: int) -> list[tuple[str, float]]:
        """Same as search(), but takes an already-computed vector - needed by
        HyDE, which embeds a generated hypothetical document, not the raw query."""
        vec = np.array(query_vec, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        sims = self._vectors @ vec
        top_idx = np.argsort(-sims)[:top_k]
        return [(self.chunk_ids[i], float(sims[i])) for i in top_idx]
