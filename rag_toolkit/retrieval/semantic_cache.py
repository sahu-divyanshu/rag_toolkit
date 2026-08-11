"""
Section 7: intercept a query before it reaches the model; if something
semantically similar was already answered, return that instead. The hard
part isn't the cache mechanics - it's calibrating the similarity threshold
(too low = wrong answers served confidently, too high = cache never hits).
See eval/cache_calibration.py for the actual calibration harness.
"""
import numpy as np

from .. import config
from ..embeddings import embed_query


class SemanticCache:
    def __init__(self, threshold: float | None = None):
        self.threshold = threshold if threshold is not None else config.CACHE_SIMILARITY_THRESHOLD
        self._queries: list[str] = []
        self._vectors: list[np.ndarray] = []
        self._responses: list[str] = []

    async def get(self, query: str) -> tuple[str, float] | None:
        """Returns (cached_response, similarity) on a hit above threshold, else None."""
        if not self._vectors:
            return None
        query_vec = np.array(await embed_query(query), dtype=np.float32)
        qn = np.linalg.norm(query_vec)
        if qn > 0:
            query_vec = query_vec / qn

        sims = np.array(self._vectors) @ query_vec
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        if best_sim >= self.threshold:
            return self._responses[best_idx], best_sim
        return None

    async def put(self, query: str, response: str) -> None:
        vec = np.array(await embed_query(query), dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        self._queries.append(query)
        self._vectors.append(vec)
        self._responses.append(response)

    def size(self) -> int:
        return len(self._queries)
