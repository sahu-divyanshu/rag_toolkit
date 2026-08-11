"""
Section 4: RRF(d) = sum over r in R of 1 / (k + rank_r(d)). k=60 is the
standard constant from the RRF literature and what the notes use.
"""
from .. import config


def reciprocal_rank_fusion(*ranked_lists: list[tuple[str, float]], k: int = None) -> list[tuple[str, float]]:
    """Each ranked_list is [(chunk_id, score), ...] already sorted best-first
    (the raw scores are ignored - RRF only cares about RANK position, which
    is what makes it possible to fuse two scores that aren't on the same
    scale, like BM25 scores and cosine similarities)."""
    if k is None:
        k = config.RRF_K

    fused: dict[str, float] = {}
    for ranked_list in ranked_lists:
        for rank, (chunk_id, _score) in enumerate(ranked_list, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)

    return sorted(fused.items(), key=lambda x: x[1], reverse=True)
