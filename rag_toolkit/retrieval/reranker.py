"""
Section 5: bi-encoders (fast, scalable, no query/doc cross-attention) vs
cross-encoders (slow, accurate, sees query+doc together). The practical
pattern from the notes: use the bi-encoder's output (already computed
during retrieval) as the wide net, then cross-encode ONLY that shortlist -
never the whole corpus.

The real cross-encoder needs a model download from Hugging Face
(cross-encoder/ms-marco-MiniLM-L-6-v2, the exact model named in the notes).
If that download isn't possible (no internet to huggingface.co, or the
`sentence-transformers` extra isn't installed), this falls back to a crude
lexical-overlap scorer so the rest of the pipeline still runs - clearly
logged as degraded, not silently swapped.
"""
import logging

from .. import config

logger = logging.getLogger(__name__)

_cross_encoder = None
_cross_encoder_load_failed = False


import re

_TOKEN = re.compile(r"[a-z0-9]+")

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "about",
    "what", "which", "who", "whom", "this", "that", "these", "those",
    "and", "or", "but", "if", "do", "does", "did", "how", "why", "when",
    "where", "can", "could", "will", "would", "should", "i", "you", "it",
}


def _lexical_overlap_fallback(query: str, doc: str) -> float:
    """Not a real cross-encoder - just token-set overlap, with stopwords
    stripped so a query like "what is the capital of France" doesn't score
    a false-positive match against every document that happens to contain
    "is"/"the"/"of", and proper tokenization so "revenue?" still matches
    "revenue" (naive .split() would treat them as different tokens).
    Exists so the pipeline is testable without a Hugging Face download.
    Expect materially worse ranking quality than the real model even with
    these fixes, especially on negation."""
    q_tokens = set(_TOKEN.findall(query.lower())) - _STOPWORDS
    d_tokens = set(_TOKEN.findall(doc.lower())) - _STOPWORDS
    if not q_tokens:
        return 0.0
    return len(q_tokens & d_tokens) / len(q_tokens)


def _get_cross_encoder():
    global _cross_encoder, _cross_encoder_load_failed
    if _cross_encoder is not None or _cross_encoder_load_failed:
        return _cross_encoder
    try:
        from sentence_transformers import CrossEncoder
        _cross_encoder = CrossEncoder(config.CROSS_ENCODER_MODEL)
        logger.info("loaded real cross-encoder: %s", config.CROSS_ENCODER_MODEL)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "could not load cross-encoder model %s (%s) - falling back to lexical-overlap "
            "scoring. Results will be materially lower quality than the real model.",
            config.CROSS_ENCODER_MODEL, exc,
        )
        _cross_encoder_load_failed = True
    return _cross_encoder


def cross_encoder_rerank(query: str, candidates: list[dict], top_k: int) -> list[tuple[str, float]]:
    """candidates: [{"chunk_id": ..., "text": ...}, ...]. Returns
    [(chunk_id, score), ...] sorted best-first, scored using the real
    cross-encoder if available, otherwise the lexical fallback above."""
    model = _get_cross_encoder()

    if model is not None:
        pairs = [(query, c["text"]) for c in candidates]
        scores = model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    else:
        scored = [(c, _lexical_overlap_fallback(query, c["text"])) for c in candidates]
        ranked = sorted(scored, key=lambda x: x[1], reverse=True)

    return [(c["chunk_id"], float(s)) for c, s in ranked[:top_k]]
