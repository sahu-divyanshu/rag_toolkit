"""
Section 6: the query-document gap. Two techniques, both via Gemini.
"""
import json

from ..embeddings import embed_document
from ..json_utils import loads_lenient
from ..llm_client import call_llm

EXPANSION_SYSTEM = """You rewrite short user questions into alternate phrasings for search.
Generate 3 alternate phrasings of the given question that preserve its exact meaning
but use different words or sentence structure. Return ONLY a JSON array of 3 strings."""

HYDE_SYSTEM = """Write a short hypothetical document (2-4 sentences) that would answer the
given question, in the same factual, formal style as real reference documentation.
Be factual. If you don't know the actual answer, write what an answer would
typically look like in style and structure - the goal is matching vocabulary and
tone, not necessarily being correct. Return only the hypothetical document text,
no preamble."""


async def expand_query(question: str) -> list[str]:
    """Technique 1: ask the model for alternate phrasings of the same question."""
    raw = await call_llm(system=EXPANSION_SYSTEM, user=question, temperature=0.7, max_tokens=300)
    try:
        phrasings = loads_lenient(raw)
        return [question] + [p for p in phrasings if isinstance(p, str)]
    except json.JSONDecodeError:
        return [question]


async def hyde_embed(question: str) -> list[float]:
    """Technique 2 (HyDE): generate a fake but stylistically-realistic answer
    document, then embed THAT instead of the raw short question. The
    hypothetical doc's vocabulary is much closer to a real corpus document's
    vocabulary than a 5-word question is, which is exactly the gap this is
    meant to close."""
    hypothetical_doc = await call_llm(system=HYDE_SYSTEM, user=question, temperature=0.3, max_tokens=200)
    return await embed_document(hypothetical_doc)
