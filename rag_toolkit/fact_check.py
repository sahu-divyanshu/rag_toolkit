"""
Section 8, step 7 of the read-path pseudocode, and the exact same technique
reused by RAGAS faithfulness scoring (Section 10). Broken out into its own
module because both call sites need identical logic - break an answer into
atomic claims, then check each one against the retrieved context.

This is also literally the same idea as the Lecture 1 fact-checking agent -
the notes call this out explicitly ("fact checking system we discussed in
1st session").
"""
import json
import re

from .llm_client import call_llm

CLAIM_EXTRACTION_SYSTEM = """You are a precise fact-checking assistant.
Break the following answer into its individual atomic factual claims - each
claim should be a single, self-contained, checkable statement.
Exclude hedges, meta-commentary, and rhetorical filler.
Return ONLY a JSON array of claim strings, no preamble, no markdown fences."""

ENTAILMENT_SYSTEM = """You are a strict fact-checker. Given a claim and a set of
context passages, decide whether the context actually supports (entails) the claim.
Return ONLY valid JSON: {"entailed": true or false, "reasoning": "<one sentence>"}
A claim is entailed only if the context directly supports it - do not use outside
knowledge, and do not give credit for claims that are merely plausible."""


def _loads(raw: str):
    """json.loads that tolerates a markdown code fence around the JSON.

    Real Gemini models often reply with ```json ... ``` even when told to return
    only JSON. Without this, is_entailed() could not parse a perfectly good
    "entailed": true reply and wrongly refused grounded answers (the mock backend
    never adds fences, so that only showed up against the real API)."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


async def extract_claims(answer_text: str) -> list[str]:
    raw = await call_llm(system=CLAIM_EXTRACTION_SYSTEM, user=answer_text, temperature=0.0, max_tokens=500)
    try:
        claims = _loads(raw)
        return [c for c in claims if isinstance(c, str)]
    except json.JSONDecodeError:
        return [answer_text]  # degrade to treating the whole answer as one claim


async def is_entailed(claim: str, context_passages: list[str]) -> tuple[bool, str]:
    context = "\n\n".join(context_passages)
    user = f"Context passages:\n{context}\n\nClaim: {claim}"
    raw = await call_llm(system=ENTAILMENT_SYSTEM, user=user, temperature=0.0, max_tokens=200)
    try:
        data = _loads(raw)
        return bool(data.get("entailed", False)), str(data.get("reasoning", ""))
    except json.JSONDecodeError:
        return False, "could not parse entailment response"
