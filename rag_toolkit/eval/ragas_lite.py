"""
Section 10 (Appendix): RAGAS-style evaluation without needing human-labeled
ground truth - use an LLM as the judge instead. Two metrics, both computed
exactly per the worked example in the notes.
"""
import json

from ..fact_check import extract_claims, is_entailed
from ..json_utils import loads_lenient
from ..llm_client import call_llm

RELEVANCE_SYSTEM = """You are a strict relevance judge. Given a question and a single
retrieved passage, decide if the passage is genuinely relevant to answering the question.
Return ONLY valid JSON: {"relevant": true or false}"""


async def _judge_relevant(question: str, passage_text: str) -> bool:
    raw = await call_llm(
        system=RELEVANCE_SYSTEM, user=f"Question: {question}\n\nPassage: {passage_text}",
        temperature=0.0, max_tokens=50,
    )
    try:
        return bool(loads_lenient(raw).get("relevant", False))
    except (json.JSONDecodeError, AttributeError):
        return False


async def context_precision(question: str, ranked_passages: list[str]) -> dict:
    """Average Precision over the ranked list, exactly as worked through in
    the notes: at each position k, if the chunk AT that position is relevant,
    contribute precision@k (relevant-so-far / k); if not, contribute 0. Sum
    those contributions and divide by the total number of relevant chunks."""
    relevance = [await _judge_relevant(question, p) for p in ranked_passages]

    relevant_so_far = 0
    contributions = []
    for k, is_relevant in enumerate(relevance, start=1):
        if is_relevant:
            relevant_so_far += 1
            contributions.append(relevant_so_far / k)
        else:
            contributions.append(0.0)

    total_relevant = sum(relevance)
    score = sum(contributions) / total_relevant if total_relevant else 0.0

    return {
        "score": round(score, 3),
        "relevance_labels": relevance,
        "contributions": [round(c, 3) for c in contributions],
        "total_relevant": total_relevant,
    }


async def faithfulness(answer_text: str, context_passages: list[str]) -> dict:
    """Faithfulness = (# claims supported by context) / (# total claims).
    Reuses the exact same claim-extraction/entailment functions the live
    pipeline uses as its own safety gate (fact_check.py) - this metric is
    quite literally scoring how often that gate WOULD have fired."""
    claims = await extract_claims(answer_text)
    if not claims:
        return {"score": 1.0, "claims": [], "supported": 0, "total": 0}

    supported = 0
    details = []
    for claim in claims:
        entailed, reasoning = await is_entailed(claim, context_passages)
        supported += int(entailed)
        details.append({"claim": claim, "entailed": entailed, "reasoning": reasoning})

    return {
        "score": round(supported / len(claims), 3),
        "claims": details,
        "supported": supported,
        "total": len(claims),
    }
