"""
Section 8's read-path pseudocode, implemented step for step:

    query_vector = embed(question)
    dense_results = qdrant_ann_search(query_vector, top_k=40)
    sparse_results = elasticsearch_bm25(question, top_k=40)
    candidates = rrf_fusion(dense_results, sparse_results)
    ranked = cross_encoder_rerank(question, candidates, top_k=40)
    if no passage in ranked has score > 0.4: return refused_response(...)
    top_passages = ranked[:5]
    raw_answer = llm_generate(build_prompt(question, top_passages), temperature=0)
    if raw_answer starts with "INSUFFICIENT_CONTEXT": return refused_response(...)
    claims = extract_atomic_claims(raw_answer)
    for each claim: if not nli_entailed(claim, top_passages): return refused_response(...)
    return {answer, passages, refused: false}

At this demo's scale, Qdrant/ElasticSearch are replaced by the in-memory
BM25Index/VectorIndex built earlier - same algorithm, different scale.
"""
from . import config
from .fact_check import extract_claims, is_entailed
from .llm_client import call_llm
from .retrieval.bm25_index import BM25Index
from .retrieval.fusion import reciprocal_rank_fusion
from .retrieval.metadata_filter import pre_filter
from .retrieval.reranker import cross_encoder_rerank
from .retrieval.vector_index import VectorIndex

ANSWER_SYSTEM = """You are a careful question-answering assistant. Answer the
question using ONLY the provided passages - do not use outside knowledge.
If the passages do not contain enough information to answer, respond with
exactly: INSUFFICIENT_CONTEXT
Otherwise, answer directly and concisely, grounded strictly in the passages."""


class RagIndex:
    """Bundles the BM25 + vector indexes over a (possibly metadata-filtered)
    chunk set. Built once per corpus; `ask()` below queries an existing one."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.chunks_by_id = {c["chunk_id"]: c for c in chunks}
        self.bm25 = BM25Index(chunks)
        self.vector = VectorIndex()

    @classmethod
    async def build(cls, chunks: list[dict]) -> "RagIndex":
        idx = cls(chunks)
        await idx.vector.build(chunks)
        return idx


async def ask(question: str, index: RagIndex, filters: dict | None = None) -> dict:
    # Metadata pre-filter (Section 4) - narrow the candidate set BEFORE search
    candidate_chunks = pre_filter(index.chunks, filters)
    if not candidate_chunks:
        return _refused("no_documents_match_filters", question)

    candidate_ids = {c["chunk_id"] for c in candidate_chunks}

    # Dense + sparse retrieval, run against the full index then filtered to
    # the allowed candidate set (simplest correct approach at this scale;
    # a real Qdrant/ES setup would pre-filter natively during the search).
    dense_results = [(cid, s) for cid, s in await index.vector.search(question, top_k=config.DENSE_TOP_K * 2)
                      if cid in candidate_ids][: config.DENSE_TOP_K]
    sparse_results = [(cid, s) for cid, s in index.bm25.search(question, top_k=config.BM25_TOP_K * 2)
                       if cid in candidate_ids][: config.BM25_TOP_K]

    if not dense_results and not sparse_results:
        return _refused("no_relevant_passages", question)

    # Reciprocal Rank Fusion (Section 4)
    fused = reciprocal_rank_fusion(dense_results, sparse_results)
    fused_chunks = [index.chunks_by_id[cid] for cid, _ in fused if cid in index.chunks_by_id]

    # Cross-encoder re-rank on just the fused shortlist, not the whole corpus (Section 5)
    reranked = cross_encoder_rerank(question, fused_chunks, top_k=config.RERANK_TOP_K)

    # Safety gate 1: retrieval confidence
    if not reranked or reranked[0][1] < config.RETRIEVAL_CONFIDENCE_THRESHOLD:
        return _refused("low_retrieval_confidence", question)

    top_passages = [index.chunks_by_id[cid] for cid, _ in reranked]
    passage_texts = [p["text"] for p in top_passages]

    # Generation, grounded strictly in the retrieved passages
    prompt = "Question: " + question + "\n\nPassages:\n" + "\n\n".join(passage_texts)
    raw_answer = await call_llm(system=ANSWER_SYSTEM, user=prompt, temperature=0.0, max_tokens=500)

    # Safety gate 2: model self-reports insufficient context
    if raw_answer.strip().startswith("INSUFFICIENT_CONTEXT"):
        return _refused("no_relevant_passages", question)

    # Safety gate 3: claim-level NLI entailment check (same technique as the
    # Lecture 1 fact-checker, reused here as a guardrail rather than an
    # end product)
    claims = await extract_claims(raw_answer)
    for claim in claims:
        entailed, reasoning = await is_entailed(claim, passage_texts)
        if not entailed:
            return _refused("unverified_claim", question, extra={"failed_claim": claim, "reasoning": reasoning})

    return {
        "answer": raw_answer,
        "refused": False,
        "refusal_reason": None,
        "passages": [{"chunk_id": cid, "doc_id": index.chunks_by_id[cid]["doc_id"], "score": score,
                       "text": index.chunks_by_id[cid]["text"]} for cid, score in reranked],
        "query": question,
    }


def _refused(reason: str, question: str, extra: dict | None = None) -> dict:
    result = {
        "answer": "Sorry, I could not find anything relevant.",
        "refused": True,
        "refusal_reason": reason,
        "passages": [],
        "query": question,
    }
    if extra:
        result.update(extra)
    return result
