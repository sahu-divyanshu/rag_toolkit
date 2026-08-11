import argparse
import asyncio
import json
import logging

from .eval.cache_calibration import calibrate
from .pipeline import RagIndex, ask
from .retrieval.chunker import chunk_corpus
from .retrieval.corpus import DOCUMENTS
from .retrieval.query_rewrite import expand_query, hyde_embed
from .tools.orchestrator import run_tool_turn
from .tools.schemas import GOOD_GET_WEATHER, GOOD_SEARCH_PRODUCTS, WEAK_GET_WEATHER, WEAK_SEARCH_PRODUCTS
from .tools.streaming_demo import stream_tool_call_demo


async def cmd_tool_demo(args):
    r = await run_tool_turn(args.prompt, [GOOD_GET_WEATHER])
    print(json.dumps(r, indent=2, default=str))


async def cmd_schema_demo(_args):
    prompt = "What's the weather like?"  # deliberately missing a location - stresses the schema
    print("=== WEAK schema (Section 2, violations of all 3 rules) ===")
    r_weak = await run_tool_turn(prompt, [WEAK_GET_WEATHER])
    print(json.dumps(r_weak, indent=2, default=str))
    print("\n=== GOOD schema (explicit semantics, required params, enum) ===")
    r_good = await run_tool_turn(prompt, [GOOD_GET_WEATHER])
    print(json.dumps(r_good, indent=2, default=str))


async def cmd_parallel_demo(args):
    for strategy in ["partial", "abort", "graceful"]:
        print(f"--- strategy={strategy}, fail_rate={args.fail_rate} ---")
        r = await run_tool_turn(
            "Compare the weather in Tokyo, London, Delhi, and Singapore",
            [GOOD_GET_WEATHER],
            failure_strategy=strategy,
            fail_rate=args.fail_rate,
        )
        print(json.dumps(r, indent=2, default=str))
        print()


async def cmd_stream_demo(args):
    await stream_tool_call_demo(args.prompt)


async def cmd_search(args):
    chunks = chunk_corpus(DOCUMENTS)
    index = await RagIndex.build(chunks)

    dense = await index.vector.search(args.query, top_k=5)
    sparse = index.bm25.search(args.query, top_k=5)
    from .retrieval.fusion import reciprocal_rank_fusion
    fused = reciprocal_rank_fusion(dense, sparse)

    print("Dense (semantic):", dense)
    print("Sparse (BM25):   ", sparse)
    print("Fused (RRF):     ", fused)


async def cmd_rerank_demo(args):
    chunks = chunk_corpus(DOCUMENTS)
    from .retrieval.reranker import cross_encoder_rerank
    result = cross_encoder_rerank(args.query, chunks, top_k=5)
    for chunk_id, score in result:
        text = next(c["text"] for c in chunks if c["chunk_id"] == chunk_id)
        print(f"{score:.3f}  {chunk_id}  {text[:70]}")


async def cmd_hyde_demo(args):
    expanded = await expand_query(args.query)
    print("Expanded phrasings:", expanded)
    vec = await hyde_embed(args.query)
    print(f"HyDE embedding produced, dim={len(vec)}")


async def cmd_cache_calibrate(_args):
    results = await calibrate([0.75, 0.80, 0.85, 0.90, 0.95])
    print(f"{'threshold':>10} {'hit_rate':>10} {'accuracy':>10} {'correct':>8} {'incorrect':>10}")
    for r in results:
        print(f"{r['threshold']:>10} {r['hit_rate']:>10} {r['accuracy']:>10} "
              f"{r['correct_hits']:>8} {r['incorrect_hits']:>10}")


async def cmd_ask(args):
    chunks = chunk_corpus(DOCUMENTS)
    index = await RagIndex.build(chunks)
    filters = json.loads(args.filters) if args.filters else None
    result = await ask(args.question, index, filters=filters)
    print(json.dumps(result, indent=2, default=str))


async def cmd_eval(_args):
    from .eval.ragas_lite import context_precision, faithfulness
    chunks = chunk_corpus(DOCUMENTS)
    index = await RagIndex.build(chunks)

    question = "What does error code 1099-MISC mean?"
    result = await ask(question, index)
    if result["refused"]:
        print("Pipeline refused - nothing to evaluate. Try a different question.")
        return

    passages = [p["text"] for p in result["passages"]]
    cp = await context_precision(question, passages)
    fs = await faithfulness(result["answer"], passages)

    print("Question:", question)
    print("Answer:  ", result["answer"])
    print()
    print("Context Precision:", json.dumps(cp, indent=2))
    print("Faithfulness:      ", json.dumps(fs, indent=2))


def main():
    parser = argparse.ArgumentParser(description="RAG Toolkit - Lecture 2 concepts, implemented end to end.")
    parser.add_argument("--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("tool-demo", help="Section 1: basic tool-calling loop")
    p.add_argument("--prompt", default="What is the weather in Tokyo?")
    p.set_defaults(fn=cmd_tool_demo)

    p = sub.add_parser("schema-demo", help="Section 2: weak vs good tool schema")
    p.set_defaults(fn=cmd_schema_demo)

    p = sub.add_parser("parallel-demo", help="Section 3: parallel calls + 3 failure strategies")
    p.add_argument("--fail-rate", type=float, default=0.5, dest="fail_rate")
    p.set_defaults(fn=cmd_parallel_demo)

    p = sub.add_parser("stream-demo", help="Section 9: streaming tool calls, TTFT")
    p.add_argument("--prompt", default="What is the weather in Tokyo?")
    p.set_defaults(fn=cmd_stream_demo)

    p = sub.add_parser("search", help="Section 4: dense vs sparse vs RRF-fused search")
    p.add_argument("query")
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("rerank-demo", help="Section 5: cross-encoder rerank over the whole corpus")
    p.add_argument("query")
    p.set_defaults(fn=cmd_rerank_demo)

    p = sub.add_parser("hyde-demo", help="Section 6: query expansion + HyDE")
    p.add_argument("query")
    p.set_defaults(fn=cmd_hyde_demo)

    p = sub.add_parser("cache-calibrate", help="Section 7: semantic cache threshold calibration sweep")
    p.set_defaults(fn=cmd_cache_calibrate)

    p = sub.add_parser("ask", help="Section 8: full zero-hallucination RAG pipeline")
    p.add_argument("question")
    p.add_argument("--filters", help='JSON metadata filter, e.g. \'{"quarter": "Q1-2026"}\'')
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("eval", help="Section 10: RAGAS-lite context precision + faithfulness")
    p.set_defaults(fn=cmd_eval)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                         format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(args.fn(args))


if __name__ == "__main__":
    main()
