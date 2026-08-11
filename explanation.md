# How This Project Actually Works — Explained in Plain English

This walks through every part of the RAG Toolkit, file by file, with the
important flows explained line by line. Read Section 1 for the map, then
Section 2 (the full pipeline) is the centerpiece — everything else feeds
into it or demonstrates a piece of it standalone.

---

## 1. The cast of files

| File | Job, in one line |
|---|---|
| `config.py` | Every tunable number, in one place |
| `llm_client.py` | The only place that actually calls Gemini for text generation |
| `embeddings.py` | The only place that actually calls Gemini for embeddings |
| `mock_backend.py` | Fakes both of the above for offline testing |
| `fact_check.py` | Claim extraction + entailment checking — shared by the pipeline's safety gate AND the RAGAS eval |
| `pipeline.py` | **The main event** — the full `ask()` function implementing Section 8's design |
| `tools/schemas.py` | Weak vs. good tool-schema pairs (Section 2) |
| `tools/executors.py` | Fake tool implementations with a controllable failure rate |
| `tools/orchestrator.py` | The tool-calling loop: parallel calls, 3 failure strategies (Sections 1, 3) |
| `tools/streaming_demo.py` | Streaming + TTFT demo (Section 9) |
| `retrieval/corpus.py` | The sample documents everything searches over |
| `retrieval/chunker.py` | Splits documents into overlapping sentence-based chunks |
| `retrieval/bm25_index.py` | Sparse (keyword) search |
| `retrieval/vector_index.py` | Dense (semantic) search |
| `retrieval/fusion.py` | Reciprocal Rank Fusion — merges the two search results |
| `retrieval/metadata_filter.py` | Hard filters (date, tags, quarter) applied before search |
| `retrieval/reranker.py` | Cross-encoder re-ranking (with a lexical fallback) |
| `retrieval/query_rewrite.py` | Query expansion + HyDE |
| `retrieval/semantic_cache.py` | The cache itself |
| `eval/cache_calibration.py` | The threshold-tuning experiment for the cache |
| `eval/ragas_lite.py` | Context precision + faithfulness scoring |
| `cli.py` | The door you walk through to run any of this |

---

## 2. The main event: `ask()` in `pipeline.py`

This is the "RAG with zero hallucinations" system from the notes, built for
real. One question goes in; either a grounded answer or an honest refusal
comes out. Here's what happens, step by step.

### Step 0 — Narrow the playing field first

**File: `pipeline.py`, lines 54–59**
```python
candidate_chunks = pre_filter(index.chunks, filters)
if not candidate_chunks:
    return _refused("no_documents_match_filters", question)

candidate_ids = {c["chunk_id"] for c in candidate_chunks}
```
If you passed a filter like `{"quarter": "Q1-2026"}`, this throws out every
chunk that doesn't match *before* any searching happens. Think of it like
sorting a filing cabinet down to one drawer before you start reading labels
— you never even look at the documents that couldn't possibly be relevant.
If nothing matches the filter at all, refuse immediately — there's nothing
to search.

### Step 1 — Search two different ways at once

**File: `pipeline.py`, lines 61–70**
```python
dense_results = [(cid, s) for cid, s in await index.vector.search(question, top_k=config.DENSE_TOP_K * 2)
                  if cid in candidate_ids][: config.DENSE_TOP_K]
sparse_results = [(cid, s) for cid, s in index.bm25.search(question, top_k=config.BM25_TOP_K * 2)
                   if cid in candidate_ids][: config.BM25_TOP_K]

if not dense_results and not sparse_results:
    return _refused("no_relevant_passages", question)
```
Two completely different search methods run here:
- **Dense (semantic)** — turns your question into a vector and finds
  chunks whose *meaning* is close, even with zero shared words. Good at
  "how do I reset my password" matching a doc titled "Account Recovery."
- **Sparse (BM25)** — classic keyword search. Good at exact matches like
  "error code 1099-MISC," which dense search is bad at (there's no rich
  *meaning* to embed in a bare error code).

Both run every time — you don't have to guess which one the question needs.

### Step 2 — Merge the two ranked lists into one

**File: `pipeline.py`, lines 72–74**
```python
fused = reciprocal_rank_fusion(dense_results, sparse_results)
fused_chunks = [index.chunks_by_id[cid] for cid, _ in fused if cid in index.chunks_by_id]
```
This calls Reciprocal Rank Fusion, which lives in its own file:

**File: `retrieval/fusion.py`, lines 8–20**
```python
def reciprocal_rank_fusion(*ranked_lists: list[tuple[str, float]], k: int = None) -> list[tuple[str, float]]:
    if k is None:
        k = config.RRF_K

    fused: dict[str, float] = {}
    for ranked_list in ranked_lists:
        for rank, (chunk_id, _score) in enumerate(ranked_list, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)

    return sorted(fused.items(), key=lambda x: x[1], reverse=True)
```
The clever bit: this **ignores the actual scores** (a BM25 score and a
cosine similarity aren't even on the same scale — you can't average them
meaningfully) and only looks at **rank position** — 1st place, 2nd place,
etc., in each list. A chunk that ranked well in *either* search method gets
a real boost. `k=60` is a damping constant — it softens the gap between,
say, 1st and 2nd place, so RRF doesn't overreact to small rank differences.

### Step 3 — The expensive, accurate re-rank — but only on the shortlist

**File: `pipeline.py`, line 77**
```python
reranked = cross_encoder_rerank(question, fused_chunks, top_k=config.RERANK_TOP_K)
```
This is the bi-encoder vs. cross-encoder lesson in action. The dense/sparse
search above (bi-encoder-style, fast, approximate) already narrowed the
field down to a handful of fused candidates. *Only now* does the expensive,
much more accurate cross-encoder run — and only on that small shortlist,
never the whole corpus. Inside `reranker.py`, this tries to load the real
model first:

**File: `retrieval/reranker.py`, lines 44–58**
```python
def cross_encoder_rerank(query: str, candidates: list[dict], top_k: int) -> list[tuple[str, float]]:
    model = _get_cross_encoder()

    if model is not None:
        pairs = [(query, c["text"]) for c in candidates]
        scores = model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    else:
        scored = [(c, _lexical_overlap_fallback(query, c["text"])) for c in candidates]
        ranked = sorted(scored, key=lambda x: x[1], reverse=True)

    return [(c["chunk_id"], float(s)) for c, s in ranked[:top_k]]
```
If the real cross-encoder model can't be downloaded (no internet to
Hugging Face — exactly what happened in this sandbox), it falls back to
counting overlapping non-stopword tokens between the query and each
candidate instead. Much cruder, but it means the whole pipeline still runs
end to end rather than crashing outright.

### Step 4 — First refusal gate: "are we even confident enough to try?"

**File: `pipeline.py`, lines 79–81**
```python
if not reranked or reranked[0][1] < config.RETRIEVAL_CONFIDENCE_THRESHOLD:
    return _refused("low_retrieval_confidence", question)
```
If even the *best*-ranked chunk scores below 0.4, the system refuses right
here — before ever calling the model to generate an answer. This is the
mechanism that correctly refuses something like "what is the capital of
France?" against this corpus: nothing in an account-recovery/error-code/
revenue corpus is genuinely relevant to that question, so nothing clears
the bar.

### Step 5 — Generate an answer, grounded strictly in what was retrieved

**File: `pipeline.py`, lines 83–92**
```python
top_passages = [index.chunks_by_id[cid] for cid, _ in reranked]
passage_texts = [p["text"] for p in top_passages]

prompt = "Question: " + question + "\n\nPassages:\n" + "\n\n".join(passage_texts)
raw_answer = await call_llm(system=ANSWER_SYSTEM, user=prompt, temperature=0.0, max_tokens=500)

if raw_answer.strip().startswith("INSUFFICIENT_CONTEXT"):
    return _refused("no_relevant_passages", question)
```
The system prompt (`ANSWER_SYSTEM`, right above this function in the same
file) explicitly instructs the model to answer *only* from the passages
and to say the literal words `INSUFFICIENT_CONTEXT` if they don't actually
contain the answer. This is the model self-reporting a retrieval miss,
which is the **second** refusal gate — a different failure mode than Step
4 (Step 4 catches "nothing looked relevant"; this catches "things looked
somewhat relevant, but on closer reading they don't actually answer this").
`temperature=0.0` here isn't an accident — for a system whose entire
selling point is correctness, you want the same question to produce the
same answer every time, not a different roll of the dice per request.

### Step 6 — The third gate, and the most interesting one: fact-check your own answer

**File: `pipeline.py`, lines 94–101**
```python
claims = await extract_claims(raw_answer)
for claim in claims:
    entailed, reasoning = await is_entailed(claim, passage_texts)
    if not entailed:
        return _refused("unverified_claim", question, extra={"failed_claim": claim, "reasoning": reasoning})
```
This is the system checking its own homework before showing it to you.
`extract_claims` and `is_entailed` live in their own shared module:

**File: `fact_check.py`, lines 22–37**
```python
async def extract_claims(answer_text: str) -> list[str]:
    raw = await call_llm(system=CLAIM_EXTRACTION_SYSTEM, user=answer_text, temperature=0.0, max_tokens=500)
    try:
        claims = json.loads(raw)
        return [c for c in claims if isinstance(c, str)]
    except json.JSONDecodeError:
        return [answer_text]  # degrade to treating the whole answer as one claim


async def is_entailed(claim: str, context_passages: list[str]) -> tuple[bool, str]:
    context = "\n\n".join(context_passages)
    user = f"Context passages:\n{context}\n\nClaim: {claim}"
    raw = await call_llm(system=ENTAILMENT_SYSTEM, user=user, temperature=0.0, max_tokens=200)
    try:
        data = json.loads(raw)
        return bool(data.get("entailed", False)), str(data.get("reasoning", ""))
    except json.JSONDecodeError:
        return False, "could not parse entailment response"
```
In plain English: take the answer the model just wrote, break it into
individual factual sentences (`extract_claims`), then for *each* one, ask a
separate, strict question: *"does the retrieved text actually say this, or
is the model adding something on its own?"* (`is_entailed`). If even one
claim isn't actually backed by what was retrieved, the **whole answer is
thrown away** and the system refuses instead of showing a partially-made-up
response. This is deliberately the same technique as the Lecture 1
fact-checking agent — the notes call this out directly, and this project
reuses the actual functions rather than reimplementing the idea twice.

### Step 7 — If it survived all three gates, return it

**File: `pipeline.py`, lines 103–110**
```python
return {
    "answer": raw_answer,
    "refused": False,
    "refusal_reason": None,
    "passages": [{"chunk_id": cid, "doc_id": index.chunks_by_id[cid]["doc_id"], "score": score,
                   "text": index.chunks_by_id[cid]["text"]} for cid, score in reranked],
    "query": question,
}
```
Notice the response always includes the actual source passages, not just
the answer text — so anyone reading the response (a person, or an
automated auditor) can check the claim against the source themselves,
rather than trusting the system blindly.

---

## 3. Tool use: the model never touches anything itself

### The core loop

**File: `tools/orchestrator.py`, lines 54–64**
```python
tools = [_to_gemini_tool(s) for s in tool_schemas]
contents = [types.Content(role="user", parts=[types.Part(text=prompt)])]

first = await call_llm_raw(contents=contents, tools=tools)
model_parts = first.candidates[0].content.parts
contents.append(types.Content(role="model", parts=model_parts))

calls = [p.function_call for p in model_parts if getattr(p, "function_call", None) is not None]
if not calls:
    return {"answer": first.text, "tool_calls": [], "aborted": False}
```
Send the prompt plus a list of available tools. The model's response comes
back not as one thing, but as a list of "parts" — some might be plain text,
some might be `function_call` requests. This code specifically pulls out
*only* the function-call parts. If there aren't any, the model decided it
didn't need a tool at all, and you're done.

### Running multiple tool calls at once (parallel calls)

**File: `tools/orchestrator.py`, lines 66–73**
```python
semaphore = asyncio.Semaphore(config.BATCH_SIZE)

async def _bounded(call):
    async with semaphore:
        return await _run_one(call.name, dict(call.args), fail_rate)

results = await asyncio.gather(*[_bounded(c) for c in calls])
```
If the model asked for weather in 4 different cities, `calls` has 4 items
here — and this fires all 4 off *at the same time* instead of one after
another, capped at `BATCH_SIZE` running concurrently (a toll booth with a
limited number of lanes, same idea as the Lecture 1 project's backpressure
control).

### The three failure-handling strategies, for real

**File: `tools/orchestrator.py`, lines 79–101**
```python
if failures and failure_strategy == "abort":
    return {"answer": None, "tool_calls": trace, "aborted": True,
            "abort_reason": f"{len(failures)}/{len(results)} tool calls failed, strategy=abort"}

response_parts = []
for call, (name, result) in zip(calls, results):
    if isinstance(result, Exception):
        if failure_strategy == "partial":
            continue  # send only successful results - model reasons with what it has
        response_parts.append(types.Part.from_function_response(name=name, response={"error": str(result)}))
    else:
        response_parts.append(types.Part.from_function_response(name=name, response={"result": result}))

if not response_parts:
    return {"answer": None, "tool_calls": trace, "aborted": True,
            "abort_reason": "all tool calls failed and partial strategy had nothing left to send"}
```
Three different behaviors, chosen by you when calling `run_tool_turn(...)`:
- **`abort`** — if anything failed at all, stop right here, don't even try to answer.
- **`partial`** — quietly drop the failed calls and let the model work with whatever succeeded.
- **`graceful`** — tell the model explicitly which calls failed (as an
  `{"error": ...}` result) instead of hiding it, so the model can mention
  the gap in its answer rather than pretending everything worked.

The `if not response_parts` check right after is a real bug I caught while
testing this: if *every* call fails under the `partial` strategy, there's
nothing left to send back, and sending an empty turn to the real API would
likely error out. This stops that from happening by aborting cleanly
instead.

---

## 4. Query rewriting: closing the gap between how people ask and how documents are written

**File: `retrieval/query_rewrite.py`, lines 33–39**
```python
async def hyde_embed(question: str) -> list[float]:
    hypothetical_doc = await call_llm(system=HYDE_SYSTEM, user=question, temperature=0.3, max_tokens=200)
    return await embed_document(hypothetical_doc)
```
This is HyDE. Instead of embedding your short, casual question directly
(which might be worded nothing like the formal documentation you're
searching), it first asks the model to *write a fake answer* in the same
style real documentation would use, and embeds **that** instead. A
generated paragraph in "documentation voice" sits much closer, in vector
space, to real documentation than a 5-word question does — even if the
generated paragraph's specific facts are wrong, its *vocabulary* is right,
and vocabulary is what embedding similarity is actually measuring.

---

## 5. Semantic caching: the threshold is the whole game

**File: `retrieval/semantic_cache.py`, lines 15–28**
```python
async def get(self, query: str) -> tuple[str, float] | None:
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
```
Embed the incoming query, compare it against every previously-cached query,
and if the *closest* one clears `self.threshold`, return that cached
answer instead of calling the model again. The entire quality of this
cache lives in that one number. Too low, and a genuinely different
question ("who directed Arrival") gets served the cached answer for a
different one ("explain the ending of Arrival") just because they mention
the same movie. Too high, and almost nothing ever matches, and you've
built a cache that doesn't cache anything.

**The calibration experiment** (`eval/cache_calibration.py`) exists purely
to find that number empirically rather than guessing — it seeds the cache
with known questions, then fires deliberately-tricky "near-miss" questions
at it across a range of thresholds, and measures how often the cache gets
fooled at each one.

---

## 6. RAGAS-lite: scoring the pipeline without a human grading it

**File: `eval/ragas_lite.py`, lines 22–33**
```python
async def context_precision(question: str, ranked_passages: list[str]) -> dict:
    relevance = [await _judge_relevant(question, p) for p in ranked_passages]

    relevant_so_far = 0
    contributions = []
    for k, is_relevant in enumerate(relevance, start=1):
        if is_relevant:
            relevant_so_far += 1
            contributions.append(relevant_so_far / k)
        else:
            contributions.append(0.0)
```
For each retrieved passage, in order, ask the model "is this actually
relevant?" Then walk down the ranked list: every time you hit a relevant
one, record how many relevant items you've seen so far divided by your
current position — this rewards relevant items showing up *early*. Every
time you hit an irrelevant one, that position contributes exactly zero.
Average those numbers over the total relevant count, and you get a single
score that specifically punishes burying a good passage near the bottom of
the list, even if it technically got retrieved.

**Faithfulness** (right below it in the same file) reuses `fact_check.py`'s
`extract_claims`/`is_entailed` — it's quite literally scoring how often the
pipeline's own Step 6 safety gate *would have fired* on a given answer.

---

## 7. Mock mode: how everything above got tested without a real key

**File: `llm_client.py`, lines 40–43**
```python
if config.MOCK_MODE:
    from . import mock_backend
    return mock_backend.fake_generation(system, user)
```
Every text-generation call funnels through this one check. `embeddings.py`
has the identical pattern for embedding calls. When `MOCK_MODE=1`,
`mock_backend.py` inspects the prompt for keywords ("relevant," "entail,"
"hypothetical," etc.) and returns a plausible fake response matching the
expected shape — enough to prove the wiring, routing, and control-flow
logic all work correctly, which is how every command in this project got
verified before being handed to you. It will never prove real retrieval
*quality* — mock embeddings are structured random noise, not real meaning.

---

## 8. Debugging this with `launch.json`

Open the project root in VS Code, use Run and Debug, and pick:
1. **"RAG Toolkit - ask (Mock Mode)"** — steps through the full pipeline with fake responses, no key needed.
2. **"RAG Toolkit - ask (Real API, reads .env)"** — copy `.env.example` to `.env`, add your real `GEMINI_API_KEY`, run for real.
3. **"RAG Toolkit - tool-demo (Mock Mode)"** — steps through the tool-calling loop specifically.
4. **"RAG Toolkit - eval (Mock Mode)"** — steps through the RAGAS-lite scoring.

**First breakpoint to set:** `pipeline.py`, line 53 (`async def ask(...)`) —
step through from there and you'll walk through every stage in Section 2
above, in the actual order they run.
