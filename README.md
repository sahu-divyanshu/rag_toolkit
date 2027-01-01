# RAG Toolkit - Lecture 2 Concepts, Implemented End to End

Every technique from "Tool Use and RAG in Prod" (Lecture 2), wired into one
project, using Gemini for every LLM call (generation and embeddings).

**Live demo: https://rag-toolkit-xi.vercel.app**

## Web app

`app.py` and `public/` wrap the toolkit in a small FastAPI backend and a plain
HTML/CSS/JS front end (no build step), deployed on Vercel:

- **Ask** runs the full zero-hallucination pipeline and shows which of the
  three safety gates (retrieval confidence, context, claim check) let the
  answer through or blocked it.
- **Retrieval lab** shows dense, BM25 and RRF-fused rankings side by side.
- **Knowledge base** lists the 8 documents the system is allowed to use.

```bash
pip install fastapi "uvicorn[standard]"   # on top of requirements.txt
uvicorn app:app --reload                  # then open http://localhost:8000
```

With no `GEMINI_API_KEY` the app starts in **demo mode** (the toolkit's own
`MOCK_MODE`): keyword search and reranking are real, but embeddings and model
text are scripted placeholders, and the UI says so. With a key it runs live.

Deployment notes:

- Vercel installs from `pyproject.toml`, which leaves out `sentence-transformers`
  (PyTorch does not fit a serverless bundle). The deployed app therefore uses
  the lexical-overlap reranker fallback described under "Honest limitations";
  `requirements.txt` still installs the real cross-encoder locally.
- There is no request-rate limit (questions are capped at 300 characters): the
  key behind the demo is free-tier, so it cannot be billed. When its quota runs
  out Google answers 429, and the UI opens a popup where the visitor can paste
  their **own** Gemini key and carry on. Use a key with no billing attached, or
  add a limit back (an earlier version had per-IP and global budgets, commit 05f581e). The
  key travels in an `X-Gemini-Key` header, is used for that one call, and is
  never stored or logged by the server. The browser keeps it only in that tab's
  `sessionStorage` until the visitor presses "Forget my key".
- The toolkit now defaults to `gemini-2.5-flash` (set `GEN_MODEL` to override);
  its old default, the `gemini-flash-latest` alias, returned HTTP 404 for some keys.

## Setup

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your-key-here    # free at https://aistudio.google.com/apikey
```

## Test without spending quota first

```bash
MOCK_MODE=1 python3 -m rag_toolkit.cli ask "What does error code 1099-MISC mean?"
```
This fakes every LLM call and embedding deterministically, so you can verify
the plumbing (routing, fusion, gating logic) works before spending real
quota. It will NOT show real retrieval quality - mock embeddings are
random, not semantically meaningful. Every command below was tested this
way before this project was handed to you.

## Commands, mapped to the lecture sections

| Command | Section | What it shows |
|---|---|---|
| `tool-demo` | 1 | The call → intercept → execute → respond loop |
| `schema-demo` | 2 | Weak vs. good tool schema, same ambiguous prompt |
| `parallel-demo --fail-rate 0.5` | 3 | Parallel tool calls + all 3 failure strategies |
| `stream-demo` | 9 | Streaming, TTFT, and the Gemini-vs-Claude difference (see below) |
| `search "<query>"` | 4 | Dense vs. sparse vs. RRF-fused results, side by side |
| `rerank-demo "<query>"` | 5 | Cross-encoder (or lexical fallback) re-ranking over the corpus |
| `hyde-demo "<query>"` | 6 | Query expansion + HyDE hypothetical-document embedding |
| `cache-calibrate` | 7 | Threshold sweep: hit rate vs. accuracy at 0.75-0.95 |
| `ask "<question>" [--filters '{"quarter":"Q1-2026"}']` | 8 | The full zero-hallucination pipeline |
| `eval` | 10 | RAGAS-lite context precision + faithfulness on a live answer |

Run any of them with `--verbose` for step-by-step logging.

## A real technical finding worth knowing about

The lecture's streaming section teaches "buffer tool-call JSON fragments
until complete, or risk executing on a half-baked argument" - this is
correct for Claude, which streams tool arguments as partial deltas. I
checked this directly against the Gemini SDK before building `stream-demo`:
`FunctionCall.partial_args` exists as a field, but its own docstring says
**"This field is not supported in Gemini API"** - it's Vertex-AI-only. On a
plain `GEMINI_API_KEY`, a function call arrives as one complete unit in a
single chunk. There's no partial-JSON risk to guard against on this API the
way there is on Claude's. `stream-demo` still defensively checks for
partial fragments (so the code is correct if you ever move to Vertex AI
with `stream_function_call_arguments=True`), but expect it to report a
complete call every time on a plain key.

## Honest limitations

- **Cross-encoder re-ranking needs a Hugging Face model download**
  (`cross-encoder/ms-marco-MiniLM-L-6-v2`, the exact model named in the
  notes). This sandbox's network can't reach `huggingface.co`, so every
  test above ran on the lexical-overlap fallback (`reranker.py` logs a
  warning when this happens). Run it with real internet access to get the
  real model.
- **Semantic cache calibration is scaled down** from the notes' 500 queries
  to 10 seed groups (`eval/cache_seed_data.py`), to keep this runnable
  without burning a large amount of free-tier quota. Add more groups and
  re-run for a statistically meaningful threshold choice.
- **The vector index is plain in-memory numpy**, not Qdrant - fine at this
  corpus size (8 documents), a deliberate simplification of the 10M-document
  case study's real infrastructure.
- **Free-tier Gemini rate limits are account-specific and not fixed** - see
  `aistudio.google.com/rate-limit` for your real number. `BATCH_SIZE=2` is
  a conservative starting default (same reasoning as the Lecture 1
  fact-checker project).
