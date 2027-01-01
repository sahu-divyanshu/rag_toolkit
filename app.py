"""
Web layer for rag_toolkit, deployed on Vercel as a single FastAPI function.

The toolkit itself is untouched: this file only exposes what `python -m
rag_toolkit.cli ask` and `... search` already do over HTTP, so a browser UI
(public/) can call them.

Two modes, chosen automatically at startup:
  * live  - GEMINI_API_KEY is set. Real embeddings and generation.
  * demo  - no key. The toolkit's own MOCK_MODE backend is used: retrieval
            by BM25 and the lexical reranker is real, but embeddings and LLM
            text are scripted placeholders.

Run locally:   uvicorn app:app --reload        (then open http://localhost:8000)
"""
import asyncio
import importlib.util
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from typing import Literal, Optional

# --- Mode + serverless settings. Must be decided BEFORE importing rag_toolkit,
# because rag_toolkit.config reads the environment once at import time. ---
LIVE = bool(os.environ.get("GEMINI_API_KEY"))
if not LIVE:
    os.environ["MOCK_MODE"] = "1"
# The CLI default is 5 retries with backoff up to 30s. On a web request that
# means a quota error hangs for minutes; fail fast instead.
os.environ.setdefault("MAX_RETRIES", "2")

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from google.genai import errors as genai_errors  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from rag_toolkit import config  # noqa: E402
from rag_toolkit.pipeline import RagIndex, ask  # noqa: E402
from rag_toolkit.retrieval.chunker import chunk_corpus  # noqa: E402
from rag_toolkit.retrieval.corpus import DOCUMENTS  # noqa: E402
from rag_toolkit.retrieval.fusion import reciprocal_rank_fusion  # noqa: E402

logger = logging.getLogger("rag_web")

# ---------------------------------------------------------------------------
# Limits. These protect the server-side Gemini key in live mode.
#
# HONEST CAVEAT: serverless instances do not share memory, so these counters
# are per warm instance and reset on a cold start. They blunt casual abuse
# (a refresh-happy visitor, a loop in a browser tab), not a determined
# attacker. For a hard cap, add a Vercel Firewall rate-limit rule and keep
# the Gemini key on a free-tier project with no billing attached.
# ---------------------------------------------------------------------------
MAX_QUESTION_CHARS = 300
PER_IP_LIMIT = 10          # live-mode requests per IP ...
PER_IP_WINDOW_S = 600      # ... per 10 minutes
GLOBAL_LIMIT = 150         # live-mode requests per instance ...
GLOBAL_WINDOW_S = 3600     # ... per hour
REQUEST_TIMEOUT_S = 50     # vercel.json allows 60

_ip_hits: dict[str, deque] = defaultdict(deque)
_global_hits: deque = deque()

ALL_CHUNKS = chunk_corpus(DOCUMENTS)
QUARTERS = sorted({d["metadata"]["quarter"] for d in DOCUMENTS if "quarter" in d["metadata"]})
TAGS = sorted({t for d in DOCUMENTS for t in d["metadata"].get("tags", [])})

_index: Optional[RagIndex] = None
_index_lock = asyncio.Lock()

app = FastAPI(title="RAG Toolkit", docs_url=None, redoc_url=None, openapi_url=None)


# --------------------------------------------------------------------------- helpers
def _client_ip(request: Request) -> str:
    # Vercel sets these itself, so a visitor cannot spoof them.
    return (
        request.headers.get("x-vercel-forwarded-for")
        or request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        or (request.client.host if request.client else "unknown")
    )


def _prune(hits: deque, window: int, now: float) -> None:
    while hits and now - hits[0] > window:
        hits.popleft()


def check_budget(request: Request) -> None:
    """Counts one request against the per-IP and global budgets (live mode only)."""
    if not LIVE:
        return
    now = time.monotonic()
    ip_hits = _ip_hits[_client_ip(request)]
    _prune(ip_hits, PER_IP_WINDOW_S, now)
    _prune(_global_hits, GLOBAL_WINDOW_S, now)

    if len(ip_hits) >= PER_IP_LIMIT:
        wait = int(PER_IP_WINDOW_S - (now - ip_hits[0])) + 1
        raise HTTPException(429, detail={
            "code": "rate_limited",
            "message": f"You've used {PER_IP_LIMIT} live requests in the last {PER_IP_WINDOW_S // 60} minutes. "
                       f"Try again in about {max(1, wait // 60)} min.",
        }, headers={"Retry-After": str(wait)})
    if len(_global_hits) >= GLOBAL_LIMIT:
        raise HTTPException(429, detail={
            "code": "busy",
            "message": "The demo has hit its hourly budget. Please try again later.",
        }, headers={"Retry-After": "600"})

    ip_hits.append(now)
    _global_hits.append(now)


async def get_index() -> RagIndex:
    """Builds the BM25 + vector indexes once per warm instance."""
    global _index
    if _index is None:
        async with _index_lock:
            if _index is None:
                _index = await RagIndex.build(ALL_CHUNKS)
    return _index


def _passage(index: RagIndex, chunk_id: str, score: float) -> dict:
    chunk = index.chunks_by_id[chunk_id]
    return {"chunk_id": chunk_id, "doc_id": chunk["doc_id"], "score": round(float(score), 4), "text": chunk["text"]}


@app.exception_handler(HTTPException)
async def http_error(_request: Request, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, dict) else {"code": "error", "message": str(exc.detail)}
    return JSONResponse({"error": detail}, status_code=exc.status_code, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def invalid_input(_request: Request, _exc: RequestValidationError):
    return JSONResponse({"error": {
        "code": "invalid_input",
        "message": f"That request wasn't valid. Questions must be 3 to {MAX_QUESTION_CHARS} characters, "
                   "and filters must come from the lists.",
    }}, status_code=422)


async def _run(coro):
    """Runs a pipeline call with a deadline and turns failures into clean JSON errors.
    Never echoes upstream exception text (it could contain request details)."""
    error_id = uuid.uuid4().hex[:8]
    try:
        return await asyncio.wait_for(coro, timeout=REQUEST_TIMEOUT_S)
    except asyncio.TimeoutError:
        raise HTTPException(504, detail={"code": "timeout", "error_id": error_id,
                                         "message": "The model took too long to answer. Please try again."})
    except genai_errors.ClientError as exc:
        logger.error("[%s] gemini client error %s", error_id, getattr(exc, "code", "?"))
        if exc.code == 429:
            raise HTTPException(429, detail={"code": "quota", "error_id": error_id,
                                             "message": "The Gemini quota behind this demo is used up for now. Try again in a minute."})
        raise HTTPException(503, detail={"code": "upstream_rejected", "error_id": error_id,
                                         "message": "The server's Gemini key was rejected. This is a configuration problem on our side."})
    except genai_errors.ServerError:
        logger.error("[%s] gemini server error", error_id)
        raise HTTPException(502, detail={"code": "upstream_down", "error_id": error_id,
                                         "message": "Gemini is having trouble right now. Please retry shortly."})
    except Exception:  # noqa: BLE001
        logger.exception("[%s] unexpected error", error_id)
        raise HTTPException(500, detail={"code": "internal", "error_id": error_id,
                                         "message": "Something went wrong on our side."})


# --------------------------------------------------------------------------- models
class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)
    quarter: Optional[Literal["Q1-2026", "Q4-2025"]] = None
    tag: Optional[str] = Field(default=None, max_length=40)


class SearchIn(BaseModel):
    query: str = Field(min_length=2, max_length=MAX_QUESTION_CHARS)


# --------------------------------------------------------------------------- routes
@app.get("/api/status")
async def status():
    has_cross_encoder = importlib.util.find_spec("sentence_transformers") is not None
    return {
        "mode": "live" if LIVE else "demo",
        "generation_model": config.GEN_MODEL if LIVE else None,
        "embedding_model": config.EMBED_MODEL if LIVE else None,
        "reranker": "cross-encoder" if has_cross_encoder else "lexical-overlap fallback",
        "documents": len(DOCUMENTS),
        "chunks": len(ALL_CHUNKS),
        "max_question_chars": MAX_QUESTION_CHARS,
        "confidence_threshold": config.RETRIEVAL_CONFIDENCE_THRESHOLD,
        "per_ip_limit": PER_IP_LIMIT if LIVE else None,
        "per_ip_window_minutes": PER_IP_WINDOW_S // 60,
    }


@app.get("/api/corpus")
async def corpus():
    return {
        "documents": [{"id": d["id"], "text": d["text"], "metadata": d["metadata"]} for d in DOCUMENTS],
        "quarters": QUARTERS,
        "tags": TAGS,
    }


@app.post("/api/ask")
async def ask_endpoint(body: AskIn, request: Request):
    tag = body.tag if body.tag in TAGS else None
    if body.tag and tag is None:
        raise HTTPException(422, detail={"code": "bad_filter", "message": f"Unknown tag '{body.tag}'."})

    filters: dict = {}
    if body.quarter:
        filters["quarter"] = body.quarter
    if tag:
        filters["tags"] = [tag]

    check_budget(request)

    async def work():
        index = await get_index()
        return await ask(body.question.strip(), index, filters=filters or None)

    started = time.perf_counter()
    result = await _run(work())
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    result["filters"] = filters
    return result


@app.post("/api/search")
async def search_endpoint(body: SearchIn, request: Request):
    check_budget(request)

    async def work():
        index = await get_index()
        query = body.query.strip()
        dense = await index.vector.search(query, top_k=5)
        sparse = index.bm25.search(query, top_k=5)
        fused = reciprocal_rank_fusion(dense, sparse)[:5]
        return {
            "query": query,
            "dense": [_passage(index, cid, s) for cid, s in dense],
            # A BM25 score of 0 means "shares no word with the query" - listing those as
            # results would be noise, so they are dropped from what is displayed. (They are
            # still part of the fusion input above, exactly as in the CLI's `search`.)
            "sparse": [_passage(index, cid, s) for cid, s in sparse if s > 0],
            "fused": [_passage(index, cid, s) for cid, s in fused],
        }

    started = time.perf_counter()
    result = await _run(work())
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    return result


# --------------------------------------------------------------------------- local dev only
# On Vercel, public/ is served by the CDN and must NOT be mounted here. Locally
# there is no CDN, so serve it from the app.
if not os.environ.get("VERCEL"):
    import json
    from pathlib import Path

    from fastapi.staticfiles import StaticFiles

    # Apply the same response headers vercel.json sets in production (notably the
    # strict Content-Security-Policy), so local testing catches anything it would block.
    _headers = {
        h["key"]: h["value"]
        for rule in json.loads(Path("vercel.json").read_text()).get("headers", [])
        for h in rule["headers"]
    }

    @app.middleware("http")
    async def _local_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.update(_headers)
        return response

    app.mount("/", StaticFiles(directory="public", html=True), name="public")
