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
import contextvars
import importlib.util
import logging
import os
import re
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
# The toolkit's default model alias, gemini-flash-latest, returns 404 ("not found for API
# version v1") for some keys. gemini-2.5-flash is a stable model that works. Override
# with a GEN_MODEL environment variable.
os.environ.setdefault("GEN_MODEL", "gemini-2.5-flash")

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from google.genai import errors as genai_errors  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from google import genai  # noqa: E402

from rag_toolkit import config, embeddings, llm_client  # noqa: E402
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

# Per-visitor keys: once the shared key's free credits run out, a visitor can paste
# their own Gemini key in the UI. It travels in the X-Gemini-Key header of each
# request, lives only in a ContextVar for the duration of that request, and is used
# to build a throwaway client. It is never cached, stored, logged or returned.
# (The toolkit's get_client() returns one process-wide client built from the server
# key, so it is swapped for a per-request lookup here; the toolkit files are untouched.)
BYO_PER_IP_LIMIT = 60      # visitor-key requests per IP per window: caps compute, not Gemini spend
_KEY_RE = re.compile(r"^[A-Za-z0-9._~\-]{20,200}$")
_visitor_key: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("visitor_key", default=None)
_byo_hits: dict[str, deque] = defaultdict(deque)
_server_get_client = llm_client.get_client


def _get_client():
    key = _visitor_key.get()
    if key:
        return genai.Client(api_key=key)  # fresh per request, deliberately not cached
    return _server_get_client()


llm_client.get_client = _get_client
embeddings.get_client = _get_client  # embeddings.py imported the name directly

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


def read_visitor_key(request: Request) -> Optional[str]:
    """Returns the visitor's own Gemini key from X-Gemini-Key, or None.

    Only meaningful in live mode; demo mode never calls Gemini, so the header is ignored."""
    raw = request.headers.get("x-gemini-key")
    if raw is None or not LIVE:
        return None
    key = raw.strip()
    if not _KEY_RE.match(key):
        raise HTTPException(400, detail={
            "code": "invalid_key",
            "message": "That doesn't look like a Gemini API key. Copy the whole key from Google AI Studio.",
        })
    return key


def check_budget(request: Request, byo: bool = False) -> None:
    """Counts one request against a budget (live mode only).

    Requests using the server's key share the per-IP and global budgets above. Requests
    using the visitor's own key spend their own Gemini quota, so they skip those budgets
    and only get a generous per-IP cap that protects this server's compute."""
    if not LIVE:
        return
    now = time.monotonic()
    if byo:
        hits = _byo_hits[_client_ip(request)]
        _prune(hits, PER_IP_WINDOW_S, now)
        if len(hits) >= BYO_PER_IP_LIMIT:
            raise HTTPException(429, detail={
                "code": "rate_limited",
                "message": "Too many requests from this network in a short time. Please wait a few minutes.",
            }, headers={"Retry-After": "120"})
        hits.append(now)
        return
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


async def _run(coro, key: Optional[str] = None):
    """Runs a pipeline call with a deadline and turns failures into clean JSON errors.

    `key` is the visitor's own Gemini key, if any; it is exposed to the toolkit through a
    ContextVar for exactly this call. Upstream exception text is never returned, and for
    visitor-key calls it is never logged either (only the type and HTTP code are)."""
    error_id = uuid.uuid4().hex[:8]
    byo = key is not None
    token = _visitor_key.set(key)  # wait_for() below creates its task after this, so the task sees it
    try:
        return await asyncio.wait_for(coro, timeout=REQUEST_TIMEOUT_S)
    except asyncio.TimeoutError:
        raise HTTPException(504, detail={"code": "timeout", "error_id": error_id,
                                         "message": "The model took too long to answer. Please try again."})
    except genai_errors.ClientError as exc:
        code = getattr(exc, "code", None)
        logger.error("[%s] gemini client error %s (byo=%s)", error_id, code, byo)
        text = str(exc).lower()
        if code == 429:
            if byo:
                raise HTTPException(429, detail={"code": "byo_quota", "error_id": error_id,
                                                 "message": "Your Gemini key has hit its rate limit or quota. Wait a minute, or use a different key."})
            raise HTTPException(429, detail={"code": "quota", "error_id": error_id,
                                             "message": "This demo's free Gemini credits are used up for now."})
        if code in (401, 403) or "api key" in text or "api_key" in text:
            if byo:
                raise HTTPException(401, detail={"code": "byo_rejected", "error_id": error_id,
                                                 "message": "Google rejected that key. Check it was copied in full and that the Gemini API is enabled for it."})
            raise HTTPException(503, detail={"code": "upstream_rejected", "error_id": error_id,
                                             "message": "The demo's own Gemini key isn't working right now."})
        if code == 404:
            raise HTTPException(502, detail={"code": "model_unavailable", "error_id": error_id,
                                             "message": "The Gemini model this demo uses isn't available for that key."})
        raise HTTPException(502, detail={"code": "upstream_error", "error_id": error_id,
                                         "message": "Gemini couldn't handle that request. Please try again."})
    except genai_errors.ServerError:
        logger.error("[%s] gemini server error", error_id)
        raise HTTPException(502, detail={"code": "upstream_down", "error_id": error_id,
                                         "message": "Gemini is having trouble right now. Please retry shortly."})
    except Exception as exc:  # noqa: BLE001
        if byo:  # a traceback could quote request details; don't risk writing the visitor's key to a log
            logger.error("[%s] unexpected %s (byo=True)", error_id, type(exc).__name__)
        else:
            logger.exception("[%s] unexpected error", error_id)
        raise HTTPException(500, detail={"code": "internal", "error_id": error_id,
                                         "message": "Something went wrong on our side."})
    finally:
        _visitor_key.reset(token)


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
        "byo_key": LIVE,  # visitors can supply their own key once the shared credits run out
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

    key = read_visitor_key(request)
    check_budget(request, byo=key is not None)

    async def work():
        index = await get_index()
        return await ask(body.question.strip(), index, filters=filters or None)

    started = time.perf_counter()
    result = await _run(work(), key)
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    result["filters"] = filters
    return result


@app.post("/api/search")
async def search_endpoint(body: SearchIn, request: Request):
    key = read_visitor_key(request)
    check_budget(request, byo=key is not None)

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
    result = await _run(work(), key)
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
