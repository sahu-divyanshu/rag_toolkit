"""
Fake Gemini responses/embeddings for local testing without a real key or
network access. Deterministic so tests are repeatable. Text generation
mocks are keyword-sniffed against the system prompt to return a plausible
shape; embeddings are a hash-based pseudo-random vector - this proves the
PLUMBING works (shapes, wiring, control flow) but will NOT show real
semantic clustering. Only a real gemini-embedding-001 call demonstrates
actual retrieval quality.
"""
import hashlib
import json
import random


def fake_embedding(text: str, dim: int) -> list[float]:
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % (2**32)
    rng = random.Random(seed)
    vec = [rng.uniform(-1, 1) for _ in range(dim)]
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec] if norm else vec


def fake_generation(system: str, user: str) -> str:
    s = system.lower()

    if "generate 3 alternate phrasings" in user.lower() or "alternate phrasings" in s:
        return json.dumps(["Mock rephrasing one", "Mock rephrasing two", "Mock rephrasing three"])

    if "hypothetical" in s or "write a short document" in s:
        return "This is a mock hypothetical answer document standing in for a real generated passage."

    if "extract" in s and "claim" in s:
        return json.dumps(["Mock claim one extracted from the answer.", "Mock claim two extracted from the answer."])

    if "entail" in s or "supports the claim" in s:
        return json.dumps({"entailed": True, "reasoning": "Mock entailment check for local testing."})

    if "relevant" in s and ("chunk" in s or "passage" in s):
        return json.dumps({"relevant": True})

    if "insufficient_context" in s:
        return "Based on the retrieved passages, mock synthesized answer for local testing."

    return "Mock generated text for local testing purposes."


# --- Fake objects that duck-type google.genai's response shape, so the tool
# orchestrator (which inspects candidates[0].content.parts for function_call
# blocks) works identically in mock mode. ---

class _FakeFunctionCall:
    def __init__(self, name, args):
        self.name = name
        self.args = args


class _FakePart:
    def __init__(self, text=None, function_call=None):
        self.text = text
        self.function_call = function_call


class _FakeContent:
    def __init__(self, parts):
        self.parts = parts


class _FakeCandidate:
    def __init__(self, parts):
        self.content = _FakeContent(parts)


class _FakeResponse:
    def __init__(self, parts, text):
        self.candidates = [_FakeCandidate(parts)]
        self.text = text


_CITIES = ["tokyo", "london", "new york", "delhi", "singapore"]
_TICKERS = ["aapl", "googl", "msft"]


def fake_raw_response(contents, tool_names: set[str]):
    """Mock stand-in for a Gemini generate_content call in the tool-calling
    path. Scans the conversation for known city/ticker names and emits one
    function_call per match (this is what lets the parallel-call demo show
    multiple simultaneous calls even in mock mode). If the most recent
    content already contains function_response parts, this is the SECOND
    turn (tool results coming back) - return a final text answer instead."""
    last = contents[-1]
    if any(getattr(p, "function_response", None) is not None for p in getattr(last, "parts", [])):
        n = len(last.parts)
        return _FakeResponse(
            parts=[_FakePart(text=f"Mock final answer incorporating {n} tool result(s).")],
            text=f"Mock final answer incorporating {n} tool result(s).",
        )

    text = " ".join(getattr(p, "text", "") or "" for c in contents for p in getattr(c, "parts", []))
    lower = text.lower()
    calls = []
    if "get_weather" in tool_names:
        for city in _CITIES:
            if city in lower:
                calls.append(_FakeFunctionCall("get_weather", {"location": city.title(), "unit": "celsius"}))
    if "get_stock_price" in tool_names:
        for ticker in _TICKERS:
            if ticker in lower:
                calls.append(_FakeFunctionCall("get_stock_price", {"ticker": ticker.upper()}))

    if not calls:
        return _FakeResponse(parts=[_FakePart(text="Mock direct answer, no tool needed.")],
                              text="Mock direct answer, no tool needed.")
    return _FakeResponse(parts=[_FakePart(function_call=c) for c in calls], text=None)
