"""
Section 1 (the call/response loop) and Section 3 (parallel calls + failure
handling) of the notes, implemented for real against Gemini.

The model NEVER executes anything itself (Section 1's core point) - this
module is the "hands": it reads the model's function_call parts, actually
runs them, and sends results back.
"""
import asyncio
from typing import Literal

from google.genai import types

from .. import config
from ..llm_client import call_llm_raw
from .executors import TOOL_EXECUTORS

FailureStrategy = Literal["partial", "abort", "graceful"]


def _to_gemini_tool(schema: dict) -> types.Tool:
    fd = types.FunctionDeclaration(
        name=schema["name"],
        description=schema["description"],
        parameters_json_schema=schema["parameters"],
    )
    return types.Tool(function_declarations=[fd])


async def _run_one(name: str, args: dict, fail_rate: float) -> tuple[str, dict | Exception]:
    executor = TOOL_EXECUTORS.get(name)
    if executor is None:
        return name, RuntimeError(f"no executor registered for tool '{name}'")
    try:
        result = await executor(**args, fail_rate=fail_rate)
        return name, result
    except Exception as exc:  # noqa: BLE001 - deliberately broad, this is the failure-handling demo
        return name, exc


async def run_tool_turn(
    prompt: str,
    tool_schemas: list[dict],
    failure_strategy: FailureStrategy = "partial",
    fail_rate: float = 0.0,
) -> dict:
    """
    Sends `prompt` with the given tools available. If the model requests one
    or more tool calls (Section 3: it CAN request several in one turn - that
    is what makes this "parallel"), runs them all concurrently, applies the
    chosen failure_strategy, sends results back, and returns the final
    answer plus a trace of what happened for inspection.
    """
    tools = [_to_gemini_tool(s) for s in tool_schemas]
    contents = [types.Content(role="user", parts=[types.Part(text=prompt)])]

    first = await call_llm_raw(contents=contents, tools=tools)
    model_parts = first.candidates[0].content.parts
    contents.append(types.Content(role="model", parts=model_parts))

    calls = [p.function_call for p in model_parts if getattr(p, "function_call", None) is not None]
    if not calls:
        # model answered directly, no tool needed
        return {"answer": first.text, "tool_calls": [], "aborted": False}

    # --- Section 3: fan out concurrently (this is the "parallel tool calls" part) ---
    semaphore = asyncio.Semaphore(config.BATCH_SIZE)

    async def _bounded(call):
        async with semaphore:
            return await _run_one(call.name, dict(call.args), fail_rate)

    results = await asyncio.gather(*[_bounded(c) for c in calls])

    trace = [{"name": n, "args": dict(c.args), "result": r if not isinstance(r, Exception) else f"ERROR: {r}"}
              for c, (n, r) in zip(calls, results)]
    failures = [r for (_, r) in results if isinstance(r, Exception)]

    # --- Section 3: three failure-handling strategies, applied here ---
    if failures and failure_strategy == "abort":
        return {"answer": None, "tool_calls": trace, "aborted": True,
                "abort_reason": f"{len(failures)}/{len(results)} tool calls failed, strategy=abort"}

    response_parts = []
    for call, (name, result) in zip(calls, results):
        if isinstance(result, Exception):
            if failure_strategy == "partial":
                continue  # send only successful results - model reasons with what it has
            # "graceful": tell the model the call failed instead of silently omitting it,
            # so it can decide how to phrase a degraded answer
            response_parts.append(types.Part.from_function_response(name=name, response={"error": str(result)}))
        else:
            response_parts.append(types.Part.from_function_response(name=name, response={"result": result}))

    if not response_parts:
        # every call failed and "partial" strategy left nothing to send back -
        # sending an empty-parts turn to the real API is invalid, and there's
        # nothing useful for the model to reason about anyway.
        return {"answer": None, "tool_calls": trace, "aborted": True,
                "abort_reason": "all tool calls failed and partial strategy had nothing left to send"}

    contents.append(types.Content(role="user", parts=response_parts))

    final = await call_llm_raw(contents=contents, tools=tools)

    return {"answer": final.text, "tool_calls": trace, "aborted": False}
