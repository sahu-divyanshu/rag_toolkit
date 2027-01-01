"""Tolerant JSON parsing for model replies."""
import json
import re


def loads_lenient(raw: str):
    """json.loads that tolerates a markdown code fence around the JSON.

    Real Gemini models often reply with ```json ... ``` even when told to return
    only JSON. A plain json.loads on that raises, and callers that treat a parse
    failure as "no / not entailed" then give wrong answers (the mock backend never
    adds fences, so this only shows up against the real API)."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)
