"""
Section 9 (Appendix) of the notes: streaming tool calls and TTFT.

IMPORTANT DIFFERENCE FROM THE LECTURE'S ANTHROPIC EXAMPLE:
Claude streams tool-call arguments as partial JSON fragments (input_json_delta
events) - you MUST buffer until content_block_stop before parsing, or you risk
firing a tool call on incomplete arguments (the notes' "delete that record..."
warning).

On the plain Gemini Developer API (a GEMINI_API_KEY, not Vertex AI), this is
checked directly against the SDK: `FunctionCall.partial_args` exists as a
field, but its own docstring says "This field is not supported in Gemini
API" - it's Vertex-AI-only. On a plain API key, a function call arrives as
ONE complete unit in a single stream chunk. There is no partial-JSON risk to
guard against here the way there is on Claude.

This demo still buffers defensively (never call execute_tool on a call whose
name hasn't fully arrived) because that's good practice regardless of
provider - it just won't ever actually see a partial fragment on this API.
"""
from google.genai import types

from .. import config
from ..llm_client import get_client
from .schemas import GOOD_GET_WEATHER


def _to_gemini_tool(schema: dict) -> types.Tool:
    fd = types.FunctionDeclaration(
        name=schema["name"], description=schema["description"], parameters_json_schema=schema["parameters"]
    )
    return types.Tool(function_declarations=[fd])


async def stream_tool_call_demo(prompt: str = "What is the weather in Tokyo?") -> None:
    """Prints tokens as they arrive (demonstrating low TTFT for the text
    portion) and reports how the function call itself arrived."""
    if config.MOCK_MODE:
        print("[mock mode] streaming a canned response - see README for what real streaming looks like")
        print("Text delta: ", end="", flush=True)
        for word in ["Let", "me", "check", "that", "for", "you..."]:
            print(word, end=" ", flush=True)
        print()
        print("\n[function_call arrived complete, in a single chunk]")
        print("  name=get_weather args={'location': 'Tokyo', 'unit': 'celsius'}")
        return

    client = get_client()
    tools = [_to_gemini_tool(GOOD_GET_WEATHER)]
    cfg = types.GenerateContentConfig(tools=tools, temperature=0.0)

    current_name = None
    current_args = None
    saw_partial_fragment = False

    stream = await client.aio.models.generate_content_stream(model=config.GEN_MODEL, contents=prompt, config=cfg)
    async for chunk in stream:
        if not chunk.candidates:
            continue
        for part in chunk.candidates[0].content.parts:
            if getattr(part, "text", None):
                print(part.text, end="", flush=True)
            fc = getattr(part, "function_call", None)
            if fc is not None:
                if getattr(fc, "partial_args", None):
                    # would only fire on Vertex AI with stream_function_call_arguments=True -
                    # included so this code is correct if you ever move off the plain API key
                    saw_partial_fragment = True
                    continue
                # plain Gemini API: complete call arrives in one shot
                current_name = fc.name
                current_args = dict(fc.args)

    print()
    if current_name:
        print(f"[function_call arrived complete] name={current_name} args={current_args}")
    if saw_partial_fragment:
        print("[saw partial_args fragments - unexpected on a plain API key, see module docstring]")
