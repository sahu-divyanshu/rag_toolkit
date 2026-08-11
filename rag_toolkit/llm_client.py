from google import genai
from google.genai import errors, types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential

from . import config

_client: genai.Client | None = None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def _is_retryable(exc: BaseException) -> bool:
    # 429 = rate limited, 5xx = transient. A 400/403 won't fix itself by waiting.
    if isinstance(exc, errors.ClientError):
        return exc.code == 429
    if isinstance(exc, errors.ServerError):
        return True
    return False


@retry(
    retry=retry_if_exception(_is_retryable),
    wait=wait_random_exponential(multiplier=1, max=30),
    stop=stop_after_attempt(config.MAX_RETRIES),
    reraise=True,
)
async def call_llm(
    system: str,
    user: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    response_schema=None,
    tools=None,
) -> str:
    """Plain text-in, text-out generative call. For tool-calling, use
    tools.orchestrator instead - it needs the raw response object, not just
    text, to inspect function_call parts."""
    if config.MOCK_MODE:
        from . import mock_backend
        return mock_backend.fake_generation(system, user)

    client = get_client()
    cfg = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        max_output_tokens=max_tokens,
        response_mime_type="application/json" if response_schema else "text/plain",
        response_schema=response_schema,
        tools=tools,
    )
    resp = await client.aio.models.generate_content(
        model=config.GEN_MODEL,
        contents=user,
        config=cfg,
    )
    return resp.text or ""


@retry(
    retry=retry_if_exception(_is_retryable),
    wait=wait_random_exponential(multiplier=1, max=30),
    stop=stop_after_attempt(config.MAX_RETRIES),
    reraise=True,
)
async def call_llm_raw(contents: list, tools, temperature: float = 0.0, max_tokens: int = 1024):
    """Returns the full response object rather than just .text - needed by
    the tool orchestrator, which must inspect candidates[0].content.parts
    for function_call blocks across potentially multiple conversation turns."""
    if config.MOCK_MODE:
        from . import mock_backend
        tool_names = {fd.name for t in (tools or []) for fd in (t.function_declarations or [])}
        return mock_backend.fake_raw_response(contents, tool_names)

    client = get_client()
    cfg = types.GenerateContentConfig(tools=tools, temperature=temperature, max_output_tokens=max_tokens)
    return await client.aio.models.generate_content(model=config.GEN_MODEL, contents=contents, config=cfg)
