"""
Wraps Gemini's embedding endpoint. Uses asymmetric task types deliberately:
RETRIEVAL_DOCUMENT when embedding corpus chunks, RETRIEVAL_QUERY when
embedding a user's search query. This is not cosmetic - gemini-embedding-001
is trained to produce better retrieval quality when told which side of the
query/document pair a given piece of text is (see Google's own task-type
docs). Embedding both sides identically is a common, silent quality bug.
"""
from google.genai import types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential

from . import config
from .llm_client import _is_retryable, get_client


@retry(
    retry=retry_if_exception(_is_retryable),
    wait=wait_random_exponential(multiplier=1, max=30),
    stop=stop_after_attempt(config.MAX_RETRIES),
    reraise=True,
)
async def embed(text: str, is_query: bool) -> list[float]:
    if config.MOCK_MODE:
        from . import mock_backend
        return mock_backend.fake_embedding(text, config.EMBED_DIM)

    client = get_client()
    cfg = types.EmbedContentConfig(
        task_type="RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT",
        output_dimensionality=config.EMBED_DIM,
    )
    resp = await client.aio.models.embed_content(model=config.EMBED_MODEL, contents=text, config=cfg)
    return list(resp.embeddings[0].values)


async def embed_query(text: str) -> list[float]:
    return await embed(text, is_query=True)


async def embed_document(text: str) -> list[float]:
    return await embed(text, is_query=False)
