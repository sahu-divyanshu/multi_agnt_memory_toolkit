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
async def call_llm(system: str, user: str, temperature: float = 0.0, max_tokens: int = 1024,
                    response_schema=None) -> str:
    if config.MOCK_MODE:
        from . import mock_backend
        return mock_backend.fake_generation(system, user)

    client = get_client()
    cfg = types.GenerateContentConfig(
        system_instruction=system, temperature=temperature, max_output_tokens=max_tokens,
        response_mime_type="application/json" if response_schema else "text/plain",
        response_schema=response_schema,
    )
    resp = await client.aio.models.generate_content(model=config.GEN_MODEL, contents=user, config=cfg)
    return resp.text or ""


@retry(
    retry=retry_if_exception(_is_retryable),
    wait=wait_random_exponential(multiplier=1, max=30),
    stop=stop_after_attempt(config.MAX_RETRIES),
    reraise=True,
)
async def embed(text: str, is_query: bool = False) -> list[float]:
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
