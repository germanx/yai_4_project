import asyncio
from time import perf_counter
from typing import Any

from openai import AsyncOpenAI

from src.http_request_logging import (
    record_request_error,
    record_request_llm_usage,
    record_request_model,
)
from src.metrics import observe_llm_request, observe_llm_tokens
from src.settings import Settings


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self._client = AsyncOpenAI(
            base_url=settings.base_url,
            api_key=settings.openai_api_key,
        )
        self._semaphore = asyncio.Semaphore(
            settings.max_concurrent_requests,
        )

    async def close(self) -> None:
        await self._client.close()

    async def create_chat_completion(
        self,
        *,
        metric_endpoint: str = "unknown",
        **kwargs: Any,
    ) -> Any:
        model = str(kwargs.get("model", "unknown"))
        record_request_model(model)
        started = perf_counter()
        try:
            async with self._semaphore:
                response = await self._client.chat.completions.create(**kwargs)
        except Exception:
            record_request_error("llm_error", "LLM request failed")
            observe_llm_request(model, "error", perf_counter() - started)
            raise

        observe_llm_request(model, "success", perf_counter() - started)
        usage = getattr(response, "usage", None)
        total_tokens = getattr(usage, "total_tokens", None)
        record_request_llm_usage(
            model,
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
            total_tokens,
        )
        if isinstance(total_tokens, int):
            observe_llm_tokens(model, total_tokens, metric_endpoint)
        return response