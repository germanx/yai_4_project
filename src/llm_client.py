import asyncio
from typing import Any

from openai import AsyncOpenAI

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

    async def create_chat_completion(self, **kwargs: Any) -> Any:
        async with self._semaphore:
            return await self._client.chat.completions.create(**kwargs)