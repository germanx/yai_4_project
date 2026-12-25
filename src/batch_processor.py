import asyncio
import json
from collections import defaultdict
from dataclasses import dataclass
from uuid import uuid4

from openai import AsyncOpenAI

from src.settings import Settings
from src.llm_client import LLMClient


@dataclass
class BatchResult:
    """
    Объект, возвращаемый процессором в качестве результата на один запрос
    """
    content: str
    tokens_used: int


@dataclass
class BatchItem:
    """
    Объект, описывающий один запрос в процессор. 
    """
    id: str
    messages: list[dict[str, str]]
    model: str | None
    temperature: float
    max_tokens: int | None
    future: asyncio.Future[BatchResult]


class BatchProcessor:
    """
    Класс, который хранит очередь, запускает worker и принимает запросы через `submit()`
    """
    def __init__(self, client: LLMClient, settings: Settings) -> None:
        self.client = client
        self.settings = settings
        self.queue: asyncio.Queue[BatchItem] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None 

    async def start(self) -> None:
        self._task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        if self._task is None:
            return

        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass

    async def submit(
        self,
        messages: list[dict[str, str]],
        model: str | None,
        temperature: float,
        max_tokens: int | None,
    ) -> BatchResult:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[BatchResult] = loop.create_future()

        item = BatchItem(
            id=uuid4().hex,
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            future=future,
        )
        await self.queue.put(item)

        return await future

    async def _worker(self) -> None:
        while True:
            await asyncio.sleep(self.settings.batch_window_ms / 1000)

            batch: list[BatchItem] = []
            while not self.queue.empty() and len(batch) < self.settings.batch_size:
                batch.append(await self.queue.get())

            if not batch:
                continue

            await self._process_batch(batch)

    async def _process_batch(self, batch: list[BatchItem]) -> None:
        groups: dict[tuple[str, float, int], list[BatchItem]] = defaultdict(list)

        for item in batch:
            key = (
                item.model or self.settings.default_model,
                item.temperature,
                item.max_tokens or self.settings.max_tokens,
            )
            groups[key].append(item)

        await asyncio.gather(
            *[
                self._process_prompt_batch(
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    batch=items,
                )
                for (model, temperature, max_tokens), items in groups.items()
            ]
        )

    async def _process_prompt_batch(
        self,
        model: str,
        temperature: float,
        max_tokens: int,
        batch: list[BatchItem],
    ) -> None:
        try:
            response = await self.client.create_chat_completion(
                metric_endpoint="/chat/batch",
                model=model,
                messages=self._build_batch_messages(batch),
                temperature=temperature,
                max_tokens=(max_tokens + 64) * len(batch),
            )
            message = response.choices[0].message
            content = message.content or "{}"
            parsed_results = self._parse_batch_response(content)

            for item in batch:
                item_content = parsed_results.get(item.id)
                if item_content is None:
                    item.future.set_exception(
                        ValueError(f"нет ответа для batch item {item.id}")
                    )
                    continue

                item.future.set_result(
                    BatchResult(
                        content=item_content,
                        tokens_used=0,
                    )
                )
        except Exception as exc:
            for item in batch:
                item.future.set_exception(exc)

    def _build_batch_messages(self, batch: list[BatchItem]) -> list[dict[str, str]]:
        tasks = [
            {
                "id": item.id,
                "messages": item.messages,
            }
            for item in batch
        ]

        system_prompt = (
            "Ты обрабатываешь несколько независимых пользовательских запросов. "
            "Для каждого запроса верни отдельный ответ. "
            "Не смешивай данные между запросами. "
            "Верни только валидный JSON без Markdown. "
            "Формат ответа: "
            '{"results": [{"id": "<id>", "content": "<answer>"}]}.'
        )

        user_prompt = (
            "Обработай следующие запросы:\n"
            f"{json.dumps(tasks, ensure_ascii=False)}"
        )

        return [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

    def _parse_batch_response(self, content: str) -> dict[str, str]:
        payload = json.loads(content)
        results = payload.get("results", [])

        if not isinstance(results, list):
            raise ValueError("поле results должно быть списком")

        parsed: dict[str, str] = {}
        for result in results:
            item_id = result.get("id")
            item_content = result.get("content")
            if isinstance(item_id, str) and isinstance(item_content, str):
                parsed[item_id] = item_content

        return parsed
    