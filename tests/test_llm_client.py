import asyncio
from types import SimpleNamespace
from typing import Any

from prometheus_client import REGISTRY, generate_latest

from src.llm_client import LLMClient
from src.settings import Settings


class FakeAsyncOpenAI:
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self.both_started = asyncio.Event()
        self.release_requests = asyncio.Event()
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create_completion)
        )

    async def create_completion(self, **kwargs: Any) -> dict[str, Any]:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        if self.active == 2:
            self.both_started.set()
        await self.both_started.wait()
        await self.release_requests.wait()
        self.active -= 1
        return SimpleNamespace(usage=SimpleNamespace(total_tokens=5))

    async def close(self) -> None:
        return None


def test_llm_client_limits_concurrent_model_requests(
    monkeypatch: Any,
) -> None:
    fake_client = FakeAsyncOpenAI()
    monkeypatch.setattr(
        "src.llm_client.AsyncOpenAI",
        lambda **_: fake_client,
    )
    settings = Settings(
        _env_file=None,
        openai_api_key="test-key",
        max_concurrent_requests=2,
    )
    client = LLMClient(settings)

    async def run_requests() -> list[dict[str, Any]]:
        tasks = [
            asyncio.create_task(
                client.create_chat_completion(
                    request=index,
                    model="test-model",
                    metric_endpoint="/test",
                )
            )
            for index in range(3)
        ]
        await asyncio.wait_for(fake_client.both_started.wait(), timeout=1)
        await asyncio.sleep(0)
        assert fake_client.active == 2
        assert not tasks[2].done()
        fake_client.release_requests.set()
        return await asyncio.gather(*tasks)

    results = asyncio.run(run_requests())

    assert len(results) == 3
    assert fake_client.max_active == 2
    metrics_text = generate_latest(REGISTRY).decode()
    assert 'ai_llm_requests_total{model="test-model",result="success"} 3.0' in metrics_text
    assert 'ai_llm_token_usage_total{model="test-model"} 15.0' in metrics_text
    assert (
        'llm_token_usage_total{endpoint="/test",model="test-model"} 15.0'
        in metrics_text
    )
