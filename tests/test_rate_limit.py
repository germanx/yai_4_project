from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from src.app import app, get_agent_chat_service
from src.rate_limit import get_limiter
from src.settings import get_settings


PAYLOAD = {
    "user_id": "user-42",
    "session_id": "session-42",
    "message": "Сколько будет два плюс два?",
}


@pytest.fixture(autouse=True)
def reset_rate_limiter(monkeypatch: pytest.MonkeyPatch):
    """
    Сбрасывает лимиты на все вызовы.
    Необходимо вызывать перед каждым тестом (autouse=True),
    чтобы вызовы одного теста не складывались с вызовами другого
    """
    monkeypatch.setenv("CHAT_RATE_LIMIT", "10/minute")
    monkeypatch.setenv("RATE_LIMIT_RETRY_AFTER", "60")
    get_settings.cache_clear()
    get_limiter().reset()

    yield

    get_limiter().reset()
    get_settings.cache_clear()

@pytest.fixture
def agent_chat_service_stub():
    """
    Заглушка сервиса диалогов без вызова агента или LLM.
    """
    stub = SimpleNamespace(
        chat=AsyncMock(return_value=SimpleNamespace(answer="четыре"))
    )
    app.dependency_overrides[get_agent_chat_service] = lambda: stub

    yield stub

    app.dependency_overrides.pop(get_agent_chat_service, None)


def test_rate_limit_rejects_requests_after_tenth(
    agent_chat_service_stub,
) -> None:
    client = TestClient(app, client=("192.0.2.1", 50000))

    responses = [
        client.post("/chat", json=PAYLOAD) for _ in range(15)
    ]

    assert [
        response.status_code for response in responses[:10]
    ] == [200] * 10
    assert [
        response.status_code for response in responses[10:]
    ] == [429] * 5
    assert agent_chat_service_stub.chat.await_count == 10

    for response in responses[10:]:
        assert response.headers["Retry-After"] == "60"
        assert response.json() == {
            "detail": "Превышен лимит запросов. Повторите попытку через 60 секунд.",
        }

    metrics = client.get("/metrics").text
    rate_limit_metric = next(
        line
        for line in metrics.splitlines()
        if line.startswith('ai_rate_limit_rejections_total{endpoint="/chat"} ')
    )
    assert float(rate_limit_metric.rsplit(" ", 1)[1]) >= 5


def test_burst_is_isolated_by_ip(agent_chat_service_stub) -> None:
    requests_by_ip = {
        "192.0.2.1": 30,
        "192.0.2.2": 5,
        "192.0.2.3": 5,
        "192.0.2.4": 5,
        "192.0.2.5": 5,
    }
    results: list[tuple[str, int, int]] = []

    for ip, requests_count in requests_by_ip.items():
        client = TestClient(app, client=(ip, 50000))
        statuses = [
            client.post("/chat", json=PAYLOAD).status_code
            for _ in range(requests_count)
        ]
        successful = statuses.count(200)
        blocked = statuses.count(429)
        results.append((ip, successful, blocked))

    print(f"{'IP':<15} {'Successful':>10} {'Blocked':>10}")
    for ip, successful, blocked in results:
        print(f"{ip:<15} {successful:>10} {blocked:>10}")

    assert results == [
        ("192.0.2.1", 10, 20),
        ("192.0.2.2", 5, 0),
        ("192.0.2.3", 5, 0),
        ("192.0.2.4", 5, 0),
        ("192.0.2.5", 5, 0),
    ]
    assert agent_chat_service_stub.chat.await_count == 30
