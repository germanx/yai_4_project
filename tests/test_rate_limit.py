from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from src.app import app, get_llm_client
from src.rate_limit import get_limiter
from src.settings import get_settings


PAYLOAD = {
    "messages": [
        {
            "role": "user",
            "content": "Сколько будет два плюс два?",
        }
    ],
    "max_tokens": 20,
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
def llm_client_stub():
    """
    Замена get_llm_client на AsyncMock
    Данный объект при вызове create_chat_completion не будет
    делать настоящий API-вызов, вместо этого он вернёт заранее
    заготовленное сообщение
    """
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="четыре"),
            )
        ],
        usage=SimpleNamespace(total_tokens=1),
    )
    stub = AsyncMock()
    stub.create_chat_completion.return_value = response
    app.dependency_overrides[get_llm_client] = lambda: stub

    yield stub

    app.dependency_overrides.pop(get_llm_client, None)


def test_rate_limit_rejects_requests_after_tenth(
    llm_client_stub,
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
    assert llm_client_stub.create_chat_completion.await_count == 10

    for response in responses[10:]:
        assert response.headers["Retry-After"] == "60"
        assert response.json() == {
            "detail": "Rate limit exceeded. Retry in 60 seconds.",
        }


def test_burst_is_isolated_by_ip(llm_client_stub) -> None:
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
    assert llm_client_stub.create_chat_completion.await_count == 30 
