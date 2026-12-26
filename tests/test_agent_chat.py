import asyncio
import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic_settings import SettingsConfigDict

from booking_service.app import create_app as create_booking_app
from src.agents import (
    SimpleReActAgent,
    confirms_booking_offer,
    explicitly_requests_booking,
)
from src.app import AgentChatService, app, get_agent_chat_service
from src.rate_limit import get_limiter
from src.settings import Settings, get_settings


class IsolatedSettings(Settings):
    model_config = SettingsConfigDict(env_file=None, case_sensitive=False)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[Settings],
        init_settings: Any,
        env_settings: Any,
        dotenv_settings: Any,
        file_secret_settings: Any,
    ) -> tuple[Any, ...]:
        return (init_settings,)


@pytest.fixture(autouse=True)
def reset_rate_limiter(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CHAT_RATE_LIMIT", "100/minute")
    get_settings.cache_clear()
    get_limiter().reset()
    yield
    get_limiter().reset()
    get_settings.cache_clear()


class ScriptedLLM:
    def __init__(
        self,
        replies: list[
            tuple[str, dict[str, Any]]
            | Callable[[list[dict[str, Any]]], tuple[str, dict[str, Any]]]
        ],
    ) -> None:
        self.replies = iter(replies)
        self.messages_seen: list[list[dict[str, Any]]] = []
        self.call_number = 0

    async def create_chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        **_: Any,
    ) -> SimpleNamespace:
        self.messages_seen.append(messages)
        reply = next(self.replies)
        name, arguments = reply(messages) if callable(reply) else reply
        self.call_number += 1
        tool_call = SimpleNamespace(
            id=f"call-{self.call_number}",
            function=SimpleNamespace(
                name=name,
                arguments=json.dumps(arguments, ensure_ascii=False),
            ),
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=None, tool_calls=[tool_call])
                )
            ]
        )


def finish(answer: str) -> tuple[str, dict[str, Any]]:
    return "finish", {"thought": "Задача выполнена.", "answer": answer}


def finish_from_tool(
    messages: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    result = json.loads(messages[-1]["content"])
    airport = next(item for item in result if item["city"] == "Казань")
    return finish(f"Код аэропорта Казани: {airport['code']}")


def connect_booking_service(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
    *,
    handler: Callable[[httpx.Request], httpx.Response] | None = None,
) -> None:
    async_client = httpx.AsyncClient

    def create_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        transport = (
            httpx.MockTransport(handler)
            if handler is not None
            else httpx.ASGITransport(app=booking_app)
        )
        kwargs["transport"] = transport
        return async_client(*args, **kwargs)

    monkeypatch.setattr("src.agents.httpx.AsyncClient", create_client)


def chat_client(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
    llm: ScriptedLLM,
    *,
    booking_handler: Callable[[httpx.Request], httpx.Response] | None = None,
) -> TestClient:
    connect_booking_service(
        monkeypatch,
        booking_app,
        handler=booking_handler,
    )
    agent = SimpleReActAgent(llm, IsolatedSettings(openai_api_key="test-key"))
    service = AgentChatService(agent)
    monkeypatch.setitem(
        app.dependency_overrides,
        get_agent_chat_service,
        lambda: service,
    )
    return TestClient(app)


@pytest.fixture
def booking_app():
    return create_booking_app()


def test_lists_airports_and_selects_code_by_city(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    llm = ScriptedLLM(
        [
            ("airport_list", {"thought": "Нужно найти аэропорт Казани."}),
            finish_from_tool,
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)

    response = client.post(
        "/chat",
        json={
            "user_id": "user-airport",
            "session_id": "session-airport",
            "message": "Какой код у аэропорта в Казани?",
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Код аэропорта Казани: KZN"
    assert "Казань" in llm.messages_seen[1][-1]["content"]

    metrics_response = client.get("/metrics")
    metrics_text = metrics_response.text
    assert metrics_response.status_code == 200
    assert "http_requests_total" in metrics_text
    assert 'ai_agent_tool_calls_total{result="success",tool="airport_list"}' in metrics_text
    assert 'agent_tool_calls_total{tool="airport_list"}' in metrics_text
    assert (
        'ai_booking_service_requests_total{operation="list_airports",status="200"}'
        in metrics_text
    )
    assert 'ai_request_latency_seconds_bucket{endpoint="/chat"' in metrics_text
    assert 'ai_request_max_latency_seconds{endpoint="/chat"}' in metrics_text


def test_rejects_airport_code_not_returned_by_service(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    llm = ScriptedLLM(
        [
            ("airport_list", {"thought": "Найти код аэропорта."}),
            finish("Код аэропорта Казани: XYZ"),
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)

    response = client.post(
        "/chat",
        json={
            "user_id": "user-facts",
            "session_id": "session-facts-airport",
            "message": "Какой код у аэропорта в Казани?",
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == (
        "Не могу подтвердить эти данные по результатам сервиса бронирований. "
        "Пожалуйста, повторите запрос."
    )


@pytest.mark.parametrize(
    "answer",
    [
        "Рейс SU-9999 доступен.",
        "Рейс SU-100 стоит 999999 RUB.",
        "Рейс SU-100 стоит 999999.",
    ],
)
def test_rejects_flight_or_price_not_returned_by_service(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
    answer: str,
) -> None:
    llm = ScriptedLLM(
        [
            (
                "flight_list",
                {
                    "thought": "Найти доступные рейсы.",
                    "origin": "SVO",
                    "destination": "KZN",
                    "departure_date": "2026-10-10",
                },
            ),
            finish(answer),
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)

    response = client.post(
        "/chat",
        json={
            "user_id": "user-facts",
            "session_id": "session-facts-flight",
            "message": "Найди рейс из Москвы в Казань.",
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"].startswith("Не могу подтвердить")


def test_rejects_booking_id_not_returned_by_service(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    llm = ScriptedLLM(
        [
            ("user_bookings", {"thought": "Проверить бронирования."}),
            finish("Бронирование booking-999 отменено."),
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)

    response = client.post(
        "/chat",
        json={
            "user_id": "user-facts",
            "session_id": "session-facts-booking",
            "message": "Какой статус моей брони?",
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Бронирования не найдены."


def test_rejects_booking_status_that_conflicts_with_service(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    with TestClient(booking_app) as booking_client:
        created = booking_client.post(
            "/bookings",
            json={"user_id": "user-facts", "flight_id": "SU-100"},
        ).json()

    llm = ScriptedLLM(
        [
            ("user_bookings", {"thought": "Проверить статус брони."}),
            finish(f"Бронирование {created['booking_id']} отменено."),
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)

    response = client.post(
        "/chat",
        json={
            "user_id": "user-facts",
            "session_id": "session-facts-status",
            "message": "Какой статус моей брони?",
        },
    )

    assert response.status_code == 200
    assert created["booking_id"] in response.json()["answer"]
    assert "confirmed (подтверждено)" in response.json()["answer"]
    assert "cancelled" not in response.json()["answer"]


def test_searches_and_books_a_flight(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    llm = ScriptedLLM(
        [
            (
                "flight_list",
                {
                    "thought": "Найти рейс.",
                    "origin": "SVO",
                    "destination": "KZN",
                    "departure_date": "2026-10-10",
                    "direct_only": True,
                },
            ),
            (
                "create_booking",
                {"thought": "Забронировать выбранный рейс.", "flight_id": "SU-100"},
            ),
            finish("Готово"),
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)

    response = client.post(
        "/chat",
        json={
            "user_id": "user-booking",
            "session_id": "session-booking",
            "message": (
                "Найди и забронируй прямой рейс в Казань на 2026-10-10."
            ),
        },
    )
    with TestClient(booking_app) as booking_client:
        bookings = booking_client.get("/users/user-booking/bookings").json()

    assert response.status_code == 200
    assert len(bookings) == 1
    assert bookings[0]["booking_id"] in response.json()["answer"]
    assert bookings[0]["flight_id"] == "SU-100"
    assert bookings[0]["status"] == "confirmed"
    assert "confirmed (подтверждено)" in response.json()["answer"]


def test_bare_buy_command_books_selected_flight_and_lists_booking(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    llm = ScriptedLLM(
        [
            (
                "flight_list",
                {
                    "thought": "Найти рейсы на явно указанную дату.",
                    "origin": "SVO",
                    "destination": "KZN",
                    "departure_date": "2026-10-10",
                    "direct_only": True,
                },
            ),
            finish("Какой рейс вы хотели бы выбрать?"),
            finish("Вы выбрали рейс."),
            (
                "create_booking",
                {"thought": "Пользователь попросил купить выбранный рейс.", "flight_id": "SU-100"},
            ),
            finish("Готово"),
            ("user_bookings", {"thought": "Показать актуальные бронирования."}),
            finish("У вас нет активных бронирований."),
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)
    user_id = "user-buy-selected-flight"
    session_id = "session-buy-selected-flight"

    search = client.post(
        "/chat",
        json={
            "user_id": user_id,
            "session_id": session_id,
            "message": "Найди рейс из SVO в KZN на 2026-10-10, только прямой.",
        },
    )
    select = client.post(
        "/chat",
        json={
            "user_id": user_id,
            "session_id": session_id,
            "message": "SU-100",
        },
    )
    purchase = client.post(
        "/chat",
        json={"user_id": user_id, "session_id": session_id, "message": "купить"},
    )
    bookings = client.post(
        "/chat",
        json={
            "user_id": user_id,
            "session_id": session_id,
            "message": "покажи список бронирований",
        },
    )

    assert search.status_code == select.status_code == purchase.status_code == 200
    assert bookings.status_code == 200
    booking_id = "booking-001"
    assert booking_id in purchase.json()["answer"]
    assert "confirmed (подтверждено)" in purchase.json()["answer"]
    assert booking_id in bookings.json()["answer"]
    assert "SU-100" in bookings.json()["answer"]
    assert "confirmed (подтверждено)" in bookings.json()["answer"]


def test_yes_after_booking_offer_creates_booking_from_service_result(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    llm = ScriptedLLM(
        [
            (
                "flight_list",
                {
                    "thought": "Найти подходящий рейс.",
                    "origin": "SVO",
                    "destination": "KZN",
                    "departure_date": "2026-10-10",
                    "direct_only": True,
                },
            ),
            finish(
                "Хотите ли вы забронировать этот рейс? "
                "Пожалуйста, подтвердите согласие."
            ),
            (
                "create_booking",
                {"thought": "Пользователь подтвердил бронирование.", "flight_id": "SU-100"},
            ),
            finish(
                "Бронирование SU-100 успешно создано, цена 7500 рублей, "
                "номер booking-999999."
            ),
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)
    user_id = "user-yes-booking-offer"
    session_id = "session-yes-booking-offer"

    offer = client.post(
        "/chat",
        json={
            "user_id": user_id,
            "session_id": session_id,
            "message": "Найди рейс из SVO в KZN на 2026-10-10, только прямой.",
        },
    )
    confirmation = client.post(
        "/chat",
        json={
            "user_id": user_id,
            "session_id": session_id,
            "message": "да",
        },
    )
    with TestClient(booking_app) as booking_client:
        bookings = booking_client.get(f"/users/{user_id}/bookings").json()

    assert offer.status_code == confirmation.status_code == 200
    assert len(bookings) == 1
    assert bookings[0]["booking_id"] in confirmation.json()["answer"]
    assert "booking-999999" not in confirmation.json()["answer"]
    assert "SU-100" in confirmation.json()["answer"]
    assert "confirmed (подтверждено)" in confirmation.json()["answer"]
    assert "7500" not in confirmation.json()["answer"]


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("купить", True),
        ("куплю", True),
        ("покупаю билет", True),
        ("не хочу купить", False),
        ("не надо бронировать", False),
    ],
)
def test_recognizes_explicit_booking_confirmation(
    message: str,
    expected: bool,
) -> None:
    assert explicitly_requests_booking(message) is expected


def test_affirmative_booking_confirmation_requires_a_booking_offer() -> None:
    history = [
        {"role": "assistant", "content": "Хотите ли вы забронировать этот рейс?"},
    ]
    unrelated_history = [
        {"role": "assistant", "content": "Какой рейс вы выберете?"},
    ]

    assert confirms_booking_offer("да", history)
    assert not confirms_booking_offer("да", unrelated_history)


def test_does_not_confirm_booking_without_service_result(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    llm = ScriptedLLM([finish("Готово, бронирование создано.")])
    client = chat_client(monkeypatch, booking_app, llm)

    response = client.post(
        "/chat",
        json={
            "user_id": "user-unconfirmed-booking",
            "session_id": "session-unconfirmed-booking",
            "message": "Забронируй рейс SU-100 на 2026-10-10.",
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"].startswith("Не могу подтвердить")


def test_replaces_non_russian_characters_in_model_answer(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    llm = ScriptedLLM([finish("Какой рейс вы会选择?")])
    client = chat_client(monkeypatch, booking_app, llm)

    response = client.post(
        "/chat",
        json={
            "user_id": "user-russian-answer",
            "session_id": "session-russian-answer",
            "message": "Подскажи, пожалуйста.",
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == (
        "Извините, не удалось сформулировать ответ по-русски. "
        "Повторите, пожалуйста, запрос."
    )
    assert not any("\u4e00" <= character <= "\u9fff" for character in response.json()["answer"])


def test_existing_booking_does_not_authorize_claiming_a_new_booking(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    user_id = "user-existing-booking"
    with TestClient(booking_app) as booking_client:
        existing = booking_client.post(
            "/bookings",
            json={"user_id": user_id, "flight_id": "SU-100"},
        )
    assert existing.status_code == 201

    llm = ScriptedLLM(
        [
            ("user_bookings", {"thought": "Проверить бронирования."}),
            finish("Бронирование успешно создано."),
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)
    response = client.post(
        "/chat",
        json={
            "user_id": user_id,
            "session_id": "session-existing-booking",
            "message": "Покажи мои бронирования.",
        },
    )

    assert response.status_code == 200
    assert existing.json()["booking_id"] in response.json()["answer"]
    assert "confirmed (подтверждено)" in response.json()["answer"]
    assert "создано" not in response.json()["answer"].casefold()


def test_does_not_search_using_a_date_not_given_by_the_user(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    requests: list[httpx.Request] = []

    def unexpected_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500, request=request)

    llm = ScriptedLLM(
        [
            (
                "flight_list",
                {
                    "thought": "Найти рейс.",
                    "origin": "SVO",
                    "destination": "KZN",
                    "departure_date": "2023-11-05",
                },
            ),
            finish("Уточните, пожалуйста, дату вылета."),
        ]
    )
    client = chat_client(
        monkeypatch,
        booking_app,
        llm,
        booking_handler=unexpected_request,
    )

    response = client.post(
        "/chat",
        json={
            "user_id": "user-date-required",
            "session_id": "session-date-required",
            "message": "Найди рейс из Шереметьево в Казань.",
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Уточните, пожалуйста, дату вылета."
    assert requests == []


def test_date_clarification_does_not_authorize_booking(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    requests: list[httpx.Request] = []

    def booking_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET" and request.url.path == "/flights":
            return httpx.Response(
                200,
                request=request,
                json=[
                    {
                        "flight_id": "SU-100",
                        "origin": "SVO",
                        "destination": "KZN",
                        "departure_at": "2026-10-10T09:00:00+03:00",
                        "arrival_at": "2026-10-10T10:35:00+03:00",
                        "direct": True,
                        "price": 7500,
                        "currency": "RUB",
                        "seats_available": 8,
                    }
                ],
            )
        return httpx.Response(500, request=request)

    llm = ScriptedLLM(
        [
            (
                "flight_list",
                {
                    "thought": "Найти рейс.",
                    "origin": "SVO",
                    "destination": "KZN",
                    "departure_date": "2023-11-05",
                },
            ),
            finish("Уточните, пожалуйста, дату вылета."),
            (
                "flight_list",
                {
                    "thought": "Найти рейс на уточнённую дату.",
                    "origin": "SVO",
                    "destination": "KZN",
                    "departure_date": "2026-10-10",
                    "direct_only": True,
                },
            ),
            (
                "create_booking",
                {"thought": "Забронировать найденный рейс.", "flight_id": "SU-100"},
            ),
            finish("Найден прямой рейс SU-100."),
        ]
    )
    client = chat_client(
        monkeypatch,
        booking_app,
        llm,
        booking_handler=booking_handler,
    )

    initial = client.post(
        "/chat",
        json={
            "user_id": "user-no-implicit-booking",
            "session_id": "session-no-implicit-booking",
            "message": "Найди рейс из Шереметьево в Казань.",
        },
    )
    clarified = client.post(
        "/chat",
        json={
            "user_id": "user-no-implicit-booking",
            "session_id": "session-no-implicit-booking",
            "message": "10 октября 2026 года, только прямой.",
        },
    )

    assert initial.status_code == clarified.status_code == 200
    assert clarified.json()["answer"] == "Найден прямой рейс SU-100."
    assert [request.method for request in requests] == ["GET"]


def test_chat_rejects_duplicate_active_booking(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    user_id = "user-duplicate"
    with TestClient(booking_app) as booking_client:
        first_booking = booking_client.post(
            "/bookings",
            json={"user_id": user_id, "flight_id": "SU-100"},
        )
        assert first_booking.status_code == 201

    llm = ScriptedLLM(
        [
            (
                "create_booking",
                {"thought": "Забронировать выбранный рейс.", "flight_id": "SU-100"},
            )
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)

    response = client.post(
        "/chat",
        json={
            "user_id": user_id,
            "session_id": "session-duplicate",
            "message": "Забронируй рейс SU-100.",
        },
    )

    assert response.status_code == 409
    assert "уже есть активное бронирование" in response.json()["detail"]
    with TestClient(booking_app) as booking_client:
        bookings = booking_client.get(f"/users/{user_id}/bookings").json()
    assert len(bookings) == 1


def test_booking_service_rejects_concurrent_duplicate_requests() -> None:
    booking_app = create_booking_app()
    user_id = "user-concurrent-duplicate"

    async def create_duplicate_requests() -> tuple[list[int], int]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=booking_app),
            base_url="http://booking-service",
        ) as booking_client:
            responses = await asyncio.gather(
                booking_client.post(
                    "/bookings",
                    json={"user_id": user_id, "flight_id": "SU-100"},
                ),
                booking_client.post(
                    "/bookings",
                    json={"user_id": user_id, "flight_id": "SU-100"},
                ),
            )
            bookings = await booking_client.get(
                f"/users/{user_id}/bookings"
            )
        return [response.status_code for response in responses], len(bookings.json())

    statuses, booking_count = asyncio.run(create_duplicate_requests())

    assert sorted(statuses) == [201, 409]
    assert booking_count == 1


@pytest.mark.parametrize(
    ("tool_name", "arguments", "question"),
    [
        (
            "flight_list",
            {
                "thought": "Найти рейс.",
                "origin": "SVO",
                "destination": "KZN",
            },
            "дату вылета",
        ),
        (
            "create_booking",
            {"thought": "Создать бронирование."},
            "выбранный рейс",
        ),
        (
            "cancel_booking",
            {"thought": "Отменить бронирование."},
            "номер бронирования",
        ),
    ],
)
def test_asks_for_missing_tool_data_before_calling_booking_service(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
    tool_name: str,
    arguments: dict[str, Any],
    question: str,
) -> None:
    requests: list[httpx.Request] = []

    def unexpected_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500, request=request)

    def ask_for_missing_data(
        messages: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        assert "Не хватает данных" in messages[-1]["content"]
        return finish(f"Уточните, пожалуйста, {question}.")

    llm = ScriptedLLM(
        [
            (tool_name, arguments),
            ask_for_missing_data,
        ]
    )
    client = chat_client(
        monkeypatch,
        booking_app,
        llm,
        booking_handler=unexpected_request,
    )

    response = client.post(
        "/chat",
        json={
            "user_id": "user-missing",
            "session_id": f"session-missing-{tool_name}",
            "message": "Выполни операцию.",
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == f"Уточните, пожалуйста, {question}."
    assert requests == []
    assert "Ничего не додумывай" in llm.messages_seen[0][0]["content"]


def test_shows_only_current_users_bookings(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    with TestClient(booking_app) as booking_client:
        own_booking = booking_client.post(
            "/bookings",
            json={"user_id": "user-list", "flight_id": "SU-100"},
        ).json()
        cancelled_booking = booking_client.post(
            "/bookings",
            json={"user_id": "user-list", "flight_id": "S7-210"},
        ).json()
        booking_client.delete(
            f"/bookings/{cancelled_booking['booking_id']}",
            params={"user_id": "user-list"},
        )
        other_booking = booking_client.post(
            "/bookings",
            json={"user_id": "user-other", "flight_id": "SU-100"},
        ).json()

    llm = ScriptedLLM(
        [
            ("user_bookings", {"thought": "Показать бронирования пользователя."}),
            finish("Готово"),
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)

    response = client.post(
        "/chat",
        json={
            "user_id": "user-list",
            "session_id": "session-list",
            "message": "Покажи мои бронирования.",
        },
    )

    assert response.status_code == 200
    answer = response.json()["answer"]
    assert own_booking["booking_id"] in answer
    assert own_booking["flight_id"] in answer
    assert "confirmed (подтверждено)" in answer
    assert cancelled_booking["booking_id"] in answer
    assert "cancelled (отменено)" in answer
    assert other_booking["booking_id"] not in answer


def test_views_and_cancels_a_booking(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    with TestClient(booking_app) as booking_client:
        created = booking_client.post(
            "/bookings",
            json={"user_id": "user-cancel", "flight_id": "SU-100"},
        )
    booking_id = created.json()["booking_id"]

    llm = ScriptedLLM(
        [
            ("user_bookings", {"thought": "Показать бронирования."}),
            (
                "cancel_booking",
                {"thought": "Отменить бронирование.", "booking_id": booking_id},
            ),
            finish("Готово"),
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)

    response = client.post(
        "/chat",
        json={
            "user_id": "user-cancel",
            "session_id": "session-cancel",
            "message": "Покажи и отмени бронирование.",
        },
    )
    with TestClient(booking_app) as booking_client:
        bookings = booking_client.get("/users/user-cancel/bookings").json()

    assert response.status_code == 200
    assert booking_id in response.json()["answer"]
    assert "cancelled (отменено)" in response.json()["answer"]
    assert bookings[0]["status"] == "cancelled"


def test_preserves_preferences_across_sessions_for_same_user(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    def answer_using_preference(
        messages: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        history_text = " ".join(message.get("content") or "" for message in messages)
        preference = (
            "Учту предпочтение: только прямые рейсы."
            if '"direct_only": true' in history_text
            else "Предпочтение не найдено."
        )
        return finish(preference)

    llm = ScriptedLLM(
        [
            finish("Запомнил, что вы предпочитаете прямые рейсы."),
            answer_using_preference,
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)

    first = client.post(
        "/chat",
        json={
            "user_id": "user-pref",
            "session_id": "session-pref",
            "message": "Предпочитаю прямые рейсы.",
        },
    )
    second = client.post(
        "/chat",
        json={
            "user_id": "user-pref",
            "session_id": "session-pref-followup",
            "message": "Подбери мне рейс.",
        },
    )

    assert first.status_code == second.status_code == 200
    assert second.json()["answer"] == "Учту предпочтение: только прямые рейсы."
    assert '"direct_only": true' in llm.messages_seen[1][-1]["content"]
    assert "Предпочитаю прямые рейсы" not in llm.messages_seen[1][-1]["content"]


def test_applies_saved_flight_preferences_in_new_session(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    def finish_with_flight_count(
        messages: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        flights = json.loads(messages[-1]["content"])["flights"]
        return finish(f"Найдено рейсов: {len(flights)}")

    llm = ScriptedLLM(
        [
            finish("Сохраню ваши предпочтения."),
            (
                "flight_list",
                {
                    "thought": "Найти подходящие рейсы.",
                    "origin": "SVO",
                    "destination": "KZN",
                    "departure_date": "2026-10-10",
                    "direct_only": False,
                },
            ),
            finish_with_flight_count,
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)

    saved = client.post(
        "/chat",
        json={
            "user_id": "user-preference-application",
            "session_id": "session-preference-save",
            "message": "Предпочитаю только прямые рейсы с бюджетом до 8000 рублей.",
        },
    )
    searched = client.post(
        "/chat",
        json={
            "user_id": "user-preference-application",
            "session_id": "session-preference-search",
            "message": "Найди рейсы из SVO в KZN на 2026-10-10.",
        },
    )
    flights = json.loads(llm.messages_seen[2][-1]["content"])["flights"]

    assert saved.status_code == searched.status_code == 200
    assert searched.json()["answer"] == f"Найдено рейсов: {len(flights)}"
    assert flights
    assert all(flight["direct"] for flight in flights)
    assert all(flight["price"] <= 8000 for flight in flights)


def test_updates_saved_preferences_when_user_changes_them(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    llm = ScriptedLLM(
        [
            finish("Предпочтения сохранены."),
            finish("Предпочтения обновлены."),
            finish("Буду учитывать обновлённые предпочтения."),
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)
    messages = [
        (
            "session-preference-initial",
            "Предпочитаю только прямые рейсы с бюджетом до 8000 рублей.",
        ),
        (
            "session-preference-update",
            "Теперь предпочитаю рейсы с пересадкой, бюджет до 9000 рублей.",
        ),
        ("session-preference-next", "Подбери рейс."),
    ]

    responses = [
        client.post(
            "/chat",
            json={
                "user_id": "user-preference-update",
                "session_id": session_id,
                "message": message,
            },
        )
        for session_id, message in messages
    ]

    assert all(response.status_code == 200 for response in responses)
    latest_context = llm.messages_seen[2][-1]["content"]
    assert '"direct_only": false' in latest_context
    assert '"max_budget": 9000' in latest_context


def test_falls_back_to_route_flights_and_warns_when_preferences_do_not_match(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    def finish_with_warning_summary(
        messages: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        result = json.loads(messages[-1]["content"])
        flights = result["flights"]
        warnings = result["warnings"]
        assert flights
        assert warnings
        return finish(
            f"Найдено {len(flights)} рейсов, "
            f"предупреждений о несоответствии предпочтениям: {len(warnings)}."
        )

    llm = ScriptedLLM(
        [
            finish("Сохраню предпочтения."),
            (
                "flight_list",
                {
                    "thought": "Сначала найти соответствующие предпочтениям рейсы.",
                    "origin": "SVO",
                    "destination": "KZN",
                    "departure_date": "2026-10-10",
                    "direct_only": False,
                },
            ),
            finish_with_warning_summary,
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)

    saved = client.post(
        "/chat",
        json={
            "user_id": "user-no-match",
            "session_id": "session-no-match-save",
            "message": (
                "Предпочитаю только прямые рейсы с бюджетом до 5000 рублей."
            ),
        },
    )
    response = client.post(
        "/chat",
        json={
            "user_id": "user-no-match",
            "session_id": "session-no-match-search",
            "message": "Найди рейсы из SVO в KZN на 2026-10-10.",
        },
    )
    result = json.loads(llm.messages_seen[2][-1]["content"])

    assert saved.status_code == response.status_code == 200
    assert len(result["flights"]) > 0
    assert len(result["warnings"]) > 0
    assert all(
        warning["flight_id"] in {
            flight["flight_id"] for flight in result["flights"]
        }
        for warning in result["warnings"]
    )
    warning_messages = [warning["message"] for warning in result["warnings"]]
    assert any("превышает бюджет" in message for message in warning_messages)
    assert any("включает пересадку" in message for message in warning_messages)
    assert "Найдено" in response.json()["answer"]
    assert "Доступные варианты по данным сервиса бронирований:" in response.json()["answer"]
    assert "Предупреждения о предпочтениях:" in response.json()["answer"]


def test_current_connection_request_overrides_saved_direct_preference(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    llm = ScriptedLLM(
        [
            finish("Сохраню предпочтение прямых рейсов."),
            (
                "flight_list",
                {
                    "thought": "Найти рейсы с пересадкой по явному запросу.",
                    "origin": "SVO",
                    "destination": "KZN",
                    "departure_date": "2026-10-10",
                    "direct_only": True,
                },
            ),
            finish("Нашёл рейсы с пересадкой."),
        ]
    )
    client = chat_client(monkeypatch, booking_app, llm)

    saved = client.post(
        "/chat",
        json={
            "user_id": "user-override",
            "session_id": "session-override-save",
            "message": "Предпочитаю только прямые рейсы.",
        },
    )
    response = client.post(
        "/chat",
        json={
            "user_id": "user-override",
            "session_id": "session-override-search",
            "message": (
                "Найди рейсы из SVO в KZN на 2026-10-10 с пересадкой."
            ),
        },
    )
    result = json.loads(llm.messages_seen[2][-1]["content"])

    assert saved.status_code == response.status_code == 200
    assert result["flights"]
    assert all(not flight["direct"] for flight in result["flights"])


def test_isolates_users_and_sessions() -> None:
    def echo_latest_user(
        messages: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        latest = next(item["content"] for item in reversed(messages) if item["role"] == "user")
        return finish(latest)

    class EchoLLM(ScriptedLLM):
        async def create_chat_completion(self, *, messages: list[dict[str, Any]], **kwargs: Any):
            self.messages_seen.append(messages)
            name, arguments = echo_latest_user(messages)
            self.call_number += 1
            tool_call = SimpleNamespace(
                id=f"echo-{self.call_number}",
                function=SimpleNamespace(
                    name=name,
                    arguments=json.dumps(arguments),
                ),
            )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=None, tool_calls=[tool_call])
                    )
                ]
            )

    llm = EchoLLM([])
    service = AgentChatService(
        SimpleReActAgent(llm, IsolatedSettings(openai_api_key="test-key"))
    )

    async def run_dialogues() -> None:
        await service.chat(
            "alice",
            "shared-session",
            "Предпочитаю только прямые рейсы ALICE_PRIVATE",
        )
        await service.chat("bob", "shared-session", "BOB_PRIVATE")
        await service.chat("alice", "other-session", "ALICE_OTHER_SESSION")
        await service.chat("alice", "shared-session", "ALICE_CONTINUED")

    asyncio.run(run_dialogues())

    bob_context = llm.messages_seen[1]
    alice_other_context = llm.messages_seen[2]
    alice_continued_context = llm.messages_seen[3]
    assert all("ALICE_PRIVATE" not in str(message) for message in bob_context)
    assert all("direct_only" not in str(message) for message in bob_context)
    assert all("ALICE_PRIVATE" not in str(message) for message in alice_other_context)
    assert any('"direct_only": true' in str(message) for message in alice_other_context)
    assert any("ALICE_PRIVATE" in str(message) for message in alice_continued_context)


def test_runs_parallel_dialogues_without_mixing_context() -> None:
    class ParallelLLM(ScriptedLLM):
        def __init__(self) -> None:
            super().__init__([])
            self.started = 0
            self.active = 0
            self.max_active = 0
            self.both_started = asyncio.Event()

        async def create_chat_completion(
            self,
            *,
            messages: list[dict[str, Any]],
            **kwargs: Any,
        ) -> SimpleNamespace:
            self.messages_seen.append(messages)
            self.started += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            if self.started == 2:
                self.both_started.set()
            await asyncio.wait_for(self.both_started.wait(), timeout=2)
            self.active -= 1
            name, arguments = echo_latest_user(messages)
            self.call_number += 1
            tool_call = SimpleNamespace(
                id=f"parallel-{self.call_number}",
                function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
            )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=None, tool_calls=[tool_call])
                    )
                ]
            )

    def echo_latest_user(
        messages: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        latest = next(item["content"] for item in reversed(messages) if item["role"] == "user")
        return finish(latest)

    llm = ParallelLLM()
    service = AgentChatService(
        SimpleReActAgent(llm, IsolatedSettings(openai_api_key="test-key"))
    )

    async def run_parallel() -> list[Any]:
        return await asyncio.gather(
            service.chat("user-a", "session-a", "CONTEXT_A"),
            service.chat("user-b", "session-b", "CONTEXT_B"),
        )

    results = asyncio.run(run_parallel())

    assert llm.max_active == 2
    assert "CONTEXT_A" in results[0].answer
    assert "CONTEXT_B" in results[1].answer
    assert all(
        not ("CONTEXT_A" in str(messages) and "CONTEXT_B" in str(messages))
        for messages in llm.messages_seen
    )


def test_reports_booking_service_error_without_real_llm(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    def unavailable(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "temporarily unavailable"})

    llm = ScriptedLLM(
        [("airport_list", {"thought": "Получить данные."})]
    )
    client = chat_client(
        monkeypatch,
        booking_app,
        llm,
        booking_handler=unavailable,
    )

    response = client.post(
        "/chat",
        json={
            "user_id": "user-error",
            "session_id": "session-error",
            "message": "Покажи аэропорты.",
        },
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Сервис бронирований временно недоступен (HTTP 503)."
    }
    assert len(llm.messages_seen) == 1
    metrics_text = client.get("/metrics").text
    assert 'booking_service_errors_total{error_type="http_5xx"}' in metrics_text


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("user_id", "пользователь"),
        ("session_id", "x" * 65),
        ("message", ""),
    ],
)
def test_invalid_chat_request_returns_descriptive_422(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: str,
) -> None:
    monkeypatch.setitem(
        app.dependency_overrides,
        get_agent_chat_service,
        lambda: None,
    )
    payload = {
        "user_id": "user-42",
        "session_id": "session-42",
        "message": "Привет",
    }
    payload[field] = value

    response = TestClient(app).post("/chat", json=payload)

    assert response.status_code == 422
    assert any(field in str(error["loc"]) for error in response.json()["detail"])


@pytest.mark.parametrize(
    ("service_detail", "expected_description"),
    [
        (
            "No seats available",
            "На выбранном рейсе нет свободных мест. Выберите другой рейс.",
        ),
        (
            "Unexpected upstream message",
            "Операцию нельзя выполнить из-за текущего состояния бронирования.",
        ),
    ],
)
def test_localizes_booking_service_4xx_errors(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
    service_detail: str,
    expected_description: str,
) -> None:
    def conflict(_: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={"detail": service_detail})

    llm = ScriptedLLM(
        [
            (
                "create_booking",
                {"thought": "Забронировать рейс.", "flight_id": "SU-100"},
            )
        ]
    )
    client = chat_client(
        monkeypatch,
        booking_app,
        llm,
        booking_handler=conflict,
    )

    response = client.post(
        "/chat",
        json={
            "user_id": "user-conflict",
            "session_id": "session-conflict",
            "message": "Забронируй рейс.",
        },
    )

    assert response.status_code == 409
    assert response.json() == {
        "detail": f"Ошибка сервиса бронирований: {expected_description}"
    }
    assert service_detail not in response.json()["detail"]


def test_rate_limits_agent_chat(
    monkeypatch: pytest.MonkeyPatch,
    booking_app: Any,
) -> None:
    from src.settings import get_settings

    monkeypatch.setenv("CHAT_RATE_LIMIT", "1/minute")
    get_settings.cache_clear()
    get_limiter().reset()
    llm = ScriptedLLM([finish("Первый ответ."), finish("Второй ответ.")])
    client = chat_client(monkeypatch, booking_app, llm)
    payload = {
        "user_id": "user-limit",
        "session_id": "session-limit",
        "message": "Привет.",
    }

    first = client.post("/chat", json=payload)
    second = client.post("/chat", json=payload)

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.headers["Retry-After"] == "60"
    assert len(llm.messages_seen) == 1
