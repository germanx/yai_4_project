import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest

from src.agents import SimpleReActAgent


def test_cancel_booking_sends_user_id_to_booking_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(204, request=request)

    async_client = httpx.AsyncClient

    def create_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(handle_request)
        return async_client(*args, **kwargs)

    monkeypatch.setattr("src.agents.httpx.AsyncClient", create_client)

    agent = SimpleReActAgent.__new__(SimpleReActAgent)
    agent._booking_service_url = "http://booking-service:8671"
    agent._user_bookings = AsyncMock(
        side_effect=[
            [{"booking_id": "booking-001", "status": "confirmed"}],
            [{"booking_id": "booking-001", "status": "cancelled"}],
        ]
    )

    result = asyncio.run(agent._cancel_booking("user-42", "booking-001"))

    assert result == {"booking_id": "booking-001", "status": "cancelled"}
    assert agent._user_bookings.await_count == 2
    assert len(requests) == 1
    assert requests[0].method == "DELETE"
    assert requests[0].url.params["user_id"] == "user-42"
