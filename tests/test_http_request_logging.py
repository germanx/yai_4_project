import asyncio
import json
from types import SimpleNamespace
from typing import Any

from src.http_request_logging import (
    HTTPRequestLoggingMiddleware,
    record_request_llm_usage,
    record_request_model,
)
from src.logging_config import uppercase_level


class CapturingLogger:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any], str]] = []

    def info(self, event: str, **fields: Any) -> None:
        self.events.append((event, fields, "INFO"))

    def warning(self, event: str, **fields: Any) -> None:
        self.events.append((event, fields, "WARNING"))

    def error(self, event: str, **fields: Any) -> None:
        self.events.append((event, fields, "ERROR"))


def test_logs_request_metadata_without_logging_secrets(
    monkeypatch: Any,
) -> None:
    logger = CapturingLogger()
    monkeypatch.setattr(
        "src.http_request_logging.structlog.get_logger",
        lambda _: logger,
    )

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope["route"] = SimpleNamespace(path="/llm/chat")
        record_request_model("sk-super-secret-key")
        record_request_llm_usage(
            "sk-super-secret-key",
            input_tokens=312,
            output_tokens=84,
            total_tokens=396,
        )
        record_request_llm_usage(
            "sk-super-secret-key",
            input_tokens=10,
            output_tokens=2,
            total_tokens=12,
        )
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": b"",
                "more_body": False,
            }
        )

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/llm/chat",
        "query_string": b"api_key=hidden-secret",
        "state": {},
    }

    async def run_middleware() -> None:
        await HTTPRequestLoggingMiddleware(app)(
            scope,
            lambda: asyncio.sleep(0),
            lambda _: asyncio.sleep(0),
        )

    asyncio.run(run_middleware())

    event, fields, level = logger.events[0]
    assert event == "http_request_completed"
    assert level == "INFO"
    assert fields["method"] == "POST"
    assert fields["route"] == "/llm/chat"
    assert fields["status_code"] == 200
    assert isinstance(fields["duration_ms"], float)
    assert fields["model"] == "[redacted]"
    assert fields["tokens"] == {"input": 322, "output": 86, "total": 408}
    assert fields["error_category"] is None
    assert fields["error_message"] is None
    assert "timestamp" not in fields
    assert "sk-super-secret-key" not in json.dumps(fields)
    assert "hidden-secret" not in json.dumps(fields)


def test_rate_limit_response_is_logged_as_a_safe_error(
    monkeypatch: Any,
) -> None:
    logger = CapturingLogger()
    monkeypatch.setattr(
        "src.http_request_logging.structlog.get_logger",
        lambda _: logger,
    )

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope["route"] = SimpleNamespace(path="/chat")
        await send(
            {
                "type": "http.response.start",
                "status": 429,
                "headers": [],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": b"",
                "more_body": False,
            }
        )

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/chat",
        "query_string": b"",
        "state": {},
    }

    async def run_middleware() -> None:
        await HTTPRequestLoggingMiddleware(app)(
            scope,
            lambda: asyncio.sleep(0),
            lambda _: asyncio.sleep(0),
        )

    asyncio.run(run_middleware())

    event, fields, level = logger.events[0]
    assert event == "http_request_completed"
    assert level == "WARNING"
    assert fields["status_code"] == 429
    assert fields["error_category"] == "rate_limit"
    assert fields["error_message"] == "Request rate limit exceeded"


def test_structured_log_level_is_uppercase() -> None:
    result = uppercase_level(None, "", {"level": "info"})

    assert result["level"] == "INFO"
