from contextvars import ContextVar, Token
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send


@dataclass
class RequestLogContext:
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    error_category: str | None = None
    error_message: str | None = None

    def record_model(self, model: str | None) -> None:
        if not model:
            return
        if self.model is None or self.model == model:
            self.model = model
        else:
            self.model = "multiple"

    def record_usage(
        self,
        model: str,
        input_tokens: int | None,
        output_tokens: int | None,
        total_tokens: int | None,
    ) -> None:
        self.record_model(model)
        self.input_tokens = _add_tokens(self.input_tokens, input_tokens)
        self.output_tokens = _add_tokens(self.output_tokens, output_tokens)
        self.total_tokens = _add_tokens(self.total_tokens, total_tokens)

    def record_error(self, category: str, message: str) -> None:
        self.error_category = category
        self.error_message = message


def _add_tokens(current: int | None, value: int | None) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return (current or 0) + value
    return current


_current_request_context: ContextVar[RequestLogContext | None] = ContextVar(
    "current_http_request_log_context",
    default=None,
)


def set_request_log_context(
    context: RequestLogContext,
) -> Token[RequestLogContext | None]:
    return _current_request_context.set(context)


def reset_request_log_context(
    token: Token[RequestLogContext | None],
) -> None:
    _current_request_context.reset(token)


def record_request_model(model: str | None) -> None:
    context = _current_request_context.get()
    if context is not None:
        context.record_model(model)


def record_request_llm_usage(
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    total_tokens: int | None,
) -> None:
    context = _current_request_context.get()
    if context is not None:
        context.record_usage(model, input_tokens, output_tokens, total_tokens)


def record_request_error(category: str, message: str) -> None:
    context = _current_request_context.get()
    if context is not None:
        context.record_error(category, message)


def _safe_model_name(model: str | None) -> str | None:
    if model is None:
        return None
    if (
        len(model) > 128
        or any(char.isspace() for char in model)
        or (
            len(model) >= 32
            and all(char.isalnum() or char in "_-" for char in model)
        )
    ):
        return "[redacted]"
    lowered = model.casefold()
    if any(
        marker in lowered
        for marker in (
            "sk-",
            "rk-",
            "pk-",
            "bearer",
            "api_key",
            "api-key",
            "apikey",
            "password",
            "credential",
            "secret",
            "token",
        )
    ) or "@" in model or "://" in model:
        return "[redacted]"
    return model


def _error_for_status(status_code: int) -> tuple[str | None, str | None]:
    if status_code == 429:
        return "rate_limit", "Request rate limit exceeded"
    if 400 <= status_code < 500:
        return "client_error", f"HTTP {status_code} response"
    if status_code >= 500:
        return "server_error", f"HTTP {status_code} response"
    return None, None


class HTTPRequestLoggingMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.logger = structlog.get_logger("http")

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        context = RequestLogContext()
        scope.setdefault("state", {})["request_log_context"] = context
        context_token = set_request_log_context(context)
        started_at = perf_counter()
        status_code = 500

        async def capture_status(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, capture_status)
        except Exception:
            if context.error_category is None:
                context.record_error("internal_error", "Internal server error")
            raise
        finally:
            duration_ms = round((perf_counter() - started_at) * 1000, 2)
            route = scope.get("route")
            route_path = getattr(route, "path", None) or "/unmatched"
            error_category = context.error_category
            error_message = context.error_message
            if error_category is None:
                error_category, error_message = _error_for_status(status_code)

            fields: dict[str, Any] = {
                "method": scope["method"],
                "route": route_path,
                "status_code": status_code,
                "duration_ms": duration_ms,
                "model": _safe_model_name(context.model),
                "tokens": {
                    "input": context.input_tokens,
                    "output": context.output_tokens,
                    "total": context.total_tokens,
                },
                "error_category": error_category,
                "error_message": error_message,
            }
            log_method = (
                self.logger.error
                if status_code >= 500
                else self.logger.warning
                if status_code >= 400
                else self.logger.info
            )
            try:
                log_method("http_request_completed", **fields)
            finally:
                reset_request_log_context(context_token)
