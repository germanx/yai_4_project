from functools import lru_cache

from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from fastapi import Request
from fastapi.responses import JSONResponse
from prometheus_client import Counter

from src.settings import get_settings

RATE_LIMIT_REJECTIONS = Counter(
    "ai_rate_limit_rejections_total",
    "Requests rejected by the API rate limiter, grouped by endpoint",
    labelnames=("endpoint",),
)


@lru_cache
def get_limiter() -> Limiter:
    return Limiter(key_func=get_remote_address)


def get_chat_rate_limit() -> str:
    return get_settings().chat_rate_limit


def rate_limit_exceeded_handler(
    request: Request,
    exc: RateLimitExceeded,
) -> JSONResponse:
    retry_after = get_settings().rate_limit_retry_after
    route = request.scope.get("route")
    endpoint = getattr(route, "path", request.url.path)
    RATE_LIMIT_REJECTIONS.labels(endpoint=endpoint).inc()
    return JSONResponse(
        status_code=429,
        content={
            "detail": (
                f"Превышен лимит запросов. Повторите попытку через "
                f"{retry_after} секунд."
            ),
        },
        headers={"Retry-After": str(retry_after)},
    ) 
 