from collections.abc import Callable

from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator.metrics import Info
from qdrant_client.http import model

REQUEST_LATENCY = Histogram(
    "ai_request_latency_seconds",
    "AI service request latency in seconds",
    labelnames=("endpoint",),
    buckets=(0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0),
)

TOKEN_USAGE = Counter(
    "llm_token_usage_total",
    "Total number of tokens used by LLM requests",
    labelnames=("model", "endpoint"),
)


def observe_ai_metrics() -> Callable[[Info], None]:
    def instrumentation(info: Info) -> None:
        endpoint = info.modified_handler
        duration = info.modified_duration
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)

        model = getattr(info.request.state, "model", None)
        total_tokens = getattr(
            info.request.state,
            "total_tokens",
            None,
        )

        data_is_unavailable = model is None or total_tokens is None
        if data_is_unavailable:
            return

        TOKEN_USAGE.labels(
            model=model,
            endpoint=endpoint,
        ).inc(total_tokens)

    return instrumentation
