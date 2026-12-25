from collections.abc import Callable
from threading import Lock

from prometheus_client import Counter, Gauge, Histogram
from prometheus_fastapi_instrumentator.metrics import Info

REQUEST_LATENCY = Histogram(
    "ai_request_latency_seconds",
    "AI service request latency in seconds",
    labelnames=("endpoint",),
    buckets=(0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0),
)
REQUEST_MAX_LATENCY = Gauge(
    "ai_request_max_latency_seconds",
    "Longest observed AI service HTTP request duration since process start",
    labelnames=("endpoint",),
)
_request_max_latency_lock = Lock()
_request_max_latency_by_endpoint: dict[str, float] = {}

TOKEN_USAGE = Counter(
    "llm_token_usage_total",
    "Total number of tokens used by LLM requests",
    labelnames=("model", "endpoint"),
)
LLM_REQUESTS = Counter(
    "ai_llm_requests_total",
    "LLM requests grouped by model and result",
    labelnames=("model", "result"),
)
LLM_REQUEST_LATENCY = Histogram(
    "ai_llm_request_duration_seconds",
    "LLM request duration in seconds",
    labelnames=("model",),
)
LLM_TOKEN_USAGE = Counter(
    "ai_llm_token_usage_total",
    "Total tokens reported by LLM responses, grouped by model",
    labelnames=("model",),
)
AGENT_TOOL_CALLS = Counter(
    "ai_agent_tool_calls_total",
    "Agent tool calls grouped by tool and result",
    labelnames=("tool", "result"),
)
AGENT_TOOL_LATENCY = Histogram(
    "ai_agent_tool_duration_seconds",
    "Agent tool execution duration in seconds",
    labelnames=("tool",),
)
BOOKING_SERVICE_REQUESTS = Counter(
    "ai_booking_service_requests_total",
    "Requests to the internal booking service grouped by operation and status",
    labelnames=("operation", "status"),
)
BOOKING_SERVICE_LATENCY = Histogram(
    "ai_booking_service_request_duration_seconds",
    "Internal booking service request duration in seconds",
    labelnames=("operation",),
)
AGENT_TOOL_CALLS_REQUIRED = Counter(
    "agent_tool_calls_total",
    "Agent tool calls grouped by tool",
    labelnames=("tool",),
)
BOOKING_SERVICE_ERRORS = Counter(
    "booking_service_errors_total",
    "Booking service errors grouped by error type",
    labelnames=("error_type",),
)


def observe_llm_request(model: str, result: str, duration: float) -> None:
    LLM_REQUESTS.labels(model=model, result=result).inc()
    LLM_REQUEST_LATENCY.labels(model=model).observe(duration)


def observe_llm_tokens(
    model: str,
    total_tokens: int,
    endpoint: str = "unknown",
) -> None:
    if total_tokens > 0:
        TOKEN_USAGE.labels(model=model, endpoint=endpoint).inc(total_tokens)
        LLM_TOKEN_USAGE.labels(model=model).inc(total_tokens)


def observe_agent_tool(tool: str, result: str, duration: float) -> None:
    AGENT_TOOL_CALLS_REQUIRED.labels(tool=tool).inc()
    AGENT_TOOL_CALLS.labels(tool=tool, result=result).inc()
    AGENT_TOOL_LATENCY.labels(tool=tool).observe(duration)


def observe_booking_service_request(
    operation: str,
    status: str,
    duration: float,
) -> None:
    BOOKING_SERVICE_REQUESTS.labels(
        operation=operation,
        status=status,
    ).inc()
    BOOKING_SERVICE_LATENCY.labels(operation=operation).observe(duration)


def observe_booking_service_error(error_type: str) -> None:
    BOOKING_SERVICE_ERRORS.labels(error_type=error_type).inc()


def observe_ai_metrics() -> Callable[[Info], None]:
    def instrumentation(info: Info) -> None:
        endpoint = info.modified_handler
        duration = info.modified_duration
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)
        with _request_max_latency_lock:
            max_duration = max(
                _request_max_latency_by_endpoint.get(endpoint, 0.0),
                duration,
            )
            _request_max_latency_by_endpoint[endpoint] = max_duration
            REQUEST_MAX_LATENCY.labels(endpoint=endpoint).set(max_duration)

    return instrumentation
