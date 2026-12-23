import asyncio
import time
from dataclasses import dataclass
from statistics import median, quantiles

import httpx


BASE_URL = "http://localhost:8000"
REQUESTS_COUNT = 20
QUESTIONS = [
    "Как включить двухфакторную аутентификацию?",
    "Сколько хранится резервная копия базы данных?",
    "Когда договор вступает в силу?",
    "Почему сократились операционные расходы?",
    "Как передаётся токен авторизации при обращении к API?",
]


@dataclass
class RequestResult:
    latency_ms: float
    status_code: int


async def measure_request(
    client: httpx.AsyncClient,
    question: str,
) -> RequestResult:
    started_at = time.perf_counter()
    try:
        response = await client.post(
            "/rag/query",
            json={"question": question},
        )
        status_code = response.status_code
    except httpx.HTTPError:
        status_code = 0

    latency_ms = (time.perf_counter() - started_at) * 1000
    return RequestResult(latency_ms, status_code)


def print_results(
    results: list[RequestResult],
    total_s: float,
) -> None:
    latencies = [result.latency_ms for result in results]
    successful = sum(result.status_code == 200 for result in results)
    p50 = median(latencies)
    p95 = quantiles(latencies, n=100, method="inclusive")[94]

    rows = [
        ("Запросы", str(len(results)), "20"),
        ("Успешные ответы", str(successful), "20"),
        ("Latency p50, мс", f"{p50:.2f}", "—"),
        ("Latency p95, мс", f"{p95:.2f}", "—"),
        ("Общее время, с", f"{total_s:.2f}", "—"),
    ]

    print(f"{'Метрика':<25} {'Значение':>12} {'Ожидание':>12}")
    for metric, value, expected in rows:
        print(f"{metric:<25} {value:>12} {expected:>12}")

    if successful != REQUESTS_COUNT:
        raise SystemExit("Не все запросы завершились успешно")


async def main() -> None:
    questions = [
        QUESTIONS[index % len(QUESTIONS)]
        for index in range(REQUESTS_COUNT)
    ]
    timeout = httpx.Timeout(300.0)
    limits = httpx.Limits(max_connections=REQUESTS_COUNT)

    async with httpx.AsyncClient(
        base_url=BASE_URL,
        timeout=timeout,
        limits=limits,
    ) as client:
        started_at = time.perf_counter()
        results = await asyncio.gather(
            *(
                measure_request(client, question)
                for question in questions
            )
        )
        total_s = time.perf_counter() - started_at

    print_results(results, total_s)


if __name__ == "__main__":
    asyncio.run(main())
    