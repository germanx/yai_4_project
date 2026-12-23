import asyncio
import time
from dataclasses import dataclass
from statistics import mean

import httpx


BASE_URL = "http://localhost:8000"
REQUESTS_COUNT = 10


@dataclass
class BenchmarkResult:
    mode: str
    total_s: float
    average_ms: float
    maximum_ms: float
    throughput: float


def build_payload() -> dict:
    return {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Ответь одним предложением: зачем нужен батчинг?"
                ),
            }
        ],
        "temperature": 0.1,
        "max_tokens": 80,
    }


async def measure_request(client: httpx.AsyncClient, path: str) -> float:
    started_at = time.perf_counter()
    response = await client.post(path, json=build_payload())
    response.raise_for_status()
    return (time.perf_counter() - started_at) * 1000


def summarize(
    mode: str,
    latencies: list[float],
    total_s: float,
) -> BenchmarkResult:
    return BenchmarkResult(
        mode=mode,
        total_s=total_s,
        average_ms=mean(latencies),
        maximum_ms=max(latencies),
        throughput=len(latencies) / total_s,
    )


async def benchmark_sequential(
    client: httpx.AsyncClient,
) -> BenchmarkResult:
    started_at = time.perf_counter()
    latencies: list[float] = []

    for _ in range(REQUESTS_COUNT):
        latency = await measure_request(client, "/chat")
        latencies.append(latency)

    total_s = time.perf_counter() - started_at
    return summarize("sequential", latencies, total_s)


async def benchmark_parallel(
    client: httpx.AsyncClient,
    path: str,
    mode: str,
) -> BenchmarkResult:
    """Измеряет параллельные запросы к выбранному эндпоинту.

    path — путь к эндпоинту, mode — название режима в итоговой таблице.
    """
    started_at = time.perf_counter()
    latencies = await asyncio.gather(
        *[
            measure_request(client, path)
            for _ in range(REQUESTS_COUNT)
        ]
    )
    total_s = time.perf_counter() - started_at
    return summarize(mode, latencies, total_s)


def print_results(results: list[BenchmarkResult]) -> None:
    print(
        f"{'Mode':<12} {'Total, s':>10} {'Avg, ms':>10} "
        f"{'Max, ms':>10} {'Req/s':>10}"
    )

    for result in results:
        print(
            f"{result.mode:<12} {result.total_s:>10.2f} "
            f"{result.average_ms:>10.2f} {result.maximum_ms:>10.2f} "
            f"{result.throughput:>10.2f}"
        )


async def main() -> None:
    timeout = httpx.Timeout(120.0)

    async with httpx.AsyncClient(
        base_url=BASE_URL,
        timeout=timeout,
    ) as client:
        results = [
            await benchmark_sequential(client),
            await benchmark_parallel(client, "/chat", "parallel"),
            await benchmark_parallel(client, "/chat/batch", "batch"),
        ]

    print_results(results)


if __name__ == "__main__":
    asyncio.run(main())
    