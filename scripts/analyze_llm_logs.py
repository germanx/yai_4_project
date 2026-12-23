import asyncio
import json
import math
from pathlib import Path
from typing import Any

import httpx


BASE_URL = "http://127.0.0.1:8000"
LOG_PATH = Path("logs/app.jsonl")
REQUESTS_PER_GROUP = 10

# Повторяем простой фрагмент, чтобы получить две устойчивые группы длины
PROMPT_PREFIX = "Reply with exactly OK. Ignore the following context:"
SHORT_PROMPT = PROMPT_PREFIX + " metric" * 90
LONG_PROMPT = PROMPT_PREFIX + " metric" * 490
REQUEST_PLAN = [
    item
    for _ in range(REQUESTS_PER_GROUP)
    for item in (
        ("about_100", SHORT_PROMPT),
        ("about_500", LONG_PROMPT),
    )
]


def percentile(values: list[float], percent: int) -> float:
    """Вычисляет перцентиль с линейной интерполяцией."""
    if not values:
        raise ValueError("Нельзя вычислить перцентиль пустой выборки")

    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return ordered[lower_index]

    weight = position - lower_index
    return (
        ordered[lower_index] * (1 - weight)
        + ordered[upper_index] * weight
    )


async def send_requests() -> list[int]:
    """Последовательно отправляет запросы двух размеров."""
    statuses: list[int] = []
    timeout = httpx.Timeout(300.0)
    
    temperature = 0
    max_tokens = 8


    async with httpx.AsyncClient(
        base_url=BASE_URL,
        timeout=timeout,
    ) as client:
        for _, prompt in REQUEST_PLAN:
            response = await client.post(
                "/chat",
                json={
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
            statuses.append(response.status_code)

    return statuses


def load_new_chat_records(
    log_path: Path,
) -> list[dict[str, Any]]:
    """Читает созданные текущим прогоном события endpoint `/chat`."""
    records: list[dict[str, Any]] = []

    with log_path.open("rb") as log_file:
        for raw_line in log_file:
            try:
                record = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

            if (
                record.get("event") == "http_request_completed"
                and record.get("endpoint") == "/chat"
            ):
                records.append(record)

    return records


def attach_prompt_groups(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Добавляет каждой записи целевую группу отправленного промпта."""
    if len(records) != len(REQUEST_PLAN):
        raise ValueError(
            f"Ожидалось {len(REQUEST_PLAN)} записей, получено {len(records)}"
        )

    for (group, _), record in zip(REQUEST_PLAN, records, strict=True):
        record["prompt_group"] = group
    return records


def numeric_values(
    records: list[dict[str, Any]],
    field: str,
) -> list[float]:
    """Извлекает доступные числовые значения поля."""
    return [
        float(record[field])
        for record in records
        if isinstance(record.get(field), int | float)
        and not isinstance(record.get(field), bool)
    ]


def print_summary(records: list[dict[str, Any]]) -> None:
    """Печатает сводные метрики и три самых медленных запроса."""
    successful = [
        record for record in records if record.get("status_code") == 200
    ]
    failed = len(records) - len(successful)
    if not successful:
        raise ValueError("В прогоне нет успешных запросов")

    required_fields = (
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "generation_speed",
    )
    for field in required_fields:
        if len(numeric_values(successful, field)) != len(successful):
            raise ValueError(
                f"Поле {field} отсутствует в части успешных запросов"
            )

    latencies = numeric_values(successful, "latency_ms")
    generation_speeds = numeric_values(successful, "generation_speed")

    print(f"Запросы: {len(records)}, успешные: {len(successful)}")
    print(f"Ошибки: {failed}")
    for percent in (50, 95, 99):
        value = percentile(latencies, percent)
        print(f"Latency p{percent}: {value:.2f} мс")

    prompt_tokens = numeric_values(successful, "prompt_tokens")
    completion_tokens = numeric_values(successful, "completion_tokens")
    total_tokens = numeric_values(successful, "total_tokens")
    print(f"Входные токены: {sum(prompt_tokens):.0f}")
    print(f"Выходные токены: {sum(completion_tokens):.0f}")
    print(f"Все токены: {sum(total_tokens):.0f}")

    if generation_speeds:
        median_speed = percentile(generation_speeds, 50)
        print(f"Generation speed p50: {median_speed:.2f} токенов/с")

    print("\nСравнение групп:")
    for group in ("about_100", "about_500"):
        group_records = [
            record
            for record in successful
            if record.get("prompt_group") == group
        ]
        group_prompt_tokens = numeric_values(
            group_records,
            "prompt_tokens",
        )
        group_latencies = numeric_values(group_records, "latency_ms")
        group_speeds = numeric_values(group_records, "generation_speed")
        average_prompt_tokens = sum(group_prompt_tokens) / len(
            group_prompt_tokens
        )
        print(
            f"{group}: "
            f"avg prompt tokens={average_prompt_tokens:.1f}, "
            f"latency p50={percentile(group_latencies, 50):.2f} мс, "
            f"speed p50={percentile(group_speeds, 50):.2f} токенов/с"
        )

    print("\nТри самых долгих запроса:")
    slowest = sorted(
        successful,
        key=lambda record: float(record["latency_ms"]),
        reverse=True,
    )[:3]
    for index, record in enumerate(slowest, start=1):
        print(
            f"{index}. latency={record['latency_ms']} мс, "
            f"group={record['prompt_group']}, "
            f"prompt_tokens={record['prompt_tokens']}, "
            f"completion_tokens={record['completion_tokens']}, "
            f"speed={record['generation_speed']}, "
            f"model={record['model']}"
        )


async def main() -> None:
    statuses = await send_requests()
    records = load_new_chat_records(LOG_PATH)
    records = attach_prompt_groups(records)

    if len(statuses) != len(REQUEST_PLAN):
        raise SystemExit("Отправлено неверное число запросов")

    print_summary(records)


if __name__ == "__main__":
    asyncio.run(main())
    