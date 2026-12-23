import json
from statistics import mean

import httpx
from httpx_sse import connect_sse


BASE_URL = "http://localhost:8000"
REQUESTS_COUNT = 5


def build_payload() -> dict:
    return {
        "messages": [
            {
                "role": "user",
                "content": "Ответь одним коротким абзацем: зачем нужен streaming?",
            }
        ],
        "temperature": 0.1,
    }


def measure_chat(client: httpx.Client) -> float:
    response = client.post(
        f"{BASE_URL}/chat",
        json=build_payload(),
    )
    response.raise_for_status()

    data = response.json()
    return float(data["time_to_first_token"])


def measure_stream(client: httpx.Client) -> float:
    with connect_sse(
        client,
        "POST",
        f"{BASE_URL}/chat/stream",
        json=build_payload(),
    ) as event_source:
        event_source.response.raise_for_status()

        for sse in event_source.iter_sse():
            if sse.event == "done":
                data = json.loads(sse.data)
                return float(data["time_to_first_token"])

            if sse.event == "error":
                raise RuntimeError(sse.data)

    raise RuntimeError("stream finished without done event")


def print_result(name: str, values: list[float]) -> None:
    print(f"\n{name}")
    for index, value in enumerate(values, start=1):
        print(f"{index}. TTFT: {value:.2f} ms")

    print(f"Average TTFT: {mean(values):.2f} ms")


def main() -> None:
    timeout = httpx.Timeout(60.0, read=None)

    with httpx.Client(timeout=timeout) as client:
        chat_ttft: list[float] = []
        stream_ttft: list[float] = []

        for _ in range(REQUESTS_COUNT):
            chat_ttft.append(measure_chat(client))

        for _ in range(REQUESTS_COUNT):
            stream_ttft.append(measure_stream(client))

    print_result("/chat", chat_ttft)
    print_result("/chat/stream", stream_ttft)


if __name__ == "__main__":
    main()
    