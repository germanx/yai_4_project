import argparse
import sys

import httpx
from httpx_sse import connect_sse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument(
        "--url",
        default="http://localhost:8000/chat/stream",
    )
    args = parser.parse_args()

    payload = {
        "messages": [
            {
                "role": "user",
                "content": args.prompt,
            }
        ],
        "temperature": 0.2,
    }

    timeout = httpx.Timeout(60.0, read=None)

    with httpx.Client(timeout=timeout) as client:
        with connect_sse(
            client,
            "POST",
            args.url,
            json=payload,
        ) as event_source:
            event_source.response.raise_for_status()

            for sse in event_source.iter_sse():
                if sse.event == "done":
                    break

                if sse.event == "error":
                    print(sse.data, file=sys.stderr)
                    raise SystemExit(1)

                if sse.data:
                    print(sse.data, end="", flush=True)

    print()


if __name__ == "__main__":
    main()
    