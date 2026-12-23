import json
import time
from pathlib import Path

from openai import OpenAI


client = OpenAI()
input_path = Path("batchinput.jsonl")

requests = [
    {
        "custom_id": "review-1",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "gpt-4.1-mini",
            "messages": [
                {
                    "role": "user",
                    "content": "Классифицируй отзыв: доставка задержалась на два дня",
                }
            ],
        },
    },
    {
        "custom_id": "review-2",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "gpt-4.1-mini",
            "messages": [
                {
                    "role": "user",
                    "content": "Классифицируй отзыв: поддержка быстро решила проблему",
                }
            ],
        },
    },
]

with input_path.open("w", encoding="utf-8") as file:
    for request in requests:
        file.write(json.dumps(request, ensure_ascii=False) + "\n")

with input_path.open("rb") as file:
    input_file = client.files.create(
        file=file,
        purpose="batch",
    )

batch = client.batches.create(
    input_file_id=input_file.id,
    endpoint="/v1/chat/completions",
    completion_window="24h",
)

while batch.status not in {"completed", "failed", "expired", "cancelled"}:
    time.sleep(30)
    batch = client.batches.retrieve(batch.id)
    print(f"batch status: {batch.status}")

if batch.status != "completed":
    raise RuntimeError(f"batch finished with status: {batch.status}")

output = client.files.content(batch.output_file_id)
print(output.text)
