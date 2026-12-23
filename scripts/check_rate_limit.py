import httpx


URL = "http://localhost:8000/chat"
PAYLOAD = {
    "messages": [
        {
            "role": "user",
            "content": (
                "Ответь одним словом: сколько будет два плюс два?"
            ),
        }
    ],
    "max_tokens": 20,
}


with httpx.Client(timeout=60.0) as client:
    for request_number in range(1, 3):
        response = client.post(URL, json=PAYLOAD)
        print(f"Запрос {request_number}: {response.status_code}")

        if response.status_code == 429:
            print(response.json())
            