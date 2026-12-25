# Sprint 4 - Project

## py install
uv init 
uv sync

source .venv/bin/activate

uv add "fastapi[standard]"
uv add openai
uv add httpx
uv add pydantic-settings

uv add --dev pytest

> специализированные инструменты для чтения SSE-потоков
uv add --dev httpx-sse

> rate-limiter
uv add slowapi

> user agent
uv add langgraph

> logs
uv add structlog

> user agent
uv add prometheus-fastapi-instrumentator prometheus-client
выведи список аэропортов

## ollama
ollama run qwen2.5:7b
BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:11434/v1")

## start
uvicorn src.app:app --reload
uv run uvicorn src.app:app --reload

> tests
uv run pytest tests/test_settings.py -v
curl http://localhost:8000/docs


## docker
docker build -t fastapi-app:0.0.4 .
docker run --rm --env-file=.env -p 8000:8000 fastapi-app:0.0.4

docker compose up
docker compose up --build
docker compose up -d --force-recreate api
docker compose up -d --build --force-recreate api

docker compose down
docker compose down --volumes

> example
docker run --env-file=.env -p 8000:8000 my-service

## Project CLI
uvx --from ./agent-cli ai-flight-chat http://localhost:8000

## Tests
uv run pytest

=================
### Requests
выведи список аэропортов

curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"Выведи список аэропортов"}'

curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"Какой код аэропорта Пулково"}'

curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"Выведи список прямых рейсов из Шереметьево в Пулково за 2026-10-10"}'

curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"Выведи список рейсов из Шереметьево в Пулково за 2026-10-10"}'

--
> Make Booking
curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"Забронируй рейс U6-1360 на 2026-10-10"}'

curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"покажи список бронирований"}'

curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"Отмени бронирование booking-001"}'

curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"Отмени бронирование booking-001"}'
{"answer":"Извините, произошла ошибка при попытке отмены бронирования booking-001. Пожалуйста, свяжитесь с нашей службой поддержки для уточнения деталей и решения этой проблемы. Мы работаем над исправлением этой ситуации как можно скорее."}


uv run pytest -q tests/test_agents.py tests/test_settings.py tests/test_rate_limit.py
curl -sS -o /tmp/booking-openapi.json -w 'HTTP %{http_code}\n' http://localhost:8671/openapi.json && python -c 'import json; d=json.load(open("/tmp/booking-openapi.json")); print(json.dumps(d["paths"]["/bookings/{booking_id}"]["delete"], indent=2))'
--------------------------------------------------------------
## Асинхронная обработка и streaming ответов

### Задание 3 из 6

> get output
curl -N http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": "Ответь одним коротким абзацем: зачем нужен streaming?"
      }
    ],
    "temperature": 0.2
  }'

> collect output
  curl -sN http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": "Ответь: зачем нужен streaming?"
      }
    ],
    "temperature": 0.2
  }' | python3 -c 'import sys
for line in sys.stdin:
    if line.startswith("data: "):
        text = line[6:].rstrip("\n")
        if text != "{}":
            print(text, end="", flush=True)
print()'


uv run python scripts/stream_chat.py "Ответь: зачем нужен streaming?"


### Задание 5 из 6
curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": "Ответь одним коротким абзацем: зачем нужен streaming?"
      }
    ],
    "temperature": 0.2
  }'

  curl -N http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": "Ответь одним коротким абзацем: зачем нужен streaming?"
      }
    ],
    "temperature": 0.2
  }'


### Задание 6 из 6
  uv run python scripts/measure_ttft.py


## Batching

### Задание 2 из 5

curl http://localhost:8000/chat/batch \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": "Ответь одним коротким абзацем: зачем нужен batching?"
      }
    ],
    "temperature": 0.2
  }'


### Задание 4 из 5 - Semaphore

curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": "Ответь одним коротким абзацем: зачем нужен semaphore?"
      }
    ],
    "temperature": 0.2
  }'

  curl -N http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": "Ответь одним коротким абзацем: зачем нужен semaphore?"
      }
    ],
    "temperature": 0.2
  }'

  curl http://localhost:8000/chat/batch \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": "Ответь одним коротким абзацем: зачем нужен semaphore?"
      }
    ],
    "temperature": 0.2
  }'

  ### Задание 5 из 5
Теперь сравните три способа отправки запросов с помощью небольшого бенчмарка. Он покажет, сколько времени занимает обработка серии запросов и как меняются latency и throughput при последовательном, параллельном и батчевом запуске.


## Rate Limiter
### Задание 3 из 6
uv run python scripts/check_rate_limit.py

### Задание 6 из 6
uv run pytest -s tests/test_rate_limit.py 


## RAG
curl -L -o corpus.json "https://code.s3.yandex.net/ai-engineer/Chroma%20%D0%B8%20Qdrant/corpus.json"
uv run python scripts/simple_create_embeddings.py

### Задание 2 из 3 - pipeline
curl -X POST http://localhost:8000/rag/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Как передаётся токен авторизации при обращении к API?"}'
  
### Задание 3 из 3 - benchmark
  uv run python scripts/benchmark_rag.py

## Agent
BASE_URL=http://localhost:11434/v1 QDRANT_HOST=localhost uv run python -m src.agents

### Задание 3 из 4

curl -X POST http://localhost:8000/agent/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "session_id": "return-demo",
    "message": "Узнай срок возврата и удвой его."
  }'
  
### Задание 4 из 4
BASE_URL=http://localhost:11434/v1 QDRANT_HOST=localhost uv run python scripts/check_agent_sessions.py


## Observability

### Задание 3 из 4
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Ответь одним словом: 2+2"}
    ]
  }'

  tail -n 1 logs/app.jsonl

### Задание 4 из 4
BASE_URL=http://localhost:11434/v1 QDRANT_HOST=localhost uv run python scripts/analyze_llm_logs.py


## Prometheus
### Задание 3 из 4
curl http://localhost:9000/metrics

### Задание 4 из 4
curl http://localhost:8000/metrics

http://localhost:9090/

curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": "Сколько будет 2 + 2?"
      }
    ]
  }'


## Grafana
Откройте http://localhost:3000. При первом локальном входе используйте имя пользователя admin и пароль admin: Grafana сразу предложит заменить стандартный пароль.
Затем откройте http://localhost:3000/explore

### Создание дашборда
http://localhost:3000/dashboards


### Задание 3 из 4
docker compose up --force-recreate grafana
