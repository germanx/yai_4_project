# ИИ-сервис бронирования авиабилетов

Демонстрационный сервис бронирования авиабилетов с чатом на FastAPI, отдельным сервисом бронирований и мониторингом в Prometheus и Grafana.

## Архитектура

```mermaid
flowchart LR
    Client["Клиент"] --> API["ИИ-сервис на FastAPI"]
    API --> Agent["Агент LangGraph и инструменты"]
    Agent --> LLM["Асинхронный клиент LLM"]
    Agent --> Booking["Сервис бронирований"]
    Prometheus -->|"сбор /metrics каждые 15 секунд"| API
    Grafana -->|"запросы метрик"| Prometheus
```

- Приложение FastAPI принимает запросы чата и запускает агента LangGraph. Агент использует инструменты для поиска рейсов и управления бронированиями через отдельный сервис.
- Общий асинхронный клиент LLM ограничивает число одновременных запросов к провайдеру. Адрес OpenAI-совместимого API задаётся через `BASE_URL`.
- История диалога изолирована по паре `(user_id, session_id)`, предпочтения пользователя — по `user_id`.
- Сервис бронирований хранит демонстрационное расписание и бронирования в памяти. Он отклоняет повторное активное бронирование одного и того же рейса одним пользователем, в том числе при одновременных запросах в рамках одного процесса.
- Prometheus собирает метрики с `/metrics` API-сервиса. Grafana автоматически настраивает источник данных Prometheus и загружает дашборд из [`grafana/provisioning/`](grafana/provisioning/) и [`grafana/dashboards/ai-service.json`](grafana/dashboards/ai-service.json).
- HTTP-запросы журналируются в структурированном формате JSON; содержимое запросов и учётные данные в журнал не записываются.


## Настройка

Создайте локальный файл `.env` на основе `.env.example` и укажите параметры провайдера. Не добавляйте `.env` и реальные учётные данные в репозиторий или документацию.

| Переменная | Обязательна | Назначение и значение по умолчанию |
| --- | --- | --- |
| `OPENAI_API_KEY` | Да | Учётные данные, принимаемые настроенным провайдером LLM. Значение в документации не приводится. |
| `BASE_URL` | Нет | Адрес OpenAI-совместимого API. По умолчанию — `http://host.docker.internal:11434/v1` для локального провайдера, доступного из Docker. |
| `DEFAULT_MODEL` | Нет | Модель, используемая, если запрос не задаёт другую; по умолчанию — `qwen2.5:7b`. |
| `MAX_TOKENS` | Нет | Максимальное число выходных токенов; по умолчанию — `1000`. |
| `LOG_LEVEL` | Нет | Уровень журналирования приложения; по умолчанию — `INFO`. |
| `BOOKING_SERVICE_URL` | Нет | Адрес сервиса бронирований; в Compose по умолчанию — `http://booking-service:8671`. При локальном запуске API укажите `http://localhost:8671`. |
| `BATCH_SIZE` | Нет | Максимальное число запросов в одной группе пакетного обработчика; по умолчанию — `8`. |
| `BATCH_WINDOW_MS` | Нет | Интервал сбора пакета в миллисекундах; по умолчанию — `200`. |
| `MAX_CONCURRENT_REQUESTS` | Нет | Максимальное число одновременных запросов к LLM; по умолчанию — `2`. |
| `CHAT_RATE_LIMIT` | Нет | Ограничение частоты запросов чата; по умолчанию — `100/minute`. |
| `RATE_LIMIT_RETRY_AFTER` | Нет | Значение `Retry-After` в секундах при превышении лимита; по умолчанию — `60`. |

`OPENAI_API_KEY` требуется даже при использовании локального провайдера. Следуйте документации провайдера и храните учётные данные только в локальном `.env` или в хранилище секретов среды развёртывания.


## Запуск

### Docker Compose

```bash
cp .env.example .env

docker compose up --build
```

API доступен по адресу `http://localhost:8000`, Prometheus — `http://localhost:9090`, Grafana — `http://localhost:3000`. При первом входе в Grafana используются стандартные учётные данные `admin` / `admin`; после входа смените пароль. Источник данных и дашборд настраиваются автоматически.

Чтобы остановить сервисы, выполните `docker compose down`. Именованные тома с данными мониторинга при этом сохраняются.

### Локальный запуск

В первом терминале запустите сервис бронирований:

```bash
cd booking-service
uv sync
uv run uvicorn booking_service.app:app --host 0.0.0.0 --port 8671
```

Затем в корне репозитория задайте в `.env` значение `BOOKING_SERVICE_URL=http://localhost:8671` и запустите API:

```bash
uv sync
uv run uvicorn src.app:app --reload
```

Интерактивная документация API доступна по адресу `http://localhost:8000/docs`.


## Тесты

Запуск тестов API и интеграционных тестов из корня репозитория:

```bash
uv sync
uv run pytest -q
```

> утилита для общения с агентом
uvx --from ./agent-cli ai-flight-chat http://localhost:8000


## Примеры запросов к чату

`POST /chat` принимает поля `user_id`, `session_id` и `message`. Чтобы продолжить диалог, используйте ту же пару идентификаторов; для изоляции контекста другого пользователя задайте другой `user_id`.

Для поиска рейсов укажите дату вылета: если её нет, ассистент сначала попросит уточнение и не будет выбирать дату самостоятельно. Поиск рейса или уточнение даты не создаёт бронь — для этого нужна явная просьба пользователя.

После успешного создания брони ответ содержит её идентификатор и подтверждённый сервисом статус. Список бронирований показывает идентификаторы и статусы из сервиса; после отмены чат сообщает статус `cancelled` (отменено).


Список аэропортов:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "demo-user",
    "session_id": "demo-session",
    "message": "Покажи список аэропортов"
  }'

curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"Какой код аэропорта Пулково"}'
```

Поиск по демонстрационному расписанию в том же диалоге:

```bash
curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"Выведи список прямых рейсов из Шереметьево в Пулково за 2026-10-10"}'

curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "demo-user",
    "session_id": "demo-session",
    "message": "Найди рейс U6-1360 на 2026-10-10"
  }'
```

search without date
```bash
curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"Найди рейс из Шереметьево в Казань"}'

curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"10 октября 2026 года, только прямой"}'
```

В следующем запросе используйте идентификатор рейса, полученный в ответе поиска:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "demo-user",
    "session_id": "demo-session",
    "message": "Забронируй найденный рейс"
  }'
```

Booking & cancelation 1
```bash
curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"Забронируй рейс U6-1360 на 2026-10-10"}'

curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"покажи список бронирований"}'

curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"Отмени бронирование booking-001"}'
```

Booking & cancelation 2
```bash
curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"Забронируй рейс SU-100"}'

curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"Забронируй рейс SU-100 на 2026-10-10"}'

curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"покажи список бронирований"}'

curl http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-f231050473ae4d83a151ecc37cddc1bf","session_id":"session-4af6186272034bf39582d94fdf0bb169","message":"Отмени бронирование booking-001"}'
```

## Мониторинг

Docker Compose автоматически настраивает Prometheus и Grafana, не требуя ручного добавления дашборда. Prometheus собирает метрики с `api:8000/metrics` каждые 15 секунд, а Grafana использует автоматически настроенный источник данных Prometheus.

На дашборде представлены:

- Частота HTTP-запросов во времени с разбивкой по эндпоинтам и количество ответов `429` за выбранный период.
- `p95` длительности ответа по эндпоинтам.
- Доли HTTP-ответов `4xx` и `5xx`, а также ошибки сервиса бронирований с группировкой по типу.
- Количество токенов за выбранный период с разбивкой по моделям и количество вызовов инструментов агента с разбивкой по инструментам.

Для расчёта значений за выбранный интервал используется Prometheus `increase(...[$__range])`, а не накопленное с момента запуска значение счётчика. Если новая серия впервые попала в сбор метрик уже после увеличения счётчика, предыдущего значения для сравнения может не быть: первое значение `increase` за интервал может оказаться нулевым или недоступным. Перед диагностикой пустой панели дождитесь следующих циклов сбора метрик.

Проверить метрики можно командой:

```bash
curl http://localhost:8000/metrics
```

В Prometheus откройте `http://localhost:9090/targets` и убедитесь, что цель API имеет состояние `UP`. В Grafana по адресу `http://localhost:3000` откройте дашборд **Эксплуатация ИИ-сервиса**.

## Известные ограничения

- История диалогов, предпочтения, расписание рейсов и бронирования хранятся в памяти и теряются при перезапуске соответствующего сервиса. 
- `user_id` передаётся клиентом и не проходит аутентификацию. 
- guardrails - не реализовывались.
- Подтверждение бронирования и его отмены не запрошивается. 
- Ограничение частоты запросов и состояние API хранятся в процессе и не синхронизируются между несколькими экземплярами.
