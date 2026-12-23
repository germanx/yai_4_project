import json
import logging
import time

from collections.abc import AsyncIterator, Awaitable, Callable

from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.sse import EventSourceResponse, format_sse_event

from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel, Field
from src.settings import Settings, get_settings

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from src.llm_client import LLMClient
from src.batch_processor import BatchProcessor
from src.rate_limit import (
    get_chat_rate_limit,
    get_limiter,
    rate_limit_exceeded_handler,
)

import asyncio
from pathlib import Path

from qdrant_client import AsyncQdrantClient
from sentence_transformers import SentenceTransformer

from src.rag_pipeline import RAGPipeline, initialize_rag_collection

from typing import Annotated, Any, Literal
from src.agents import AgentResult, SimpleReActAgent

import structlog
from openai import (
    APITimeoutError,
    BadRequestError,
    OpenAIError,
    RateLimitError,
)
from starlette.responses import Response
from src.logging_config import configure_logging

from prometheus_fastapi_instrumentator import Instrumentator, metrics
from src.metrics import observe_ai_metrics


configure_logging()
# Старый логер, не трогаем
logger = logging.getLogger(__name__)
# Добавим новый, для обработки 
request_logger = structlog.get_logger("http")


class AgentChatService:
    """
    Объект, который занимается правильным вызовом агента:
    безопасно передает правильный контекст перед вызовом
    """
    def __init__(self, agent: SimpleReActAgent) -> None:
        self._agent = agent
        # Словарь `session_id` -> история сообщений
        self._histories: dict[str, list[dict[str, Any]]] = {}
        # Словарь `session_id` -> `Lock`
        self._locks: dict[str, asyncio.Lock] = {}

    async def chat(
        self,
        session_id: str,
        message: str,
    ) -> AgentResult:
        """
        Метод берёт нужный Lock, и вызывает агента с правильной историей сообщений
        """
        lock = self._locks.setdefault(
            session_id,
            asyncio.Lock(),
        )

        async with lock:
            history = self._histories.get(session_id)
            result = await self._agent.run(
                message,
                history=history,
            )
            self._histories[session_id] = result.messages

        return result


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    # logging.basicConfig(level=settings.log_level)
    logger.setLevel(settings.log_level)

    app.state.qdrant_client = AsyncQdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
    )
    app.state.llm_client = LLMClient(settings)
    await initialize_rag_collection(
        app.state.qdrant_client,
        settings.rag_collection_name,
        Path("rag-data/corpus.json"),
        Path("rag-data/vecs.npy"),
    )
    embedding_model = await asyncio.to_thread(
        SentenceTransformer,
        settings.embedding_model_name,
    )
    app.state.rag_pipeline = RAGPipeline(
        qdrant_client=app.state.qdrant_client,
        embedding_model=embedding_model,
        llm_client=app.state.llm_client,
        collection_name=settings.rag_collection_name,
        model_name=settings.default_model,
        top_k=settings.rag_top_k,
    )

    app.state.llm_client = LLMClient(settings)
    agent = SimpleReActAgent(app.state.llm_client, settings)
    app.state.agent_chat_service = AgentChatService(agent) 

    app.state.batch_processor = BatchProcessor(
        client=app.state.llm_client,
        settings=settings,
    )
    await app.state.batch_processor.start()

    logger.info("сервис запущен")
    logger.info("base_url: %s", settings.base_url)
    logger.info("default_model: %s", settings.default_model)
    logger.info("max_tokens: %d", settings.max_tokens)
    logger.info("max_concurrent_requests: %d", settings.max_concurrent_requests)
    
    yield

    await app.state.batch_processor.stop()
    await app.state.llm_client.close()
    await app.state.qdrant_client.close()


limiter = get_limiter()

app = FastAPI(lifespan=lifespan)

app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    rate_limit_exceeded_handler,
) 


@app.middleware("http")
async def log_http_request(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Записывает итог обработки HTTP-запроса в структурированный лог.

    Args:
        request: Входящий HTTP-запрос.
        call_next: Функция передачи запроса обработчику.

    Returns:
        HTTP-ответ приложения.
    """

    started_at = time.perf_counter()  # для замера latency

    response: Response | None = None
    request.state.model = None
    request.state.generation_speed = None
    request.state.prompt_tokens = None
    request.state.completion_tokens = None
    request.state.total_tokens = None
    request.state.error_type = None

    try:
        # Вызов обработчика
        response = await call_next(request)
        return response
    finally:
        latency_ms = (time.perf_counter() - started_at) * 1000
        status_code = response.status_code if response is not None else 500
        error_type = request.state.error_type
        if error_type is None and status_code == 429:
            error_type = "rate_limit"

        route = request.scope.get("route")
        endpoint = getattr(route, "path", request.url.path)
        request_logger.info(
            "http_request_completed",
            endpoint=endpoint,
            latency_ms=round(latency_ms, 2),
            model=request.state.model,
            generation_speed=request.state.generation_speed,
            prompt_tokens=request.state.prompt_tokens,
            completion_tokens=request.state.completion_tokens,
            total_tokens=request.state.total_tokens,
            status_code=status_code,
            error_type=error_type,
        ) 


instrumentator = Instrumentator(
    excluded_handlers=["/metrics"],
)
instrumentator.add(metrics.default())
instrumentator.add(observe_ai_metrics())
instrumentator.instrument(app).expose(app) 


# Запрос пользователя
class AgentChatRequest(BaseModel):
    # ID сессии передаётся пользователем
    # Любая строка до 64 символов. Разрешена латиница, цифры, _ и -
    session_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    message: str = Field(min_length=1, max_length=4000)

# Ответ пользователю
class AgentChatResponse(BaseModel):
    answer: str


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Содержимое сообщения.",
    )


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="История сообщений диалога.",
    )
    model: str | None = None
    max_tokens: int | None = None
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Параметр случайности генерации.",
    )


class ChatResponse(BaseModel):
    response: str
    tokens_used: int
    latency_ms: float
    time_to_first_token: float 


def get_llm_client(request: Request) -> LLMClient:
    return request.app.state.llm_client


@app.post("/chat/stream")
@limiter.limit(get_chat_rate_limit)
async def chat_stream(
    request: Request,
    payload: ChatRequest,
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> EventSourceResponse:
    async def token_generator() -> AsyncIterator[str | bytes]:
        started_at = time.perf_counter()
        first_token_at: float | None = None

        try:
            stream = await llm_client.create_chat_completion(
                model=payload.model or settings.default_model,
                messages=[
                    message.model_dump() for message in payload.messages
                ],
                temperature=payload.temperature,
                max_tokens=payload.max_tokens or settings.max_tokens,
                stream=True,
            )

            async for chunk in stream:
                if not chunk.choices:
                    continue

                content = chunk.choices[0].delta.content
                if content is None or not content:
                    continue

                if first_token_at is None:
                    first_token_at = time.perf_counter()

                yield format_sse_event(data_str=content)

            finished_at = time.perf_counter()

            if first_token_at is None:
                time_to_first_token = (finished_at - started_at) * 1000
            else:
                time_to_first_token = (first_token_at - started_at) * 1000

            payload = json.dumps(
                {"time_to_first_token": round(time_to_first_token, 2)},
                ensure_ascii=False,
            )
            yield format_sse_event(event="done", data_str=payload)

        except OpenAIError as exc:
            payload = json.dumps(
                {"detail": str(exc)},
                ensure_ascii=False,
            )
            yield format_sse_event(event="error", data_str=payload)

    return EventSourceResponse(token_generator())


def get_batch_processor(request: Request) -> BatchProcessor:
    return request.app.state.batch_processor


@app.post("/chat/batch", response_model=ChatResponse)
@limiter.limit(get_chat_rate_limit)
async def chat_batch(
    request: Request,
    payload: ChatRequest,
    batch_processor: Annotated[
        BatchProcessor,
        Depends(get_batch_processor),
    ],
) -> ChatResponse:
    try:
        started_at = time.perf_counter()
        result = await batch_processor.submit(
            messages=[
                message.model_dump() for message in payload.messages
            ],
            model=payload.model,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
        )

        latency_ms = (time.perf_counter() - started_at) * 1000

        return ChatResponse(
            response=result.content,
            tokens_used=result.tokens_used,
            latency_ms=round(latency_ms, 2),
            time_to_first_token=round(latency_ms, 2),
        )

    except OpenAIError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"OpenAI API error: {exc}",
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Internal server error",
        )


@app.get("/health")
def health(
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, str]:
    # добавляем зависимость `settings`, чтобы сервис был в
    # статусе `healthy` только в том случае, если с конфигом всё ок 
    return {
        "status": "ok",
        "model": settings.default_model,
    }


def get_openai_client(request: Request) -> AsyncOpenAI:
    return app.state.openai_client 




def get_rag_pipeline(request: Request) -> RAGPipeline:
    return request.app.state.rag_pipeline


class RAGRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class RAGSource(BaseModel):
    text: str
    score: float


class RAGResponse(BaseModel):
    answer: str
    sources: list[RAGSource]


@app.post("/rag/query", response_model=RAGResponse)
async def rag_query(
    payload: RAGRequest,
    pipeline: Annotated[RAGPipeline, Depends(get_rag_pipeline)],
) -> RAGResponse:
    result = await pipeline.answer(payload.question)
    return RAGResponse.model_validate(result) 


def get_agent_chat_service(
    request: Request,
) -> AgentChatService:
    return request.app.state.agent_chat_service


@app.post("/agent/chat", response_model=AgentChatResponse)
async def agent_chat(
    payload: AgentChatRequest,
    service: Annotated[
        AgentChatService,
        Depends(get_agent_chat_service),
    ],
) -> AgentChatResponse:
    result = await service.chat(
        payload.session_id,
        payload.message,
    )
    return AgentChatResponse(answer=result.answer)


# Добавили: преобразование исключений провайдера в категории из урока
def classify_openai_error(exc: OpenAIError) -> str | None:
    if isinstance(exc, APITimeoutError):
        return "timeout"
    if isinstance(exc, RateLimitError):
        return "rate_limit"
    if isinstance(exc, BadRequestError) and exc.code in {
        "context_length_exceeded",
        "context_window_exceeded",
    }:
        return "context_exceeded"
    return None


@app.post("/chat", response_model=ChatResponse)
@limiter.limit(get_chat_rate_limit)
async def chat(
    request: Request,
    payload: ChatRequest,
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChatResponse:
    # Добавили: заранее сохраняем запрошенную модель
    requested_model = payload.model or settings.default_model
    request.state.model = requested_model

    try:
        started_at = time.perf_counter()
        response = await llm_client.create_chat_completion(
            model=requested_model,
            messages=[message.model_dump() for message in payload.messages],
            temperature=payload.temperature,
            max_tokens=payload.max_tokens or settings.max_tokens,
        )
        latency_ms = (time.perf_counter() - started_at) * 1000

        # Добавили: провайдер может вернуть фактическую версию модели
        response_model = getattr(response, "model", None)
        if response_model is not None:
            request.state.model = response_model

        # Добавили: рассчитываем completion_tokens
        completion_tokens = 0
        if response.usage is not None:
            request.state.prompt_tokens = getattr(
                response.usage,
                "prompt_tokens",
                None,
            )
            completion_tokens = (
                getattr(response.usage, "completion_tokens", 0) or 0
            )
            request.state.completion_tokens = completion_tokens
            request.state.total_tokens = getattr(
                response.usage,
                "total_tokens",
                None,
            )
        # Добавили: рассчитываем приблизительную скорость генерации
        if completion_tokens > 0 and latency_ms > 0:
            request.state.generation_speed = round(
                completion_tokens / (latency_ms / 1000),
                2,
            )

        # Добавили: классифицируем нарушение ожидаемого формата
        try:
            message = response.choices[0].message
            content = message.content or ""
            if not isinstance(content, str):
                raise TypeError("content должен быть строкой")
        except (AttributeError, IndexError, TypeError):
            request.state.error_type = "invalid_response"
            raise HTTPException(
                status_code=502,
                detail="Invalid response from model",
            )

        tokens_used = 0
        if response.usage is not None:
            tokens_used = response.usage.total_tokens or 0

        return ChatResponse(
            response=content,
            tokens_used=tokens_used,
            latency_ms=round(latency_ms, 2),
            # Унаследованное ограничение текущей реализации:
            # непотоковый endpoint не измеряет настоящий TTFT,
            # поэтому здесь сохраняется полная задержка LLM-вызова
            time_to_first_token=round(latency_ms, 2),
        )

    except OpenAIError as exc:
        # Добавили: сохраняем категорию ошибки для middleware
        request.state.error_type = classify_openai_error(exc)
        raise HTTPException(
            status_code=502,
            detail=f"OpenAI API error: {exc}",
        )
    except HTTPException:
        # Добавили: не заменяем уже классифицированную ошибку
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Internal server error",
        )
    