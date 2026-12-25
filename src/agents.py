import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

import httpx

from src.llm_client import LLMClient
from src.settings import Settings


class BookingServiceError(RuntimeError):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code


def booking_service_client_error(status_code: int, detail: Any) -> str:
    known_messages = {
        "flight not found": "Выбранный рейс не найден. Проверьте его номер.",
        "no seats available": "На выбранном рейсе нет свободных мест. Выберите другой рейс.",
        "booking already exists": "У вас уже есть активное бронирование на этот рейс.",
        "booking not found": "Бронирование не найдено или недоступно для этого пользователя.",
        "booking is cancelled": "Это бронирование уже отменено.",
    }
    normalized_detail = detail.strip().lower() if isinstance(detail, str) else ""
    if normalized_detail in known_messages:
        return known_messages[normalized_detail]
    if status_code == 404:
        return "Запрошенный рейс или бронирование не найдено."
    if status_code == 409:
        return "Операцию нельзя выполнить из-за текущего состояния бронирования."
    if status_code == 422:
        return "Сервис бронирований не принял данные. Проверьте их и повторите запрос."
    if status_code == 429:
        return "Сервис бронирований перегружен. Повторите запрос позже."
    return "Сервис бронирований отклонил запрос. Проверьте данные и повторите."


def booking_service_error(
    action: str,
    error: httpx.HTTPError,
) -> BookingServiceError:
    if isinstance(error, httpx.TimeoutException):
        return BookingServiceError(
            504,
            f"Таймаут при обращении к сервису бронирований: {action}.",
        )

    if isinstance(error, httpx.HTTPStatusError):
        status_code = error.response.status_code
        if status_code >= 500:
            return BookingServiceError(
                503,
                f"Сервис бронирований временно недоступен (HTTP {status_code}).",
            )

        try:
            payload = error.response.json()
        except ValueError:
            payload = {}
        detail = payload.get("detail") if isinstance(payload, dict) else None
        description = booking_service_client_error(status_code, detail)
        return BookingServiceError(
            status_code,
            f"Ошибка сервиса бронирований: {description}",
        )

    return BookingServiceError(
        503,
        f"Не удалось связаться с сервисом бронирований: {action}.",
    )


REQUIRED_TOOL_FIELDS: dict[str, dict[str, str]] = {
    "flight_list": {
        "origin": "аэропорт вылета",
        "destination": "аэропорт прилёта",
        "departure_date": "дата вылета",
    },
    "create_booking": {"flight_id": "выбранный рейс"},
    "cancel_booking": {"booking_id": "номер бронирования"},
}


# Системный промпт задаёт протокол ReAct для каждого шага графа
# thought хранит явное рассуждение, а finish завершает цикл
SYSTEM_PROMPT = (
    "ОБЯЗАТЕЛЬНО ОТВЕЧАЙ ТОЛЬКО НА РУССКОМ ЯЗЫКЕ. "
    "Использование китайского, английского или любых других языков в ответе строго запрещено. "
    "Ты — простой ReAct-агент. Решай задачу с помощью доступных "
    "инструментов. Перед каждым действием кратко заполняй поле "
    "thought: что уже известно и что нужно сделать дальше. "
    "Перед вызовом инструмента проверь, что все необходимые данные явно указаны "
    "пользователем или получены из результатов предыдущих инструментов. Ничего не додумывай. "
    "Если данных не хватает, не вызывай инструмент: заверши ход через finish и задай "
    "пользователю конкретный уточняющий вопрос. "
    "Коды аэропортов вылета и прилёта можно найти по коду рейса. "
    "После успешного вызова create_booking ОБЯЗАТЕЛЬНО укажи в итоговом ответе (поле answer инструмента finish) "
    "идентификатор созданного бронирования (booking_id), полученный из ответа инструмента. "
    "Когда данных достаточно, вызови finish и передай итоговый ответ поле answer. "
    "В поле answer инструмента finish всегда пиши полный, содержательный ответ с конкретными данными "
    "(коды аэропортов, названия, города, номера рейсов, цены, booking_id) — никогда не пиши в answer "
    "свои рассуждения или фразы вроде «список получен, можно вывести»."
    "Вызывай ровно один инструмент за шаг. "
    "В поле answer инструмента finish всегда пиши только фактический ответ пользователю на русском языке "
    "и никогда не придумывай реплики от имени пользователя. "
    "ПОМНИ: ВЕСЬ ОТВЕТ В ПОЛЕ answer ДОЛЖЕН БЫТЬ СТРОГО НА РУССКОМ ЯЗЫКЕ."
)
    

# Модель видит только эти JSON-схемы, а не код функций выше
# Обязательный thought делает рассуждение частью наблюдаемого протокола
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "airport_list",
            "description": (
                "Выполняет пустой запрос без фильтров и получает полный список аэропортов. "
                "Возвращает список словарей (list[dict]) со структурой: "
                "[{'code': str, 'name': str, 'city': str}]."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "thought": {
                        "type": "string",
                        "description": "Краткое обоснование, зачем требуется получить список аэропортов.",
                    },
                },
                "required": ["thought"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "flight_list",
            "description": (
                "Получает список рейсов. Нужно передать коды аэропортов вылета и прилёта, а также дату вылета. "
                "Возвращает список словарей (list[dict]) со структурой: "
                "[{'flight_id': str, 'origin': str, 'destination': str, 'departure_at': str, "
                "'arrival_at': str, 'direct': bool, 'price': number, 'currency': str, 'seats_available': int}]."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "thought": {
                        "type": "string",
                        "description": "Краткое обоснование, зачем требуется получить список рейсов.",
                    },
                    "origin": {
                        "type": "string",
                        "description": "Код IATA аэропорта вылета (например, SVO).",
                    },
                    "destination": {
                        "type": "string",
                        "description": "Код IATA аэропорта прилёта (например, LED).",
                    },
                    "departure_date": {
                        "type": "string",
                        "description": "Дата вылета.",
                    },
                    "direct_only": {
                        "type": "boolean",
                        "description": "Только прямые рейсы.",
                    },
                },
                "required": ["thought", "origin", "destination", "departure_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_booking",
            "description": (
                "Создаёт бронирование на выбранный рейс для пользователя. "
                "Нужно передать идентификатор пользователя и идентификатор рейса."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "thought": {
                        "type": "string",
                        "description": "Краткое обоснование, зачем создаётся бронирование.",
                    },
                    "flight_id": {
                        "type": "string",
                        "description": "Идентификатор рейса (flight_id), полученный из списка рейсов.",
                    },
                },
                "required": ["thought", "flight_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "user_bookings",
            "description": (
                "Получает список всех бронирований текущего пользователя."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "thought": {
                        "type": "string",
                        "description": "Краткое обоснование, зачем требуется получить список бронирований пользователя.",
                    },
                },
                "required": ["thought"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_booking",
            "description": (
                "Отменяет существующее бронирование текущего пользователя по его идентификатору."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "thought": {
                        "type": "string",
                        "description": "Краткое обоснование, зачем отменяется бронирование.",
                    },
                    "booking_id": {
                        "type": "string",
                        "description": "Идентификатор бронирования (booking_id) для отмены.",
                    },
                },
                "required": ["thought", "booking_id"],
            },
        },
    },
    # finish — служебный инструмент вместо свободного текстового ответа
    # Такой вызов даёт единый формат Thought → Action → Final Answer
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Завершает работу и возвращает полный фактический ответ пользователю.",
            "parameters": {
                "type": "object",
                "properties": {
                    "thought": {
                        "type": "string",
                        "description": "Внутреннее рассуждение агента (не показывается пользователю).",
                    },
                    "answer": {
                        "type": "string",
                        "description": (
                            "Полный текст ответа для пользователя со всеми найденными данными "
                            "(например, полный список аэропортов с кодами, названиями и городами, "
                            "список рейсов или booking_id). Не пиши сюда свои мысли или 'thought:'."
                        ),
                    },
                },
                "required": ["thought", "answer"],
            },
        },
    },
]


# Один элемент журнала соответствует шагу Thought → Action → Observation
@dataclass
class AgentStep:
    thought: str
    action: str
    observation: str | None


# Результат отделяет публичный ответ от истории и диагностического журнала
@dataclass
class AgentResult:
    answer: str
    messages: list[dict[str, Any]]
    trace: list[AgentStep]


class AgentState(TypedDict):
    # Новые сообщения дописываются в конец, вместо замены всей истории
    messages: Annotated[list[dict[str, Any]], add]
    # Журнал накапливается по тому же принципу на каждом вызове инструмента
    trace: Annotated[list[AgentStep], add]
    # Счётчик шагов нужен для ограничения числа обращений к модели
    steps: int
    # max_steps ограничивает число дорогих обращений к модели
    max_steps: int
    # Непустой final_answer служит сигналом для завершения графа
    final_answer: str | None
    user_id: str


class SimpleReActAgent:
    """Минимальный ReAct-агент с явным журналом шагов."""

    def __init__(
        self,
        llm_client: LLMClient,
        settings: Settings,
        max_steps: int = 6,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps должен быть положительным")
        self._llm_client = llm_client
        self._model = settings.default_model
        self._max_tokens = settings.max_tokens
        self._max_steps = max_steps
        self._booking_service_url = settings.booking_service_url.rstrip("/")

        # Реестр привязываем к методам экземпляра (self)
        self._tool_functions: dict[str, Callable[..., Any]] = {
            "airport_list": self._airport_list,
            "flight_list": self._flight_list,
            "create_booking": self._create_booking,
            "user_bookings": self._user_bookings,
            "cancel_booking": self._cancel_booking,
        }

        # Граф имеет цикл agent → tools → agent и две точки выхода
        # Собранный граф создаётся один раз и переиспользуется в сервисе
        builder = StateGraph(AgentState)

        # agent обращается к модели, tools выполняет выбранные действия
        # limit формирует контролируемый ответ при превышении лимита
        builder.add_node("agent", self._call_model)
        builder.add_node("tools", self._execute_tools)
        builder.add_node("limit", self._stop_at_limit)

        # Каждый новый запуск графа всегда начинается с обращения к модели
        builder.add_edge(START, "agent")

        # После модели либо выполняем tool_calls, либо завершаем граф
        builder.add_conditional_edges(
            "agent",
            self._route_after_model,
            {"tools": "tools", "end": END},
        )

        # После инструментов продолжаем цикл, завершаемся или идём в limit
        builder.add_conditional_edges(
            "tools",
            self._route_after_tools,
            {"agent": "agent", "limit": "limit", "end": END},
        )
        builder.add_edge("limit", END)
        self._graph = builder.compile()

    async def run(
        self,
        message: str,
        user_id: str,
        history: list[dict[str, Any]] | None = None,
    ) -> AgentResult:
        """Выполняет ход и возвращает обновлённую историю."""
        # копия защищает переданный список от изменения внутри агента
        messages = list(history or [])

        # Системный промпт добавляется только в начале диалога
        if not any(item.get("role") == "system" for item in messages):
            messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})

        # Один вызов run соответствует одной новой реплике пользователя
        messages.append({"role": "user", "content": message})

        # steps и trace начинаются заново, а messages могут прийти из сессии
        state = await self._graph.ainvoke(
            {
                "messages": messages,
                "trace": [],
                "steps": 0,
                "max_steps": self._max_steps,
                "user_id": user_id,
                "final_answer": None,
            }
        )

        answer = state["final_answer"]
        if answer is None:
            # Запасная ветка нужна, если провайдер проигнорировал tool_choice
            answer = self._last_assistant_text(state["messages"])

        return AgentResult(
            answer=answer,
            messages=state["messages"],
            trace=state["trace"],
        )

    async def _call_model(self, state: AgentState) -> dict[str, Any]:
        # required заставляет модель выбирать действие или служебный finish
        response = await self._llm_client.create_chat_completion(
            model=self._model,
            messages=state["messages"],
            tools=TOOLS,
            tool_choice="required",
            temperature=0.0,
            max_tokens=self._max_tokens,
        )
        message = response.choices[0].message

        # Объект SDK превращается в словарь для хранения в сессии
        return {
            "messages": [self._serialize_assistant_message(message)],
            "steps": state["steps"] + 1,
        }

    async def _execute_tools(self, state: AgentState) -> dict[str, Any]:
        assistant_message = state["messages"][-1]
        tool_messages: list[dict[str, Any]] = []
        trace: list[AgentStep] = []
        final_answer: str | None = None

        # Каждый tool_call получает ответ с тем же tool_call_id
        # Без парного tool-сообщения OpenAI-совместимый API отклонит историю
        for call in assistant_message.get("tool_calls", []):
            name = call["function"]["name"]
            call_id = call["id"]

            try:
                arguments = json.loads(call["function"]["arguments"])

                # thought записывается в trace, но не передаётся функции
                thought = str(arguments.pop("thought", ""))

                if name == "finish":
                    # finish сохраняет финальный ответ и завершает ReAct-цикл
                    final_answer = str(arguments.get("answer", ""))
                    observation = "Итоговый ответ принят."
                else:
                    missing_fields = [
                        label
                        for field, label in REQUIRED_TOOL_FIELDS.get(name, {}).items()
                        if not isinstance(arguments.get(field), str)
                        or not arguments[field].strip()
                    ]
                    if missing_fields:
                        raise ValueError(
                            "Не хватает данных: "
                            f"{', '.join(missing_fields)}. "
                            "Уточни их у пользователя перед повторным вызовом."
                        )

                    # Остальные имена разрешаются через реестр экземпляра
                    if name in {"create_booking", "user_bookings", "cancel_booking"}:
                        arguments["user_id"] = state["user_id"]

                    function = self._tool_functions[name]
                    result = function(**arguments)
                    if inspect.isawaitable(result):
                        observation = await result
                    else:
                        observation = result
            except BookingServiceError:
                raise
            except (KeyError, TypeError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
                # Ошибка инструмента становится наблюдением, а не роняет граф
                thought = ""
                observation = f"Инструмент не выполнен: {exc}"

            # trace нужен для объяснения и диагностики поведения агента
            trace.append(
                AgentStep(
                    thought=thought,
                    action=name,
                    observation=None if name == "finish" else observation,
                )
            )
            # id связывает результат с конкретным вызовом модели
            tool_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": observation if isinstance(observation, str) else json.dumps(observation, ensure_ascii=False),
                }
            )

        # После finish сохраняем assistant-сообщение для нового хода
        # Так история остаётся валидной при следующем вызове run
        if final_answer is not None:
            tool_messages.append({"role": "assistant", "content": final_answer})

        return {
            "messages": tool_messages,
            "trace": trace,
            "final_answer": final_answer,
        }

    def _route_after_model(self, state: AgentState) -> str:
        # Отсутствие tool_calls означает обычный текстовый ответ модели
        message = state["messages"][-1]
        if message.get("tool_calls"):
            return "tools"
        return "end"

    def _route_after_tools(self, state: AgentState) -> str:
        # finish имеет приоритет над лимитом, потому что ответ уже готов
        if state["final_answer"] is not None:
            return "end"
        if state["steps"] >= state["max_steps"]:
            return "limit"
        return "agent"

    def _stop_at_limit(self, state: AgentState) -> dict[str, Any]:
        # Контролируемая остановка защищает от бесконечного агентного цикла
        answer = "Не удалось завершить задачу за отведённое число шагов."
        return {
            "messages": [{"role": "assistant", "content": answer}],
            "final_answer": answer,
        }

    @staticmethod
    def _serialize_assistant_message(message: Any) -> dict[str, Any]:
        # SDK возвращает объект, а SessionStore будет хранить обычные словари
        payload: dict[str, Any] = {
            "role": "assistant",
            "content": message.content,
        }
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in message.tool_calls
            ]
        return payload

    @staticmethod
    def _last_assistant_text(messages: list[dict[str, Any]]) -> str:
        for message in reversed(messages):
            if message.get("role") == "assistant" and message.get("content"):
                return str(message["content"])
        return "Агент не вернул ответ."

    # TOOLS
    async def _airport_list(self) -> list[dict[str, str]]:
        """Отправляет пустой запрос и получает полный список аэропортов."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self._booking_service_url}/airports")
                response.raise_for_status()
                return response.json()
        except httpx.HTTPError as e:
            raise booking_service_error("получение списка аэропортов", e) from e

    async def _flight_list(
        self,
        origin: str | None = None,
        destination: str | None = None,
        departure_date: str | None = None,
        direct_only: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Получает список доступных рейсов."""
        params: dict[str, Any] = {}
        if origin:
            params["origin"] = origin
        if destination:
            params["destination"] = destination
        if departure_date:
            params["departure_date"] = departure_date
        if direct_only is not None:
            params["direct_only"] = direct_only

        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(
                    f"{self._booking_service_url}/flights",
                    params=params,
                )
                response.raise_for_status()
                return response.json()
        except httpx.HTTPError as e:
            raise booking_service_error("поиск рейсов", e) from e

    async def _create_booking(
        self,
        user_id: str,
        flight_id: str,
    ) -> dict[str, Any]:
        """Отправляет POST-запрос на создание бронирования."""
        payload = {
            "user_id": user_id,
            "flight_id": flight_id,
        }
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.post(
                    f"{self._booking_service_url}/bookings",
                    json=payload,
                )
                response.raise_for_status()
                return response.json()
        except httpx.HTTPError as e:
            raise booking_service_error("создание бронирования", e) from e

    async def _user_bookings(self, user_id: str) -> list[dict[str, Any]]:
        """Получает список бронирований указанного пользователя."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(
                    f"{self._booking_service_url}/users/{user_id}/bookings",
                )
                response.raise_for_status()
                return response.json()
        except httpx.HTTPError as e:
            raise booking_service_error("получение списка бронирований", e) from e

    async def _cancel_booking(
        self,
        user_id: str,
        booking_id: str,
    ) -> dict[str, Any] | str:
        """Отменяет бронирование, предварительно убедившись, что оно принадлежит пользователю."""
        bookings = await self._user_bookings(user_id)
        if not any(str(b.get("booking_id") or b.get("id")) == str(booking_id) for b in bookings):
            raise ValueError(f"Бронирование {booking_id} не найдено среди бронирований пользователя.")

        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.delete(
                    f"{self._booking_service_url}/bookings/{booking_id}",
                    params={"user_id": user_id},
                )
                response.raise_for_status()
                if response.status_code == 204 or not response.content:
                    return f"Бронирование {booking_id} успешно отменено."
                return response.json()
        except httpx.HTTPError as e:
            raise booking_service_error("отмена бронирования", e) from e
        

async def main() -> None:
    from src.settings import get_settings

    def print_steps(result: AgentResult) -> None:
        print("Шаги агента:")
        for number, step in enumerate(result.trace, start=1):
            print(f"{number}. Thought: {step.thought}")
            print(f"   Action: {step.action}")
            if step.observation is not None:
                print(f"   Observation: {step.observation}")

        print(f"Ответ: {result.answer}")

    settings = get_settings()
    llm_client = LLMClient(settings)
    agent = SimpleReActAgent(llm_client, settings)

    try:
        result = await agent.run(
            "Выведи список кодов аэропортов."
        )
        print_steps(result)
    finally:
        await llm_client.close()


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
