import inspect
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from operator import add
from time import perf_counter
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

import httpx

from src.llm_client import LLMClient
from src.metrics import (
    observe_agent_tool,
    observe_booking_service_error,
    observe_booking_service_request,
)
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

RUSSIAN_MONTHS = {
    "января": 1,
    "февраля": 2,
    "марта": 3,
    "апреля": 4,
    "мая": 5,
    "июня": 6,
    "июля": 7,
    "августа": 8,
    "сентября": 9,
    "октября": 10,
    "ноября": 11,
    "декабря": 12,
}
EXPLICIT_DATE_PATTERNS = (
    re.compile(r"\b(?P<year>20\d{2})-(?P<month>\d{1,2})-(?P<day>\d{1,2})\b"),
    re.compile(r"\b(?P<day>\d{1,2})[./](?P<month>\d{1,2})[./](?P<year>20\d{2})\b"),
    re.compile(
        r"\b(?P<day>\d{1,2})\s+"
        r"(?P<month>января|февраля|марта|апреля|мая|июня|июля|августа|"
        r"сентября|октября|ноября|декабря)\s+"
        r"(?P<year>20\d{2})(?:\s+года?)?\b",
        re.IGNORECASE,
    ),
)
BOOKING_REQUEST_PATTERN = re.compile(
    r"\b(?:забронируй|забронировать|"
    r"оформи(?:те)?\s+(?:бронь|бронирование)|"
    r"оформить\s+(?:бронь|бронирование)|"
    r"создай(?:те)?\s+бронирование|"
    r"создать\s+бронирование|"
    r"купи(?:те)?(?:\s+билет)?|"
    r"купить(?:\s+билет)?|"
    r"куплю(?:\s+билет)?|"
    r"покупаю(?:\s+билет)?)\b",
    re.IGNORECASE,
)
NEGATED_BOOKING_REQUEST_PATTERN = re.compile(
    r"\b(?:не\s+(?:надо|нужно|хочу|собираюсь|планирую|буду)\s+|"
    r"не\s+|пока\s+не\s+)"
    r"(?:забронируй|забронировать|оформи(?:те)?|оформить|"
    r"создай(?:те)?|создать|купи(?:те)?|купить|куплю|покупаю)\b",
    re.IGNORECASE,
)
AFFIRMATIVE_CONFIRMATION_PATTERN = re.compile(
    r"^(?:да|ага|подтверждаю|согласен|согласна|хорошо|ок|окей)[.! ]*$",
    re.IGNORECASE,
)
BOOKING_CONFIRMATION_PROMPT_PATTERN = re.compile(
    r"(?:хотите|подтвердите|желаете|согласны).{0,120}"
    r"(?:заброниров\w*|бронирован\w*|брон[ья]|купить|покупк\w*|билет)|"
    r"(?:заброниров\w*|бронирован\w*|брон[ья]|купить|покупк\w*|билет)"
    r".{0,120}(?:\?|подтверд\w*)",
    re.IGNORECASE | re.DOTALL,
)


def extract_explicit_dates(messages: list[str]) -> set[str]:
    dates: set[str] = set()
    for message in messages:
        for pattern in EXPLICIT_DATE_PATTERNS:
            for match in pattern.finditer(message):
                values = match.groupdict()
                month_value = values["month"]
                month = (
                    RUSSIAN_MONTHS[month_value.casefold()]
                    if not month_value.isdigit()
                    else int(month_value)
                )
                try:
                    date_value = date(int(values["year"]), month, int(values["day"]))
                except ValueError:
                    continue
                dates.add(date_value.isoformat())
    return dates


def explicitly_requests_booking(message: str) -> bool:
    for match in BOOKING_REQUEST_PATTERN.finditer(message):
        if not NEGATED_BOOKING_REQUEST_PATTERN.search(message[: match.end()]):
            return True
    return False


def confirms_booking_offer(message: str, history: list[dict[str, Any]]) -> bool:
    normalized_message = re.sub(
        r"^\[user_id:[^\]]+\]\s*",
        "",
        message.strip(),
        flags=re.IGNORECASE,
    )
    if not AFFIRMATIVE_CONFIRMATION_PATTERN.fullmatch(normalized_message):
        return False

    last_assistant_message = next(
        (
            item.get("content")
            for item in reversed(history)
            if item.get("role") == "assistant"
            and isinstance(item.get("content"), str)
            and item["content"].strip()
        ),
        "",
    )
    return bool(
        isinstance(last_assistant_message, str)
        and BOOKING_CONFIRMATION_PROMPT_PATTERN.search(last_assistant_message)
    )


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
    "Перед поиском рейса обязательно получи от пользователя точную дату вылета; не выбирай дату сам "
    "и не используй дату, которой пользователь не называл. Если даты нет, уточни её до поиска. "
    "Вызывай create_booking только после явной просьбы пользователя забронировать или купить билет; "
    "короткий ответ пользователя «купить», «куплю» или «покупаю» после выбора рейса также является "
    "явной просьбой. Короткое «да» считается согласием только в ответ на последний вопрос агента "
    "о бронировании. Одного поиска рейса или уточнения его даты недостаточно для бронирования. "
    "Если данных не хватает, не вызывай инструмент: заверши ход через finish и задай "
    "пользователю конкретный уточняющий вопрос. "
    "При поиске рейсов текущие явные условия пользователя важнее сохранённых предпочтений. "
    "Сначала ищи рейсы, которые соответствуют маршруту, дате и применимым предпочтениям. "
    "Если таких рейсов нет, проверь доступные варианты, ослабив только сохранённые "
    "предпочтения, и явно поясни для каждого неподходящего варианта, чему он не соответствует. "
    "Не утверждай, что рейсов по маршруту нет, пока не выполнил такой повторный поиск. "
    "Коды аэропортов вылета и прилёта можно найти по коду рейса. "
    "После успешного вызова create_booking ОБЯЗАТЕЛЬНО укажи в итоговом ответе (поле answer инструмента finish) "
    "идентификатор созданного бронирования (booking_id), полученный из ответа инструмента. "
    "Когда данных достаточно, вызови finish и передай итоговый ответ поле answer. "
    "В поле answer инструмента finish всегда пиши полный, содержательный ответ с конкретными данными "
    "(коды аэропортов, названия, города, номера рейсов, цены, booking_id) — никогда не пиши в answer "
    "свои рассуждения или фразы вроде «список получен, можно вывести»."
    " Указывай только коды аэропортов, номера рейсов, цены, идентификаторы и статусы, "
    "которые подтверждены результатами инструментов. Не придумывай и не оценивай их."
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
                "Возвращает объект с массивом flights (данные рейсов) и warnings (предупреждения, "
                "если не нашлось вариантов, соответствующих всем предпочтениям)."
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
    observation: Any


UNVERIFIED_FACTS_ANSWER = (
    "Не могу подтвердить эти данные по результатам сервиса бронирований. "
    "Пожалуйста, повторите запрос."
)
NON_RUSSIAN_SCRIPT_PATTERN = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]"
)
NON_RUSSIAN_ANSWER = (
    "Извините, не удалось сформулировать ответ по-русски. "
    "Повторите, пожалуйста, запрос."
)


def contains_non_russian_script(text: str) -> bool:
    return NON_RUSSIAN_SCRIPT_PATTERN.search(text) is not None


def include_fallback_flights(
    answer: str,
    trace: list["AgentStep"],
) -> str:
    search_result = next(
        (
            step.observation
            for step in reversed(trace)
            if step.action == "flight_list"
            and isinstance(step.observation, dict)
            and step.observation.get("warnings")
        ),
        None,
    )
    if not isinstance(search_result, dict):
        return answer

    flights = search_result.get("flights", [])
    warnings = search_result.get("warnings", [])
    lines = ["Доступные варианты по данным сервиса бронирований:"]
    for flight in flights:
        if not isinstance(flight, dict):
            continue
        flight_id = flight.get("flight_id", "Рейс")
        route = f"{flight.get('origin', '?')} → {flight.get('destination', '?')}"
        departure = flight.get("departure_at", "время не указано")
        price = flight.get("price")
        currency = flight.get("currency", "")
        direct = "прямой" if flight.get("direct") else "с пересадкой"
        price_description = (
            f", цена {price} {currency}" if price is not None else ""
        )
        lines.append(
            f"- {flight_id}: {route}, вылет {departure}, "
            f"{direct}{price_description}."
        )

    if warnings:
        lines.append("Предупреждения о предпочтениях:")
        for warning in warnings:
            if isinstance(warning, dict):
                lines.append(
                    f"- {warning.get('flight_id', 'Рейс')}: "
                    f"{warning.get('message', 'не соответствует сохранённым предпочтениям')}."
                )

    return f"{answer}\n\n" + "\n".join(lines)


AIRPORT_CODE_PATTERN = re.compile(r"\b([A-Za-z]{3})\b")
FLIGHT_ID_PATTERN = re.compile(r"\b([A-Z0-9]{1,3}-\d+)\b", re.IGNORECASE)
BOOKING_ID_PATTERN = re.compile(r"\b(booking-\d+)\b", re.IGNORECASE)
PRICE_PATTERN = re.compile(
    r"(?P<amount>\d[\d \u00a0]*(?:[.,]\d+)?)\s*"
    r"(?P<currency>RUB|USD|EUR|руб(?:ля|лей|ль)?\.?|₽|\$|€)",
    re.IGNORECASE,
)
PRICE_CLAIM_PATTERN = re.compile(
    r"\b(?:цена|стоимость|стоит|price|costs?)\b\s*"
    r"(?:билета|рейса)?\s*[:—-]?\s*(?P<amount>\d[\d \u00a0]*)",
    re.IGNORECASE,
)
STATUS_PATTERNS = {
    "confirmed": re.compile(
        r"\b(?:confirmed|подтвержден\w*|подтверждён\w*)\b",
        re.IGNORECASE,
    ),
    "cancelled": re.compile(
        r"\b(?:cancelled|canceled|отменен\w*|отменён\w*)\b",
        re.IGNORECASE,
    ),
}
BOOKING_SUCCESS_PATTERN = re.compile(
    r"\b(?:забронирован\w*|"
    r"(?:брон[ья]|бронировани\w*|билет)\s+"
    r"(?:успешно\s+)?(?:создан\w*|оформлен\w*)|"
    r"(?:успешно\s+)?(?:создан\w*|оформлен\w*)\s+"
    r"(?:брон[ья]|бронировани\w*|билет))\b",
    re.IGNORECASE,
)
NON_AIRPORT_CODES = {
    "API",
    "EUR",
    "HTTP",
    "JSON",
    "LLM",
    "RUB",
    "RUR",
    "USD",
    "UTC",
}


def answer_is_grounded(answer: str, trace: list[AgentStep]) -> bool:
    airport_codes: set[str] = set()
    flight_ids: set[str] = set()
    booking_statuses: dict[str, set[str]] = {}
    created_booking_ids: set[str] = set()
    prices: set[tuple[int, str]] = set()

    def collect(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                collect(item)
            return
        if not isinstance(value, dict):
            return

        code = value.get("code")
        if isinstance(code, str):
            airport_codes.add(code.upper())

        for key in ("origin", "destination"):
            airport = value.get(key)
            if isinstance(airport, str):
                airport_codes.add(airport.upper())

        flight_id = value.get("flight_id")
        if isinstance(flight_id, str):
            flight_ids.add(flight_id.upper())

        booking_id = value.get("booking_id")
        if isinstance(booking_id, str):
            booking_id = booking_id.lower()
            statuses = booking_statuses.setdefault(booking_id, set())
            status = value.get("status")
            if isinstance(status, str):
                statuses.add(status.lower())

        price = value.get("price")
        currency = value.get("currency")
        if (
            isinstance(price, (int, float))
            and not isinstance(price, bool)
            and isinstance(currency, str)
        ):
            prices.add((int(price), currency.upper()))
        for nested_value in value.values():
            if isinstance(nested_value, (dict, list)):
                collect(nested_value)

    for step in trace:
        collect(step.observation)
        if (
            step.action == "create_booking"
            and isinstance(step.observation, dict)
            and isinstance(step.observation.get("booking_id"), str)
            and step.observation.get("status") == "confirmed"
        ):
            created_booking_ids.add(step.observation["booking_id"].casefold())
        if (
            step.action == "cancel_booking"
            and isinstance(step.observation, str)
            and "успешно отменено" in step.observation.casefold()
        ):
            match = BOOKING_ID_PATTERN.search(step.observation)
            if match:
                booking_statuses.setdefault(match.group(1).lower(), set()).add(
                    "cancelled"
                )

    if any(
        code.upper() not in airport_codes
        and code.upper() not in NON_AIRPORT_CODES
        for code in AIRPORT_CODE_PATTERN.findall(answer)
    ):
        return False

    if any(
        flight_id.upper() not in flight_ids
        for flight_id in FLIGHT_ID_PATTERN.findall(answer)
    ):
        return False

    if any(
        booking_id.lower() not in booking_statuses
        for booking_id in BOOKING_ID_PATTERN.findall(answer)
    ):
        return False

    for match in PRICE_PATTERN.finditer(answer):
        amount = int(re.sub(r"\D", "", match.group("amount")))
        currency = match.group("currency").upper()
        if currency in {"₽", "РУБ", "РУБЛЯ", "РУБЛЕЙ", "РУБЛЬ"}:
            currency = "RUB"
        elif currency == "$":
            currency = "USD"
        elif currency == "€":
            currency = "EUR"
        if (amount, currency) not in prices:
            return False

    known_price_amounts = {amount for amount, _ in prices}
    for match in PRICE_CLAIM_PATTERN.finditer(answer):
        amount = int(re.sub(r"\D", "", match.group("amount")))
        if amount not in known_price_amounts:
            return False

    answer_statuses = {
        status
        for status, pattern in STATUS_PATTERNS.items()
        if pattern.search(answer)
    }
    if BOOKING_SUCCESS_PATTERN.search(answer):
        answer_booking_ids = {
            booking_id.casefold()
            for booking_id in BOOKING_ID_PATTERN.findall(answer)
        }
        if not created_booking_ids or (
            answer_booking_ids and not answer_booking_ids <= created_booking_ids
        ):
            return False
    if answer_statuses:
        answer_booking_ids = {
            booking_id.lower()
            for booking_id in BOOKING_ID_PATTERN.findall(answer)
        }
        if answer_booking_ids:
            if any(
                not answer_statuses <= booking_statuses.get(booking_id, set())
                for booking_id in answer_booking_ids
            ):
                return False
        elif not any(
            answer_statuses <= statuses for statuses in booking_statuses.values()
        ):
            return False

    return True


def booking_status_label(status: str) -> str:
    labels = {
        "confirmed": "подтверждено",
        "cancelled": "отменено",
    }
    return f"{status} ({labels[status]})" if status in labels else status


def format_booking_result(answer: str, trace: list[AgentStep]) -> str:
    booking_step = next(
        (
            step
            for step in reversed(trace)
            if step.action in {"create_booking", "user_bookings", "cancel_booking"}
        ),
        None,
    )
    if booking_step is None:
        return answer

    if booking_step.action == "user_bookings":
        bookings = booking_step.observation
        if not isinstance(bookings, list):
            return answer
        if not bookings:
            return "Бронирования не найдены."

        lines = ["Бронирования:"]
        for booking in bookings:
            if not isinstance(booking, dict):
                continue
            booking_id = booking.get("booking_id")
            if not isinstance(booking_id, str):
                continue
            flight_id = booking.get("flight_id")
            status = booking.get("status")
            details = []
            if isinstance(flight_id, str):
                details.append(f"рейс {flight_id}")
            if isinstance(status, str):
                details.append(f"статус: {booking_status_label(status)}")
            suffix = f" — {', '.join(details)}" if details else ""
            lines.append(f"- {booking_id}{suffix}")
        return "\n".join(lines) if len(lines) > 1 else "Бронирования не найдены."

    booking = booking_step.observation
    if not isinstance(booking, dict):
        return answer
    booking_id = booking.get("booking_id")
    status = booking.get("status")
    if not isinstance(booking_id, str) or not isinstance(status, str):
        return answer

    if booking_step.action == "cancel_booking":
        return (
            f"Бронирование {booking_id} отменено. "
            f"Статус: {booking_status_label(status)}."
        )

    if booking_step.action == "create_booking":
        if status != "confirmed":
            return answer
        flight_id = booking.get("flight_id")
        flight_details = f" Рейс: {flight_id}." if isinstance(flight_id, str) else ""
        return (
            f"Бронирование создано. Идентификатор: {booking_id}."
            f"{flight_details} Статус: {booking_status_label(status)}."
        )

    return answer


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
    preferences: dict[str, Any]
    search_overrides: dict[str, Any]
    explicit_departure_dates: set[str]
    booking_requested: bool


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
        preferences: dict[str, Any] | None = None,
        search_overrides: dict[str, Any] | None = None,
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
                "preferences": preferences or {},
                "search_overrides": search_overrides or {},
                "explicit_departure_dates": extract_explicit_dates(
                    [
                        item["content"]
                        for item in messages
                        if item.get("role") == "user"
                        and isinstance(item.get("content"), str)
                    ]
                    + [message]
                ),
                "booking_requested": explicitly_requests_booking(message)
                or confirms_booking_offer(message, messages[:-1]),
                "final_answer": None,
            }
        )

        answer = state["final_answer"]
        if answer is None:
            # Запасная ветка нужна, если провайдер проигнорировал tool_choice
            answer = self._last_assistant_text(state["messages"])
        if contains_non_russian_script(answer):
            answer = NON_RUSSIAN_ANSWER
            for message in reversed(state["messages"]):
                if message.get("role") == "assistant" and message.get("content"):
                    message["content"] = answer
                    break

        return AgentResult(
            answer=answer,
            messages=state["messages"],
            trace=state["trace"],
        )

    async def _call_model(self, state: AgentState) -> dict[str, Any]:
        # required заставляет модель выбирать действие или служебный finish
        response = await self._llm_client.create_chat_completion(
            metric_endpoint="/chat",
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
            tool_started = perf_counter()
            tool_result = "error"

            try:
                arguments = json.loads(call["function"]["arguments"])

                # thought записывается в trace, но не передаётся функции
                thought = str(arguments.pop("thought", ""))

                if name == "finish":
                    # finish сохраняет финальный ответ и завершает ReAct-цикл
                    candidate_answer = str(arguments.get("answer", ""))
                    current_trace = state["trace"] + trace
                    successful_creation = any(
                        step.action == "create_booking"
                        and isinstance(step.observation, dict)
                        and isinstance(step.observation.get("booking_id"), str)
                        and step.observation.get("status") == "confirmed"
                        for step in current_trace
                    )
                    latest_mutation = next(
                        (
                            step
                            for step in reversed(current_trace)
                            if step.action in {"create_booking", "cancel_booking"}
                        ),
                        None,
                    )
                    latest_booking_result = next(
                        (
                            step
                            for step in reversed(current_trace)
                            if step.action
                            in {"create_booking", "user_bookings", "cancel_booking"}
                        ),
                        None,
                    )
                    authoritative_booking_result = (
                        latest_booking_result is not None
                        and (
                            (
                                latest_booking_result.action == "create_booking"
                                and isinstance(latest_booking_result.observation, dict)
                                and isinstance(
                                    latest_booking_result.observation.get("booking_id"),
                                    str,
                                )
                                and latest_booking_result.observation.get("status")
                                == "confirmed"
                            )
                            or (
                                latest_booking_result.action == "user_bookings"
                                and isinstance(latest_booking_result.observation, list)
                            )
                            or (
                                latest_booking_result.action == "cancel_booking"
                                and isinstance(latest_booking_result.observation, dict)
                                and isinstance(
                                    latest_booking_result.observation.get("booking_id"),
                                    str,
                                )
                                and latest_booking_result.observation.get("status")
                                == "cancelled"
                            )
                        )
                    )
                    mutation_succeeded = (
                        latest_mutation is not None
                        and isinstance(latest_mutation.observation, dict)
                        and isinstance(
                            latest_mutation.observation.get("booking_id"), str
                        )
                        and latest_mutation.observation.get("status")
                        == (
                            "confirmed"
                            if latest_mutation.action == "create_booking"
                            else "cancelled"
                        )
                    )
                    unsupported_booking_claim = (
                        BOOKING_SUCCESS_PATTERN.search(candidate_answer)
                        and not successful_creation
                    )
                    unsupported_completion = (
                        state["booking_requested"]
                        and re.search(r"\bготово\b", candidate_answer, re.IGNORECASE)
                        and not successful_creation
                    )
                    failed_mutation_completion = (
                        latest_mutation is not None
                        and not mutation_succeeded
                        and re.search(r"\bготово\b", candidate_answer, re.IGNORECASE)
                    )
                    if authoritative_booking_result:
                        final_answer = format_booking_result(
                            candidate_answer,
                            current_trace,
                        )
                        observation = "Ответ сформирован по результатам сервиса бронирований."
                    elif contains_non_russian_script(candidate_answer):
                        final_answer = NON_RUSSIAN_ANSWER
                        observation = "Ответ отклонён: обнаружен не русский письменный знак."
                    elif (
                        unsupported_booking_claim
                        or unsupported_completion
                        or failed_mutation_completion
                    ):
                        final_answer = UNVERIFIED_FACTS_ANSWER
                        observation = "Создание бронирования не подтверждено сервисом."
                    elif answer_is_grounded(
                        candidate_answer,
                        current_trace,
                    ):
                        final_answer = format_booking_result(
                            include_fallback_flights(
                                candidate_answer, current_trace
                            ),
                            current_trace,
                        )
                        observation = "Итоговый ответ принят."
                    else:
                        final_answer = UNVERIFIED_FACTS_ANSWER
                        observation = "Ответ содержал неподтверждённые данные."
                    tool_result = "success"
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

                    if (
                        name == "flight_list"
                        and arguments.get("departure_date")
                        not in state["explicit_departure_dates"]
                    ):
                        raise ValueError(
                            "Дата вылета не была явно указана пользователем. "
                            "Уточни дату перед поиском."
                        )
                    if name == "create_booking" and not state["booking_requested"]:
                        raise ValueError(
                            "Пользователь явно не просил оформить бронирование. "
                            "Не создавай его без такой просьбы."
                        )

                    # Остальные имена разрешаются через реестр экземпляра
                    if name in {"create_booking", "user_bookings", "cancel_booking"}:
                        arguments["user_id"] = state["user_id"]
                    if name == "flight_list":
                        arguments["_preferences"] = state["preferences"]
                        arguments["_search_overrides"] = state["search_overrides"]

                    function = self._tool_functions[name]
                    result = function(**arguments)
                    if inspect.isawaitable(result):
                        observation = await result
                    else:
                        observation = result
                    tool_result = "success"
            except BookingServiceError:
                raise
            except (KeyError, TypeError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
                # Ошибка инструмента становится наблюдением, а не роняет граф
                thought = ""
                observation = f"Инструмент не выполнен: {exc}"
            finally:
                observe_agent_tool(
                    name,
                    tool_result,
                    perf_counter() - tool_started,
                )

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
    async def _booking_request(
        self,
        method: str,
        path: str,
        operation: str,
        **kwargs: Any,
    ) -> httpx.Response:
        started = perf_counter()
        status = "connection_error"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.request(
                    method,
                    f"{self._booking_service_url}{path}",
                    **kwargs,
                )
                status = str(response.status_code)
                response.raise_for_status()
                return response
        except httpx.TimeoutException:
            status = "timeout"
            raise
        except httpx.HTTPStatusError as error:
            status = str(error.response.status_code)
            raise
        finally:
            observe_booking_service_request(
                operation,
                status,
                perf_counter() - started,
            )
            if status == "timeout":
                error_type = "timeout"
            elif status == "connection_error":
                error_type = "connection_error"
            elif status.startswith("4"):
                error_type = "http_4xx"
            elif status.startswith("5"):
                error_type = "http_5xx"
            else:
                error_type = None
            if error_type is not None:
                observe_booking_service_error(error_type)

    async def _airport_list(self) -> list[dict[str, str]]:
        """Отправляет пустой запрос и получает полный список аэропортов."""
        try:
            response = await self._booking_request(
                "GET",
                "/airports",
                "list_airports",
            )
            return response.json()
        except httpx.HTTPError as e:
            raise booking_service_error("получение списка аэропортов", e) from e

    async def _flight_list(
        self,
        origin: str | None = None,
        destination: str | None = None,
        departure_date: str | None = None,
        direct_only: bool | None = None,
        _preferences: dict[str, Any] | None = None,
        _search_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Получает список доступных рейсов."""
        preferences = _preferences or {}
        overrides = _search_overrides or {}
        preferred_direct = preferences.get("direct_only")
        preferred_budget = preferences.get("max_budget")

        if "direct_only" in overrides:
            effective_direct = overrides["direct_only"]
        elif overrides.get("connections_only"):
            effective_direct = False
        elif preferred_direct is True:
            effective_direct = True
        else:
            effective_direct = direct_only

        effective_budget = overrides.get("max_budget", preferred_budget)

        params: dict[str, Any] = {}
        if origin:
            params["origin"] = origin
        if destination:
            params["destination"] = destination
        if departure_date:
            params["departure_date"] = departure_date
        if effective_direct is not None:
            params["direct_only"] = effective_direct

        try:
            response = await self._booking_request(
                "GET",
                "/flights",
                "search_flights",
                params=params,
            )
            flights = response.json()
        except httpx.HTTPError as e:
            raise booking_service_error("поиск рейсов", e) from e

        def matches_current_constraints(flight: dict[str, Any]) -> bool:
            if overrides.get("connections_only") and flight.get("direct"):
                return False
            if isinstance(effective_budget, (int, float)):
                price = flight.get("price")
                if not isinstance(price, (int, float)) or price > effective_budget:
                    return False
            return True

        matching_flights = [
            flight for flight in flights if matches_current_constraints(flight)
        ]
        if matching_flights:
            return {"flights": matching_flights, "warnings": []}

        relax_saved_direct = (
            preferred_direct is True
            and "direct_only" not in overrides
            and not overrides.get("connections_only")
        )
        relax_saved_budget = (
            isinstance(preferred_budget, (int, float))
            and "max_budget" not in overrides
        )
        if not (relax_saved_direct or relax_saved_budget):
            return {"flights": [], "warnings": []}

        fallback_params = dict(params)
        if relax_saved_direct:
            fallback_params["direct_only"] = False

        try:
            response = await self._booking_request(
                "GET",
                "/flights",
                "search_flights_fallback",
                params=fallback_params,
            )
            fallback_flights = response.json()
        except httpx.HTTPError as e:
            raise booking_service_error(
                "повторный поиск рейсов без сохранённых предпочтений",
                e,
            ) from e

        warnings: list[dict[str, str]] = []
        for flight in fallback_flights:
            if overrides.get("connections_only") and flight.get("direct"):
                continue
            if (
                "direct_only" in overrides
                and overrides["direct_only"]
                and not flight.get("direct")
            ):
                continue
            if "max_budget" in overrides:
                price = flight.get("price")
                if not isinstance(price, (int, float)) or price > overrides["max_budget"]:
                    continue

            reasons: list[str] = []
            if (
                relax_saved_direct
                and not flight.get("direct")
            ):
                reasons.append("включает пересадку, хотя пользователь предпочитает прямые рейсы")
            price = flight.get("price")
            if (
                relax_saved_budget
                and isinstance(price, (int, float))
                and price > preferred_budget
            ):
                reasons.append(
                    f"цена {price} {flight.get('currency', '')} превышает "
                    f"бюджет {preferred_budget} {flight.get('currency', '')}".strip()
                )
            if reasons:
                warnings.append(
                    {
                        "flight_id": str(flight.get("flight_id", "")),
                        "message": "; ".join(reasons),
                    }
                )

        return {
            "flights": fallback_flights,
            "warnings": warnings,
        }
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
            response = await self._booking_request(
                "POST",
                "/bookings",
                "create_booking",
                json=payload,
            )
            return response.json()
        except httpx.HTTPError as e:
            raise booking_service_error("создание бронирования", e) from e

    async def _user_bookings(self, user_id: str) -> list[dict[str, Any]]:
        """Получает список бронирований указанного пользователя."""
        try:
            response = await self._booking_request(
                "GET",
                f"/users/{user_id}/bookings",
                "list_bookings",
            )
            return response.json()
        except httpx.HTTPError as e:
            raise booking_service_error("получение списка бронирований", e) from e

    async def _cancel_booking(
        self,
        user_id: str,
        booking_id: str,
    ) -> dict[str, Any]:
        """Отменяет бронирование, предварительно убедившись, что оно принадлежит пользователю."""
        bookings = await self._user_bookings(user_id)
        if not any(str(b.get("booking_id") or b.get("id")) == str(booking_id) for b in bookings):
            raise ValueError(f"Бронирование {booking_id} не найдено среди бронирований пользователя.")

        try:
            response = await self._booking_request(
                "DELETE",
                f"/bookings/{booking_id}",
                "cancel_booking",
                params={"user_id": user_id},
            )
            if response.content:
                result = response.json()
                if (
                    isinstance(result, dict)
                    and result.get("booking_id") == booking_id
                    and result.get("status") == "cancelled"
                ):
                    return result
            updated_bookings = await self._user_bookings(user_id)
            updated_booking = next(
                (
                    booking
                    for booking in updated_bookings
                    if str(booking.get("booking_id") or booking.get("id"))
                    == str(booking_id)
                ),
                None,
            )
            if updated_booking is None or updated_booking.get("status") != "cancelled":
                raise RuntimeError(
                    f"Сервис не подтвердил отмену бронирования {booking_id}."
                )
            return updated_booking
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
