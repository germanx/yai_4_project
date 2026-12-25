import logging
from pathlib import Path
from typing import Any

import structlog


def uppercase_level(
    _: Any,
    __: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    level = event_dict.get("level")
    if isinstance(level, str):
        event_dict["level"] = level.upper()
    return event_dict


def configure_logging(
    log_path: Path = Path("logs/app.jsonl"),
) -> None:
    """Настраивает вывод JSON-логов в консоль и JSONL-файл.

    Args:
        log_path: Путь к файлу, в который будут записываться события.
    """
    # Создаём каталог автоматически
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Добавляем одинаковые поля во все записи
    # Список используется и для structlog, и для стандартного logging
    shared_processors: list[structlog.types.Processor] = [
        # Добавляем уровень, имя логера и временную метку в UTC
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        uppercase_level,
    ]

    structlog.configure(
        processors=[
            *shared_processors,
            # передаём словарь обработчикам стандартного logging
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        # Направляем события structlog в стандартную систему logging
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        # Сохраняем настроенный логер после первого обращения
        cache_logger_on_first_use=True,
    )

    # Форматируем одинаково события structlog и сторонних библиотек
    formatter = structlog.stdlib.ProcessorFormatter(
        # Применяем общие процессоры к обычным записям logging
        foreign_pre_chain=shared_processors,
        processors=[
            # Удаляем внутренние поля ProcessorFormatter
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            # Превращаем итоговый словарь в одну JSON-строку
            structlog.processors.JSONRenderer(ensure_ascii=False),
        ],
    )

    # Отправляем один JSON в консоль и JSONL-файл
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    # Обработчик FileHandler дописывает записи в конец файла
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    # Убираем старые обработчики, добавляем новые
    for handler in root_logger.handlers:
        handler.close()
    root_logger.handlers = [console_handler, file_handler]
    root_logger.setLevel(logging.INFO)
    for logger_name in ("uvicorn.access", "httpx", "httpx2", "httpcore"):
        logging.getLogger(logger_name).disabled = True
    