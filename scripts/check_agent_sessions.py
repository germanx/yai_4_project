import asyncio
from dataclasses import dataclass

import httpx


BASE_URL = "http://localhost:8000"
DIALOGUES = {
    "dialog-alpha": [
        "Запомни: маркер этой сессии — ALPHA-314.",
        "Сколько будет 14 умножить на 2?",
        "Какой маркер я попросил запомнить?",
        "Вычти 5 из результата вычисления.",
        "Назови только маркер этой сессии.",
    ],
    "dialog-beta": [
        "Запомни: маркер этой сессии — BETA-271.",
        "Сколько будет 10 умножить на 3?",
        "Какой маркер я попросил запомнить?",
        "Прибавь 7 к результату вычисления.",
        "Назови только маркер этой сессии.",
    ],
}


@dataclass
class DialogueResult:
    session_id: str
    answers: list[str]


async def run_dialogue(
    client: httpx.AsyncClient,
    session_id: str,
    messages: list[str],
) -> DialogueResult:
    answers = []
    for message in messages:
        response = await client.post(
            "/agent/chat",
            json={
                "session_id": session_id,
                "message": message,
            },
        )
        response.raise_for_status()
        answers.append(response.json()["answer"])

    return DialogueResult(session_id, answers)


async def check_invalid_session_id(
    client: httpx.AsyncClient,
) -> int:
    response = await client.post(
        "/agent/chat",
        json={
            "session_id": "invalid session",
            "message": (
                "Запрос не должен попасть к агенту."
            ),
        },
    )
    return response.status_code


def print_results(
    alpha: DialogueResult,
    beta: DialogueResult,
    invalid_status: int,
) -> None:
    alpha_text = " ".join(alpha.answers).upper()
    beta_text = " ".join(beta.answers).upper()

    checks = [
        (
            "В диалоге alpha получено 5 ответов",
            len(alpha.answers) == 5,
        ),
        (
            "В диалоге beta получено 5 ответов",
            len(beta.answers) == 5,
        ),
        (
            "Диалог alpha сохранил свой маркер",
            "ALPHA-314" in alpha.answers[-1].upper(),
        ),
        (
            "Диалог beta сохранил свой маркер",
            "BETA-271" in beta.answers[-1].upper(),
        ),
        (
            "Маркер beta не попал в диалог alpha",
            "BETA-271" not in alpha_text,
        ),
        (
            "Маркер alpha не попал в диалог beta",
            "ALPHA-314" not in beta_text,
        ),
        (
            "Неверный session_id возвращает 422",
            invalid_status == 422,
        ),
    ]

    print(f"{'Проверка':<48} {'Результат':>10}")
    for description, passed in checks:
        status = "OK" if passed else "FAIL"
        print(f"{description:<48} {status:>10}")

    if not all(passed for _, passed in checks):
        raise SystemExit("Изоляция сессий нарушена")


async def main() -> None:
    timeout = httpx.Timeout(300.0)
    async with httpx.AsyncClient(
        base_url=BASE_URL,
        timeout=timeout,
    ) as client:
        alpha, beta = await asyncio.gather(
            run_dialogue(
                client,
                "dialog-alpha",
                DIALOGUES["dialog-alpha"],
            ),
            run_dialogue(
                client,
                "dialog-beta",
                DIALOGUES["dialog-beta"],
            ),
        )
        invalid_status = await check_invalid_session_id(client)

    print_results(alpha, beta, invalid_status)


if __name__ == "__main__":
    asyncio.run(main())
    