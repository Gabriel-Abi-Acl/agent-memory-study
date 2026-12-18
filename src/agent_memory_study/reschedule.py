"""Recupera o dia e o horário de uma conversa curta sobre uma única reunião."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections.abc import Sequence
from datetime import time

from agent_memory_study.memory.window import WindowMemory
from agent_memory_study.types import Message

_EXAMPLE = ("Vamos marcar para quinta às 15h?", "Melhor na sexta, no mesmo horário.")

# A gramática fechada evita interpretar uma alternativa ou uma negação como confirmação.
_TURN = re.compile(
    r"(?:na verdade )?"
    r"(?:(?:vamos marcar|marque|melhor|pode ser|prefiro|mude|troque|remarque) )?"
    r"(?:para )?"
    r"(?:(?:(?:na |no )?"
    r"(?P<day>(?:segunda|ter[çc]a|quarta|quinta|sexta)(?:-feira)?|s[áa]bado|domingo)"
    r"|(?P<same_day>(?:no )?mesmo dia))(?: |$))?"
    r"(?:(?:[àa]s? )?(?P<time>[0-9]{1,2}(?:h|[h:][0-9]{2}))"
    r"|(?P<same_time>(?:no )?mesmo hor[áa]rio))?"
)


def resolve_request(messages: Sequence[str]) -> dict[str, str]:
    """Aplica as correções na ordem dos turnos do usuário. Exige um pedido completo."""
    if isinstance(messages, str) or not isinstance(messages, Sequence):
        raise ValueError("Informe uma sequência de mensagens.")
    request: dict[str, str] = {}
    for index, message in enumerate(messages, start=1):
        if not isinstance(message, str):
            raise ValueError(f"Turno {index} inválido.")
        text = unicodedata.normalize("NFC", message).casefold().strip().rstrip(".?!")
        turn = _TURN.fullmatch(re.sub(r"[,\s]+", " ", text))
        if not turn or not (turn["day"] or turn["time"]):
            raise ValueError(f"Turno {index} ambíguo ou fora da gramática de agendamento.")
        if turn["same_day"] and "day" not in request:
            raise ValueError("Falta o dia anterior para manter o mesmo dia.")
        if turn["same_time"] and "time" not in request:
            raise ValueError("Falta o horário anterior para manter o mesmo horário.")
        if day := turn["day"]:
            day = day.removesuffix("-feira")
            request["day"] = {"terca": "terça", "sabado": "sábado"}.get(day, day)
        if clock := turn["time"]:
            hour, minute = re.split("[h:]", clock)
            try:
                value = time(int(hour), int(minute or 0))
            except ValueError as exc:
                raise ValueError(f"Horário inválido no turno {index}.") from exc
            request["time"] = value.strftime("%H:%M")
    if "day" not in request or "time" not in request:
        raise ValueError("Informe dia e horário para a reunião.")
    return request


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("messages", nargs="*", default=_EXAMPLE, help="Uma fala por argumento.")
    parser.add_argument("--window", type=int, help="Quantidade de mensagens visíveis.")
    args = parser.parse_args(argv)
    try:
        memory = WindowMemory(size=args.window if args.window is not None else len(args.messages))
        for content in args.messages:
            memory.add(Message("user", content))
        request = resolve_request([turn.content for turn in memory.context()])
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(request, ensure_ascii=False))


if __name__ == "__main__":
    main()
