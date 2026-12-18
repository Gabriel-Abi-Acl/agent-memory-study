"""Uma conversa, dois fatos independentes e uma correção antes de gravar na agenda."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_memory_study.eval_dialogues import load_eval_dialogues
from agent_memory_study.metrics import locate_probe_turn
from agent_memory_study.reschedule import main, resolve_request

FIXTURE = Path(__file__).parents[1] / "data" / "eval" / "reschedule.v1.jsonl"


def test_fixture_keeps_time_and_overrides_day() -> None:
    (dialogue,) = load_eval_dialogues(FIXTURE)
    time_probe, day_probe = dialogue.probes
    turns = dialogue.turns[: locate_probe_turn(dialogue, time_probe)]
    messages = [turn.content for turn in turns if turn.role == "user"]

    initial = resolve_request(messages[:1])
    final = resolve_request(messages)

    assert initial == {"day": "quinta", "time": "15:00"}
    assert final == {"day": "sexta", "time": "15:00"}
    assert day_probe.type == "fact_update"
    assert day_probe.reference_answer == final["day"]
    assert time_probe.type == "immediate_recall"
    assert time_probe.reference_answer == final["time"].replace(":00", "h")


@pytest.mark.parametrize(
    ("messages", "day", "clock"),
    [
        (
            [
                "Vamos marcar para segunda às 9h?",
                "Melhor na terça, no mesmo horário.",
                "Pode ser às 14h30?",
            ],
            "terça",
            "14:30",
        ),
        (["Quarta-feira às 9h", "No mesmo dia, às 16:05"], "quarta", "16:05"),
        (["sexta 23h59", "Melhor no SABADO, no mesmo horario."], "sábado", "23:59"),
        (["Domingo às 8h", "Na verdade, terça-feira 00:00"], "terça", "00:00"),
        (["Marque para segunda", "às 13h", "quarta"], "quarta", "13:00"),
    ],
)
def test_applies_only_the_updates_in_each_turn(messages: list[str], day: str, clock: str) -> None:
    assert resolve_request(messages) == {"day": day, "time": clock}


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [""],
        ["quinta"],
        ["às 15h"],
        ["sexta, no mesmo horário"],
        ["no mesmo dia às 15h"],
        ["quinta às 15h", "sexta ou sábado?"],
        ["quinta às 15h", "não quero sexta"],
        ["quinta às 15h", "sexta de manhã"],
        ["quinta às 15h", "sexta às 9h ou 10h"],
        ["sexta às 24h"],
        ["sexta 9:60"],
        ["sexta 15h5"],
        ["sexta15h"],
    ],
)
def test_never_guesses_missing_invalid_or_ambiguous_values(messages: list[str]) -> None:
    with pytest.raises(ValueError):
        resolve_request(messages)


def test_cli_refuses_to_book_when_the_first_message_is_lost(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main([])
    assert json.loads(capsys.readouterr().out) == {"day": "sexta", "time": "15:00"}

    with pytest.raises(SystemExit) as error:
        main(["--window", "1"])
    assert error.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "Falta o horário anterior" in output.err
