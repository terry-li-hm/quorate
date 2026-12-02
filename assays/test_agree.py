"""Offline tests of agree's ballot protocol and CLI integration."""

import asyncio
import json
import random
import re
from collections import defaultdict
from io import StringIO

import pytest
from rich.console import Console

from quorate import cli, runlog
from quorate.config import DEFAULT_AGREE_SEATS, ModelCallResult, ModelEntry, ReasoningEffort
from quorate.modes import agree

QUESTION = "Which storage format should we use?"
OPTIONS = ("JSON", "YAML")
NAMES = [seat.name for seat in DEFAULT_AGREE_SEATS]
MODELS = [seat.model for seat in DEFAULT_AGREE_SEATS]
PROPOSALS = ("Use JSON.", "Use YAML.", "Use TOML.", "Use plain text.")


class ScriptedRunner:
    def __init__(self, *rounds):
        self.rounds = rounds
        self.calls = defaultdict(list)

    async def __call__(self, entry, messages, timeout, effort):
        calls = self.calls[entry.model]
        number = len(calls)
        calls.append((messages, timeout, effort))
        text = self.rounds[number][MODELS.index(entry.model)]
        if isinstance(text, Exception):
            raise text
        return ModelCallResult(
            entry.name, entry.model, text, "scripted", tokens_in=12, tokens_out=7
        )

    def prompt(self, model, number):
        messages, _, _ = self.calls[model][number]
        return "\n\n".join(message.content for message in messages)


@pytest.fixture(autouse=True)
def records(monkeypatch):
    recorded = []
    monkeypatch.setattr(runlog, "append", recorded.append)
    return recorded


def run(runner, **kwargs):
    return asyncio.run(agree.run_agree(QUESTION, seat_runner=runner, seed=17, **kwargs))


def ballot(*letters):
    return tuple(f"CHOICE: {letter}" for letter in letters)


def blind_positions():
    return tuple(f"Consider trade-offs.\nPOSITION: {proposal}" for proposal in PROPOSALS)


def test_all_choose_b_in_blind_ballot(records):
    runner = ScriptedRunner(ballot(*"BBBB"))
    result = run(runner, options=OPTIONS, json_output=True)

    assert result["outcome"] == "agreed"
    assert len(result["rounds"]) == 1
    assert result["agreed_position"] == {"letter": "B", "text": "YAML"}
    assert result["seats"] == NAMES
    assert result["options"] == list(OPTIONS)
    assert result["final_choices"] == dict.fromkeys(NAMES, "B")
    assert result["terminal"]["status"] == "complete"
    for model in MODELS:
        assert len(runner.calls[model]) == 1
        assert runner.calls[model][0][1:] == (300, ReasoningEffort.HIGH)
        assert "A: JSON\nB: YAML" in runner.prompt(model, 0)
        assert "CHOICE: <letter>" in runner.prompt(model, 0)
    assert result["rounds"][0]["responses"][0] == {
        "seat": NAMES[0],
        "choice": "B",
        "parsed": True,
        "response": "CHOICE: B",
        "provider": "scripted",
        "latency_s": 0.0,
        "tokens": {"input": 12, "output": 7},
    }
    assert len(records) == 1
    assert result["run_id"] == records[0].ts


def test_open_positions_agree_after_one_challenge(records):
    runner = ScriptedRunner(blind_positions(), ballot(*"AAAA"))
    result = run(runner, json_output=True)

    assert result["outcome"] == "agreed"
    assert [row["round"] for row in result["rounds"]] == [0, 1]
    assert result["shuffle_seed"] == 17
    order = list(PROPOSALS)
    random.Random(result["shuffle_seed"]).shuffle(order)
    assert result["positions"] == dict(zip("ABCD", order, strict=True))
    assert result["agreed_position"] == {"letter": "A", "text": order[0]}
    assert result["changed_views"] == [
        name for name, proposal in zip(NAMES, PROPOSALS, strict=True) if proposal != order[0]
    ]
    assert len(records) == 1
    record = records[0].to_dict()
    assert record["mode"] == "agree"
    assert record["outcome"] == "agreed"
    assert len(record["models"]) == 8
    assert all(model["calls"] == 2 for model in record["model_usage"])
    assert "Consider trade-offs" not in json.dumps(record)


def test_split_after_two_challenges_shows_human_panels():
    runner = ScriptedRunner(*(ballot(*"AABB"),) * 3)
    out = StringIO()
    result = run(runner, options=OPTIONS, console=Console(file=out, width=100))

    assert result["outcome"] == "split"
    assert [row["round"] for row in result["rounds"]] == [0, 1, 2]
    assert result["agreed_position"] is None
    assert result["changed_views"] == []
    assert result["terminal"]["status"] == "complete"
    text = out.getvalue()
    for name in NAMES:
        assert text.count(name) == 3
    assert text.splitlines()[-1] == "Split after 2 challenge rounds: A \u00d72, B \u00d72"


def test_new_position_is_appended_for_next_round():
    runner = ScriptedRunner(
        blind_positions(),
        ("CHOICE: NEW\nPOSITION: Combine JSON and YAML.", *ballot(*"EAA")),
        ballot(*"EEEE"),
    )
    result = run(runner, json_output=True)

    assert result["outcome"] == "agreed"
    assert result["positions"]["E"] == "Combine JSON and YAML."
    first, second, *_ = result["rounds"][1]["responses"]
    assert (first["choice"], first["parsed"]) == ("NEW", True)
    assert (second["choice"], second["parsed"]) == (None, False)  # E wasn't on that ballot
    assert result["agreed_position"] == {"letter": "E", "text": "Combine JSON and YAML."}
    for model in MODELS:
        assert "E: Combine JSON and YAML." in runner.prompt(model, 2)


def test_blind_error_drops_seat_but_three_continue():
    runner = ScriptedRunner(
        (*ballot(*"ABB"), "[Error: route failed]"),
        ballot(*"BBB"),
    )
    result = run(runner, options=OPTIONS, json_output=True)

    assert result["outcome"] == "agreed"
    assert result["quorum_target"] == 3
    assert len(result["rounds"]) == 2
    assert len(result["rounds"][1]["responses"]) == 3
    assert len(runner.calls[MODELS[-1]]) == 1
    assert result["final_choices"][NAMES[-1]] is None
    assert result["changed_views"] == NAMES[:1]
    assert result["terminal"]["status"] == "partial"


def test_two_blind_errors_stop_without_quorum():
    runner = ScriptedRunner(
        (*ballot(*"BB"), RuntimeError("private error"), "[Error: route failed]")
    )
    result = run(runner, options=OPTIONS, json_output=True)

    assert result["outcome"] == "no_quorum"
    assert len(result["rounds"]) == 1
    assert result["agreed_position"] is None
    assert result["terminal"]["reason_code"] == "no_quorum"
    assert result["terminal"]["failed_phase"] == "responses"
    assert "private error" not in json.dumps(result)


def test_challenge_cannot_lower_quorum_after_blind_dropout():
    error = "[Error: unreachable]"
    runner = ScriptedRunner((*ballot(*"ABB"), error), (*ballot(*"BB"), error))
    result = run(runner, options=OPTIONS, json_output=True)

    assert result["outcome"] == "no_quorum"
    assert result["quorum_target"] == 3
    assert len(result["rounds"]) == 2


@pytest.mark.parametrize(
    "unparsed", ["Use YAML.", "CHOICE: B\nChoice: z", "CHOICE: NEW\nPOSITION: XML."]
)
def test_unparsed_choice_blocks_agreement(unparsed):
    runner = ScriptedRunner((*ballot(*"BBB"), unparsed), ballot(*"BBBB"))
    result = run(runner, options=OPTIONS, json_output=True)

    assert result["outcome"] == "agreed"
    assert len(result["rounds"]) == 2
    assert result["rounds"][0]["responses"][-1]["parsed"] is False
    assert result["rounds"][0]["responses"][-1]["choice"] is None


def test_challenge_prompts_anonymize_and_shuffle_each_previous_round():
    def answers(number, votes):
        return tuple(
            f"Argument {number}.{i} from {seat.name.upper()} ({seat.model}).\nCHOICE: {vote}"
            for i, (seat, vote) in enumerate(zip(DEFAULT_AGREE_SEATS, votes, strict=True), 1)
        )

    runner = ScriptedRunner(answers(0, "AABB"), answers(1, "AABB"), ballot(*"AABB"))
    result = run(runner, options=OPTIONS, context=f"Public example: {MODELS[0]}", json_output=True)

    assert result["outcome"] == "split"
    for number in (1, 2):
        order = list(range(1, 5))
        random.Random(result["shuffle_seed"] + number).shuffle(order)
        for model in MODELS:
            prompt = runner.prompt(model, number)
            assert QUESTION in prompt
            assert "Public example" in prompt
            assert "One of the answers may be your own" in prompt
            assert re.findall(r"^Answer (\d):$", prompt, re.M) == list("1234")
            assert re.findall(rf"Argument {number - 1}\.(\d)", prompt) == list(map(str, order))
            assert all(identifier.lower() not in prompt.lower() for identifier in NAMES + MODELS)


def test_rejects_max_rounds_three(monkeypatch, capsys):
    runner = ScriptedRunner()
    monkeypatch.setattr(agree, "_subscription_seat_runner", runner)
    with pytest.raises(ValueError, match="--max-rounds must be 1 or 2"):
        run(runner, max_rounds=3, json_output=True)
    with pytest.raises(SystemExit) as exc:
        cli.app(["agree", QUESTION, "--max-rounds", "3", "--json"])
    assert exc.value.code != 0
    output = capsys.readouterr()
    assert "--max-rounds must be 1 or 2" in output.out + output.err
    assert not runner.calls


def test_rejects_unsupported_seat_before_calling():
    runner = ScriptedRunner()
    seats = [*DEFAULT_AGREE_SEATS[:2], ModelEntry("Grok", "x-ai/grok-4")]
    with pytest.raises(ValueError, match="Unsupported agree seat 'x-ai/grok-4'"):
        run(runner, seats=seats, json_output=True)
    assert not runner.calls


def test_cli_end_to_end_scripted(monkeypatch, capsys):
    runner = ScriptedRunner(ballot(*"ABA"), ballot(*"BBB"))
    monkeypatch.setattr(agree, "_subscription_seat_runner", runner)
    with pytest.raises(SystemExit) as exc:
        cli.app(
            [
                "agree",
                QUESTION,
                "--context=A public example.",
                f"--option={OPTIONS[0]}",
                f"--option={OPTIONS[1]}",
                "--seats= opus,fable,neon ",
                "--max-rounds=1",
                "--timeout=24.5",
                "--json",
            ]
        )
    assert exc.value.code == 0
    raw = capsys.readouterr().out
    envelope = json.loads(raw)
    print(raw, end="")  # Keep the real CLI envelope visible in the scripted proof run.

    assert envelope["ok"] is True
    result = envelope["result"]
    assert result["outcome"] == "agreed"
    assert result["seats"] == NAMES[:3]
    assert result["agreed_position"] == {"letter": "B", "text": "YAML"}
    assert [row["round"] for row in result["rounds"]] == [0, 1]
    assert result["options"] == list(OPTIONS)
    assert runner.calls[MODELS[0]][1][1:] == (24.5, ReasoningEffort.HIGH)
    assert "A public example." in runner.prompt(MODELS[0], 1)
