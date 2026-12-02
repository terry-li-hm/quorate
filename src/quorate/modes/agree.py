"""Subscription-only panel with a blind round and anonymous challenges."""

from __future__ import annotations

import asyncio
import random
import re
import secrets
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from string import ascii_uppercase
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from quorate import api, prompts, runlog
from quorate.config import (
    DEFAULT_AGREE_SEATS,
    Message,
    ModelCallResult,
    ModelEntry,
    ReasoningEffort,
)
from quorate.modes import terminal

SeatRunner = Callable[
    [ModelEntry, list[Message], float, ReasoningEffort], Awaitable[ModelCallResult]
]
_SubscriptionRoute = Callable[
    [str, list[Message], float, ReasoningEffort | None], Awaitable[api.ProviderResult]
]
_CHOICE = re.compile(r"^\s*CHOICE:\s*([A-Z]|NEW)\b", re.IGNORECASE | re.ASCII)
_POSITION = re.compile(r"^\s*POSITION:\s*(\S.*?)\s*$", re.IGNORECASE)


def _route(model: str) -> tuple[str, _SubscriptionRoute]:
    routes = {
        "anthropic": ("claude-print", api._claude_print),
        "google": ("antigravity-cli", api._antigravity_prompt),
        "openai": ("codex-exec", api._codex_exec),
    }
    prefix, _, bare = model.partition("/")
    if prefix not in routes or not bare:
        raise ValueError(
            f"Unsupported agree seat {model!r}; use an anthropic/, google/, or openai/ model ID"
        )
    return routes[prefix]


def _validate_seats(seats: Sequence[ModelEntry]) -> list[ModelEntry]:
    if not 3 <= len(seats) <= 6:
        raise ValueError("--seats requires 3 to 6 seats")
    roster: list[ModelEntry] = []
    used: set[str] = set()
    for entry in seats:
        _route(entry.model)
        # Names are also the keys of final_choices, even for repeated seats.
        name, suffix = entry.name, 1
        while name in used:
            suffix += 1
            name = f"{entry.name} ({suffix})"
        used.add(name)
        roster.append(entry._replace(name=name))
    return roster


async def _subscription_seat_runner(
    entry: ModelEntry, messages: list[Message], timeout: float, effort: ReasoningEffort
) -> ModelCallResult:
    provider, run = _route(entry.model)
    start = time.monotonic()
    content, tokens = await run(entry.model, messages, timeout, effort)
    usage = tokens or {}
    return ModelCallResult(
        name=entry.name,
        model_id=entry.model,
        response=content,
        provider=provider,
        latency_s=time.monotonic() - start,
        tokens_in=usage.get("tokens_in"),
        tokens_out=usage.get("tokens_out"),
    )


async def _attempt(
    runner: SeatRunner, entry: ModelEntry, messages: list[Message], timeout: float
) -> ModelCallResult:
    start = time.monotonic()
    try:
        return await runner(entry, messages, timeout, ReasoningEffort.HIGH)
    except Exception:
        provider, _ = _route(entry.model)
        return ModelCallResult(
            entry.name,
            entry.model,
            "[Error: seat route failed]",
            provider,
            time.monotonic() - start,
        )


def _position(line: str) -> str | None:
    match = _POSITION.fullmatch(line)
    return match[1] if match else None


def _ballot(
    response: str, positions: dict[str, str], allow_new: bool
) -> tuple[str | None, str | None]:
    lines = [line for line in response.splitlines() if line.strip()]
    for index in range(len(lines) - 1, -1, -1):
        match = _CHOICE.match(lines[index])
        if not match:
            continue
        choice = match[1].upper()
        if choice in positions:
            return choice, None
        if choice == "NEW" and allow_new and index == len(lines) - 2:
            if proposal := _position(lines[-1]):
                return choice, proposal
        break
    return None, None


def _parse_round(
    results: dict[str, ModelCallResult],
    positions: dict[str, str],
    *,
    blind_open: bool,
    allow_new: bool,
    seed: int,
) -> tuple[dict[str, str | None], dict[str, str | None]]:
    raw: dict[str, str | None] = dict.fromkeys(results)
    proposals = []
    for name, result in results.items():
        if result.is_error:
            continue
        if blind_open:
            proposal = _position(result.response.rstrip().rsplit("\n", 1)[-1])
        else:
            raw[name], proposal = _ballot(result.response, positions, allow_new)
        if proposal is not None:
            proposals.append((name, proposal))

    if blind_open:
        random.Random(seed).shuffle(proposals)
    # A letter introduced this round was not on this round's ballot.
    choices = raw.copy()
    for name, proposal in proposals:
        letter = ascii_uppercase[len(positions)]
        positions[letter] = proposal
        choices[name] = letter
        if blind_open:
            raw[name] = letter
    return raw, choices


def _prompt_data(question: str, context: str | None, positions: dict[str, str]) -> str:
    sections = [f"Question:\n{question}"]
    if context:
        sections.append(f"Context:\n{context}")
    if positions:
        sections.append("Positions:\n" + "\n".join(f"{k}: {v}" for k, v in positions.items()))
    return "\n\n".join(sections)


def _anonymizer(seats: list[ModelEntry]) -> Callable[[str], str]:
    identifiers = {value for entry in seats for value in (entry.name, entry.model) if value}
    pattern = re.compile(
        "|".join(re.escape(value) for value in sorted(identifiers, key=len, reverse=True)),
        re.IGNORECASE,
    )
    return lambda text: pattern.sub("[redacted]", text)


def _response_row(name: str, result: ModelCallResult, choice: str | None) -> dict[str, Any]:
    tokens = None
    if result.tokens_in is not None or result.tokens_out is not None:
        tokens = {"input": result.tokens_in, "output": result.tokens_out}
    return {
        "seat": name,
        "choice": choice,
        "parsed": choice is not None,
        "error" if result.is_error else "response": result.response,
        "provider": result.provider,
        "latency_s": round(result.latency_s, 2),
        "tokens": tokens,
    }


async def run_agree(
    question: str,
    context: str | None = None,
    *,
    options: Sequence[str] = (),
    seats: Sequence[ModelEntry] | None = None,
    max_rounds: int = 2,
    timeout: float = 300,
    console: Console | None = None,
    json_output: bool = False,
    seat_runner: SeatRunner | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run a blind ballot and up to two challenges, with a fixed quorum target."""
    if max_rounds not in (1, 2):
        raise ValueError("--max-rounds must be 1 or 2")
    if options and not 2 <= len(options) <= 6:
        raise ValueError("--option requires 2 to 6 options")
    roster = _validate_seats(DEFAULT_AGREE_SEATS if seats is None else seats)
    console = console or Console(quiet=json_output)
    runner = seat_runner or _subscription_seat_runner
    shuffle_seed = secrets.randbits(32) if seed is None else seed
    redact = _anonymizer(roster)
    positions = dict(zip(ascii_uppercase, options))
    rounds: list[dict[str, Any]] = []
    all_results: list[ModelCallResult] = []
    dropped: list[ModelCallResult] = []
    first_choices: dict[str, str | None] = {}
    choices: dict[str, str | None] = {}
    results: list[ModelCallResult] = []
    active = roster
    outcome = "split"
    agreed_position = None
    start = time.monotonic()

    for number in range(max_rounds + 1):
        data = _prompt_data(question, context, positions)
        if number == 0:
            ending = prompts.AGREE_CHOICE if options else prompts.AGREE_BLIND_POSITION
            instructions = f"{prompts.AGREE_BLIND}\n{ending}"
            inputs = [data] * len(active)
        else:
            instructions = f"{prompts.AGREE_CHALLENGE}\n{prompts.AGREE_CHOICE}"
            if not options:
                instructions += f"\n{prompts.AGREE_ALLOW_NEW}"
            answers = [redact(result.response) for result in results if not result.is_error]
            random.Random(shuffle_seed + number).shuffle(answers)
            answers_text = "\n\n".join(f"Answer {i}:\n{text}" for i, text in enumerate(answers, 1))
            shared = f"{redact(data)}\n\nPrevious-round answers:\n\n{answers_text}"
            inputs = [
                f"{shared}\n\nYour previous choice: {choices[entry.name] or 'no parsed choice'}."
                for entry in active
            ]

        tasks = [
            _attempt(runner, entry, [Message.system(instructions), Message.user(text)], timeout)
            for entry, text in zip(active, inputs, strict=True)
        ]
        results = await asyncio.gather(*tasks)
        all_results.extend(results)
        # Blind-round failures are not retried, but still count against the configured quorum.
        success_count, target, quorum = api.quorum_health(results + dropped)
        if number == 0:
            initial_success = success_count
            dropped = [result for result in results if result.is_error]

        by_seat = {entry.name: result for entry, result in zip(active, results, strict=True)}
        raw, choices = _parse_round(
            by_seat,
            positions,
            blind_open=number == 0 and not options,
            allow_new=not options,
            seed=shuffle_seed,
        )
        responses = [_response_row(name, result, raw[name]) for name, result in by_seat.items()]
        rounds.append({"round": number, "responses": responses})
        if not json_output:
            for name, result in by_seat.items():
                console.print(
                    Panel(
                        Text(result.response) if result.is_error else Markdown(result.response),
                        title=Text(f"Round {number} · {name}"),
                        subtitle=choices[name],
                        border_style="red" if result.is_error else "dim",
                    )
                )

        if number == 0:
            first_choices = choices
            active = [entry for entry in active if not by_seat[entry.name].is_error]
        if not quorum:
            outcome = "no_quorum"
            break
        distinct = {choices[name] for name, result in by_seat.items() if not result.is_error}
        if (options or number > 0) and len(distinct) == 1:
            if letter := distinct.pop():
                agreed_position = {"letter": letter, "text": positions[letter]}
                outcome = "agreed"
                break

    duration = time.monotonic() - start
    record = runlog.build_record(
        mode="agree", results=all_results, total_duration_s=duration, outcome=outcome
    )
    runlog.append(record)
    final_choices = {entry.name: choices.get(entry.name) for entry in roster}
    if not json_output:
        if agreed_position:
            summary = f"Agreed on {agreed_position['letter']}: {agreed_position['text']}"
        elif outcome == "no_quorum":
            summary = f"No quorum in round {number}: {success_count} responded, {target} required"
        else:
            counts = Counter(choice or "unparsed or missing" for choice in final_choices.values())
            tally = ", ".join(f"{choice} \u00d7{count}" for choice, count in sorted(counts.items()))
            unit = "round" if number == 1 else "rounds"
            summary = f"Split after {number} challenge {unit}: {tally}"
        console.print(summary, markup=False, highlight=False)
    return {
        "run_id": record.ts,
        "question": question,
        "seats": [entry.name for entry in roster],
        "options": list(options),
        "positions": positions,
        "shuffle_seed": shuffle_seed,
        "rounds": rounds,
        "outcome": outcome,
        "agreed_position": agreed_position,
        "final_choices": final_choices,
        "changed_views": [
            name for name, choice in final_choices.items() if choice != first_choices[name]
        ],
        "success_count": initial_success,
        "failed_count": len(dropped),
        "quorum_target": target,
        "quorum_achieved": quorum,
        "duration_s": round(duration, 1),
        "terminal": (
            terminal.failed("responses", "no_quorum")
            if outcome == "no_quorum"
            else terminal.finished(missing_contributions=any(r.is_error for r in all_results))
        ),
    }
