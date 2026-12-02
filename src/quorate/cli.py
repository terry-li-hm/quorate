"""CLI entry point using cyclopts — subcommand per mode."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Annotated, Never

import cyclopts
from porin import EXIT_ERROR, CommandTree, action, emit_err, emit_ok, err
from rich.console import Console

from quorate import __version__


def _is_agent() -> bool:
    """True when stdout is a pipe/redirect (agent consuming), not a TTY."""
    return not sys.stdout.isatty()


# --- Command tree (bare invocation → agent self-discovery) ---

_tree = CommandTree("quorate")
_tree.add_command(
    "council",
    description="Full deliberation — blind phase, debate, judge synthesis, critique",
    params=[
        {"name": "question", "type": "string", "required": True},
        {
            "name": "--context",
            "type": "string",
            "description": "Non-sensitive context file(s) or text; repeatable",
        },
        {
            "name": "--persona",
            "type": "string",
            "description": "Public, synthetic, or sanitized persona file",
        },
        {
            "name": "--deep",
            "type": "boolean",
            "default": False,
            "description": "Force 2+ debate rounds",
        },
        {
            "name": "--no-divergence",
            "type": "boolean",
            "default": False,
            "description": "Skip the blind divergence score taken before the debate",
        },
        {
            "name": "--shuffle-traces",
            "type": "boolean",
            "default": False,
            "description": "Shuffle synthesis trace order before judge",
        },
        {
            "name": "--prune-cot",
            "type": "boolean",
            "default": False,
            "description": "Prune hedge/self-questioning text before judge",
        },
        {
            "name": "--local",
            "type": "boolean",
            "default": False,
            "description": "Use only Codex and Gemini over a sanitized workspace snapshot",
        },
        {
            "name": "--workspace",
            "type": "string",
            "description": "Public, synthetic, or sanitized workspace; requires --local",
        },
        {
            "name": "--json",
            "type": "boolean",
            "default": False,
            "description": "Force JSON in TTY (auto in pipes)",
        },
    ],
    annotations={"readonly": True},
)
_tree.add_command(
    "quick",
    description="Parallel queries — all models answer independently",
    params=[
        {"name": "question", "type": "string", "required": True},
        {
            "name": "--context",
            "type": "string",
            "description": "Non-sensitive context file(s) or text; repeatable",
        },
        {
            "name": "--persona",
            "type": "string",
            "description": "Public, synthetic, or sanitized persona file",
        },
        {
            "name": "--local",
            "type": "boolean",
            "default": False,
            "description": "Use only Codex and Gemini over a sanitized workspace snapshot",
        },
        {
            "name": "--workspace",
            "type": "string",
            "description": "Public, synthetic, or sanitized workspace; requires --local",
        },
        {"name": "--json", "type": "boolean", "default": False},
    ],
    annotations={"readonly": True},
)
_tree.add_command(
    "agree",
    description="Subscription-only consensus panel — blind ballot and anonymous challenges",
    params=[
        {"name": "question", "type": "string", "required": True},
        {
            "name": "--context",
            "type": "string",
            "description": "Non-sensitive context file(s) or text; repeatable",
        },
        {"name": "--option", "type": "string", "description": "Fixed ballot option; repeatable"},
        {
            "name": "--seats",
            "type": "string",
            "description": "3 to 6 comma-separated seat IDs or aliases",
        },
        {"name": "--max-rounds", "type": "integer", "default": 2},
        {"name": "--timeout", "type": "number", "default": 300},
        {"name": "--json", "type": "boolean", "default": False},
    ],
    annotations={"readonly": True},
)
_tree.add_command(
    "rate",
    description="Rate an agree run and show the kill rule",
    params=[
        {"name": "value", "type": "string", "description": "Rating (c/i/u/w/t or full word)"},
        {"name": "--run", "type": "string", "description": "Run ID; defaults to latest unrated"},
        {"name": "--json", "type": "boolean", "default": False},
    ],
    annotations={"readonly": False},
)
_tree.add_command(
    "benchmark",
    description="Run fixed synthetic roster canaries and save a dated health snapshot",
    params=[
        {
            "name": "--timeout",
            "type": "number",
            "default": 90,
            "description": (
                "Requested per-route timeout in seconds; thinking models use at least 180"
            ),
        },
        {
            "name": "--no-save",
            "type": "boolean",
            "default": False,
            "description": "Do not write the dated local snapshot",
        },
        {"name": "--json", "type": "boolean", "default": False},
    ],
    annotations={"readonly": True},
)
_tree.add_command(
    "usage",
    description="Summarize rolling route usage, reliability, latency, and API cost",
    params=[
        {
            "name": "--days",
            "type": "integer",
            "default": 30,
            "description": "Rolling observation window",
        },
        {
            "name": "--no-save",
            "type": "boolean",
            "default": False,
            "description": "Do not write the dated local snapshot",
        },
        {"name": "--json", "type": "boolean", "default": False},
    ],
    annotations={"readonly": True},
)
_tree.add_command(
    "brainstorm",
    description="Divergent ideation — independent lenses, cross-pollination, curated shortlist",
    params=[
        {"name": "question", "type": "string", "required": True},
        {
            "name": "--context",
            "type": "string",
            "description": "Non-sensitive context file(s) or text; repeatable",
        },
        {
            "name": "--local",
            "type": "boolean",
            "default": False,
            "description": "Use only Codex and Gemini over a sanitized workspace snapshot",
        },
        {
            "name": "--workspace",
            "type": "string",
            "description": "Public, synthetic, or sanitized workspace; requires --local",
        },
        {"name": "--json", "type": "boolean", "default": False},
    ],
    annotations={"readonly": True},
)
_tree.add_command(
    "redteam",
    description="Adversarial stress-test — find what breaks",
    params=[
        {"name": "question", "type": "string", "required": True},
        {
            "name": "--context",
            "type": "string",
            "description": "Non-sensitive context file(s) or text; repeatable",
        },
    ],
    annotations={"readonly": True},
)
_tree.add_command(
    "premortem",
    description="Assume failure, write past-tense narratives",
    params=[
        {"name": "question", "type": "string", "required": True},
        {
            "name": "--context",
            "type": "string",
            "description": "Non-sensitive context file(s) or text; repeatable",
        },
    ],
    annotations={"readonly": True},
)
_tree.add_command(
    "oxford",
    description="Binary debate — structured FOR vs AGAINST",
    params=[
        {"name": "question", "type": "string", "required": True},
        {
            "name": "--context",
            "type": "string",
            "description": "Non-sensitive context file(s) or text; repeatable",
        },
        {
            "name": "--shuffle-traces",
            "type": "boolean",
            "default": False,
            "description": "Shuffle synthesis trace order before judge",
        },
        {
            "name": "--prune-cot",
            "type": "boolean",
            "default": False,
            "description": "Prune hedge/self-questioning text before judge",
        },
    ],
    annotations={"readonly": True},
)
_tree.add_command(
    "discuss",
    description="Open roundtable — no judge, conversational",
    params=[
        {"name": "question", "type": "string", "required": True},
        {
            "name": "--context",
            "type": "string",
            "description": "Non-sensitive context file(s) or text; repeatable",
        },
        {
            "name": "--shuffle-traces",
            "type": "boolean",
            "default": False,
            "description": "Shuffle synthesis trace order before judge",
        },
        {
            "name": "--prune-cot",
            "type": "boolean",
            "default": False,
            "description": "Prune hedge/self-questioning text before judge",
        },
    ],
    annotations={"readonly": True},
)


app = cyclopts.App(
    name="quorate",
    help=(
        "Multi-model deliberation CLI — frontier LLMs debate, then judge. "
        "Inputs are sent to multiple external providers; use non-sensitive material only."
    ),
    version=__version__,
)


# --- Shared parameter resolution ---

PROTECTED_ROOTS_ENV = "QUORATE_PROTECTED_ROOTS"


def _configured_protected_roots() -> tuple[Path, ...]:
    """Return configured roots whose files must never leave the machine."""
    roots: list[Path] = []
    for raw_root in os.environ.get(PROTECTED_ROOTS_ENV, "").split(os.pathsep):
        if not raw_root.strip():
            continue
        try:
            roots.append(Path(raw_root).expanduser().resolve())
        except (OSError, RuntimeError, ValueError) as exc:
            Console().print(f"[red]Invalid {PROTECTED_ROOTS_ENV} entry:[/red] {raw_root} ({exc})")
            raise SystemExit(1) from exc
    return tuple(roots)


def _refuse_protected_file(path: Path, input_kind: str) -> None:
    """Fail closed when a file resolves inside a configured protected root."""
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        Console().print(f"[red]Could not safely resolve {input_kind} file:[/red] {path} ({exc})")
        raise SystemExit(1) from exc

    if any(resolved.is_relative_to(root) for root in _configured_protected_roots()):
        Console().print(f"[red]Refusing protected {input_kind} file:[/red] {path}")
        Console().print(
            "[dim]Quorate sends inputs to multiple external model providers. "
            "Use only a deliberately sanitized copy outside protected roots.[/dim]"
        )
        raise SystemExit(1)


def _safe_is_file(path: Path) -> bool:
    """Path.is_file() that treats an over-long or invalid path name as not-a-file.

    A question or context string longer than the OS filename limit raises
    OSError from stat(); such input is inline text, not a path.
    """
    try:
        return path.is_file()
    except OSError:
        return False


def _resolve_question(question: str | None) -> str:
    if question:
        path = Path(question).expanduser()
        if _safe_is_file(path):
            _refuse_protected_file(path, "question")
            return path.read_text().strip()
        return question
    # No question — emit command tree for agent discovery
    if _is_agent():
        emit_ok("quorate", _tree.to_dict())
        raise SystemExit(0)
    Console().print("[red]No question provided.[/red]")
    raise SystemExit(1)


def _resolve_context(context: tuple[str, ...]) -> str | None:
    """Resolve context: each item can be a file path or inline text. Multiple items concatenated."""
    if not context:
        return None
    parts = []
    for item in context:
        path = Path(item).expanduser()
        if _safe_is_file(path):
            _refuse_protected_file(path, "context")
            parts.append(path.read_text().strip())
        else:
            parts.append(item)
    return "\n\n---\n\n".join(parts)


PERSONA_PREFIX = (
    "PERSONA INSTRUCTION: You are reviewing as the principal whose stakeholder profile follows."
    " Adopt this principal's voice, posture, attention budget, decision-thresholds, and what they"
    " read for. Speak in the first person. Respond as they would respond, not as a generic"
    " reviewer. Cite the profile fields you are leaning on (e.g. 'profile §Voice — joint threshold"
    " development'). Do not break character.\n\nSTAKEHOLDER PROFILE:\n"
)


def _resolve_persona(persona: str | None) -> str | None:
    """Resolve persona: file path → wrapped persona-prompt text. Returns None if not given."""
    if not persona:
        return None
    path = Path(persona).expanduser()
    if not _safe_is_file(path):
        Console().print(f"[red]Persona file not found:[/red] {persona}")
        raise SystemExit(1)
    _refuse_protected_file(path, "persona")
    return PERSONA_PREFIX + path.read_text().strip()


def _merge_persona_context(persona_text: str | None, context_text: str | None) -> str | None:
    """Prepend persona block to context. Both optional."""
    if persona_text and context_text:
        return f"{persona_text}\n\n---\n\n{context_text}"
    return persona_text or context_text


def _resolve_local_runner(local: bool, workspace: str | None):
    """Validate paired local-mode flags and construct the isolated runner."""
    if local != bool(workspace):
        Console().print("[red]--local and --workspace must be supplied together.[/red]")
        raise SystemExit(1)
    if not local:
        return None

    from quorate.local import LocalRunner, WorkspaceBoundaryError, build_workspace_snapshot

    try:
        snapshot = build_workspace_snapshot(
            workspace or "",
            protected_roots=_configured_protected_roots(),
        )
    except WorkspaceBoundaryError as exc:
        Console().print(f"[red]Refusing local workspace:[/red] {exc}")
        raise SystemExit(1) from exc
    return LocalRunner(snapshot)


def _emit_result(command: str, result: str | dict | None, json_output: bool) -> None:
    """Emit terminal failures or, in JSON mode, a porin envelope."""
    if isinstance(result, dict) and "terminal" in result:
        terminal = result["terminal"]
        status = terminal["status"]
        counts = (
            f"{result['success_count']} successful initial responses, "
            f"{result['failed_count']} failed; {result['quorum_target']} required"
        )
        if status == "failed":
            reason = "No quorum" if terminal["reason_code"] == "no_quorum" else result["error"]
            message = f"Failed in {terminal['failed_phase']}: {reason} ({counts})"
            if json_output:
                _emit_failure(command, result, message, terminal["exit_code"])
            Console(stderr=True).print(message)
            raise SystemExit(terminal["exit_code"])
        if not json_output:
            if status == "partial":
                Console().print(f"Partial: missing seat contributions ({counts})")
            return
    # Non-deliberation reports and older structured results have no terminal block.
    elif not json_output:
        return
    elif not result:
        emit_err(
            command,
            "No result produced",
            EXIT_ERROR,
            fix="Check model availability with: quorate quick 'test'",
        )
        return
    elif isinstance(result, dict) and result.get("error"):
        _emit_failure(command, result, str(result["error"]), EXIT_ERROR)
    elif isinstance(result, dict) and result.get("quorum_achieved") is False:
        success_count = result.get("success_count", 0)
        quorum_target = result.get("quorum_target", 0)
        _emit_failure(
            command,
            result,
            f"No quorum: {success_count} successful responses; {quorum_target} required",
            EXIT_ERROR,
        )
    data = result if isinstance(result, dict) else {"response": result}
    emit_ok(
        command,
        data,
        [
            action("quorate redteam --context <file>", "Stress-test the synthesis"),
        ],
    )


def _emit_failure(command: str, result: dict, message: str, code: int) -> Never:
    envelope = err(
        command, message, code, fix="Inspect the failed phase and its route diagnostics."
    )
    envelope["result"] = result
    print(json.dumps(envelope, ensure_ascii=False))
    raise SystemExit(code)


# --- Presets: named council configurations ---

PRESETS = {
    "redteam": {
        "description": "Adversarial stress-test — find what breaks.",
        "context_prefix": (
            "RED TEAM EXERCISE: Your job is to BREAK this plan, not improve it. "
            "Every attack must be specific: 'When X happens, Y fails because Z.' "
            "Find specific, concrete failure modes. Be adversarial, not constructive."
        ),
        "rounds": 1,
    },
    "premortem": {
        "description": "Assume failure, write past-tense narratives.",
        "context_prefix": (
            "PRE-MORTEM EXERCISE: Assume this plan has ALREADY FAILED. It is 12 months later. "
            "Write in first person, past tense: 'Here's what happened.' "
            "No hedging words (might, could, possibly). Give a specific chain of events: "
            "trigger → escalation → breakdown → consequence. "
            "Include one decision we got wrong and one signal we ignored."
        ),
        "rounds": 1,
    },
    "oxford": {
        "description": "Binary debate — structured FOR vs AGAINST.",
        "context_prefix": (
            "OXFORD DEBATE: This is a binary motion. Two sides will argue FOR and AGAINST. "
            "You are assigned a side regardless of your personal view. Argue it convincingly. "
            "Present 2-3 clear arguments with evidence. Concede what you must — "
            "selective concession is persuasive, blanket denial is not."
        ),
        "rounds": 1,
    },
    "discuss": {
        "description": "Open roundtable — no judge, conversational.",
        "context_prefix": (
            "ROUNDTABLE DISCUSSION: This is an open exploration, not a debate. "
            "Riff on what others said — 'that reminds me of...' or 'the interesting thing is...' "
            "Share analogies and surprising angles. No bullet points. "
            "Think conference after-party, not panel presentation."
        ),
        "rounds": 1,
        "no_judge": True,
        "no_critic": True,
    },
}


# --- Subcommands ---


@app.default
def auto(
    question: str | None = None,
    *,
    context: tuple[str, ...] = (),
    deep: bool = False,
    json_output: Annotated[bool, cyclopts.Parameter(name="--json")] = False,
) -> None:
    """Auto-classify and deliberate (default when no subcommand given)."""
    json_output = json_output or _is_agent()
    text = _resolve_question(question)
    resolved_ctx = _resolve_context(context)
    mode = asyncio.run(_classify(text))
    if not json_output:
        Console().print(f"[dim]→ {mode}[/dim]\n")
    ctx_tuple = (resolved_ctx,) if resolved_ctx else ()
    if mode == "brainstorm":
        brainstorm(question=text, context=ctx_tuple, json_output=json_output)
        return
    if mode in PRESETS:
        _preset_cmd(mode)(question=text, context=resolved_ctx, json_output=json_output)
        return
    if mode == "quick":
        quick(question=text, context=ctx_tuple, json_output=json_output)
        return
    council(question=text, context=ctx_tuple, deep=deep, json_output=json_output)


@app.command
def quick(
    question: str | None = None,
    *,
    context: tuple[str, ...] = (),
    persona: str | None = None,
    local: bool = False,
    workspace: str | None = None,
    json_output: Annotated[bool, cyclopts.Parameter(name="--json")] = False,
) -> None:
    """Parallel queries — all models answer independently.

    --persona <profile-path> makes every model answer as the named principal.
    Persona and context must be public, synthetic, or deliberately sanitized.
    """
    json_output = json_output or _is_agent()
    from quorate.local import local_models
    from quorate.modes.quick import run_quick

    text = _resolve_question(question)
    resolved_ctx = _merge_persona_context(_resolve_persona(persona), _resolve_context(context))
    local_runner = _resolve_local_runner(local, workspace)
    console = Console(quiet=json_output)
    result = asyncio.run(
        run_quick(
            text,
            context=resolved_ctx,
            models=local_models() if local_runner else None,
            console=console,
            json_output=json_output,
            parallel_runner=local_runner.run_parallel if local_runner else None,
        )
    )
    _emit_result("quorate quick", result, json_output)


@app.command
def agree(
    question: str | None = None,
    *,
    context: tuple[str, ...] = (),
    option: tuple[str, ...] = (),
    seats: str | None = None,
    max_rounds: int = 2,
    timeout: float = 300,
    json_output: Annotated[bool, cyclopts.Parameter(name="--json")] = False,
) -> None:
    """Find agreement with a blind round and up to two anonymous challenges.

    Inputs go to four external subscription providers by default and must be
    public, synthetic, or deliberately sanitized. There is no API fallback.
    """
    from quorate.config import resolved_agree_seats
    from quorate.modes.agree import run_agree

    json_output = json_output or _is_agent()
    text = _resolve_question(question)
    resolved_ctx = _resolve_context(context)
    try:
        result = asyncio.run(
            run_agree(
                text,
                context=resolved_ctx,
                options=option,
                seats=resolved_agree_seats(seats),
                max_rounds=max_rounds,
                timeout=timeout,
                json_output=json_output,
            )
        )
    except ValueError as exc:
        if json_output:
            emit_err("quorate agree", str(exc), EXIT_ERROR, fix="See quorate agree --help.")
        else:
            Console(stderr=True).print(str(exc), markup=False)
        raise SystemExit(EXIT_ERROR) from exc
    if json_output:
        _emit_result("quorate agree", result, json_output)
    elif code := result["terminal"]["exit_code"]:
        raise SystemExit(code)


@app.command
def rate(
    value: str | None = None,
    *,
    run: str | None = None,
    json_output: Annotated[bool, cyclopts.Parameter(name="--json")] = False,
) -> None:
    """Record whether an agree run changed or improved the decision and show the kill rule.

    Ratings: c (changed), i (improved), u (unchanged), w (worsened), t (test).
    With no rating, list unrated runs; --run selects the run to rate by ID.
    """
    json_output = json_output or _is_agent()
    from quorate.runlog import agree_kill_rule, rate_agree_run, unrated_agree_runs

    try:
        if value is None:
            if run is not None:
                raise ValueError("--run requires a rating value.")
            result = {"unrated": unrated_agree_runs()}
        else:
            result = {"rated": rate_agree_run(value, run_id=run)}
        rule = result["kill_rule"] = agree_kill_rule()
    except ValueError as exc:
        if json_output:
            emit_err("quorate rate", str(exc), EXIT_ERROR, fix="See quorate rate --help.")
        else:
            Console(stderr=True).print(str(exc), markup=False)
        raise SystemExit(EXIT_ERROR) from exc

    if not json_output:
        console = Console()
        if "rated" in result:
            rated = result["rated"]
            console.print(f"{rated['run_id']}: {rated['decision_value']}", markup=False)
        else:
            for row in result["unrated"]:
                console.print(f"{row['run_id']}: {row['outcome']} (unrated)", markup=False)
        console.print(f"Kill rule: {rule['verdict']}", markup=False)
        console.print(
            f"{rule['runs_in_window']}/{rule['window_size']} runs, "
            f"{rule['positive']}/{rule['keep_at']} positive, "
            f"{rule['unrated']} unrated, {rule['open_slots']} open slots.",
            markup=False,
        )
        console.print(rule["next_step"], markup=False)
    _emit_result("quorate rate", result, json_output)


@app.command
def benchmark(
    *,
    timeout: float = 90,
    save: bool = True,
    json_output: Annotated[bool, cyclopts.Parameter(name="--json")] = False,
) -> None:
    """Run fixed synthetic canaries across the current roster.

    Responses are never persisted. The dated snapshot contains route, latency,
    deterministic pass state, safe diagnostics, token usage, and estimated cost.
    Thinking models receive at least 180 seconds even when a lower timeout is
    requested.
    """
    json_output = json_output or _is_agent()
    from quorate.benchmark import run_benchmark

    console = Console(quiet=json_output)
    report = asyncio.run(run_benchmark(timeout=timeout, save=save))
    if not json_output:
        status_style = {
            "healthy": "green",
            "degraded": "yellow",
            "unhealthy": "red",
        }[report["status"]]
        console.print(f"[{status_style}]Roster status: {report['status']}[/{status_style}]")
        for model in report["models"]:
            console.print(
                f"  {model['name']}: {model['passed']}/{model['canaries']} passed, "
                f"{model['mean_latency_s']:.2f}s mean"
            )
        console.print(f"\n{report['recommended_action']}")
        if report.get("snapshot_path"):
            console.print(f"[dim]Snapshot: {report['snapshot_path']}[/dim]")
    _emit_result("quorate benchmark", report, json_output)


@app.command
def usage(
    *,
    days: int = 30,
    save: bool = True,
    json_output: Annotated[bool, cyclopts.Parameter(name="--json")] = False,
) -> None:
    """Summarize rolling route usage without retaining prompts or responses."""
    json_output = json_output or _is_agent()
    from quorate.runlog import usage_report

    try:
        report = usage_report(days=days, save=save)
    except ValueError as exc:
        emit_err(
            "quorate usage",
            str(exc),
            EXIT_ERROR,
            fix="Use --days with a positive integer.",
        )
        raise SystemExit(EXIT_ERROR) from exc
    console = Console(quiet=json_output)
    if not json_output:
        console.print(f"Runs in the last {days} days: {report['runs']}")
        for model in report["models"]:
            console.print(
                f"  {model['name']}: {model['reachable']}/{model['appearances']} reachable, "
                f"{model['mean_latency_s']}s mean"
            )
        evaluations = report["evaluations"]
        console.print(
            f"Categorically rated runs: {evaluations['rated_runs']} {evaluations['decision_value']}"
        )
        if report.get("snapshot_path"):
            console.print(f"[dim]Snapshot: {report['snapshot_path']}[/dim]")
    _emit_result("quorate usage", report, json_output)


@app.command
def brainstorm(
    question: str | None = None,
    *,
    context: tuple[str, ...] = (),
    local: bool = False,
    workspace: str | None = None,
    json_output: Annotated[bool, cyclopts.Parameter(name="--json")] = False,
) -> None:
    """Generate independently, cross-pollinate once, then curate a shortlist."""
    json_output = json_output or _is_agent()
    from quorate.local import CODEX_ENTRY, GEMINI_ENTRY, local_models
    from quorate.modes.brainstorm import run_brainstorm

    text = _resolve_question(question)
    resolved_ctx = _resolve_context(context)
    local_runner = _resolve_local_runner(local, workspace)
    console = Console(quiet=json_output)
    result = asyncio.run(
        run_brainstorm(
            text,
            context=resolved_ctx,
            models=local_models() if local_runner else None,
            console=console,
            json_output=json_output,
            prompt_round_runner=local_runner.run_prompt_round if local_runner else None,
            judge_runner=local_runner.query_judge if local_runner else None,
            curator_model=CODEX_ENTRY.model if local_runner else None,
            curator_fallback_model=GEMINI_ENTRY.model if local_runner else None,
        )
    )
    _emit_result("quorate brainstorm", result, json_output)


@app.command
def council(
    question: str | None = None,
    *,
    context: tuple[str, ...] = (),
    persona: str | None = None,
    deep: bool = False,
    fast: bool = False,
    divergence: bool = True,
    shuffle_traces: bool = False,
    prune_cot: bool = False,
    local: bool = False,
    workspace: str | None = None,
    json_output: Annotated[bool, cyclopts.Parameter(name="--json")] = False,
) -> None:
    """Full deliberation — blind phase, debate, judge synthesis, critique.

    --fast skips debate + critique for ~2-3 min runtime; use for short inputs.
    --deep runs 2 debate rounds (12-15 min); use for substantive papers.
    Default: 1 debate round + critique (5-8 min).
    --persona <profile-path> makes every model debate as the named principal.
    Persona and context must be public, synthetic, or deliberately sanitized.
    --no-divergence skips the blind divergence score, one small call that
    records how far apart the panel started so the run log can show which
    questions actually split it.
    """
    json_output = json_output or _is_agent()
    from quorate.local import CODEX_ENTRY, GEMINI_ENTRY, local_models
    from quorate.modes.council import run_council

    text = _resolve_question(question)
    resolved_ctx = _merge_persona_context(_resolve_persona(persona), _resolve_context(context))
    local_runner = _resolve_local_runner(local, workspace)
    if fast:
        rounds = 0
    elif deep:
        rounds = 2
    else:
        rounds = 1
    console = Console(quiet=json_output)
    result = asyncio.run(
        run_council(
            text,
            context=resolved_ctx,
            models=local_models() if local_runner else None,
            rounds=rounds,
            judge_model=CODEX_ENTRY.model if local_runner else None,
            critic_model=GEMINI_ENTRY.model if local_runner else None,
            no_critic=fast,
            score_divergence=divergence,
            shuffle_traces_enabled=shuffle_traces,
            prune_cot_enabled=prune_cot,
            console=console,
            json_output=json_output,
            parallel_runner=local_runner.run_parallel if local_runner else None,
            model_runner=local_runner.query_model if local_runner else None,
            judge_runner=local_runner.query_judge if local_runner else None,
            judge_fallback_model=GEMINI_ENTRY.model if local_runner else None,
            critic_fallback_model=CODEX_ENTRY.model if local_runner else None,
        )
    )
    _emit_result("quorate council", result, json_output)


def _preset_cmd(name: str):
    """Create a handler function for a preset."""

    def handler(
        question: str | None = None,
        context: str | None = None,
        shuffle_traces: bool = False,
        prune_cot: bool = False,
        json_output: bool = False,
        **_kwargs,
    ) -> None:
        preset = PRESETS[name]
        prefix = preset["context_prefix"]
        full_context = f"{prefix}\n\n{context}" if context else prefix
        council(
            question=question,
            context=(full_context,),
            shuffle_traces=shuffle_traces,
            prune_cot=prune_cot,
            json_output=json_output,
        )

    return handler


# Register preset subcommands
for _name, _cfg in PRESETS.items():
    _fn = _preset_cmd(_name)
    _fn.__name__ = _name
    _fn.__doc__ = _cfg["description"]

    @app.command(name=_name)
    def _cmd(
        question: str | None = None,
        *,
        context: tuple[str, ...] = (),
        shuffle_traces: bool = False,
        prune_cot: bool = False,
        json_output: Annotated[bool, cyclopts.Parameter(name="--json")] = False,
        _preset_name: Annotated[str, cyclopts.Parameter(parse=False)] = _name,
    ) -> None:
        resolved_ctx = _resolve_context(context)
        _preset_cmd(_preset_name)(
            question=question,
            context=resolved_ctx,
            shuffle_traces=shuffle_traces,
            prune_cot=prune_cot,
            json_output=json_output,
        )

    _cmd.__doc__ = _cfg["description"]


# --- Auto-classify ---


async def _classify(question: str) -> str:
    from quorate.api import query_judge
    from quorate.config import CLASSIFIER_MODEL, Message
    from quorate.prompts import CLASSIFIER_PROMPT

    messages = [Message.system(CLASSIFIER_PROMPT), Message.user(question)]
    response = await query_judge(CLASSIFIER_MODEL, messages, max_tokens=10, timeout=15)
    result = response.strip().lower().rstrip(".")
    valid = {"quick", "council", "brainstorm", "redteam", "oxford", "discuss"}
    return result if result in valid else "council"
