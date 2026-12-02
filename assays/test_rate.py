"""Offline tests for agree-run ratings and the pre-registered kill rule."""

import datetime as dt
import json

import pytest
from porin import EXIT_ERROR

from quorate import cli, runlog

START = runlog.KILL_RULE_START
DEADLINE = runlog.KILL_RULE_DEADLINE
GRACE = runlog.KILL_RULE_RATING_GRACE


def _row(day, value=None, *, mode="agree", outcome="agreed"):
    return {
        "ts": (START + dt.timedelta(days=day)).isoformat(),
        "mode": mode,
        "outcome": outcome,
        "decision_value": value,
    }


def _write_log(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def log(tmp_path):
    return tmp_path / "runs.jsonl"


@pytest.mark.parametrize(
    ("letter", "word"),
    [("c", "changed"), ("i", "improved"), ("u", "unchanged"), ("w", "worsened"), ("t", "test")],
)
@pytest.mark.parametrize("use_word", [False, True], ids=["letter", "word"])
def test_rating_vocabulary(log, letter, word, use_word):
    row = _row(0)
    _write_log(log, row)
    value = word if use_word else letter

    assert runlog.rate_agree_run(f" {value.upper()}\t", path=log) == {
        "run_id": row["ts"],
        "previous": None,
        "decision_value": word,
    }
    assert json.loads(log.read_text()) == {**row, "decision_value": word}


def test_unknown_rating_lists_all_choices(log):
    _write_log(log, _row(0))
    before = log.read_bytes()
    with pytest.raises(ValueError) as exc:
        runlog.rate_agree_run("changes", path=log)
    for choice in ("c (changed)", "i (improved)", "u (unchanged)", "w (worsened)", "t (test)"):
        assert choice in str(exc.value)
    assert log.read_bytes() == before


def test_default_rates_last_unrated_agree_in_file_order(log):
    first, last = _row(4), _row(1, "pending", outcome="split")
    _write_log(log, first, last, _row(3, "changed"), _row(5, mode="council"))

    assert runlog.unrated_agree_runs(path=log) == [
        {"run_id": first["ts"], "outcome": "agreed"},
        {"run_id": last["ts"], "outcome": "split"},
    ]
    assert runlog.rate_agree_run("u", path=log) == {
        "run_id": last["ts"],
        "previous": "pending",
        "decision_value": "unchanged",
    }
    assert runlog.rate_agree_run("i", path=log)["run_id"] == first["ts"]
    assert runlog.unrated_agree_runs(path=log) == []
    with pytest.raises(ValueError, match="No unrated agree run"):
        runlog.rate_agree_run("c", path=log)


def test_run_id_can_rerate_an_earlier_run(log):
    row, latest = _row(0, "worsened"), _row(1)
    _write_log(log, row, latest)
    assert runlog.rate_agree_run("c", run_id=row["ts"], path=log) == {
        "run_id": row["ts"],
        "previous": "worsened",
        "decision_value": "changed",
    }
    assert runlog.unrated_agree_runs(path=log) == [{"run_id": latest["ts"], "outcome": "agreed"}]


@pytest.mark.parametrize(
    ("day", "message"),
    [(0, "More than one run"), (1, "not an agree run"), (2, "No run found")],
)
def test_refuses_ambiguous_non_agree_and_unknown_ids(log, day, message):
    _write_log(log, _row(0), _row(0, mode="quick"), _row(1, mode="council"))
    before = log.read_bytes()
    with pytest.raises(ValueError, match=message):
        runlog.rate_agree_run("i", run_id=_row(day)["ts"], path=log)
    assert log.read_bytes() == before


def test_only_target_line_changes(log):
    row = _row(1, outcome="convergé")
    lines = [
        b'  {"mode":"quick", "decision_value":null}  \r\n',
        b"\xff not JSON\r\n",
        b"\r\n",
        json.dumps(row).encode() + b"\r\n",
        b' {"mode":"council", "outcome":"matched"} ',
    ]
    log.write_bytes(b"".join(lines))
    runlog.rate_agree_run("i", path=log)

    expected = json.dumps({**row, "decision_value": "improved"}, ensure_ascii=False) + "\n"
    changed = log.read_bytes().splitlines(keepends=True)
    assert len(changed) == len(lines)
    assert changed == [*lines[:3], expected.encode(), lines[4]]


def test_missing_log_is_empty(log):
    with pytest.raises(ValueError, match="No unrated agree run"):
        runlog.rate_agree_run("i", path=log)
    with pytest.raises(ValueError, match="No run found"):
        runlog.rate_agree_run("c", run_id=_row(0)["ts"], path=log)
    assert runlog.unrated_agree_runs(path=log) == []
    assert runlog.agree_kill_rule(path=log, now=START)["verdict"] == "pending"
    assert not log.exists()


def test_kill_rule_keeps_at_third_positive_even_with_window_open(log):
    _write_log(log, _row(0, "changed"), _row(1, "improved"), _row(2, "improved"))
    status = runlog.agree_kill_rule(path=log, now=START + dt.timedelta(days=3))
    assert (status["positive"], status["keep_at"], status["open_slots"]) == (3, 3, 5)
    assert status["window_closed"] is False
    assert status["verdict"] == "keep"


def test_kill_rule_pending_with_an_open_window(log):
    _write_log(log, _row(0, "improved"), _row(1, "pending"))
    status = runlog.agree_kill_rule(path=log, now=START + dt.timedelta(days=2))
    assert (status["runs_in_window"], status["positive"], status["unrated"]) == (2, 1, 1)
    assert (status["window_size"], status["open_slots"]) == (8, 6)
    assert status["window_closed"] is False
    assert status["verdict"] == "pending"
    assert status["start"] == "2026-12-03T00:00:00+08:00"
    assert status["closes_at"] == status["deadline"] == "2027-03-02T23:59:59+08:00"
    assert status["final_by"] == "2027-03-16T23:59:59+08:00"


def test_kill_rule_removes_early_when_bar_is_out_of_reach(log):
    _write_log(log, *(_row(i, "unchanged" if i % 2 else "worsened") for i in range(6)))
    status = runlog.agree_kill_rule(path=log, now=START + dt.timedelta(days=6))
    assert (status["positive"], status["unrated"], status["open_slots"]) == (0, 0, 2)
    assert status["window_closed"] is False
    assert status["verdict"] == "remove"
    assert "Terry to approve deletion" in status["next_step"]
    assert "hand method stays in the skill" in status["next_step"]


def test_kill_rule_full_window_awaits_ratings_until_grace_ends(log):
    _write_log(log, _row(0, "changed"), _row(1, "pending"), *(_row(i) for i in range(2, 8)))
    eighth = START + dt.timedelta(days=7)
    assert runlog.agree_kill_rule(path=log, now=eighth)["verdict"] == "awaiting_ratings"
    status = runlog.agree_kill_rule(path=log, now=eighth + GRACE)
    assert status["window_closed"] is True
    assert status["closes_at"] == eighth.isoformat()
    assert status["final_by"] == (eighth + GRACE).isoformat()
    assert (status["unrated"], status["open_slots"]) == (7, 0)
    assert status["verdict"] == "awaiting_ratings"
    assert (
        runlog.agree_kill_rule(path=log, now=eighth + GRACE + dt.timedelta(seconds=1))["verdict"]
        == "remove"
    )


def test_kill_rule_deadline_closes_short_window_strictly_after_cutoff(log):
    last = {**_row(0, "pending"), "ts": DEADLINE.isoformat()}
    late_time = DEADLINE + dt.timedelta(seconds=1)
    late = {**_row(0, "improved"), "ts": late_time.isoformat()}
    _write_log(log, _row(0, "changed"), _row(1), last, late)
    assert runlog.agree_kill_rule(path=log, now=DEADLINE)["verdict"] == "pending"
    status = runlog.agree_kill_rule(path=log, now=late_time)
    assert status["window_closed"] is True
    assert (status["runs_in_window"], status["positive"], status["open_slots"]) == (3, 1, 0)
    assert status["runs"][-1]["run_id"] == last["ts"]
    assert status["verdict"] == "awaiting_ratings"


def test_kill_rule_only_includes_first_eight_real_runs_in_date_range(log):
    rows = [_row(i, "unchanged") for i in range(8)]
    rows[1]["ts"] = (START + dt.timedelta(minutes=1)).astimezone(dt.timezone.utc).isoformat()
    _write_log(
        log,
        _row(8, "changed"),
        _row(100, "improved"),
        _row(-1, "changed"),
        _row(0.5, "test"),
        _row(0.25, "improved", mode="quick"),
        {**_row(0, "changed"), "ts": "invalid"},
        *reversed(rows),
    )
    with log.open("a", encoding="utf-8") as fh:
        fh.write("not JSON\n[]\n")
    status = runlog.agree_kill_rule(path=log, now=DEADLINE)
    assert status["runs"] == [
        {"run_id": row["ts"], "outcome": "agreed", "decision_value": "unchanged"} for row in rows
    ]
    assert status["positive"] == 0


@pytest.fixture
def cli_run(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    log = tmp_path / "quorate" / "runs.jsonl"
    log.parent.mkdir()
    row = _row(0, outcome="[split]")
    _write_log(log, row)
    return row["ts"]


def test_cli_rate_lists_then_rates(cli_run, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.app(["rate", "--json"])
    assert exc.value.code == 0
    listing = json.loads(capsys.readouterr().out)["result"]
    assert listing["unrated"] == [{"run_id": cli_run, "outcome": "[split]"}]
    assert listing["kill_rule"]["unrated"] == 1

    with pytest.raises(SystemExit) as exc:
        cli.app(["rate", "c", "--json"])
    assert exc.value.code == 0
    rated = json.loads(capsys.readouterr().out)["result"]
    assert rated["rated"] == {"run_id": cli_run, "previous": None, "decision_value": "changed"}
    assert rated["kill_rule"]["positive"] == 1
    assert rated["kill_rule"]["unrated"] == 0
    assert runlog.unrated_agree_runs() == []


@pytest.mark.parametrize(
    ("args", "message"),
    [(["x"], "Invalid agree rating"), (["--run", "some-id"], "--run requires a rating value")],
)
def test_cli_rate_refuses_invalid_input(cli_run, capsys, args, message):
    with pytest.raises(SystemExit) as exc:
        cli.app(["rate", *args, "--json"])
    assert exc.value.code == EXIT_ERROR
    output = capsys.readouterr().out
    assert json.loads(output)["ok"] is False
    assert message in output
    assert "See quorate rate --help." in output
    assert runlog.unrated_agree_runs() == [{"run_id": cli_run, "outcome": "[split]"}]


def test_cli_rate_human_output_is_plain(cli_run, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_is_agent", lambda: False)
    with pytest.raises(SystemExit) as exc:
        cli.app(["rate"])
    assert exc.value.code == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"{cli_run}: [split] (unrated)"
    assert lines[1].startswith("Kill rule: ")
    assert "1/8 runs, 0/3 positive, 1 unrated" in lines[2]
    assert lines[3]

    with pytest.raises(SystemExit) as exc:
        cli.app(["rate", "i", "--run", cli_run])
    assert exc.value.code == 0
    assert capsys.readouterr().out.splitlines()[0] == f"{cli_run}: improved"
