"""tests/test_evals.py — validité du jeu d'éval, journal des runs, causes d'échec, leçons."""

from __future__ import annotations

import json
import shutil

import pytest

from core import obs
from evals.run_eval import hidden_check, summarize
from evals.tasks import PYTEST_INI, TASKS


@pytest.mark.parametrize("task_id", list(TASKS))
def test_eval_task_is_valid(task_id, tmp_path):
    """Les tests cachés échouent sur l'état initial et passent avec la solution de référence."""
    task = TASKS[task_id]
    start, solved = tmp_path / "start", tmp_path / "solved"
    for d, files in ((start, task["seed"]), (solved, {**task["seed"], **task["ref"]})):
        d.mkdir()
        (d / "pytest.ini").write_text(PYTEST_INI)
        for name, content in files.items():
            (d / name).write_text(content)
    assert not hidden_check(start, task["check"])
    assert hidden_check(solved, task["check"])
    shutil.rmtree(tmp_path)


def test_summarize():
    rows = [
        {"passed": True, "first_try": True, "retries": 0, "duration_s": 10},
        {"passed": True, "first_try": False, "retries": 2, "duration_s": 20},
        {"passed": False, "first_try": False, "retries": 3, "duration_s": 30},
        {"passed": False, "first_try": False, "retries": 3, "duration_s": 40},
    ]
    assert summarize(rows) == {"runs": 4, "pass_rate": 0.5, "first_try_rate": 0.25,
                               "avg_retries": 2.0, "avg_duration_s": 25.0}


@pytest.mark.parametrize("node,err,expected", [
    ("coder", "Erreur Coder: x", "coder_error"),
    ("reviewer", "critère manquant", "review"),
    ("executor", "Tests pytest échoués:\n...", "tests"),
    ("executor", "Gates échouées:\n[mypy] exit 1", "gate:mypy"),
    ("executor", "Gates échouées:\n[syntax] a.py:1", "gate:syntax"),
])
def test_classify_failure(node, err, expected):
    assert obs.classify_failure(node, err) == expected


def _run(request="fais x", events=()):
    o = obs.RunObserver("r1", request)
    for e in events:
        o.feed(e)
    return o


def _end(name, **out):
    return {"event": "on_chain_end", "name": name, "data": {"output": out}}


def test_run_is_journaled_with_retries_and_causes(tmp_path):
    o = _run(events=[
        _end("executor", last_error="Gates échouées:\n[ruff] exit 1"),
        _end("retry"),
        _end("executor", last_error=None),
        _end("finalize", status="success"),
    ])
    o.close()
    rec = json.loads((tmp_path / "runs.jsonl").read_text().splitlines()[-1])
    assert (rec["status"], rec["retries"], rec["first_try"]) == ("success", 1, False)
    assert rec["causes"] == ["gate:ruff"] and rec["request"] == "fais x"


def test_first_try_success_and_timeout_cause(tmp_path):
    _run(events=[_end("finalize", status="success")]).close()
    _run().close("timeout")
    first, second = (json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines())
    assert first["first_try"] is True
    assert second["status"] == "error" and second["causes"] == ["timeout"]


def test_lessons_need_flag_and_min_count(tmp_path, monkeypatch):
    for _ in range(3):
        _run(events=[_end("executor", last_error="Gates échouées:\n[ruff] exit 1")]).close()
    _run(events=[_end("reviewer", last_error="x")]).close()   # 1 seule occurrence: ignorée
    assert obs.lessons() == ""                                # désactivé par défaut
    monkeypatch.setenv("AGENT_LESSONS", "1")
    text = obs.lessons()
    assert obs.LESSONS["gate:ruff"] in text and obs.LESSONS["review"] not in text


def test_journal_failure_never_breaks_run(monkeypatch, tmp_path):
    monkeypatch.setenv("RUN_LOG_PATH", str(tmp_path / "no" / "such" / "dir" / "runs.jsonl"))
    _run(events=[_end("finalize", status="success")]).close()   # ne lève pas
