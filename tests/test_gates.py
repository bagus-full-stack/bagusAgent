"""tests/test_gates.py — gates déterministes, édition par blocs, finalize fail-closed."""

from __future__ import annotations

import os
import shutil

import pytest

from agents.gates import apply_op, conventions, repo_map, run_gates, unified_diff
from agents.nodes import finalize_node
from core.state import AgentState, Block, EditOp


@pytest.fixture(autouse=True)
def _roots(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_ALLOWED_ROOTS", str(tmp_path))


def test_gates_syntax_error_reported(tmp_path):
    (tmp_path / "bad.py").write_text("def f(:\n")
    ok, report = run_gates(str(tmp_path), ["bad.py"])
    assert not ok and "[syntax] bad.py:1" in report


def test_gates_no_python_is_ok(tmp_path):
    assert run_gates(str(tmp_path), ["index.html"]) == (True, "")


def test_gates_valid_file_passes_syntax(tmp_path):
    (tmp_path / "ok.py").write_text("x = 1\n")
    _, report = run_gates(str(tmp_path), ["ok.py"])
    assert "[syntax]" not in report  # ruff/mypy/bandit peuvent être absents ou stricts


def test_apply_op_full_content():
    assert apply_op(EditOp(path="a.py", content="x=1"), None) == "x=1"


def test_apply_op_blocks_replace_once():
    op = EditOp(path="a.py", blocks=[Block(search="x=1", replace="x=2")])
    assert apply_op(op, "x=1\ny=3\n") == "x=2\ny=3\n"


@pytest.mark.parametrize("current", ["y=3\n", "x=1\nx=1\n", None])
def test_apply_op_blocks_rejects_missing_duplicate_or_absent_file(current):
    op = EditOp(path="a.py", blocks=[Block(search="x=1", replace="x=2")])
    with pytest.raises(ValueError):
        apply_op(op, current)


def test_apply_op_requires_content_or_blocks():
    with pytest.raises(ValueError):
        apply_op(EditOp(path="a.py"), "x")


def test_repo_map_signatures_and_bad_syntax():
    m = repo_map({
        "a.py": "import os\n\nclass C:\n    def m(self, x: int) -> str: ...\n\ndef f(a, b=1): ...\n",
        "bad.py": "def (",
        "x.js": "1",
    })
    assert "imports: os" in m and "class C: m(self, x: int) -> str" in m
    assert "def f(a, b=1)" in m and "(syntaxe invalide)" in m and "x.js" in m


def test_conventions_picks_readme_and_pyproject():
    c = conventions({"README.md": "# Hello", "pyproject.toml": "[tool.ruff]", "a.py": ""})
    assert "# Hello" in c and "[tool.ruff]" in c


def test_unified_diff_new_and_changed():
    assert "+x=1" in unified_diff("a.py", None, "x=1")
    d = unified_diff("a.py", "x=1\n", "x=2\n")
    assert "-x=1" in d and "+x=2" in d


@pytest.mark.asyncio
async def test_finalize_reports_failure_when_review_not_passed():
    out = await finalize_node(AgentState(review_passed=False, last_error="boom", retry_count=3))
    assert out["status"] == "failed" and "boom" in out["final_response"]


@pytest.mark.asyncio
async def test_finalize_success():
    out = await finalize_node(AgentState(review_passed=True))
    assert out["status"] == "success"


def test_graph_compiles_both_modes():
    from agents.graph import build_graph
    assert build_graph(False) is not None and build_graph(True) is not None
    assert os.getenv("AGENT_ALLOWED_ROOTS")


class _Fake:
    def __init__(self, out):
        self.out = out

    async def ainvoke(self, _messages):
        return self.out


@pytest.mark.asyncio
async def test_produce_edits_writes_and_patches(tmp_path, monkeypatch):
    from agents import nodes
    from core.state import CoderOutput, SubTask

    (tmp_path / "a.py").write_text("x = 1\n")
    task = SubTask(id="t1", description="change x", files_affected=["a.py"])
    state = AgentState(workspace_root=str(tmp_path), tasks=[task], current_task_id="t1")
    out = CoderOutput(edits=[
        EditOp(path="a.py", blocks=[Block(search="x = 1", replace="x = 2")]),
        EditOp(path="tests/test_a.py", content="def test_a():\n    assert True\n"),
    ])
    monkeypatch.setattr(nodes, "_structured", lambda llm, schema: _Fake(out))

    edits, _ = await nodes._produce_edits(state, task)
    assert (tmp_path / "a.py").read_text() == "x = 2\n"
    assert {e.path: e.original for e in edits} == {"a.py": "x = 1\n", "tests/test_a.py": None}


@pytest.mark.asyncio
async def test_produce_edits_rejects_path_escape_and_writes_nothing(tmp_path, monkeypatch):
    from agents import nodes
    from core.state import CoderOutput, SubTask

    ws = tmp_path / "ws"
    ws.mkdir()
    task = SubTask(id="t1", description="d")
    state = AgentState(workspace_root=str(ws), tasks=[task])
    out = CoderOutput(edits=[
        EditOp(path="ok.py", content="x=1"),
        EditOp(path="../evil.py", content="x=1"),
    ])
    monkeypatch.setattr(nodes, "_structured", lambda llm, schema: _Fake(out))

    with pytest.raises(ValueError):
        await nodes._produce_edits(state, task)
    assert not (ws / "ok.py").exists() and not (tmp_path / "evil.py").exists()


def test_gates_json_syntax(tmp_path):
    (tmp_path / "bad.json").write_text("{oops")
    (tmp_path / "ok.json").write_text('{"a": 1}')
    ok, report = run_gates(str(tmp_path), ["bad.json", "ok.json"])
    assert not ok and "[syntax] bad.json" in report and "ok.json" not in report


@pytest.mark.skipif(shutil.which("node") is None, reason="node absent")
def test_gates_js_syntax(tmp_path):
    (tmp_path / "bad.js").write_text("function (")
    (tmp_path / "ok.js").write_text("const a = 1;\n")
    ok, report = run_gates(str(tmp_path), ["bad.js", "ok.js"])
    assert not ok and "[syntax] bad.js" in report and "ok.js:" not in report
