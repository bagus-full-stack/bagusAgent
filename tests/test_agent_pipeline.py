"""
tests/test_agent_pipeline.py — Tests d'intégration du pipeline agent.

Lance avec : pytest tests/ -v
"""

from __future__ import annotations

import asyncio
import pytest

from core.state import AgentState, SubTask, FileEdit, TestResult
from agents.nodes import router_node


# ── Tests unitaires de l'état ──────────────────────────────────────────────────

def test_agent_state_defaults():
    state = AgentState(user_request="Ajoute des tests unitaires")
    assert state.status == "pending"
    assert state.retry_count == 0
    assert state.max_retries == 3
    assert state.file_edits == []


def test_agent_state_reducer_accumulates_edits():
    """Les reducers Annotated[list, operator.add] doivent accumuler."""
    state1 = AgentState(file_edits=[FileEdit(path="a.py", modified="x=1", language="python")])
    state2 = AgentState(file_edits=[FileEdit(path="b.py", modified="y=2", language="python")])
    # Simuler la fusion LangGraph (operator.add)
    merged = state1.file_edits + state2.file_edits
    assert len(merged) == 2
    assert {e.path for e in merged} == {"a.py", "b.py"}


# ── Tests du Router ────────────────────────────────────────────────────────────

def test_router_finalize_when_review_passed():
    state = AgentState(
        review_passed=True,
        last_error=None,
        tasks=[SubTask(id="1", description="done", status="success")],
    )
    assert router_node(state) == "finalize"


def test_router_retry_when_review_failed():
    state = AgentState(
        review_passed=False,
        last_error="Tests échoués",
        retry_count=1,
        max_retries=3,
    )
    assert router_node(state) == "retry"


def test_router_finalize_when_max_retries_exceeded():
    state = AgentState(
        review_passed=False,
        last_error="toujours cassé",
        retry_count=3,
        max_retries=3,
    )
    assert router_node(state) == "finalize"


def test_router_next_task_when_pending():
    state = AgentState(
        review_passed=True,
        last_error=None,
        tasks=[
            SubTask(id="1", description="done", status="success"),
            SubTask(id="2", description="todo", status="pending"),
        ],
    )
    assert router_node(state) == "next_task"


# ── Tests des outils ───────────────────────────────────────────────────────────

def test_run_command_success():
    from tools.dev_tools import run_command
    result = run_command.invoke({"command": "echo hello", "cwd": "/tmp"})
    assert result["exit_code"] == 0
    assert "hello" in result["stdout"]


def test_run_command_failure():
    from tools.dev_tools import run_command
    result = run_command.invoke({"command": "exit 42", "cwd": "/tmp"})
    assert result["exit_code"] == 42


def test_write_and_read_file(tmp_path):
    from tools.dev_tools import write_file, read_file
    target = str(tmp_path / "test_output.py")
    write_file.invoke({"path": target, "content": "print('hello')"})
    content = read_file.invoke({"path": target})
    assert "print('hello')" in content


def test_list_files(tmp_path):
    from tools.dev_tools import list_files
    (tmp_path / "a.py").write_text("x=1")
    (tmp_path / "b.js").write_text("const x=1")
    result = list_files.invoke({"directory": str(tmp_path), "pattern": "**/*"})
    assert "a.py" in result
    assert "b.js" in result


def test_search_code(tmp_path):
    from tools.dev_tools import search_code
    (tmp_path / "app.py").write_text("def my_function():\n    pass\n")
    result = search_code.invoke({
        "root": str(tmp_path),
        "pattern": "def my_function",
        "file_glob": "**/*.py",
    })
    assert "my_function" in result


def test_ingest_project(tmp_path):
    from tools.dev_tools import ingest_project
    (tmp_path / "main.py").write_text("print('hello')")
    (tmp_path / "README.md").write_text("# Mon projet")
    result = ingest_project.invoke({"root": str(tmp_path)})
    assert "main.py" in result
    assert "README.md" in result


# ── Test d'intégration (smoke test) ───────────────────────────────────────────

@pytest.mark.asyncio
async def test_planner_node_smoke(tmp_path):
    """Smoke test du nœud Planner — vérifie qu'il retourne un plan valide."""
    # Ce test nécessite freellmapi en cours d'exécution.
    # Skippé si le serveur n'est pas disponible.
    import httpx
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get("http://localhost:11434/v1/models", timeout=2)
            if resp.status_code != 200:
                pytest.skip("freellmapi non disponible")
    except Exception:
        pytest.skip("freellmapi non disponible")

    from agents.nodes import planner_node
    (tmp_path / "main.py").write_text("def add(a, b): return a + b\n")

    state = AgentState(
        user_request="Ajoute une fonction multiply(a, b)",
        workspace_root=str(tmp_path),
    )
    result = await planner_node(state)
    assert "tasks" in result
    assert len(result["tasks"]) > 0
