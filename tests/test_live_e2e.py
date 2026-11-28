"""tests/test_live_e2e.py — run complet contre un vrai LLM. Lance avec FREELLMAPI_LIVE=1 (+ clé/URL freellmapi)."""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(os.getenv("FREELLMAPI_LIVE") != "1", reason="FREELLMAPI_LIVE=1 requis")


@pytest.mark.asyncio
async def test_full_run_creates_working_code(tmp_path):
    from agents.graph import build_graph
    from core.state import AgentState

    state = AgentState(
        user_request="Crée calc.py avec add(a: int, b: int) -> int et ses tests pytest dans tests/test_calc.py",
        workspace_root=str(tmp_path),
        max_retries=3,
    )
    result = await build_graph().ainvoke(
        state.model_dump(), config={"configurable": {"thread_id": "live"}},
    )
    assert result["status"] == "success", result.get("final_response")
    assert (tmp_path / "calc.py").exists()
    assert any(r.passed for r in result["test_results"])
