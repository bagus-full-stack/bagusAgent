"""tests/test_prod.py — limites, sandbox, observabilité, repli de sortie structurée."""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from core import limits
from core.obs import JsonFormatter, Metrics, RunObserver
from core.state import PlanOutput
from tools.dev_tools import run_command, sandbox_argv


class _Req:
    class client:  # noqa: N801
        host = "1.2.3.4"


@pytest.fixture(autouse=True)
def _reset_limits():
    limits._hits.clear()
    limits._active = 0


def test_rate_limit_blocks_after_quota(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "2")
    limits.rate_limit(_Req())
    limits.rate_limit(_Req())
    with pytest.raises(HTTPException) as e:
        limits.rate_limit(_Req())
    assert e.value.status_code == 429 and "Retry-After" in e.value.headers


def test_run_slots_cap_and_release(monkeypatch):
    monkeypatch.setenv("RUN_MAX_CONCURRENT", "1")
    limits.acquire_run()
    with pytest.raises(HTTPException) as e:
        limits.acquire_run()
    assert e.value.status_code == 429
    limits.release_run()
    limits.acquire_run()  # le slot libéré est réutilisable


def test_request_validation_bounds():
    from main import AgentRunRequest
    with pytest.raises(ValidationError):
        AgentRunRequest(user_request="x", max_retries=99)
    with pytest.raises(ValidationError):
        AgentRunRequest(user_request="x" * 20_001)


def test_sandbox_argv_is_isolated(tmp_path):
    argv = sandbox_argv("pytest -q", str(tmp_path), {"A": "1"})
    assert argv[:3] == ["docker", "run", "--rm"]
    assert "none" in argv and "--cap-drop" in argv and "A=1" in argv
    assert argv[-3:] == ["sh", "-c", "pytest -q"]


def test_require_sandbox_refuses_host_exec(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_REQUIRE_SANDBOX", "1")
    res = run_command.invoke({"command": "echo hi", "cwd": str(tmp_path)})
    assert res["exit_code"] == -1 and "SANDBOX" in res["stderr"]


def test_secrets_not_leaked_to_commands(tmp_path, monkeypatch):
    monkeypatch.setenv("FREELLMAPI_API_KEY", "topsecret")
    monkeypatch.setenv("AGENT_API_KEY", "topsecret")
    res = run_command.invoke({"command": "python -c \"import os;print(os.getenv('FREELLMAPI_API_KEY'), os.getenv('AGENT_API_KEY'))\"",
                              "cwd": str(tmp_path)})
    assert "topsecret" not in res["stdout"]


def test_metrics_text_and_run_observer(caplog):
    m = Metrics()
    m.inc("runs_total", status="success")
    m.set("runs_active", 2)
    assert 'dev_agent_runs_total{status="success"} 1' in m.text() and "dev_agent_runs_active 2" in m.text()

    obs = RunObserver("abc")
    obs.feed({"event": "on_chain_end", "name": "retry"})
    obs.feed({"event": "on_chain_end", "name": "finalize", "data": {"output": {"status": "failed"}}})
    assert (obs.retries, obs.status) == (1, "failed")


def test_json_formatter_includes_run_id():
    import logging
    rec = logging.LogRecord("x", logging.INFO, "f", 1, "run_end", None, None)
    rec.run_id = "abc"
    assert '"run_id": "abc"' in JsonFormatter().format(rec)


@pytest.mark.asyncio
async def test_structured_falls_back_to_json_text():
    from agents.nodes import _structured

    class NoTools:
        def with_structured_output(self, *a, **k):
            raise NotImplementedError("pas de tool-calling")

        async def ainvoke(self, _messages):
            return AIMessage(content='Voici:\n```json\n{"project_summary": "ok", "tasks": []}\n```')

    out = await _structured(NoTools(), PlanOutput).ainvoke([])
    assert out.project_summary == "ok"


class _FakeGraph:
    async def astream_events(self, *_a, **_k):
        yield {"event": "on_chain_end", "name": "retry", "data": {}}
        yield {"event": "on_chain_end", "name": "finalize",
               "data": {"output": {"status": "success", "messages": [{"role": "assistant", "content": "fini"}]}}}


def test_run_endpoint_end_to_end_with_metrics(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import main

    monkeypatch.setenv("AGENT_API_KEY", "k")
    monkeypatch.setattr(main, "default_graph", _FakeGraph())
    auth = {"Authorization": "Bearer k"}
    with TestClient(main.app) as c:
        assert c.post("/agent/run", json={"user_request": "x", "workspace_root": str(tmp_path)}).status_code == 401
        r = c.post("/agent/run", json={"user_request": "x", "workspace_root": str(tmp_path)}, headers=auth)
        assert r.status_code == 200
        stream = c.get(r.json()["stream_url"], headers=auth).text
        assert '"type": "done"' in stream and "fini" in stream
        assert 'dev_agent_runs_total{status="success"}' in c.get("/metrics", headers=auth).text
        assert c.get("/metrics").status_code == 401


def test_run_endpoint_busy_returns_429(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import main

    monkeypatch.setenv("AGENT_API_KEY", "k")
    monkeypatch.setenv("RUN_MAX_CONCURRENT", "0")
    with TestClient(main.app) as c:
        r = c.post("/agent/run", json={"user_request": "x", "workspace_root": str(tmp_path)},
                   headers={"Authorization": "Bearer k"})
    assert r.status_code == 429


def test_proxy_vars_not_leaked_to_commands(tmp_path, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://egress:3128")
    res = run_command.invoke({"command": "python -c \"import os;print(os.getenv('HTTPS_PROXY'))\"", "cwd": str(tmp_path)})
    assert "egress" not in res["stdout"]


def test_multiple_workers_rejected(monkeypatch):
    import asyncio

    import main
    monkeypatch.setenv("WEB_CONCURRENCY", "2")

    async def enter():
        async with main.lifespan(main.app):
            pass

    with pytest.raises(RuntimeError):
        asyncio.run(enter())


def test_ui_page_and_assets_served_with_csp():
    from fastapi.testclient import TestClient

    import main

    with TestClient(main.app) as c:
        page = c.get("/ui")
        assert page.status_code == 200 and "Dev Agent" in page.text
        assert "script-src 'self'" in page.headers["content-security-policy"]
        assert "<script>" not in page.text and "onclick" not in page.text   # CSP: aucun script inline
        assert c.get("/static/app.js").status_code == 200 and c.get("/static/ui.css").status_code == 200


def test_runs_endpoint_requires_key_and_lists_latest_first(monkeypatch):
    from fastapi.testclient import TestClient

    import main
    from core.obs import RunObserver

    monkeypatch.setenv("AGENT_API_KEY", "k")
    RunObserver("a", "premier").close()
    RunObserver("b", "second").close("timeout")
    with TestClient(main.app) as c:
        assert c.get("/agent/runs").status_code == 401
        r = c.get("/agent/runs?limit=1", headers={"Authorization": "Bearer k"})
        assert [x["run_id"] for x in r.json()] == ["b"] and r.json()[0]["causes"] == ["timeout"]
        assert c.get("/agent/runs?limit=999", headers={"Authorization": "Bearer k"}).status_code == 422
