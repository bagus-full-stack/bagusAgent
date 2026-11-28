"""tests/test_staging.py — rien n'est écrit dans le projet sans confirmation explicite."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import main
from core import staging as stg

H = {"Authorization": "Bearer k"}


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY", "k")
    p = tmp_path / "proj"
    p.mkdir()
    (p / "a.py").write_text("x = 1\n")
    return p


def _edit(path, original, modified):
    return {"event": "on_chain_end", "name": "coder",
            "data": {"output": {"file_edits": [{"path": path, "original": original, "modified": modified}]}}}


def test_stage_copy_is_isolated_and_skips_git(project):
    (project / ".git").mkdir()
    (project / ".git" / "HEAD").write_text("ref")
    work = stg.stage_workspace(str(project), "aaaaaaaa")
    assert (stg.Path(work) / "a.py").read_text() == "x = 1\n" and not (stg.Path(work) / ".git").exists()
    (stg.Path(work) / "a.py").write_text("changed")
    assert (project / "a.py").read_text() == "x = 1\n"


def test_collector_keeps_first_original_and_last_modified():
    c = stg.ChangeCollector()
    c.feed(_edit("a.py", "x = 1\n", "x = 2\n"))
    c.feed(_edit("a.py", "x = 2\n", "x = 3\n"))
    c.feed(_edit("same.py", "s", "s"))   # sans changement net: ignoré
    assert c.files() == [{"path": "a.py", "original": "x = 1\n", "modified": "x = 3\n"}]


def test_apply_requires_confirm_and_writes_only_then(project):
    stg.save_pending("bbbbbbbb", str(project), "req", "success",
                     [{"path": "a.py", "original": "x = 1\n", "modified": "x = 2\n"},
                      {"path": "new/b.py", "original": None, "modified": "y = 1\n"}])
    with TestClient(main.app) as c:
        assert c.post("/agent/changes/bbbbbbbb/apply", json={}, headers=H).status_code == 400
        assert (project / "a.py").read_text() == "x = 1\n"                         # rien écrit sans confirm
        assert c.get("/agent/changes").status_code == 401
        listed = c.get("/agent/changes", headers=H).json()
        assert listed[0]["files"][0]["diff"] and listed[0]["files"][1]["new"] is True
        r = c.post("/agent/changes/bbbbbbbb/apply", json={"confirm": True, "paths": ["a.py"]}, headers=H)
        assert r.json() == {"applied": ["a.py"]} and (project / "a.py").read_text() == "x = 2\n"
        assert not (project / "new" / "b.py").exists()                              # sélection partielle respectée
        assert c.post("/agent/changes/bbbbbbbb/reject", headers=H).status_code == 200
        assert c.get("/agent/changes", headers=H).json() == []


def test_apply_refuses_when_project_changed(project):
    stg.save_pending("cccccccc", str(project), "r", "success", [{"path": "a.py", "original": "x = 1\n", "modified": "x = 2\n"}])
    (project / "a.py").write_text("edité à la main\n")
    with TestClient(main.app) as c:
        r = c.post("/agent/changes/cccccccc/apply", json={"confirm": True}, headers=H)
    assert r.status_code == 409 and (project / "a.py").read_text() == "edité à la main\n"


def test_apply_blocks_path_escape(project):
    stg.save_pending("dddddddd", str(project), "r", "success", [{"path": "../evil.py", "original": None, "modified": "x"}])
    with TestClient(main.app) as c:
        assert c.post("/agent/changes/dddddddd/apply", json={"confirm": True}, headers=H).status_code == 403
    assert not (project.parent / "evil.py").exists()


def test_run_id_must_be_hex(project):
    with TestClient(main.app) as c:
        assert c.post("/agent/changes/..%2Fx/apply", json={"confirm": True}, headers=H).status_code in (400, 404)


# ── suppression et renommage ───────────────────────────────────────────────────

def _coder_state(root, **files):
    from core.state import AgentState, SubTask
    task = SubTask(id="t1", description="d", files_affected=list(files))
    return AgentState(user_request="r", workspace_root=str(root), tasks=[task], current_task_id="t1"), task


async def _run_coder(monkeypatch, state, task, ops):
    from agents import nodes
    from core.state import CoderOutput

    class _LLM:
        async def ainvoke(self, _m):
            return CoderOutput(edits=ops)

    monkeypatch.setattr(nodes, "_structured", lambda *_a, **_k: _LLM())
    return await nodes._produce_edits(state, task)


@pytest.mark.asyncio
async def test_delete_and_rename_modify_the_working_copy(tmp_path, monkeypatch):
    from core.state import EditOp
    (tmp_path / "old.py").write_text("x = 1\n")
    (tmp_path / "gone.py").write_text("y = 2\n")
    state, task = _coder_state(tmp_path, **{"old.py": 1, "gone.py": 1})
    edits, _ = await _run_coder(monkeypatch, state, task,
                                [EditOp(path="old.py", rename_to="pkg/new.py"), EditOp(path="gone.py", delete=True)])
    assert not (tmp_path / "old.py").exists() and not (tmp_path / "gone.py").exists()
    assert (tmp_path / "pkg" / "new.py").read_text() == "x = 1\n"
    assert [(e.path, e.modified) for e in edits] == [("old.py", None), ("pkg/new.py", "x = 1\n"), ("gone.py", None)]


@pytest.mark.asyncio
async def test_delete_missing_file_or_rename_onto_existing_is_refused(tmp_path, monkeypatch):
    from core.state import EditOp
    (tmp_path / "a.py").write_text("a")
    (tmp_path / "b.py").write_text("b")
    state, task = _coder_state(tmp_path, **{"a.py": 1})
    with pytest.raises(ValueError, match="inexistant"):
        await _run_coder(monkeypatch, state, task, [EditOp(path="nope.py", delete=True)])
    with pytest.raises(ValueError, match="existe déjà"):
        await _run_coder(monkeypatch, state, task, [EditOp(path="a.py", rename_to="b.py")])
    assert (tmp_path / "a.py").read_text() == "a" and (tmp_path / "b.py").read_text() == "b"   # rien modifié
    with pytest.raises(ValueError, match="hors workspace"):
        await _run_coder(monkeypatch, state, task, [EditOp(path="../x.py", delete=True)])


def test_deletion_is_staged_and_applied_only_on_confirm(project):
    (project / "old.py").write_text("x = 1\n")
    c = stg.ChangeCollector()
    c.feed(_edit("old.py", "x = 1\n", None))
    c.feed(_edit("tmp.py", None, "z"))
    c.feed(_edit("tmp.py", "z", None))      # créé puis supprimé dans le même run: aucun changement net
    files = c.files()
    assert [f["path"] for f in files] == ["old.py"]
    stg.save_pending("eeeeeeee", str(project), "r", "success", files)
    with TestClient(main.app) as cl:
        shown = cl.get("/agent/changes", headers=H).json()[0]["files"][0]
        assert shown["deleted"] is True and "-x = 1" in shown["diff"]
        assert (project / "old.py").exists()                                       # pas encore appliqué
        cl.post("/agent/changes/eeeeeeee/apply", json={"confirm": True}, headers=H)
    assert not (project / "old.py").exists()
