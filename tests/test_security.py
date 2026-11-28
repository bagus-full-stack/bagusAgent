import pytest
from fastapi import HTTPException

from core.security import require_api_key, safe_workspace
from tools.dev_tools import read_file, run_command, write_file


@pytest.fixture(autouse=True)
def roots(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.setenv("AGENT_API_KEY", "secret")


def test_workspace_confined(tmp_path):
    assert safe_workspace(str(tmp_path / "p"))
    with pytest.raises(HTTPException) as e:
        safe_workspace(str(tmp_path.parent))
    assert e.value.status_code == 403


def test_api_key():
    require_api_key("Bearer secret")
    for bad in ("", "Bearer nope"):
        with pytest.raises(HTTPException) as e:
            require_api_key(bad)
        assert e.value.status_code == 401


def test_tools_confined(tmp_path):
    outside = str(tmp_path.parent / "x.txt")
    assert "hors des racines" in write_file.invoke({"path": outside, "content": "x"})
    assert "hors des racines" in read_file.invoke({"path": outside})
    assert run_command.invoke({"command": "echo hi", "cwd": str(tmp_path.parent)})["exit_code"] == -1
    assert "✓" in write_file.invoke({"path": str(tmp_path / "ok.txt"), "content": "x"})
