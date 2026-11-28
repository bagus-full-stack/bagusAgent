import os

os.environ.setdefault("FREELLMAPI_API_KEY", "test-key")

import pytest


@pytest.fixture(autouse=True)
def _allowed_roots(tmp_path, monkeypatch):
    """Les tests travaillent dans tmp_path; aucune racine ni limite héritée de l'environnement."""
    monkeypatch.setenv("AGENT_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.setenv("RUN_LOG_PATH", str(tmp_path / "runs.jsonl"))
    monkeypatch.setenv("AGENT_STAGING_DIR", str(tmp_path / "staging"))
    for var in ("AGENT_SANDBOX", "AGENT_REQUIRE_SANDBOX", "AGENT_LESSONS"):
        monkeypatch.delenv(var, raising=False)
