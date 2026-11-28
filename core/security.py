"""core/security.py — auth par clé API et confinement du workspace."""

from __future__ import annotations

import hmac
import os
import tempfile
from pathlib import Path

from fastapi import Header, HTTPException


def require_api_key(authorization: str = Header(default="")) -> None:
    """Exige `Authorization: Bearer <AGENT_API_KEY>`. Fail-closed si la clé n'est pas configurée."""
    key = os.getenv("AGENT_API_KEY", "")
    if not key:
        raise HTTPException(status_code=503, detail="AGENT_API_KEY non configurée")
    token = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(token.encode(), key.encode()):
        raise HTTPException(status_code=401, detail="Clé API invalide")


def allowed_roots() -> list[Path]:
    """Racines autorisées (AGENT_ALLOWED_ROOTS, séparées par os.pathsep). Défaut : cwd."""
    raw = os.getenv("AGENT_ALLOWED_ROOTS", "")
    roots = [r for r in raw.split(os.pathsep) if r.strip()] or [os.getcwd()]
    # Les copies de travail (validation avant écriture) sont toujours autorisées; pas le dossier des changements en attente
    return [*(Path(r).resolve() for r in roots), (staging_dir() / "work").resolve()]


def staging_dir() -> Path:
    """Dossier des copies de travail et des changements en attente (AGENT_STAGING_DIR)."""
    return Path(os.getenv("AGENT_STAGING_DIR") or Path(tempfile.gettempdir()) / "dev-agent-staging")


def in_allowed_roots(path: str) -> bool:
    p = Path(path).resolve()
    return any(p == r or r in p.parents for r in allowed_roots())


def safe_workspace(path: str) -> str:
    """Résout `path` et refuse (403) tout dossier hors des racines autorisées."""
    p = Path(path).resolve()
    if not in_allowed_roots(path):
        raise HTTPException(status_code=403, detail="workspace_root hors des racines autorisées")
    return str(p)
