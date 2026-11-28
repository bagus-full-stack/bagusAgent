"""
core/staging.py — l'agent travaille dans une COPIE du projet; rien n'est écrit dans le vrai dossier
sans validation explicite (apply). Les changements en attente sont persistés (survivent au redémarrage).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

from agents.gates import unified_diff
from core.security import in_allowed_roots, staging_dir

IGNORED = {".git", ".venv", "venv", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
_ID = re.compile(r"^[0-9a-f]{8}$")


class Conflict(Exception):
    """Le projet a changé depuis la copie: les fichiers listés ne correspondent plus à leur état de départ."""

    def __init__(self, paths: list[str]) -> None:
        super().__init__(", ".join(paths))
        self.paths = paths


def approval_enabled() -> bool:
    return os.getenv("AGENT_APPROVAL", "1") != "0"


def _pending_dir() -> Path:
    d = staging_dir() / "pending"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _pending_path(run_id: str) -> Path:
    if not _ID.match(run_id):
        raise ValueError("run_id invalide")
    return _pending_dir() / f"{run_id}.json"


# ── Copie de travail ───────────────────────────────────────────────────────────

def stage_workspace(origin: str, run_id: str) -> str:
    """Copie le projet (sans .git, .venv, caches) dans un dossier de travail et retourne son chemin."""
    src = Path(origin)
    dst = staging_dir() / "work" / run_id
    if not src.is_dir():           # projet à créer: copie vide
        dst.mkdir(parents=True)
        return str(dst)
    limit = int(os.getenv("STAGING_MAX_MB", "500")) * 2**20
    total = 0
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in IGNORED and (Path(root) / d).resolve() != staging_dir().resolve()]
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
        if total > limit:
            raise ValueError(f"projet trop gros pour la validation (> {limit // 2**20} Mo, STAGING_MAX_MB)")
    # shortcut: copie complète à chaque run -> overlay / git worktree pour les très gros projets
    skip = staging_dir().resolve()   # jamais se recopier soi-même si le staging est dans le projet
    ignore = shutil.ignore_patterns(*IGNORED)
    shutil.copytree(src, dst, symlinks=True,
                    ignore=lambda d, names: set(ignore(d, names)) | {n for n in names if (Path(d) / n).resolve() == skip})
    return str(dst)


def cleanup_workspace(shadow: str) -> None:
    shutil.rmtree(shadow, ignore_errors=True)


# ── Collecte des changements ───────────────────────────────────────────────────

def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


class ChangeCollector:
    """Agrège les FileEdit des nœuds coder: état de départ du 1er edit, contenu final du dernier."""

    def __init__(self) -> None:
        self._files: dict[str, dict[str, Any]] = {}

    def feed(self, event: Any) -> None:
        if event.get("event") != "on_chain_end" or event.get("name") not in ("coder", "subagent_dispatcher"):
            return
        out = event.get("data", {}).get("output")
        for e in (out.get("file_edits") or []) if isinstance(out, dict) else []:
            cur = self._files.setdefault(_get(e, "path"), {"original": _get(e, "original")})
            cur["modified"] = _get(e, "modified")

    def files(self) -> list[dict[str, Any]]:
        return [{"path": p, **v} for p, v in self._files.items() if v["original"] != v["modified"]]


# ── Changements en attente ─────────────────────────────────────────────────────

def save_pending(run_id: str, origin: str, request: str, status: str, files: list[dict[str, Any]]) -> None:
    rec = {"run_id": run_id, "origin": origin, "request": request[:500], "status": status,
           "ts": time.time(), "files": files}
    _pending_path(run_id).write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")


def load_pending(run_id: str) -> dict[str, Any]:
    try:
        return json.loads(_pending_path(run_id).read_text(encoding="utf-8"))
    except OSError:
        raise KeyError(run_id) from None


def discard(run_id: str) -> None:
    _pending_path(run_id).unlink(missing_ok=True)


def view(rec: dict[str, Any]) -> dict[str, Any]:
    """Représentation pour l'UI: diff unifié par fichier."""
    return {**{k: rec[k] for k in ("run_id", "origin", "request", "status", "ts")},
            "files": [{"path": f["path"], "new": f["original"] is None, "deleted": f["modified"] is None,
                       "diff": unified_diff(f["path"], f["original"], f["modified"])} for f in rec["files"]]}


def list_pending() -> list[dict[str, Any]]:
    recs = []
    for p in _pending_dir().glob("*.json"):
        try:
            recs.append(view(json.loads(p.read_text(encoding="utf-8"))))
        except (OSError, ValueError, KeyError):
            continue
    return sorted(recs, key=lambda r: r["ts"], reverse=True)


def apply_pending(run_id: str, paths: list[str] | None = None) -> list[str]:
    """Écrit les fichiers choisis (tous par défaut) dans le vrai projet. Tout ou rien."""
    rec = load_pending(run_id)
    origin = Path(rec["origin"]).resolve()
    if not in_allowed_roots(str(origin)):
        raise PermissionError("projet hors des racines autorisées")
    chosen = [f for f in rec["files"] if paths is None or f["path"] in paths]
    if not chosen:
        raise ValueError("aucun fichier sélectionné")

    targets, conflicts = [], []
    for f in chosen:
        target = (origin / f["path"]).resolve()
        if not target.is_relative_to(origin):
            raise PermissionError(f"chemin hors projet: {f['path']}")
        current = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else None
        if current != f["original"]:
            conflicts.append(f["path"])
        targets.append((target, f))
    if conflicts:   # le projet a bougé depuis la copie: ne rien écraser
        raise Conflict(conflicts)

    for target, f in targets:
        if f["modified"] is None:
            target.unlink(missing_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f["modified"], encoding="utf-8")

    left = [f for f in rec["files"] if f not in chosen]
    if left:
        save_pending(run_id, rec["origin"], rec["request"], rec["status"], left)
    else:
        discard(run_id)
    return [f["path"] for f in chosen]


def purge_old(hours: float = 24) -> None:
    """Supprime changements en attente et copies de travail abandonnés (crash, oubli)."""
    cutoff = time.time() - hours * 3600
    for p in _pending_dir().glob("*.json"):
        if p.stat().st_mtime < cutoff:
            p.unlink(missing_ok=True)
    for d in (staging_dir() / "work").glob("*"):
        if d.stat().st_mtime < cutoff:
            shutil.rmtree(d, ignore_errors=True)
