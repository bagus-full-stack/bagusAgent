"""core/limits.py — rate limit par IP et plafond de runs concurrents."""

from __future__ import annotations

import os
import time
from collections import deque

from fastapi import HTTPException, Request

from core.obs import metrics

# shortcut: compteurs en mémoire (1 worker); Redis si plusieurs workers
_hits: dict[str, deque[float]] = {}
_active = 0


def _too_many(detail: str, retry_after: int = 1) -> HTTPException:
    return HTTPException(status_code=429, detail=detail, headers={"Retry-After": str(retry_after)})


def rate_limit(request: Request) -> None:
    """RATE_LIMIT_PER_MIN requêtes / minute / IP (défaut 20). Derrière un proxy: uvicorn --proxy-headers."""
    limit = int(os.getenv("RATE_LIMIT_PER_MIN", "20"))
    now = time.monotonic()
    q = _hits.setdefault(request.client.host if request.client else "?", deque())
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= limit:
        metrics.inc("rejected_total", reason="rate_limit")
        raise _too_many("Trop de requêtes", retry_after=int(60 - (now - q[0])) + 1)
    q.append(now)


def acquire_run() -> None:
    """Réserve un slot de run (RUN_MAX_CONCURRENT, défaut 4) ou lève 429. À libérer avec release_run()."""
    global _active
    if _active >= int(os.getenv("RUN_MAX_CONCURRENT", "4")):
        metrics.inc("rejected_total", reason="busy")
        raise _too_many("Trop de runs simultanés", retry_after=5)
    _active += 1
    metrics.set("runs_active", _active)


def release_run() -> None:
    global _active
    _active = max(0, _active - 1)
    metrics.set("runs_active", _active)
