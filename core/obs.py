"""core/obs.py — logs JSON, métriques Prometheus minimales, journal des runs, leçons."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

log = logging.getLogger("dev_agent")
_STD = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """Une ligne JSON par log; les champs passés via `extra=` (ex. run_id) sont inclus."""

    def format(self, record: logging.LogRecord) -> str:
        data = {"ts": self.formatTime(record), "level": record.levelname, "logger": record.name,
                "msg": record.getMessage()}
        data.update({k: v for k, v in record.__dict__.items() if k not in _STD})
        if record.exc_info:
            data["exc"] = self.formatException(record.exc_info)
        return json.dumps(data, ensure_ascii=False, default=str)


class Metrics:
    # shortcut: en mémoire, 1 worker; prometheus_client si plusieurs workers
    def __init__(self) -> None:
        self._c: defaultdict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._g: dict[str, float] = {}

    def inc(self, name: str, n: float = 1, **labels: str) -> None:
        self._c[(name, tuple(sorted(labels.items())))] += n

    def set(self, name: str, value: float) -> None:
        self._g[name] = value

    def text(self) -> str:
        lines = []
        for (name, labels), v in sorted(self._c.items()):
            lab = ",".join(f'{k}="{val}"' for k, val in labels)
            lines.append(f"dev_agent_{name}{{{lab}}} {v}" if lab else f"dev_agent_{name} {v}")
        lines += [f"dev_agent_{k} {v}" for k, v in sorted(self._g.items())]
        return "\n".join(lines) + "\n"


metrics = Metrics()


# ── Causes d'échec et journal ──────────────────────────────────────────────────

def classify_failure(node: str, err: str) -> str:
    """Cause d'un retry: gate:<outil>, tests, review ou coder_error."""
    if node == "reviewer":
        return "review"
    if node == "executor":
        if err.startswith("Gates échouées"):
            m = re.search(r"\[(syntax|ruff|mypy|bandit)\]", err)
            return f"gate:{m.group(1)}" if m else "gate"
        return "tests"
    return "coder_error"


def _journal_path() -> str:
    return os.getenv("RUN_LOG_PATH", "runs.jsonl")


def journal_append(record: dict[str, Any]) -> None:
    """Ajoute un run au journal JSONL. Ne casse jamais le run."""
    try:
        with open(_journal_path(), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError as e:
        log.warning("journal_indisponible", extra={"error": str(e)})


def read_runs(limit: int = 50) -> list[dict[str, Any]]:
    """Derniers runs du journal, du plus récent au plus ancien."""
    try:
        # shortcut: relit tout le journal -> rotation/index quand il grossit
        lines = Path(_journal_path()).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    runs: list[dict[str, Any]] = []
    for line in reversed(lines):
        try:
            runs.append(json.loads(line))
        except ValueError:
            continue
        if len(runs) >= limit:
            break
    return runs


# Une leçon par cause fréquente, injectée dans le prompt du Coder (AGENT_LESSONS=1)
LESSONS = {
    "gate:syntax": "Livre des fichiers complets et syntaxiquement valides (guillemets, parenthèses, indentation).",
    "gate:ruff": "Respecte ruff (E, F, I): aucun import inutilisé, imports triés, pas de variable inutilisée.",
    "gate:mypy": "Annotations de types complètes et cohérentes sur toutes les signatures.",
    "gate:bandit": "Évite shell=True, assert de contrôle, secrets en dur, désérialisation non sûre.",
    "tests": "Relis les assertions en échec avant de corriger; ne modifie pas un test pour le faire passer.",
    "review": "Couvre chaque critère d'acceptation par un test explicite et gère les cas limites.",
    "coder_error": "Respecte le format: blocs 'search' exacts et uniques, ou 'content' complet pour un nouveau fichier.",
}


def lessons(recent: int = 200, top: int = 3, min_count: int = 3) -> str:
    """Leçons des causes les plus fréquentes des derniers runs; vide si AGENT_LESSONS != 1."""
    if os.getenv("AGENT_LESSONS") != "1":
        return ""
    try:
        # shortcut: relit tout le journal à chaque appel -> rotation/index quand il grossit
        lines = Path(_journal_path()).read_text(encoding="utf-8").splitlines()[-recent:]
    except OSError:
        return ""
    counts: Counter[str] = Counter()
    for line in lines:
        try:
            counts.update(json.loads(line).get("causes", []))
        except ValueError:
            continue
    picked = [LESSONS[c] for c, n in counts.most_common(top) if n >= min_count and c in LESSONS]
    return "\n".join(f"- {t}" for t in picked)


class RunObserver:
    """Suit un run: retries, causes, statut final; loggue, expose les métriques, journalise."""

    def __init__(self, run_id: str, request: str = "") -> None:
        self.run_id, self.request, self.retries, self.status = run_id, request, 0, "error"
        self.causes: list[str] = []
        self.t0 = time.monotonic()
        log.info("run_start", extra={"run_id": run_id})

    def feed(self, event: Any) -> None:
        if event.get("event") != "on_chain_end":
            return
        node = event.get("name")
        out = event.get("data", {}).get("output")
        if node == "retry":
            self.retries += 1
        elif node == "finalize":
            self.status = out.get("status", "error") if isinstance(out, dict) else "error"
        elif node in ("coder", "subagent_dispatcher", "executor", "reviewer"):
            err = out.get("last_error") if isinstance(out, dict) else None
            if err:
                self.causes.append(classify_failure(str(node), str(err)))

    def close(self, error: str | None = None) -> None:
        if error:
            self.status = "error"
            self.causes.append("timeout" if error == "timeout" else "run_error")
        duration = round(time.monotonic() - self.t0, 2)
        metrics.inc("runs_total", status=self.status)
        metrics.inc("retries_total", self.retries)
        for cause in self.causes:
            metrics.inc("failures_total", cause=cause)
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "run_id": self.run_id, "request": self.request[:500],
            "status": self.status, "retries": self.retries, "first_try": self.status == "success" and self.retries == 0,
            "duration_s": duration, "causes": self.causes, "error": error,
        }
        journal_append(record)
        log.info("run_end", extra={k: v for k, v in record.items() if k != "request"})
