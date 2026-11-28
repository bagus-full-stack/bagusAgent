"""
evals/run_eval.py — mesure le taux de réussite de l'agent sur un jeu fixe de tâches.

    FREELLMAPI_API_KEY=... python -m evals.run_eval --label baseline [--tasks add,slugify] [--repeat 3] [--lessons]

Succès = les tests CACHÉS passent (jamais le statut déclaré par l'agent).
Premier essai = succès sans aucun retry. Résultats: evals/results/<label>.json; chaque run est aussi journalisé.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from evals.tasks import PYTEST_INI, TASKS

RESULTS = Path(__file__).parent / "results"


def hidden_check(workdir: Path, check_code: str) -> bool:
    """Exécute les tests cachés dans le workspace (hors agent)."""
    (workdir / "test_hidden_check.py").write_text(check_code, encoding="utf-8")
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "test_hidden_check.py"],
                          cwd=workdir, capture_output=True, text=True, timeout=120)
    return proc.returncode == 0


async def run_task(task_id: str, base: Path, max_retries: int) -> dict:
    from agents.graph import build_graph
    from core.obs import RunObserver
    from core.state import AgentState

    task = TASKS[task_id]
    workdir = base / f"{task_id}-{uuid.uuid4().hex[:6]}"
    workdir.mkdir(parents=True)
    (workdir / "pytest.ini").write_text(PYTEST_INI, encoding="utf-8")
    for name, content in task["seed"].items():
        (workdir / name).write_text(content, encoding="utf-8")

    state = AgentState(user_request=task["request"], workspace_root=str(workdir), max_retries=max_retries)
    obs = RunObserver(f"eval-{task_id}", task["request"])
    error = None
    try:
        async for event in build_graph().astream_events(
            state.model_dump(),
            config={"configurable": {"thread_id": uuid.uuid4().hex}, "recursion_limit": 100},
            version="v2",
        ):
            obs.feed(event)
    except Exception as e:  # une panne LLM compte comme un échec de la tâche, pas de l'éval
        error = str(e) or type(e).__name__
    obs.close(error)

    passed = hidden_check(workdir, task["check"])
    return {"task": task_id, "passed": passed, "first_try": passed and obs.retries == 0,
            "retries": obs.retries, "causes": obs.causes, "agent_status": obs.status,
            "duration_s": round(time.monotonic() - obs.t0, 1), "error": error}


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "runs": n,
        "pass_rate": round(sum(r["passed"] for r in rows) / n, 3),
        "first_try_rate": round(sum(r["first_try"] for r in rows) / n, 3),
        "avg_retries": round(sum(r["retries"] for r in rows) / n, 2),
        "avg_duration_s": round(sum(r["duration_s"] for r in rows) / n, 1),
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--repeat", type=int, default=1, help="répétitions par tâche (variance du LLM)")
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--lessons", action="store_true", help="active AGENT_LESSONS=1 (leçons tirées du journal)")
    args = ap.parse_args()

    base = Path(tempfile.mkdtemp(prefix="agent-eval-"))
    os.environ["AGENT_ALLOWED_ROOTS"] = str(base)
    os.environ.setdefault("RUN_LOG_PATH", str(RESULTS / "runs.jsonl"))
    if args.lessons:
        os.environ["AGENT_LESSONS"] = "1"
    RESULTS.mkdir(exist_ok=True)

    ids = [t for t in args.tasks.split(",") if t]
    unknown = [t for t in ids if t not in TASKS]
    if unknown:
        raise SystemExit(f"tâches inconnues: {unknown}")

    rows = []
    for _ in range(args.repeat):
        for task_id in ids:
            row = await run_task(task_id, base, args.max_retries)
            rows.append(row)
            print(f"{task_id:15} {'PASS' if row['passed'] else 'FAIL'} first_try={row['first_try']} "
                  f"retries={row['retries']} causes={row['causes']}")

    summary = summarize(rows)
    print(json.dumps(summary, indent=2))
    (RESULTS / f"{args.label}.json").write_text(
        json.dumps({"label": args.label, "lessons": args.lessons, "summary": summary, "rows": rows}, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
