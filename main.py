"""
main.py — Serveur FastAPI exposant l'agent via HTTP + SSE.

Compatible avec Continue.dev (protocole CustomLLM / OpenAI-compat).

Endpoints :
  POST /v1/chat/completions   — Standard OpenAI compat (Continue.dev l'utilise)
  POST /agent/run             — Lancement d'une session d'agent complète
  GET  /agent/stream/{run_id} — SSE stream de progression
  GET  /health                — Healthcheck
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from agents.graph import default_graph, parallel_graph
from core import staging as stg
from core.limits import acquire_run, rate_limit, release_run
from core.obs import JsonFormatter, RunObserver, metrics, read_runs
from core.security import require_api_key, safe_workspace
from core.state import AgentState, detect_workspace_root

log = logging.getLogger("dev_agent")
_handler = logging.StreamHandler()
_handler.setFormatter(
    JsonFormatter() if os.getenv("LOG_FORMAT", "text") == "json"
    else logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
)
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), handlers=[_handler])

MAX_REQUEST_CHARS = 20_000
RECURSION_LIMIT = int(os.getenv("RUN_RECURSION_LIMIT", "100"))   # défaut LangGraph (25) trop bas pour plusieurs tâches + retries
RUN_TTL_S = 600   # une file jamais consommée est purgée après ce délai


def _run_timeout() -> float:
    return float(os.getenv("RUN_TIMEOUT_S", "900"))


async def _events(graph: Any, *args: Any, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
    async for event in graph.astream_events(*args, **kwargs):
        yield event

# ── Stockage en mémoire des runs actifs ────────────────────────────────────────
# shortcut: état en mémoire, 1 seul worker (uvicorn sans --workers) -> Redis si plusieurs workers
_active_runs: dict[str, asyncio.Queue[str]] = {}
_tasks: set[asyncio.Task[None]] = set()


# ── Schemas de requête ─────────────────────────────────────────────────────────

class AgentRunRequest(BaseModel):
    user_request: str = Field(max_length=MAX_REQUEST_CHARS)
    workspace_root: str = "."
    parallel_mode: bool = False
    max_retries: int = Field(default=3, ge=0, le=5)


class OpenAIMessage(BaseModel):
    role: str
    content: str


class OpenAIChatRequest(BaseModel):
    model: str = "dev-agent"
    messages: list[OpenAIMessage]
    stream: bool = False
    temperature: float = 0.0


def extract_workspace_from_message(message: str, fallback: str) -> str:
    """
    Priorité 1 : chemin Windows explicite dans le message
    Priorité 2 : chemin Unix explicite dans le message
    Priorité 3 : fallback (detect_workspace_root)
    """
    # Chercher un chemin Windows complet dans le message
    # Ex: "C:\Users\homni\Documents\Projects\agentTest"
    win_paths = re.findall(r"[A-Za-z]:\\(?:[^\s,\"'\n\\]+\\)*[^\s,\"'\n\\]+", message)
    for path_str in win_paths:
        p = Path(safe_workspace(path_str))
        # Créer le dossier s'il n'existe pas encore
        p.mkdir(parents=True, exist_ok=True)
        return str(p)

    # Chercher un chemin Unix complet
    unix_paths = re.findall(r"\/(?:[^\s,\"'\n]+\/)*[^\s,\"'\n]+", message)
    for path_str in unix_paths:
        if len(Path(path_str).parts) > 2:  # éviter les faux positifs comme "/v1"
            p = Path(safe_workspace(path_str))
            p.mkdir(parents=True, exist_ok=True)
            return str(p)

    return fallback

# ── Application FastAPI ────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if int(os.getenv("WEB_CONCURRENCY", "1")) > 1:
        # limites, files SSE et métriques sont en mémoire: plusieurs workers les rendraient faux
        raise RuntimeError("1 seul worker supporté (WEB_CONCURRENCY=1)")
    stg.purge_old()
    log.info("Dev Agent API démarrée")
    yield
    log.info("Dev Agent API arrêtée")


app = FastAPI(
    title="Dev Agent API",
    description="Agent de développement autonome — LangGraph + freellmapi + Continue.dev",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in os.getenv("CORS_ORIGINS", "").split(",") if o],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Healthcheck ────────────────────────────────────────────────────────────────

@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "agent": "dev-agent", "version": "0.1.0"}


# ── Endpoint principal : lancement d'un run agent ──────────────────────────────

@app.post("/agent/run", dependencies=[Depends(rate_limit), Depends(require_api_key)])
async def run_agent(req: AgentRunRequest) -> dict[str, str]:
    """
    Lance une session d'agent de manière asynchrone.
    Retourne immédiatement un run_id pour suivre la progression via SSE.
    """
    workspace = safe_workspace(req.workspace_root)   # 403 avant de réserver un slot
    run_id = str(uuid.uuid4())[:8]
    work = await _stage(workspace, run_id)   # copie de travail: le vrai projet n'est pas touché avant validation
    collector = stg.ChangeCollector()
    queue: asyncio.Queue[str] = asyncio.Queue()
    _active_runs[run_id] = queue
    asyncio.get_running_loop().call_later(RUN_TTL_S, _active_runs.pop, run_id, None)

    initial_state = AgentState(
        user_request=req.user_request,
        workspace_root=work,
        max_retries=req.max_retries,
    )

    graph = parallel_graph if req.parallel_mode else default_graph

    async def _run() -> None:
        obs = RunObserver(run_id, req.user_request)
        error: str | None = None
        try:
            config: RunnableConfig = {"configurable": {"thread_id": run_id}, "recursion_limit": RECURSION_LIMIT}

            async with asyncio.timeout(_run_timeout()):
                async for event in _events(graph, 
                    initial_state.model_dump(),
                    config=config,
                    version="v2",
                ):
                    obs.feed(event)
                    collector.feed(event)
                    kind = event.get("event", "")

                    if kind == "on_chat_model_stream":
                        # Streamer les tokens LLM
                        chunk = event.get("data", {}).get("chunk", {})
                        token = getattr(chunk, "content", "") or ""
                        if token:
                            await queue.put(json.dumps({"type": "token", "data": token}))

                    elif kind == "on_chain_end":
                        # Mise à jour d'état après chaque nœud
                        node = event.get("name", "")
                        output = event.get("data", {}).get("output", {})
                        msg = _extract_message(node, output)
                        if msg:
                            await queue.put(json.dumps({"type": "progress", "node": node, "message": msg}))

        except Exception as e:
            error = "timeout" if isinstance(e, TimeoutError) else (str(e) or type(e).__name__)
            log.exception("run_failed", extra={"run_id": run_id})
            await queue.put(json.dumps({"type": "error", "message": error}))
        finally:
            obs.close(error)
            release_run()
            n = _finish_staging(run_id, workspace, work, req.user_request, obs.status, collector)
            if n:
                await queue.put(json.dumps({"type": "changes", "run_id": run_id, "count": n}))
            await queue.put(json.dumps({"type": "done"}))

    task = asyncio.create_task(_run())
    _tasks.add(task)   # référence forte: évite la collecte du task en cours
    task.add_done_callback(_tasks.discard)
    return {"run_id": run_id, "stream_url": f"/agent/stream/{run_id}"}


# ── SSE Stream ────────────────────────────────────────────────────────────────

@app.get("/agent/stream/{run_id}", dependencies=[Depends(require_api_key)])
async def stream_run(run_id: str) -> StreamingResponse:
    """SSE endpoint — Continue.dev peut s'y abonner pour les mises à jour."""
    if run_id not in _active_runs:
        raise HTTPException(status_code=404, detail="Run introuvable")

    queue = _active_runs[run_id]

    async def _sse() -> AsyncIterator[str]:
        try:
            while True:
                event = await asyncio.wait_for(queue.get(), timeout=120)
                yield f"data: {event}\n\n"
                data = json.loads(event)
                if data.get("type") in ("done", "error"):
                    break
        except asyncio.TimeoutError:
            yield 'data: {"type": "timeout"}\n\n'
        finally:
            _active_runs.pop(run_id, None)

    return StreamingResponse(_sse(), media_type="text/event-stream")


# ── OpenAI-compatible endpoint (Continue.dev CustomLLM) ───────────────────────

@app.post("/v1/chat/completions", dependencies=[Depends(rate_limit), Depends(require_api_key)])
async def openai_compat(req: OpenAIChatRequest) -> Any:
    """
    Endpoint compatible OpenAI pour Continue.dev.
    Continue.dev envoie la conversation ici ; on extrait le dernier message
    et on lance l'agent. Si stream=True, on retourne du SSE.
    """
    last_user_msg = next(
        (m.content for m in reversed(req.messages) if m.role == "user"), ""
    )

    if not last_user_msg:
        raise HTTPException(status_code=400, detail="Aucun message utilisateur trouvé")
    if len(last_user_msg) > MAX_REQUEST_CHARS:
        raise HTTPException(status_code=413, detail="Message trop long")

    # Priorité : chemin dans le message, sinon détection automatique
    workspace = extract_workspace_from_message(last_user_msg, fallback=safe_workspace(detect_workspace_root()))
    log.info("workspace_root détecté : %s", workspace)

    run_id = str(uuid.uuid4())[:8]
    work = await _stage(workspace, run_id)
    collector = stg.ChangeCollector()
    initial_state = AgentState(user_request=last_user_msg, workspace_root=work)
    config: RunnableConfig = {"configurable": {"thread_id": run_id}, "recursion_limit": RECURSION_LIMIT}
    acquire_run()
    obs = RunObserver(run_id, last_user_msg)

    if req.stream:
        async def _stream_openai() -> AsyncIterator[str]:
            final_response = ""
            error: str | None = None
            allowed_nodes = {"chat", "coder", "planner", "finalize"}

            try:
                async with asyncio.timeout(_run_timeout()):
                    async for event in _events(default_graph, 
                            initial_state.model_dump(), config=config, version="v2"
                    ):
                        obs.feed(event)
                        collector.feed(event)
                        kind = event.get("event", "")
                        node = event.get("metadata", {}).get("langgraph_node", "")

                        # Streamer les tokens LLM des nœuds autorisés
                        if kind == "on_chat_model_stream" and node in allowed_nodes:
                            chunk = event.get("data", {}).get("chunk", {})
                            token = getattr(chunk, "content", "") or ""

                            # Ignorer les tokens JSON bruts (réponses du Coder/Reviewer)
                            if token and not token.strip().startswith(("{", "[")):
                                payload = {
                                    "choices": [{"delta": {"content": token, "role": "assistant"}, "index": 0}],
                                    "model": req.model,
                                }
                                yield f"data: {json.dumps(payload)}\n\n"

                        # Capturer la réponse finale du finalize_node
                        elif kind == "on_chain_end" and node == "finalize":
                            output = event.get("data", {}).get("output", {})
                            if isinstance(output, dict):
                                final_response = output.get("final_response", "")
            except Exception as e:
                error = "timeout" if isinstance(e, TimeoutError) else (str(e) or type(e).__name__)
                log.exception("run_failed", extra={"run_id": run_id})
                final_response = f"Erreur: {error}"
            finally:
                obs.close(error)
                release_run()
                n = _finish_staging(run_id, workspace, work, last_user_msg, obs.status, collector)
                final_response += _pending_note(n, run_id)

            # Envoyer le résumé final si pas déjà streamé
            if final_response:
                payload = {
                    "choices": [{"delta": {"content": "\n\n" + final_response, "role": "assistant"}, "index": 0}],
                    "model": req.model,
                }
                yield f"data: {json.dumps(payload)}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(_stream_openai(), media_type="text/event-stream")

    # Mode non-streamé : attendre la fin
    error = None
    try:
        async with asyncio.timeout(_run_timeout()):
            result = await default_graph.ainvoke(initial_state.model_dump(), config=config)
            collector.feed({"event": "on_chain_end", "name": "coder",
                            "data": {"output": {"file_edits": result.get("file_edits", [])}}})
        obs.status, obs.retries = result.get("status", "error"), result.get("retry_count", 0)
    except TimeoutError:
        error = "timeout"
        raise HTTPException(status_code=504, detail="Run trop long") from None
    except Exception as e:
        error = str(e) or type(e).__name__
        log.exception("run_failed", extra={"run_id": run_id})
        raise HTTPException(status_code=500, detail="Erreur interne") from None
    finally:
        obs.close(error)
        release_run()
        note = _pending_note(_finish_staging(run_id, workspace, work, last_user_msg, obs.status, collector), run_id)
    return {
        "choices": [{"message": {"role": "assistant", "content": result.get("final_response", "") + note}, "index": 0}],
        "model": req.model,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


@app.get("/agent/runs", dependencies=[Depends(require_api_key)])
async def list_runs(limit: int = Query(default=50, ge=1, le=200)) -> list[dict[str, Any]]:
    """Derniers runs (statut, retries, causes d'échec) pour l'interface."""
    return read_runs(limit)


# ── Interface web minimale ─────────────────────────────────────────────────────
# La page est publique (aucun secret); ses appels API exigent la clé saisie par l'utilisateur.
_STATIC = Path(__file__).parent / "static"
_UI_CSP = "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'"


@app.get("/ui", include_in_schema=False)
async def ui() -> FileResponse:
    return FileResponse(_STATIC / "index.html", headers={"Content-Security-Policy": _UI_CSP})


app.mount("/static", StaticFiles(directory=_STATIC), name="static")


@app.get("/metrics", dependencies=[Depends(require_api_key)], response_class=PlainTextResponse)
async def prometheus_metrics() -> str:
    return metrics.text()


# ── Validation des changements (rien n'est écrit dans le projet sans confirmation) ──

async def _stage(workspace: str, run_id: str) -> str:
    """Réserve un slot et crée la copie de travail; libère le slot si la copie échoue."""
    acquire_run()
    if not stg.approval_enabled():
        return workspace
    try:
        return await asyncio.to_thread(stg.stage_workspace, workspace, run_id)
    except ValueError as e:
        release_run()
        raise HTTPException(status_code=413, detail=str(e)) from None
    except Exception:
        release_run()
        raise


def _finish_staging(run_id: str, origin: str, work: str, request: str, status: str, collector: stg.ChangeCollector) -> int:
    """Enregistre les changements en attente, supprime la copie. Retourne le nombre de fichiers en attente."""
    if work == origin:   # AGENT_APPROVAL=0: écriture directe
        return 0
    files = collector.files()
    try:
        if files:
            stg.save_pending(run_id, origin, request, status, files)
    finally:
        stg.cleanup_workspace(work)
    return len(files)


def _pending_note(n: int, run_id: str) -> str:
    return f"\n\n⏸️ {n} fichier(s) en attente de validation (run {run_id}): ouvre /ui pour relire et appliquer." if n else ""


class ApplyRequest(BaseModel):
    confirm: bool = False
    paths: list[str] | None = None


@app.get("/agent/changes", dependencies=[Depends(require_api_key)])
async def pending_changes() -> list[dict[str, Any]]:
    return stg.list_pending()


@app.post("/agent/changes/{run_id}/apply", dependencies=[Depends(require_api_key)])
async def apply_changes(run_id: str, req: ApplyRequest) -> dict[str, Any]:
    """Écrit dans le vrai projet. Exige `confirm: true`; refuse si le projet a changé depuis la copie."""
    if not req.confirm:
        raise HTTPException(status_code=400, detail="confirmation requise (confirm: true)")
    try:
        applied = stg.apply_pending(run_id, req.paths)
    except KeyError:
        raise HTTPException(status_code=404, detail="Changements introuvables") from None
    except stg.Conflict as e:
        raise HTTPException(status_code=409, detail=f"Le projet a changé depuis la copie: {', '.join(e.paths)}") from None
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e)) from None
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    metrics.inc("changes_total", len(applied), result="applied")
    log.info("changes_applied", extra={"run_id": run_id, "files": applied})
    return {"applied": applied}


@app.post("/agent/changes/{run_id}/reject", dependencies=[Depends(require_api_key)])
async def reject_changes(run_id: str) -> dict[str, str]:
    try:
        n = len(stg.load_pending(run_id)["files"])
        stg.discard(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Changements introuvables") from None
    metrics.inc("changes_total", n, result="rejected")
    return {"status": "rejected"}


# ── Utilitaires ────────────────────────────────────────────────────────────────

def _extract_message(node: str, output: Any) -> str | None:
    """Extrait un message lisible depuis la sortie d'un nœud."""
    if not isinstance(output, dict):
        return None
    msgs = output.get("messages", [])
    if msgs and isinstance(msgs[-1], dict):
        return msgs[-1].get("content", "")
    return None


# ── Entrypoint ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("main:app", host=os.getenv("HOST", "127.0.0.1"), port=8000, reload=os.getenv("DEV_RELOAD") == "1")
