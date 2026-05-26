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
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agents.graph import default_graph, parallel_graph
from core.state import AgentState
from core.state import detect_workspace_root

import re
from pathlib import Path


# ── Stockage en mémoire des runs actifs ────────────────────────────────────────
_active_runs: dict[str, asyncio.Queue[str]] = {}


# ── Schemas de requête ─────────────────────────────────────────────────────────

class AgentRunRequest(BaseModel):
    user_request: str
    workspace_root: str = "."
    parallel_mode: bool = False
    max_retries: int = 3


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
        p = Path(path_str)
        # Créer le dossier s'il n'existe pas encore
        p.mkdir(parents=True, exist_ok=True)
        return str(p)

    # Chercher un chemin Unix complet
    unix_paths = re.findall(r"\/(?:[^\s,\"'\n]+\/)*[^\s,\"'\n]+", message)
    for path_str in unix_paths:
        p = Path(path_str)
        if len(p.parts) > 2:  # éviter les faux positifs comme "/v1"
            p.mkdir(parents=True, exist_ok=True)
            return str(p)

    return fallback

# ── Application FastAPI ────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    print("🚀 Dev Agent API démarrée")
    yield
    print("⏹  Dev Agent API arrêtée")


app = FastAPI(
    title="Dev Agent API",
    description="Agent de développement autonome — LangGraph + freellmapi + Continue.dev",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Healthcheck ────────────────────────────────────────────────────────────────

@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "agent": "dev-agent", "version": "0.1.0"}


# ── Endpoint principal : lancement d'un run agent ──────────────────────────────

@app.post("/agent/run")
async def run_agent(req: AgentRunRequest) -> dict[str, str]:
    """
    Lance une session d'agent de manière asynchrone.
    Retourne immédiatement un run_id pour suivre la progression via SSE.
    """
    run_id = str(uuid.uuid4())[:8]
    queue: asyncio.Queue[str] = asyncio.Queue()
    _active_runs[run_id] = queue

    initial_state = AgentState(
        user_request=req.user_request,
        workspace_root=req.workspace_root,
        max_retries=req.max_retries,
    )

    graph = parallel_graph if req.parallel_mode else default_graph

    async def _run() -> None:
        try:
            config = {"configurable": {"thread_id": run_id}}

            async for event in graph.astream_events(
                initial_state.model_dump(),
                config=config,
                version="v2",
            ):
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
            await queue.put(json.dumps({"type": "error", "message": str(e)}))
        finally:
            await queue.put(json.dumps({"type": "done"}))

    asyncio.create_task(_run())
    return {"run_id": run_id, "stream_url": f"/agent/stream/{run_id}"}


# ── SSE Stream ────────────────────────────────────────────────────────────────

@app.get("/agent/stream/{run_id}")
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

@app.post("/v1/chat/completions")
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

    # Priorité : chemin dans le message, sinon détection automatique
    workspace = extract_workspace_from_message(last_user_msg, fallback=detect_workspace_root())
    print(f"🗂️  workspace_root détecté : {workspace}")

    initial_state = AgentState(user_request=last_user_msg, workspace_root=workspace)
    config = {"configurable": {"thread_id": str(uuid.uuid4())[:8]}}

    if req.stream:
        async def _stream_openai() -> AsyncIterator[str]:
            final_response = ""
            allowed_nodes = {"chat", "coder", "planner", "finalize"}

            async for event in default_graph.astream_events(
                    initial_state.model_dump(), config=config, version="v2"
            ):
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

            # Envoyer le résumé final si pas déjà streamé
            if final_response:
                payload = {
                    "choices": [{"delta": {"content": "\n\n" + final_response, "role": "assistant"}, "index": 0}],
                    "model": req.model,
                }
                yield f"data: {json.dumps(payload)}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(_stream_openai(), media_type="text/event-stream")

    else:
        # Mode non-streamé : attendre la fin
        result = await default_graph.ainvoke(initial_state.model_dump(), config=config)
        final = result.get("final_response", "")
        return {
            "choices": [{"message": {"role": "assistant", "content": final}, "index": 0}],
            "model": req.model,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }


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
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
