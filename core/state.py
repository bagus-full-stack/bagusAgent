"""
core/state.py — AgentState global partagé entre tous les nœuds LangGraph.

L'état est immuable entre chaque nœud : LangGraph applique les reducers
et produit un nouvel objet à chaque transition.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal
from pydantic import BaseModel, Field
from pathlib import Path
import os


def detect_workspace_root(start_path: str | None = None) -> str:
    """
    Remonte l'arborescence depuis start_path pour trouver
    la racine du projet via ses fichiers marqueurs.
    """
    markers = [
        ".git", "pyproject.toml", "package.json",
        "Cargo.toml", "go.mod", "pom.xml", ".continue"
    ]
    start = Path(start_path or os.getcwd()).resolve()

    current = start
    while current.parent != current:
        if any((current / m).exists() for m in markers):
            return str(current)
        current = current.parent

    return str(start)  # fallback : dossier de départ

# ── Types de base ──────────────────────────────────────────────────────────────

TaskStatus = Literal["pending", "running", "success", "failed", "retrying", "chat", "code"]
NodeName = Literal["planner", "coder", "executor", "reviewer", "router", "subagent_dispatcher"]


class SubTask(BaseModel):
    """Sous-tâche déléguée à un sous-agent ou exécutée séquentiellement."""
    id: str
    description: str
    files_affected: list[str] = Field(default_factory=list)
    language: str = "unknown"
    status: TaskStatus = "pending"
    result: str | None = None
    error: str | None = None


class FileEdit(BaseModel):
    """Représente une modification de fichier proposée par le Coder."""
    path: str
    original: str | None = None   # None = nouveau fichier
    modified: str
    language: str = "unknown"


class TestResult(BaseModel):
    """Résultat d'une suite de tests."""
    command: str
    exit_code: int
    stdout: str
    stderr: str

    @property
    def passed(self) -> bool:
        return self.exit_code == 0


class SecurityFinding(BaseModel):
    """Vulnérabilité détectée par Bandit / Semgrep."""
    tool: str
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    message: str
    file: str
    line: int


# ── AgentState ─────────────────────────────────────────────────────────────────

class AgentState(BaseModel):
    """
    État global du graphe LangGraph.

    Les champs annotés avec `Annotated[list, operator.add]` sont des
    reducers : LangGraph *concatène* les nouvelles valeurs aux anciennes
    plutôt que de les écraser. Cela permet aux nœuds parallèles (sous-agents)
    d'écrire indépendamment dans le même champ.
    """

    # ── Entrée utilisateur ──
    user_request: str = ""
    workspace_root: str = ""          # Chemin absolu du projet ouvert dans l'IDE

    # ── Intent (chat ou code) ──
    intent: str = "code"
    
    # ── Contexte projet (ingéré par le Planner) ──
    project_files: dict[str, str] = Field(default_factory=dict)   # path → contenu
    project_summary: str = ""         # Résumé synthétique du projet

    # ── Plan d'exécution ──
    tasks: list[SubTask] = Field(default_factory=list)
    current_task_id: str | None = None

    # ── Modifications de code ──
    file_edits: Annotated[list[FileEdit], operator.add] = Field(default_factory=list)

    # ── Résultats d'exécution ──
    test_results: Annotated[list[TestResult], operator.add] = Field(default_factory=list)
    terminal_output: str = ""

    # ── Revue qualité ──
    security_findings: Annotated[list[SecurityFinding], operator.add] = Field(default_factory=list)
    review_feedback: str = ""
    review_passed: bool = False

    # ── Boucle d'auto-correction ──
    retry_count: int = 0
    max_retries: int = 3
    last_error: str | None = None

    # ── Messages LLM (historique de la conversation interne) ──
    messages: Annotated[list[dict[str, Any]], operator.add] = Field(default_factory=list)

    # ── Sortie finale ──
    final_response: str = ""
    status: TaskStatus = "pending"

    model_config = {"arbitrary_types_allowed": True}
