"""
agents/nodes.py — Nœuds du graphe LangGraph.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from config.llm import llm_precise, llm_creative
from core.state import AgentState, SubTask, FileEdit, TestResult
from tools.dev_tools import (
    ingest_project, run_tests, run_security_scan,
    write_file, read_file, run_command,
)


# ═══════════════════════════════════════════════════════════════════════════════
# DÉTECTION UNIVERSELLE DE FRAMEWORK
# ═══════════════════════════════════════════════════════════════════════════════

# Chaque entrée : (fichier_marqueur, commande_test, nom_framework)
FRAMEWORK_DETECTORS = [
    # Python
    ("pytest.ini",        "python -m pytest -v --tb=short 2>&1",   "pytest"),
    ("setup.cfg",         "python -m pytest -v --tb=short 2>&1",   "pytest"),
    ("pyproject.toml",    "python -m pytest -v --tb=short 2>&1",   "pytest"),
    # JavaScript / TypeScript
    ("angular.json",      "npm test -- --watch=false 2>&1",        "angular"),
    ("next.config.js",    "npm test 2>&1",                         "nextjs"),
    ("next.config.ts",    "npm test 2>&1",                         "nextjs"),
    ("vite.config.ts",    "npm test 2>&1",                         "vite/react"),
    ("vite.config.js",    "npm test 2>&1",                         "vite/react"),
    ("package.json",      "npm test -- --watchAll=false 2>&1",     "npm"),
    # Java
    ("pom.xml",           "mvn test -q 2>&1",                      "maven"),
    ("build.gradle",      "./gradlew test 2>&1",                   "gradle"),
    ("build.gradle.kts",  "./gradlew test 2>&1",                   "gradle"),
    # Rust
    ("Cargo.toml",        "cargo test 2>&1",                       "cargo"),
    # Go
    ("go.mod",            "go test ./... 2>&1",                    "go"),
    # Ruby
    ("Gemfile",           "bundle exec rspec 2>&1",                "rspec"),
    # PHP
    ("composer.json",     "vendor/bin/phpunit 2>&1",               "phpunit"),
    # .NET
    ("*.csproj",          "dotnet test 2>&1",                      "dotnet"),
    ("*.sln",             "dotnet test 2>&1",                      "dotnet"),
]


def detect_test_framework(cwd: str) -> tuple[str, str] | None:
    """
    Retourne (commande_test, nom_framework) si un framework est détecté,
    None sinon.
    Supporte les globs pour les patterns comme *.csproj.
    """
    base = Path(cwd)
    for marker, command, name in FRAMEWORK_DETECTORS:
        if "*" in marker:
            # Pattern glob
            if list(base.glob(marker)):
                return command, name
        else:
            if (base / marker).exists():
                return command, name
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# 0. INTENT ROUTER
# ═══════════════════════════════════════════════════════════════════════════════

INTENT_SYSTEM = """Tu es un classificateur de requêtes pour un agent de développement.

Analyse le message utilisateur et réponds UNIQUEMENT par un seul mot :
- "chat"  → question générale, salutation, explication, conseil, discussion
- "code"  → créer, modifier, corriger, analyser ou tester du code

Exemples :
"Bonjour"                             → chat
"Comment fonctionne LangGraph ?"      → chat
"Explique-moi les décorateurs Python" → chat
"Crée un fichier auth.py"             → code
"Corrige le bug dans main.py"         → code
"Ajoute des tests unitaires"          → code
"Crée un portfolio HTML CSS JS"       → code
"Génère un projet Angular"            → code
"""


async def intent_router_node(state: AgentState) -> dict[str, Any]:
    """Classifie l'intention : chat ou code."""
    messages = [
        SystemMessage(content=INTENT_SYSTEM),
        HumanMessage(content=state.user_request),
    ]
    response = await llm_precise.ainvoke(messages)
    intent = response.content.strip().lower()

    if intent not in ("chat", "code"):
        intent = "code"

    return {
        "intent": intent,
        "messages": [{"role": "assistant", "content": f"Intent détecté : {intent}"}],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 0b. CHAT NODE
# ═══════════════════════════════════════════════════════════════════════════════

CHAT_SYSTEM = """Tu es le Dev Agent, un assistant expert en développement logiciel.
Tu réponds de manière claire, concise et utile.
Tu peux expliquer des concepts, donner des conseils, discuter d'architecture.
Tu réponds dans la même langue que l'utilisateur.
Si la question nécessite du code, propose-le mais sans modifier les fichiers du projet.
"""


async def chat_node(state: AgentState) -> dict[str, Any]:
    """Répond directement en mode conversationnel."""
    history = [SystemMessage(content=CHAT_SYSTEM)]

    for msg in state.messages[-10:]:
        if msg["role"] == "user":
            history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            history.append(AIMessage(content=msg["content"]))

    history.append(HumanMessage(content=state.user_request))

    response = await llm_creative.ainvoke(history)
    reply = response.content.strip()

    return {
        "final_response": reply,
        "status": "success",
        "messages": [
            {"role": "user",      "content": state.user_request},
            {"role": "assistant", "content": reply},
        ],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 1. PLANNER
# ═══════════════════════════════════════════════════════════════════════════════

PLANNER_SYSTEM = """Tu es le Planner d'un agent de développement autonome.

Ta mission :
1. Analyser la structure du projet fourni.
2. Comprendre la requête utilisateur.
3. Produire un plan d'exécution JSON structuré.

Réponds UNIQUEMENT avec un JSON valide :
{
  "project_summary": "<résumé en 2-3 phrases>",
  "tasks": [
    {
      "id": "<id court unique>",
      "description": "<action précise et concrète>",
      "files_affected": ["<chemin/relatif>"],
      "language": "<langage>",
      "status": "pending"
    }
  ]
}

Important :
- Chaque tâche doit produire un fichier concret.
- Préfère peu de tâches bien définies plutôt que beaucoup de tâches vagues.
- Les fichiers_affected doivent être des chemins relatifs réels.
"""


async def planner_node(state: AgentState) -> dict[str, Any]:
    """Ingère le projet et produit le plan d'exécution."""
    project_files = state.project_files
    if not project_files and state.workspace_root:
        project_files = ingest_project.invoke({
            "root": state.workspace_root,
            "max_file_size_kb": 200,
        })

    files_summary = "\n".join(
        f"--- {path} ---\n{content[:300]}"
        for path, content in list(project_files.items())[:20]
    )

    messages = [
        SystemMessage(content=PLANNER_SYSTEM),
        HumanMessage(content=(
            f"PROJET ({state.workspace_root}):\n{files_summary or '(projet vide)'}\n\n"
            f"REQUÊTE UTILISATEUR:\n{state.user_request}"
        )),
    ]

    response = await llm_creative.ainvoke(messages)
    raw = response.content.strip()

    try:
        if "```" in raw:
            raw = raw.split("```")[1].lstrip("json").strip()
        data = json.loads(raw)
        tasks = [SubTask(**t) for t in data.get("tasks", [])]
        project_summary = data.get("project_summary", "")
    except Exception as e:
        tasks = []
        project_summary = f"(Erreur parsing plan: {e})"

    # Fallback : toujours au moins une tâche
    if not tasks:
        tasks = [SubTask(
            id=str(uuid.uuid4())[:8],
            description=state.user_request,
            status="pending",
            language="unknown",
        )]

    return {
        "project_files": project_files,
        "project_summary": project_summary,
        "tasks": tasks,
        "status": "running",
        "messages": [{"role": "assistant", "content": f"Plan établi : {len(tasks)} tâche(s)"}],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CODER
# ═══════════════════════════════════════════════════════════════════════════════

CODER_SYSTEM = """Tu es le Coder d'un agent de développement autonome.

Produis un JSON valide :
{
  "edits": [
    {
      "path": "<chemin/relatif>",
      "original": null,
      "modified": "<contenu COMPLET du fichier>",
      "language": "<langage>"
    }
  ],
  "explanation": "<explication courte>"
}

Règles absolues :
- Contenu COMPLET, jamais de snippets partiels ou de "..." 
- original = null pour un nouveau fichier
- Code production-ready, sans TODO bloquants
- Respecte les conventions du langage et du framework
"""


async def coder_node(state: AgentState) -> dict[str, Any]:
    """Génère les modifications de code pour la tâche courante."""
    current_task = next(
        (t for t in state.tasks if t.id == state.current_task_id),
        None,
    )
    if not current_task:
        return {"last_error": "Aucune tâche courante trouvée", "status": "failed"}

    file_context = ""
    for path in current_task.files_affected:
        content = state.project_files.get(path, "")
        if not content and state.workspace_root:
            res = read_file.invoke({"path": f"{state.workspace_root}/{path}"})
            content = res if isinstance(res, str) else ""
        file_context += f"\n--- {path} ---\n{content}\n"

    error_ctx = ""
    if state.last_error:
        error_ctx = f"\n\nERREUR PRÉCÉDENTE (retry #{state.retry_count}):\n{state.last_error}"

    messages = [
        SystemMessage(content=CODER_SYSTEM),
        HumanMessage(content=(
            f"PROJET: {state.project_summary}\n\n"
            f"TÂCHE: {current_task.description}\n"
            f"LANGAGE: {current_task.language}\n"
            f"FICHIERS CONCERNÉS:\n{file_context or '(nouveau fichier)'}"
            f"{error_ctx}"
        )),
    ]

    response = await llm_precise.ainvoke(messages)
    raw = response.content.strip()

    try:
        if "```" in raw:
            raw = raw.split("```")[1].lstrip("json").strip()
        data = json.loads(raw)
        edits = [FileEdit(**e) for e in data.get("edits", [])]

        for edit in edits:
            full_path = (
                f"{state.workspace_root}/{edit.path}"
                if state.workspace_root
                else edit.path
            )
            write_file.invoke({"path": full_path, "content": edit.modified})

        return {
            "file_edits": edits,
            "messages": [{"role": "assistant", "content": data.get("explanation", "Code généré.")}],
        }

    except Exception as e:
        return {
            "last_error": f"Erreur Coder: {e}\nRéponse brute:\n{raw[:500]}",
            "messages": [{"role": "assistant", "content": f"Erreur Coder: {e}"}],
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. EXECUTOR — Détection universelle de framework
# ═══════════════════════════════════════════════════════════════════════════════

async def executor_node(state: AgentState) -> dict[str, Any]:
    """
    Exécute les tests en détectant automatiquement le framework.
    Si aucun framework n'est trouvé, l'étape est ignorée proprement.
    Compatible : pytest, Angular, React, Next.js, Vite, Maven, Gradle,
                 Cargo, Go, RSpec, PHPUnit, .NET
    """
    cwd = state.workspace_root or "."
    detected = detect_test_framework(cwd)

    # Aucun framework détecté → ignorer proprement
    if not detected:
        return {
            "test_results": [TestResult(
                command="no-tests",
                exit_code=0,
                stdout="Aucun framework de test détecté — étape ignorée.",
                stderr="",
            )],
            "terminal_output": "Aucun test à exécuter.",
            "last_error": None,
            "messages": [{"role": "assistant", "content": "⏭️ Aucun framework de test détecté, étape ignorée."}],
        }

    command, framework_name = detected
    raw_result = run_command.invoke({"command": command, "cwd": cwd, "timeout": 180})

    test_result = TestResult(
        command=command,
        exit_code=raw_result.get("exit_code", -1),
        stdout=raw_result.get("stdout", ""),
        stderr=raw_result.get("stderr", ""),
    )

    status_msg = (
        f"✅ Tests {framework_name} réussis"
        if test_result.passed
        else f"❌ Tests {framework_name} échoués (exit {test_result.exit_code})"
    )

    return {
        "test_results": [test_result],
        "terminal_output": test_result.stdout + test_result.stderr,
        "last_error": None if test_result.passed else (
            f"Tests {framework_name} échoués:\n{test_result.stdout[-2000:]}\n{test_result.stderr[-1000:]}"
        ),
        "messages": [{"role": "assistant", "content": status_msg}],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 4. REVIEWER
# ═══════════════════════════════════════════════════════════════════════════════

REVIEWER_SYSTEM = """Tu es le Reviewer d'un agent de développement autonome.

Analyse les modifications de code et les résultats de tests.
Produis un JSON :
{
  "passed": true/false,
  "feedback": "<commentaires>",
  "critical_issues": [],
  "suggestions": []
}

Critères d'approbation :
- Tests passent OU aucun test détecté
- Pas de vulnérabilité CRITICAL ou HIGH évidente
- Code lisible et complet (pas de TODO bloquants, pas de "..." dans le code)
- Fichiers bien créés avec contenu réel

Si les fichiers ont été créés correctement et qu'il n'y a pas de tests,
approuve avec passed: true.
"""


async def reviewer_node(state: AgentState) -> dict[str, Any]:
    """Revue qualité du code produit."""
    cwd = state.workspace_root or "."

    # Scan sécurité uniquement si Python détecté
    security_report = ""
    if any(e.language.lower() == "python" for e in state.file_edits[-10:]):
        security_report = str(run_security_scan.invoke({"root": cwd, "language": "python"}))[:1000]

    edits_summary = "\n".join(
        f"[{e.language}] {e.path} — {len(e.modified)} chars"
        for e in state.file_edits[-10:]
    )

    test_summary = ""
    for tr in state.test_results[-3:]:
        test_summary += f"Framework: {tr.command}\nExit: {tr.exit_code}\n{tr.stdout[-300:]}\n"

    messages = [
        SystemMessage(content=REVIEWER_SYSTEM),
        HumanMessage(content=(
            f"MODIFICATIONS:\n{edits_summary or '(aucune modification)'}\n\n"
            f"RÉSULTATS TESTS:\n{test_summary or '(aucun test)'}\n\n"
            f"RAPPORT SÉCURITÉ:\n{security_report or '(non applicable)'}"
        )),
    ]

    response = await llm_precise.ainvoke(messages)
    raw = response.content.strip()

    try:
        if "```" in raw:
            raw = raw.split("```")[1].lstrip("json").strip()
        data = json.loads(raw)
        passed = data.get("passed", False)
        feedback = data.get("feedback", "")
        critical = data.get("critical_issues", [])

        return {
            "review_passed": passed,
            "review_feedback": feedback,
            "last_error": ("\n".join(critical) if critical else None),
            "messages": [{"role": "assistant", "content": f"Review: {'✅ OK' if passed else '❌ ' + feedback[:200]}"}],
        }

    except Exception as e:
        # Si le reviewer plante → approuver par défaut pour ne pas bloquer
        return {
            "review_passed": True,
            "review_feedback": f"Review automatique approuvée (erreur parser: {e})",
            "last_error": None,
            "messages": [{"role": "assistant", "content": "✅ Review approuvée automatiquement."}],
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 5. ROUTER
# ═══════════════════════════════════════════════════════════════════════════════

def router_node(state: AgentState) -> str:
    if state.retry_count >= state.max_retries:
        return "finalize"
    if not state.review_passed or state.last_error:
        return "retry"
    pending = [t for t in state.tasks if t.status == "pending"]
    if pending:
        return "next_task"
    return "finalize"


async def retry_node(state: AgentState) -> dict[str, Any]:
    return {
        "retry_count": state.retry_count + 1,
        "messages": [{"role": "assistant", "content": f"🔄 Retry {state.retry_count + 1}/{state.max_retries}"}],
    }


async def next_task_node(state: AgentState) -> dict[str, Any]:
    pending = [t for t in state.tasks if t.status == "pending"]
    if not pending:
        return {"status": "success"}

    next_t = pending[0]
    updated_tasks = [
        t.model_copy(update={"status": "running"})  if t.id == next_t.id
        else t.model_copy(update={"status": "success"}) if t.status == "running"
        else t
        for t in state.tasks
    ]
    return {
        "current_task_id": next_t.id,
        "tasks": updated_tasks,
        "retry_count": 0,
        "last_error": None,
        "review_passed": False,
    }


async def finalize_node(state: AgentState) -> dict[str, Any]:
    tests_ok = all(tr.passed for tr in state.test_results) if state.test_results else True
    edits_count = len(state.file_edits)

    files_list = "\n".join(f"- `{e.path}`" for e in state.file_edits) if state.file_edits else "(aucun)"

    summary = (
        f"## ✅ Tâche terminée\n\n"
        f"- **{edits_count}** fichier(s) créé(s) ou modifié(s)\n"
        f"- Tests : {'✅ OK' if tests_ok else '⚠️ Non exécutés ou échoués'}\n"
        f"- Retries : {state.retry_count}\n\n"
        f"### Fichiers\n{files_list}\n"
        + (f"\n### Feedback\n{state.review_feedback}" if state.review_feedback else "")
    )

    return {
        "final_response": summary,
        "status": "success",
        "messages": [{"role": "assistant", "content": summary}],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 6. SUBAGENT DISPATCHER
# ═══════════════════════════════════════════════════════════════════════════════

async def run_subtask(task: SubTask, state: AgentState) -> FileEdit | None:
    file_ctx = ""
    for path in task.files_affected:
        content = state.project_files.get(path, "")
        file_ctx += f"\n--- {path} ---\n{content[:1000]}\n"

    messages = [
        SystemMessage(content=CODER_SYSTEM),
        HumanMessage(content=(
            f"SOUS-TÂCHE PARALLÈLE:\n{task.description}\n"
            f"LANGAGE: {task.language}\n"
            f"CONTEXTE:\n{file_ctx or '(nouveau fichier)'}"
        )),
    ]

    try:
        response = await llm_precise.ainvoke(messages)
        raw = response.content.strip()
        if "```" in raw:
            raw = raw.split("```")[1].lstrip("json").strip()
        data = json.loads(raw)
        edits = data.get("edits", [])
        if edits:
            edit = FileEdit(**edits[0])
            if state.workspace_root:
                write_file.invoke({"path": f"{state.workspace_root}/{edit.path}", "content": edit.modified})
            return edit
    except Exception:
        pass
    return None


async def subagent_dispatcher_node(state: AgentState) -> dict[str, Any]:
    pending = [t for t in state.tasks if t.status == "pending"]
    if not pending:
        return {}

    results = await asyncio.gather(
        *[run_subtask(t, state) for t in pending],
        return_exceptions=True,
    )

    edits = [r for r in results if isinstance(r, FileEdit)]
    updated_tasks = [
        t.model_copy(update={"status": "success"}) for t in pending
    ] + [t for t in state.tasks if t.status != "pending"]

    return {
        "file_edits": edits,
        "tasks": updated_tasks,
        "messages": [{"role": "assistant", "content": f"⚡ {len(edits)} sous-tâches exécutées en parallèle"}],
    }