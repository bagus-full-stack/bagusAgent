"""
agents/nodes.py — Nœuds du graphe LangGraph.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from agents.gates import (
    apply_op,
    conventions,
    repo_map,
    run_gates,
    symbol_hits,
    unified_diff,
)
from config.llm import llm_creative, llm_precise
from core.obs import lessons
from core.state import (
    AgentState,
    CoderOutput,
    FileEdit,
    PlanOutput,
    ReviewOutput,
    SubTask,
    TestResult,
)
from tools.dev_tools import delete_file, ingest_project, read_file, run_command, write_file


class _Structured:
    """Sortie structurée par tool-calling; repli JSON dans le texte si le backend ne le supporte pas."""

    def __init__(self, llm, schema):
        self.llm, self.schema = llm, schema

    async def ainvoke(self, messages):
        try:
            return await self.llm.with_structured_output(
                self.schema, method="function_calling"
            ).ainvoke(messages)
        except Exception:
            ask = HumanMessage(content=(
                "Réponds UNIQUEMENT par un objet JSON valide conforme à ce schéma, sans texte autour:\n"
                + json.dumps(self.schema.model_json_schema())
            ))
            raw = str((await self.llm.ainvoke([*messages, ask])).content)
            start, end = raw.find("{"), raw.rfind("}")
            return self.schema.model_validate_json(raw[start:end + 1])


def _structured(llm, schema):
    return _Structured(llm, schema)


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
    intent = str(response.content).strip().lower()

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
    history: list[BaseMessage] = [SystemMessage(content=CHAT_SYSTEM)]

    for msg in state.messages[-10:]:
        if msg["role"] == "user":
            history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            history.append(AIMessage(content=msg["content"]))

    history.append(HumanMessage(content=state.user_request))

    response = await llm_creative.ainvoke(history)
    reply = str(response.content).strip()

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
1. Analyser la carte du projet et ses conventions.
2. Comprendre la requête utilisateur.
3. Produire un plan d'exécution structuré.

Règles :
- Préfère peu de tâches bien définies plutôt que beaucoup de tâches vagues.
- files_affected : chemins relatifs réels (existants ou à créer), tests inclus.
- acceptance : 2 à 5 critères vérifiables par un test automatisé (entrée -> sortie attendue, erreur levée, etc.).
- id : court et unique.
"""


async def planner_node(state: AgentState) -> dict[str, Any]:
    """Ingère le projet et produit le plan d'exécution."""
    project_files = state.project_files
    if not project_files and state.workspace_root:
        project_files = ingest_project.invoke({
            "root": state.workspace_root,
            "max_file_size_kb": 200,
        })

    rmap = repo_map(project_files)
    conv = conventions(project_files)

    messages = [
        SystemMessage(content=PLANNER_SYSTEM),
        HumanMessage(content=(
            f"PROJET ({state.workspace_root}) — CARTE:\n{rmap or '(projet vide)'}\n\n"
            f"CONVENTIONS:\n{conv or '(aucune)'}\n\n"
            f"REQUÊTE UTILISATEUR:\n{state.user_request}"
        )),
    ]

    try:
        plan: PlanOutput = await _structured(llm_creative, PlanOutput).ainvoke(messages)
        tasks = [SubTask(**t.model_dump()) for t in plan.tasks]
        project_summary = plan.project_summary
    except Exception as e:
        tasks = []
        project_summary = f"(Erreur plan: {e})"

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
        "repo_map": rmap,
        "conventions": conv,
        "tasks": tasks,
        "status": "running",
        "messages": [{"role": "assistant", "content": f"Plan établi : {len(tasks)} tâche(s)"}],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CODER
# ═══════════════════════════════════════════════════════════════════════════════

CODER_SYSTEM = """Tu es le Coder d'un agent de développement autonome. Niveau senior exigé.

Format de sortie :
- Fichier NOUVEAU : edits[].content = contenu COMPLET du fichier.
- Fichier EXISTANT : edits[].blocks = liste de {search, replace}. 'search' est un extrait EXACT
  du fichier, présent UNE seule fois (ajoute des lignes de contexte si besoin). Ne réécris pas tout le fichier.
- Jamais de "..." ni de snippet partiel.
- SUPPRIMER un fichier existant : edits[] = {path, delete: true}. RENOMMER/DÉPLACER : {path, rename_to: "nouveau/chemin"}
  (le contenu suit; corrige ensuite les imports et références dans les autres fichiers). Uniquement si la tâche l'exige.

Démarche : TESTS D'ABORD. Écris d'abord les tests (un par critère d'acceptation, un par branche
significative) dans les fichiers de tests du projet, puis le code qui les fait passer.

Règles de code :
- Pas de duplication : réutilise les fonctions et classes de la CARTE DU REPO.
- Erreurs gérées aux frontières (entrées externes, I/O, réseau), jamais avalées en silence.
- Types complets (annotations sur toutes les signatures) et petites fonctions à responsabilité unique.
- Aucune nouvelle dépendance sans nécessité absolue.
- Respecte les conventions et le style du projet (CONVENTIONS, EXEMPLE).
- Si une ERREUR PRÉCÉDENTE est fournie, corrige exactement ce qu'elle décrit à partir du CODE PRÉCÉDENT.
"""


def _read(state: AgentState, path: str) -> str | None:
    """Contenu courant d'un fichier (project_files puis disque), None s'il n'existe pas."""
    if path in state.project_files:
        return state.project_files[path]
    if not state.workspace_root:
        return None
    res = read_file.invoke({"path": f"{state.workspace_root}/{path}"})
    return None if res.startswith("ERREUR") else res


async def _produce_edits(state: AgentState, task: SubTask) -> tuple[list[FileEdit], str]:
    """Appelle le Coder, applique les edits sur disque. Lève une exception si invalide."""
    file_ctx = ""
    existing = 0
    for path in task.files_affected:
        content = _read(state, path)
        existing += content is not None
        file_ctx += f"\n--- {path} ---\n{content if content is not None else '(nouveau fichier)'}\n"
    # Code précédent de cette tâche hors fichiers déjà listés (ex. tests créés au 1er essai)
    prev = {e.path: e.modified for e in state.file_edits if e.task_id == task.id and e.modified is not None}
    for path, content in prev.items():
        if path not in task.files_affected:
            file_ctx += f"\n--- {path} (code précédent) ---\n{content}\n"
    example = ""
    if not existing:
        ex = next(((p, c) for p, c in state.project_files.items()
                   if p.endswith(".py") and not p.startswith("tests")), None)
        if ex:
            example = f"\n\nEXEMPLE DE STYLE ({ex[0]}):\n{ex[1][:1500]}"

    hits = symbol_hits(state.project_files, task.description, state.workspace_root)
    error_ctx = ""
    if state.last_error:
        error_ctx = f"\n\nERREUR PRÉCÉDENTE (retry #{state.retry_count}, sortie brute):\n{state.last_error}"
    criteria = "\n".join(f"- {c}" for c in task.acceptance) or "(aucun)"
    lesson_text = lessons()
    lesson_ctx = f"LEÇONS (erreurs fréquentes des runs passés):\n{lesson_text}\n\n" if lesson_text else ""

    messages = [
        SystemMessage(content=CODER_SYSTEM),
        HumanMessage(content=(
            f"PROJET: {state.project_summary}\n\n"
            f"CARTE DU REPO:\n{state.repo_map or '(vide)'}\n\n"
            f"CONVENTIONS:\n{state.conventions or '(aucune)'}\n\n"
            f"OCCURRENCES DES SYMBOLES CITÉS:\n{hits or '(aucune)'}\n\n"
            f"{lesson_ctx}"
            f"TÂCHE: {task.description}\n"
            f"CRITÈRES D'ACCEPTATION:\n{criteria}\n"
            f"LANGAGE: {task.language}\n"
            f"FICHIERS CONCERNÉS:\n{file_ctx or '(nouveau fichier)'}"
            f"{example}{error_ctx}"
        )),
    ]

    out: CoderOutput = await _structured(llm_precise, CoderOutput).ainvoke(messages)

    root = Path(state.workspace_root).resolve() if state.workspace_root else None
    def resolve(rel: str) -> Path:
        full = (root / rel) if root else Path(rel)
        if root and not full.resolve().is_relative_to(root):
            raise ValueError(f"chemin hors workspace: {rel}")
        return full

    def baseline(path: str, current: str | None) -> str | None:
        # état avant le 1er essai de cette tâche, pour un diff fidèle au retry
        return next((e.original for e in state.file_edits if e.path == path and e.task_id == task.id), current)

    planned: list[tuple[Path, FileEdit]] = []
    for op in out.edits:
        full = resolve(op.path)
        current = _read(state, op.path)
        if op.delete or op.rename_to:
            if current is None:
                raise ValueError(f"{op.path}: fichier inexistant, impossible à supprimer ou renommer")
            planned.append((full, FileEdit(path=op.path, original=baseline(op.path, current), modified=None,
                                           language=op.language, task_id=task.id)))
            if op.rename_to:
                dest = resolve(op.rename_to)
                if _read(state, op.rename_to) is not None:
                    raise ValueError(f"{op.rename_to}: existe déjà, renommage refusé")
                planned.append((dest, FileEdit(path=op.rename_to, original=baseline(op.rename_to, None),
                                               modified=current, language=op.language, task_id=task.id)))
            continue
        planned.append((full, FileEdit(path=op.path, original=baseline(op.path, current),
                                       modified=apply_op(op, current), language=op.language, task_id=task.id)))
    for full, edit in planned:  # écriture seulement si tous les edits sont valides
        if edit.modified is None:
            res = delete_file.invoke({"path": str(full)})
        else:
            res = write_file.invoke({"path": str(full), "content": edit.modified})
        if res.startswith("ERREUR"):
            raise ValueError(res)
    return [e for _, e in planned], out.explanation


def _merge_files(files: dict[str, str], edits: list[FileEdit]) -> dict[str, str]:
    """project_files après les edits: les fichiers supprimés disparaissent."""
    merged = {**files, **{e.path: e.modified for e in edits if e.modified is not None}}
    for e in edits:
        if e.modified is None:
            merged.pop(e.path, None)
    return merged


async def coder_node(state: AgentState) -> dict[str, Any]:
    """Génère les modifications de code pour la tâche courante."""
    current_task = next(
        (t for t in state.tasks if t.id == state.current_task_id),
        None,
    )
    if not current_task:
        return {"last_error": "Aucune tâche courante trouvée", "status": "failed"}

    try:
        edits, explanation = await _produce_edits(state, current_task)
    except Exception as e:
        return {
            "last_error": f"Erreur Coder: {e}",
            "messages": [{"role": "assistant", "content": f"Erreur Coder: {e}"}],
        }

    return {
        "file_edits": edits,
        "project_files": _merge_files(state.project_files, edits),
        "last_error": None,
        "messages": [{"role": "assistant", "content": explanation or "Code généré."}],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. EXECUTOR — Gates (syntaxe, ruff, mypy, bandit) puis tests du framework détecté
# ═══════════════════════════════════════════════════════════════════════════════

async def executor_node(state: AgentState) -> dict[str, Any]:
    """
    Lance les gates sur les fichiers écrits, puis les tests (framework auto-détecté).
    Toute erreur est posée dans last_error (sortie brute) pour le retry du Coder.
    Compatible : pytest, Angular, React, Next.js, Vite, Maven, Gradle,
                 Cargo, Go, RSpec, PHPUnit, .NET
    """
    cwd = state.workspace_root or "."

    gates_ok, gate_report = await asyncio.to_thread(
        run_gates, cwd, [p for p, e in {e.path: e for e in state.file_edits}.items() if e.modified is not None],
    )
    if not gates_ok:
        return {
            "gate_report": gate_report,
            "last_error": f"Gates échouées:\n{gate_report[-3000:]}",
            "messages": [{"role": "assistant", "content": "❌ Gates échouées (syntaxe/ruff/mypy/bandit)"}],
        }

    detected = detect_test_framework(cwd)

    # Aucun framework détecté → ignorer proprement
    if not detected:
        return {
            "gate_report": "",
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
    raw_result = await asyncio.to_thread(
        run_command.invoke, {"command": command, "cwd": cwd, "timeout": 180},
    )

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
        "gate_report": "",
        "test_results": [test_result],
        "terminal_output": test_result.stdout + test_result.stderr,
        "last_error": None if test_result.passed else (
            f"Tests {framework_name} échoués:\n{test_result.stdout[-2000:]}\n{test_result.stderr[-1000:]}"
        ),
        "messages": [{"role": "assistant", "content": status_msg}],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 4. REVIEWER — lit le vrai diff; échoue fermé
# ═══════════════════════════════════════════════════════════════════════════════

REVIEWER_SYSTEM = """Tu es le Reviewer d'un agent de développement autonome.
Les gates (syntaxe, ruff, mypy, bandit) et les tests sont DÉJÀ verts quand tu es appelé.

Lis le DIFF et vérifie :
- chaque critère d'acceptation est réellement couvert par un test ET implémenté ;
- logique correcte, cas limites et erreurs gérés aux frontières ;
- pas de duplication, pas de TODO bloquant, pas de "..." dans le code, types complets ;
- pas de vulnérabilité évidente, pas de dépendance injustifiée.

passed=false si un point manque ; liste chaque problème bloquant dans critical_issues.
"""

_DIFF_LIMIT = 12000


async def reviewer_node(state: AgentState) -> dict[str, Any]:
    """Revue qualité du diff produit. Toute défaillance = refus."""
    latest = {e.path: e for e in state.file_edits}   # dernière version de chaque fichier
    diff = "\n".join(unified_diff(e.path, e.original, e.modified) for e in latest.values())

    task = next((t for t in state.tasks if t.id == state.current_task_id), None)
    criteria = task.acceptance if task else [c for t in state.tasks for c in t.acceptance]

    last_test = state.test_results[-1] if state.test_results else None
    test_summary = (
        f"{last_test.command} (exit {last_test.exit_code})\n{last_test.stdout[-1500:]}"
        if last_test else "(aucun)"
    )

    messages = [
        SystemMessage(content=REVIEWER_SYSTEM),
        HumanMessage(content=(
            f"REQUÊTE: {state.user_request}\n\n"
            f"CRITÈRES D'ACCEPTATION:\n{chr(10).join('- ' + c for c in criteria) or '(aucun)'}\n\n"
            f"DIFF:\n{diff[:_DIFF_LIMIT] or '(aucune modification)'}\n\n"
            f"TESTS:\n{test_summary}"
        )),
    ]

    try:
        out: ReviewOutput = await _structured(llm_precise, ReviewOutput).ainvoke(messages)
    except Exception as e:
        err = f"Review impossible (sortie invalide): {e}"
        return {
            "review_passed": False,
            "review_feedback": err,
            "last_error": err,
            "messages": [{"role": "assistant", "content": f"❌ {err[:200]}"}],
        }

    passed = out.passed and not out.critical_issues
    return {
        "review_passed": passed,
        "review_feedback": out.feedback,
        "last_error": None if passed else ("\n".join(out.critical_issues) or out.feedback or "Review refusée"),
        "messages": [{"role": "assistant", "content": f"Review: {'✅ OK' if passed else '❌ ' + out.feedback[:200]}"}],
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
    ok = state.review_passed and not state.last_error
    tests_ok = state.test_results[-1].passed if state.test_results else True
    edits_count = len({e.path for e in state.file_edits})

    files_list = "\n".join(f"- `{p}`" for p in dict.fromkeys(e.path for e in state.file_edits)) or "(aucun)"

    header = "## ✅ Tâche terminée" if ok else f"## ❌ Échec après {state.retry_count} retry(s)"
    summary = (
        f"{header}\n\n"
        f"- **{edits_count}** fichier(s) créé(s) ou modifié(s)\n"
        f"- Tests : {'✅ OK' if tests_ok else '⚠️ échoués'}\n"
        f"- Retries : {state.retry_count}\n\n"
        f"### Fichiers\n{files_list}\n"
        + (f"\n### Feedback\n{state.review_feedback}" if state.review_feedback else "")
        + (f"\n\n### Dernière erreur\n```\n{state.last_error[-1500:]}\n```" if not ok and state.last_error else "")
    )

    return {
        "final_response": summary,
        "status": "success" if ok else "failed",
        "messages": [{"role": "assistant", "content": summary}],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 6. SUBAGENT DISPATCHER
# ═══════════════════════════════════════════════════════════════════════════════

async def subagent_dispatcher_node(state: AgentState) -> dict[str, Any]:
    # "running" inclus : next_task a déjà marqué la première tâche
    todo = [t for t in state.tasks if t.status in ("pending", "running")]
    if not todo:
        return {}

    results = await asyncio.gather(
        *[_produce_edits(state, t) for t in todo],
        return_exceptions=True,
    )

    edits: list[FileEdit] = []
    errors: list[str] = []
    status: dict[str, str] = {}
    for t, r in zip(todo, results):
        if isinstance(r, BaseException):
            errors.append(f"{t.id}: {r}")
            status[t.id] = "failed"
        else:
            edits += r[0]
            status[t.id] = "success"

    return {
        "file_edits": edits,
        "project_files": _merge_files(state.project_files, edits),
        "tasks": [t.model_copy(update={"status": status[t.id]}) if t.id in status else t for t in state.tasks],
        "last_error": "\n".join(errors) or None,
        "messages": [{"role": "assistant", "content": f"⚡ {len(todo) - len(errors)}/{len(todo)} sous-tâches exécutées en parallèle"}],
    }
