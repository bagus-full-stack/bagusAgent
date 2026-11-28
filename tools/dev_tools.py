"""
tools/dev_tools.py — Outils LangChain utilisés par les nœuds de l'agent.

Chaque outil est une @tool LangChain, utilisable directement
dans un AgentExecutor ou bind_tools().
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from core.security import in_allowed_roots


def _denied(path: str) -> str | None:
    """Message d'erreur si `path` est hors des racines autorisées (AGENT_ALLOWED_ROOTS)."""
    return None if in_allowed_roots(path) else f"ERREUR: chemin hors des racines autorisées — {path}"


# ── 1. Filesystem ──────────────────────────────────────────────────────────────

@tool
def read_file(path: str) -> str:
    """
    Lit le contenu d'un fichier texte, quel que soit son extension.
    Retourne le contenu brut. Lève une erreur si le fichier est binaire.
    """
    if err := _denied(path):
        return err
    p = Path(path)
    if not p.exists():
        return f"ERREUR: fichier introuvable — {path}"
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return f"ERREUR lecture: {e}"


@tool
def write_file(path: str, content: str) -> str:
    """
    Écrit (ou crée) un fichier avec le contenu fourni.
    Crée les répertoires parents si nécessaire.
    """
    if err := _denied(path):
        return err
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"✓ Fichier écrit : {path} ({len(content)} chars)"


@tool
def delete_file(path: str) -> str:
    """Supprime un fichier (jamais un dossier)."""
    if err := _denied(path):
        return err
    p = Path(path)
    if not p.is_file():
        return f"ERREUR: fichier introuvable — {path}"
    p.unlink()
    return f"✓ Fichier supprimé : {path}"


@tool
def list_files(directory: str, pattern: str = "**/*") -> str:
    """
    Liste les fichiers d'un répertoire via un glob.
    Exclut automatiquement node_modules, .git, __pycache__, .venv.
    """
    if err := _denied(directory):
        return err
    excluded = {"node_modules", ".git", "__pycache__", ".venv", "dist", "build"}
    base = Path(directory)
    results = []
    for p in base.glob(pattern):
        if p.is_file() and not any(part in excluded for part in p.parts):
            results.append(str(p.relative_to(base)))
    return "\n".join(sorted(results)) or "(aucun fichier trouvé)"


@tool
def ingest_project(root: str, max_file_size_kb: int = 200) -> dict[str, str]:
    """
    Ingère tous les fichiers texte d'un projet.
    Retourne un dict {chemin_relatif: contenu}.
    Ignore les binaires et les fichiers > max_file_size_kb.
    """
    excluded_dirs  = {".git", "node_modules", "__pycache__", ".venv", "dist", "build", ".mypy_cache"}
    text_extensions = {
        ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs", ".c", ".cpp",
        ".h", ".cs", ".rb", ".php", ".swift", ".kt", ".scala", ".r",
        ".md", ".txt", ".toml", ".yaml", ".yml", ".json", ".xml", ".html",
        ".css", ".scss", ".sh", ".bash", ".zsh", ".sql", ".env.example",
        ".dockerfile", ".tf", ".hcl", ".proto",
    }
    if err := _denied(root):
        return {"ERREUR": err}
    result: dict[str, str] = {}
    base = Path(root)

    for path in base.rglob("*"):
        if not path.is_file():
            continue
        if any(part in excluded_dirs for part in path.parts):
            continue
        if path.suffix.lower() not in text_extensions:
            continue
        if path.stat().st_size > max_file_size_kb * 1024:
            result[str(path.relative_to(base))] = f"[fichier trop grand: {path.stat().st_size // 1024}KB]"
            continue
        try:
            result[str(path.relative_to(base))] = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            pass

    return result


# ── 2. Terminal ────────────────────────────────────────────────────────────────

# Clés de l'agent + proxys d'egress: le code généré n'a ni secret ni route réseau
_SECRETS = {
    "FREELLMAPI_API_KEY", "AGENT_API_KEY",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy",
}


def sandbox_argv(command: str, cwd: str, env_extra: dict[str, str] | None = None) -> list[str]:
    """Commande `docker run` jetable : sans réseau, sans capabilities, ressources bornées."""
    argv = [
        "docker", "run", "--rm", "--network", "none",
        "--memory", os.getenv("SANDBOX_MEMORY", "1g"), "--cpus", os.getenv("SANDBOX_CPUS", "1"),
        "--pids-limit", "256", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "-v", f"{Path(cwd).resolve()}:/workspace", "-w", "/workspace",
    ]
    if hasattr(os, "getuid"):  # les fichiers écrits restent à l'utilisateur de l'hôte
        argv += ["--user", f"{os.getuid()}:{os.getgid()}"]  # type: ignore[attr-defined]
    for k, v in (env_extra or {}).items():
        argv += ["-e", f"{k}={v}"]
    return [*argv, os.getenv("AGENT_SANDBOX_IMAGE", "dev-agent-sandbox"), "sh", "-c", command]

@tool
def run_command(
    command: str,
    cwd: str | None = None,
    timeout: int = 120,
    env_extra: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Exécute une commande shell dans le répertoire de travail indiqué.
    Retourne exit_code, stdout et stderr.
    Timeout par défaut : 120 secondes.
    """
    if err := _denied(cwd or os.getcwd()):
        return {"exit_code": -1, "stdout": "", "stderr": err, "command": command}
    sandboxed = os.getenv("AGENT_SANDBOX") == "docker"
    if os.getenv("AGENT_REQUIRE_SANDBOX") == "1" and not sandboxed:
        return {"exit_code": -1, "stdout": "", "stderr": "ERREUR: AGENT_SANDBOX=docker requis", "command": command}
    # Les secrets de l'agent ne sont jamais transmis aux commandes (code généré = non fiable)
    env = {**{k: v for k, v in os.environ.items() if k not in _SECRETS}, **(env_extra or {})}
    try:
        if sandboxed:
            # shortcut: sandbox = 1 conteneur jetable par commande (sans réseau, mémoire/CPU bornés)
            proc = subprocess.run(
                sandbox_argv(command, cwd or os.getcwd(), env_extra),
                capture_output=True, text=True, timeout=timeout,
            )
        else:
            # shortcut: shell=True hors sandbox; seul cwd est confiné -> AGENT_SANDBOX=docker en prod
            proc = subprocess.run(
                command,
                shell=True,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
        return {
            "exit_code": proc.returncode,
            "stdout": proc.stdout[-8000:],   # tronquer pour le contexte LLM
            "stderr": proc.stderr[-4000:],
            "command": command,
        }
    except subprocess.TimeoutExpired:
        return {"exit_code": -1, "stdout": "", "stderr": f"Timeout après {timeout}s", "command": command}
    except Exception as e:
        return {"exit_code": -1, "stdout": "", "stderr": str(e), "command": command}


@tool
def run_tests(cwd: str, framework: str = "auto") -> dict[str, Any]:
    """
    Lance la suite de tests du projet.
    Détecte automatiquement pytest, npm test, cargo test, go test, etc.
    """
    detectors = {
        "pytest":   ("pytest.ini", "setup.cfg", "pyproject.toml"),
        "npm":      ("package.json",),
        "cargo":    ("Cargo.toml",),
        "go":       ("go.mod",),
        "gradle":   ("build.gradle", "build.gradle.kts"),
        "maven":    ("pom.xml",),
    }
    commands = {
        "pytest": "python -m pytest -v --tb=short 2>&1",
        "npm":    "npm test -- --watchAll=false 2>&1",
        "cargo":  "cargo test 2>&1",
        "go":     "go test ./... 2>&1",
        "gradle": "./gradlew test 2>&1",
        "maven":  "mvn test -q 2>&1",
    }

    detected = framework
    if framework == "auto":
        base = Path(cwd)
        for fw, markers in detectors.items():
            if any((base / m).exists() for m in markers):
                detected = fw
                break

    cmd = commands.get(detected, "echo 'Framework non détecté'")
    return run_command.invoke({"command": cmd, "cwd": cwd})   # type: ignore[return-value]


# ── 3. Code Search ─────────────────────────────────────────────────────────────

@tool
def search_code(root: str, pattern: str, file_glob: str = "**/*") -> str:
    """
    Recherche un pattern regex dans les fichiers du projet.
    Retourne les lignes correspondantes avec leur fichier et numéro de ligne.
    """
    import re
    if err := _denied(root):
        return err
    base = Path(root)
    excluded = {".git", "node_modules", "__pycache__", ".venv"}
    matches = []

    try:
        regex = re.compile(pattern)
    except re.error as e:
        return f"Pattern regex invalide : {e}"

    for path in base.glob(file_glob):
        if not path.is_file():
            continue
        if any(part in excluded for part in path.parts):
            continue
        try:
            for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if regex.search(line):
                    rel = path.relative_to(base)
                    matches.append(f"{rel}:{i}: {line.strip()}")
        except Exception:
            pass

    if not matches:
        return "Aucune correspondance trouvée."
    return "\n".join(matches[:200])   # max 200 résultats


# ── 4. Security Scanner ────────────────────────────────────────────────────────

@tool
def run_security_scan(root: str, language: str = "python") -> str:
    """
    Lance une analyse de sécurité statique.
    - Python : bandit
    - Tout langage : semgrep (si installé)
    Retourne un rapport texte des vulnérabilités.
    """
    results = []

    if language == "python":
        res = run_command.invoke({
            "command": f"bandit -r {root} -f txt -ll 2>&1",
            "cwd": root,
            "timeout": 60,
        })
        results.append("=== Bandit ===\n" + res["stdout"])  # type: ignore

    # Semgrep (agnostique langage)
    semgrep_res = run_command.invoke({
        "command": f"semgrep --config=auto {root} --text 2>&1 | head -100",
        "cwd": root,
        "timeout": 90,
    })
    if semgrep_res["exit_code"] != 127:   # 127 = not found  # type: ignore
        results.append("=== Semgrep ===\n" + semgrep_res["stdout"])  # type: ignore

    return "\n\n".join(results) or "Aucun scanner disponible."


# ── Export ─────────────────────────────────────────────────────────────────────

ALL_TOOLS = [
    read_file,
    write_file,
    list_files,
    ingest_project,
    run_command,
    run_tests,
    search_code,
    run_security_scan,
]
