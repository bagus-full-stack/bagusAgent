"""
agents/gates.py — Vérifications déterministes et contexte repo (sans LLM).
"""

from __future__ import annotations

import ast
import difflib
import json
import re
import shutil
import subprocess
from pathlib import Path

from core.state import EditOp
from tools.dev_tools import run_command, search_code

_MAP_LIMIT = 8000


# ── Contexte repo ──────────────────────────────────────────────────────────────

def _sig(n: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    ret = f" -> {ast.unparse(n.returns)}" if n.returns else ""
    return f"{'async ' if isinstance(n, ast.AsyncFunctionDef) else ''}{n.name}({ast.unparse(n.args)}){ret}"


def _py_outline(source: str) -> list[str]:
    tree = ast.parse(source)
    lines = []
    imports = sorted({
        (a.name if isinstance(n, ast.Import) else n.module or "").split(".")[0]
        for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names
    } - {""})
    if imports:
        lines.append(f"  imports: {', '.join(imports)}")
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lines.append(f"  def {_sig(n)}")
        elif isinstance(n, ast.ClassDef):
            methods = [_sig(m) for m in n.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            lines.append(f"  class {n.name}: {'; '.join(methods)}")
    return lines


def repo_map(files: dict[str, str]) -> str:
    """Carte du repo : chemins + imports + signatures Python, plafonnée."""
    out: list[str] = []
    for path in sorted(files):
        out.append(path)
        if path.endswith(".py"):
            try:
                out.extend(_py_outline(files[path]))
            except SyntaxError:
                out.append("  (syntaxe invalide)")
    return "\n".join(out)[:_MAP_LIMIT]


def conventions(files: dict[str, str]) -> str:
    """Extraits README / pyproject.toml : conventions du projet."""
    parts = []
    for name in ("README.md", "pyproject.toml"):
        key = next((p for p in files if p.lower() == name.lower()), None)
        if key:
            parts.append(f"--- {key} ---\n{files[key][:1500]}")
    return "\n\n".join(parts)


def symbol_hits(files: dict[str, str], description: str, root: str) -> str:
    """Occurrences (search_code) des symboles du repo cités dans la description."""
    defined: set[str] = set()
    for path, src in files.items():
        if path.endswith(".py"):
            try:
                defined |= {n.name for n in ast.walk(ast.parse(src))
                            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
            except SyntaxError:
                pass
    words = set(re.findall(r"[A-Za-z_]\w{2,}", description)) & defined
    if not words or not root:
        return ""
    pattern = r"\b(" + "|".join(map(re.escape, sorted(words))) + r")\b"
    return search_code.invoke({"root": root, "pattern": pattern, "file_glob": "**/*.py"})[:2000]


# ── Édition ────────────────────────────────────────────────────────────────────

def apply_op(op: EditOp, current: str | None) -> str:
    """Contenu final : blocs search/replace sur fichier existant, sinon fichier complet."""
    if op.blocks:
        if current is None:
            raise ValueError(f"{op.path}: blocks sur un fichier inexistant")
        text = current
        for b in op.blocks:
            n = text.count(b.search)
            if n != 1:
                raise ValueError(f"{op.path}: bloc 'search' trouvé {n} fois (attendu 1): {b.search[:80]!r}")
            text = text.replace(b.search, b.replace)
        return text
    if op.content is None:
        raise ValueError(f"{op.path}: ni content ni blocks")
    return op.content


def unified_diff(path: str, original: str | None, modified: str | None) -> str:
    """Diff unifié; modified=None = fichier supprimé."""
    return "\n".join(difflib.unified_diff(
        (original or "").splitlines(), (modified or "").splitlines(),
        f"a/{path}", f"b/{path}", lineterm="",
    ))


# ── Gates ──────────────────────────────────────────────────────────────────────

# shortcut: lint/types/sécurité Python seulement; JSON et JS = syntaxe (node --check); TS = tests seuls -> tsc/eslint au besoin
def run_gates(cwd: str, paths: list[str]) -> tuple[bool, str]:
    """Syntaxe (ast) puis ruff, mypy, bandit. Retourne (ok, sortie brute). Outil absent = ignoré."""
    py = sorted({p for p in paths if p.endswith(".py")})
    report: list[str] = []
    node = shutil.which("node")
    for p in sorted(set(paths)):
        f = Path(cwd) / p
        try:
            if p.endswith(".py"):
                ast.parse(f.read_text(encoding="utf-8"), filename=p)
            elif p.endswith(".json"):
                json.loads(f.read_text(encoding="utf-8"))
            elif node and p.endswith((".js", ".mjs", ".cjs")):
                res = run_command.invoke({
                    "command": f"node --check {subprocess.list2cmdline([p])}", "cwd": cwd, "timeout": 30,
                })
                if res["exit_code"] != 0:
                    report.append(f"[syntax] {p}:\n{(res['stdout'] + res['stderr']).strip()[-1000:]}")
        except SyntaxError as e:
            report.append(f"[syntax] {p}:{e.lineno}: {e.msg}")
        except ValueError as e:  # json.JSONDecodeError
            report.append(f"[syntax] {p}: {e}")
    if report or not py:
        return not report, "\n".join(report)

    args = subprocess.list2cmdline(py)
    tools = {
        "ruff":   f"python -m ruff check {args}",
        "mypy":   f"python -m mypy --ignore-missing-imports {args}",
        "bandit": f"python -m bandit -q -ll {args}",
    }
    for name, cmd in tools.items():
        res = run_command.invoke({"command": cmd, "cwd": cwd, "timeout": 90})
        out = (res["stdout"] + res["stderr"]).strip()
        if "No module named" in out:
            continue
        if res["exit_code"] != 0:
            report.append(f"[{name}] exit {res['exit_code']}\n{out[-2000:]}")
    return not report, "\n\n".join(report)
