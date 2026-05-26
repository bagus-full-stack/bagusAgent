# Dev Agent — Agent de développement autonome

Agent de développement totalement autonome basé sur **LangGraph**, **LangChain** et **freellmapi** (local), exposé via **Continue.dev** dans VS Code et IntelliJ.

---

## Architecture

```
Continue.dev (IDE)
       │ HTTP / SSE
       ▼
┌─────────────────────────────────────────────┐
│           FastAPI (main.py)                 │
│   /v1/chat/completions  /agent/run  /stream │
└────────────────────┬────────────────────────┘
                     │
       ┌─────────────▼─────────────┐
       │   LangGraph StateGraph    │
       │                           │
       │  START → planner          │
       │        → next_task        │
       │        → coder ◄──────┐  │
       │        → executor      │  │
       │        → reviewer      │  │
       │        → router ───────┘  │  (boucle auto-correction)
       │        → finalize → END   │
       └───────────────────────────┘
                     │
       ┌─────────────▼─────────────┐
       │   LangChain Tools         │
       │  • FileSystem (r/w/glob)  │
       │  • Terminal (bash/tests)  │
       │  • CodeSearch (regex/AST) │
       │  • Security (bandit/semgrep)│
       └─────────────┬─────────────┘
                     │
       ┌─────────────▼─────────────┐
       │   freellmapi (local)      │
       │   ChatOpenAI wrapper      │
       │   localhost:11434/v1      │
       └───────────────────────────┘
```

---

## Installation

### 1. Cloner et installer

```bash
git clone <repo> dev-agent
cd dev-agent
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Configurer freellmapi

```bash
# Cloner freellmapi
git clone https://github.com/<freellmapi-repo> freellmapi
cd freellmapi && pip install -r requirements.txt

# Lancer le serveur local (exemple avec llama3)
python server.py --model llama3 --port 11434
```

### 3. Variables d'environnement

```bash
# .env (copier depuis .env.example)
FREELLMAPI_BASE_URL=http://localhost:11434/v1
FREELLMAPI_MODEL=llama3
FREELLMAPI_API_KEY=dummy-local-key
```

### 4. Lancer l'agent

```bash
# Mode développement (hot-reload)
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# Mode production
python main.py
```

---

## Configuration Continue.dev

Copier `config/.continue/config.json` vers :
- **VS Code** : `~/.continue/config.json`
- **IntelliJ** : `~/.continue/config.json`

Ou via l'interface Continue.dev : *Settings → Add Model → Custom* avec `http://localhost:8000`.

---

## Utilisation

### Via Continue.dev (IDE)

```
# Dans le chat Continue.dev :
@agent Refactorise la classe UserService pour utiliser des dataclasses

# Avec contexte fichier :
@file src/api/routes.py Ajoute la validation Pydantic sur toutes les routes

# Mode auto avec terminal :
@terminal Corrige les erreurs de linting et lance les tests
```

### Via API directement

```bash
# Lancer un run agent
curl -X POST http://localhost:8000/agent/run \
  -H "Content-Type: application/json" \
  -d '{
    "user_request": "Ajoute des tests unitaires pour auth.py",
    "workspace_root": "/chemin/vers/mon-projet",
    "parallel_mode": false,
    "max_retries": 3
  }'
# → {"run_id": "abc12345", "stream_url": "/agent/stream/abc12345"}

# Suivre la progression en SSE
curl -N http://localhost:8000/agent/stream/abc12345
```

### Mode parallèle (sous-agents)

Pour des tâches indépendantes (ex : ajouter des tests sur plusieurs modules), activer `parallel_mode: true`. Les sous-tâches sont exécutées simultanément via `asyncio.gather()`.

---

## Boucle d'auto-correction

```
coder → executor (tests) → reviewer
           ↑                    │
           └────── retry ───────┘
                  (max 3x)
```

Si les tests échouent ou si le reviewer identifie des problèmes, l'agent :
1. Analyse l'erreur dans le contexte
2. Regenere le code avec le feedback
3. Relance les tests
4. Jusqu'à `max_retries` tentatives

---

## Tests

```bash
pytest tests/ -v
pytest tests/ -v -k "not smoke"   # sans les tests d'intégration
```

---

## Structure du projet

```
dev_agent/
├── main.py                    # Serveur FastAPI
├── pyproject.toml
├── config/
│   ├── llm.py                 # Wrapper freellmapi → LangChain
│   └── .continue/config.json  # Config Continue.dev
├── core/
│   └── state.py               # AgentState (source de vérité)
├── agents/
│   ├── nodes.py               # Nœuds LangGraph (Planner, Coder, etc.)
│   └── graph.py               # Construction du StateGraph
├── tools/
│   └── dev_tools.py           # Outils LangChain
└── tests/
    └── test_agent_pipeline.py
```

---

## Extension : ajouter un outil

```python
# tools/dev_tools.py
from langchain_core.tools import tool

@tool
def mon_nouvel_outil(param: str) -> str:
    """Description visible par le LLM."""
    return f"résultat: {param}"

# Ajouter à ALL_TOOLS
ALL_TOOLS.append(mon_nouvel_outil)
```

---

## Licence

MIT
