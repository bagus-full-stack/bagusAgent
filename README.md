# Dev Agent — Agent de développement autonome

Agent basé sur **LangGraph**, **LangChain** et **freellmapi** (API compatible OpenAI), exposé par **FastAPI** et utilisable depuis **Continue.dev** (VS Code, IntelliJ).

Il planifie, écrit le code **et ses tests**, vérifie par des outils déterministes (syntaxe, ruff, mypy, bandit, pytest), fait relire le diff par un reviewer LLM, puis se corrige jusqu'à `max_retries` fois.

---

## Architecture

```
Continue.dev ──HTTP/SSE──▶ FastAPI (main.py)
                              │  /v1/chat/completions  /agent/run  /agent/stream/{id}
                              │  /agent/changes (valider)  /agent/runs  /metrics  /health  /ui
                              ▼
                       LangGraph StateGraph
   intent_router ─ chat ───────────────────────────────▶ END
        └─ code ▶ planner ▶ next_task ▶ coder ▶ executor ▶ reviewer ▶ router
                                          ▲        │ gates + tests    │
                                          └─ retry ◀── échec ─────────┤
                                                        next_task ◀───┤ (tâche suivante)
                                                        finalize ─▶ END
```

| Nœud | Rôle |
|------|------|
| `planner` | Carte du repo (signatures, imports) + conventions → tâches avec **critères d'acceptation** |
| `coder` | Sortie structurée: fichier complet (nouveau), blocs `search`/`replace` (existant), `delete` ou `rename_to`. **Tests d'abord** |
| `executor` | **Gates** (syntaxe, ruff, mypy, bandit) puis tests du framework détecté |
| `reviewer` | Lit le **vrai diff** + critères; échoue fermé (sortie invalide = refus) |
| `router` | Retry avec la sortie brute de l'erreur, tâche suivante ou fin |

Un échec déterministe (coder, gates, tests) saute le reviewer et va directement au retry.
`parallel_mode: true` exécute les tâches indépendantes en parallèle (`asyncio.gather`).

---

## Installation

```bash
git clone <repo> dev-agent && cd dev-agent
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.lock          # versions épinglées (ruff, mypy, bandit inclus: l'agent les utilise)
pip install -e . pytest-asyncio           # pytest-asyncio: tests uniquement
cp .env.example .env                      # puis renseigner les clés
python main.py                            # http://127.0.0.1:8000
```

Python 3.12 recommandé. Les gates JS utilisent `node` s'il est installé.

### Variables d'environnement

| Variable | Défaut | Rôle |
|----------|--------|------|
| `FREELLMAPI_BASE_URL` / `_API_KEY` / `_MODEL` | `http://localhost:3001/v1` / — / `auto` | Backend LLM |
| `AGENT_API_KEY` | — | **Obligatoire.** `Authorization: Bearer <clé>` exigé (503 si absente) |
| `AGENT_ALLOWED_ROOTS` | cwd | Dossiers où l'agent peut lire/écrire (séparés par `;` Windows, `:` Unix) |
| `CORS_ORIGINS` | vide | Origines autorisées, séparées par des virgules |
| `RATE_LIMIT_PER_MIN` | 20 | Requêtes/min/IP (429 au-delà) |
| `RUN_MAX_CONCURRENT` | 4 | Runs simultanés (429 au-delà) |
| `RUN_TIMEOUT_S` | 900 | Durée max d'un run |
| `RUN_RECURSION_LIMIT` | 100 | Pas LangGraph max par run |
| `AGENT_APPROVAL` | `1` | `0` = l'agent écrit directement dans le projet, sans validation (déconseillé) |
| `AGENT_STAGING_DIR` | dossier temp de l'OS | Copies de travail et changements en attente (à mettre sur un disque persistant en prod) |
| `STAGING_MAX_MB` | 500 | Taille max d'un projet copié (413 au-delà) |
| `AGENT_SANDBOX` / `AGENT_REQUIRE_SANDBOX` | — | `docker` = commandes dans un conteneur jetable; `1` = refuse hors sandbox |
| `RUN_LOG_PATH` | `runs.jsonl` | Journal des runs |
| `AGENT_LESSONS` | — | `1` = injecte dans le coder les leçons des échecs fréquents |
| `LOG_FORMAT` / `LOG_LEVEL` | `text` / `INFO` | `json` pour la prod |

Continue.dev: mettre la même valeur que `AGENT_API_KEY` dans `apiKey` de `config/.continue/config.json`.

---

## Prise en main

### 1. Démarrer

```bash
# .env minimal
AGENT_API_KEY=<une-clé-de-ton-choix>
FREELLMAPI_BASE_URL=http://localhost:11434/v1   # ton backend LLM (Ollama, llama-server, freellmapi...)
FREELLMAPI_API_KEY=<clé-du-backend>             # "local" si le backend n'en exige pas
FREELLMAPI_MODEL=<nom-du-modèle>
AGENT_ALLOWED_ROOTS=C:\Users\moi\Projets        # dossier parent de TES projets (; entre plusieurs sur Windows)

python main.py          # vérifier: curl http://127.0.0.1:8000/health
```

`AGENT_ALLOWED_ROOTS` est la seule zone où l'agent peut lire et écrire. Un projet hors de cette zone est refusé (403). Sans cette variable, seul le dossier courant de l'agent est autorisé.

### 2. Brancher Continue.dev

Dans `~/.continue/config.yaml` (modèle fourni: `config/.continue/config.yaml`):

```yaml
models:
  - name: Dev Agent
    provider: openai
    model: dev-agent
    apiBase: http://localhost:8000/v1     # avec /v1
    apiKey: <la même valeur que AGENT_API_KEY>
    roles: [chat]
```

Choisis ce modèle dans le chat de Continue. Clé fausse = erreur 401.

### 3. Interface web (alternative à Continue.dev)

Ouvre **http://127.0.0.1:8000/ui** : clé API, **chemin du projet**, demande, retries, mode parallèle. La page suit le run en direct (plan, gates, retries, résumé final) et liste les 30 derniers runs (statut, retries, durée, causes d'échec). La clé reste dans l'onglet (`sessionStorage`) et n'est jamais envoyée ailleurs que vers l'API. Le champ projet évite l'oubli de chemin décrit plus bas.

### 4. Donner une tâche

L'agent classe chaque message en **chat** (question, explication: réponse directe, aucun fichier touché) ou **code** (créer, modifier, corriger, tester: il travaille sur le disque).

**Indique toujours le chemin absolu du projet dans le message** (le chemin de l'IDE n'est pas transmis):

```
Dans C:\Users\moi\Projets\shop, ajoute une route GET /health et ses tests.
Dans /home/moi/projets/api, corrige le bug de pagination dans users.py.
```

**Sans chemin, l'agent travaille sur une copie de son propre dépôt** (racine détectée depuis le dossier où `main.py` tourne); rien n'y est écrit sans ta validation. Un chemin inexistant mais dans la zone autorisée est créé.

### 5. Ce qui se passe

1. Le **planner** lit le projet et annonce un plan (tâches + critères d'acceptation).
2. Pour chaque tâche, le **coder** écrit les tests puis le code **dans une copie du projet** (ton dossier n'est pas touché).
3. Les **gates** (syntaxe, ruff, mypy, bandit) et les tests tournent. En cas d'échec, le coder reçoit la sortie brute et réessaie (jusqu'à `max_retries`, 3 par défaut).
4. Le **reviewer** lit le diff. Refus = nouvel essai.
5. Un résumé final liste les fichiers modifiés, ou l'erreur restante si l'agent a échoué (`❌ Échec après N retry(s)`).
6. **Rien n'est écrit dans ton projet sans ta confirmation.** Les changements attendent dans « Changements à valider » (`/ui`): tu relis le diff de chaque fichier, tu coches ceux à garder, puis **Appliquer** (confirmation demandée) ou **Rejeter**. Si un fichier a changé dans ton projet depuis la copie, l'application est refusée (409) pour ne rien écraser. Les suppressions et renommages apparaissent comme « (SUPPRIMÉ) » avec un avertissement dédié dans la confirmation; un renommage = suppression de l'ancien chemin + création du nouveau.

### 6. Bonnes pratiques

- **Versionne quand même** (`git status` propre) avant d'appliquer: après « Appliquer », annule avec `git restore .` si besoin.
- **Une demande précise, un objectif**: "ajoute X dans `fichier.py`, avec ces cas: ..." plutôt que "améliore le projet". Les critères d'acceptation du plan viennent de ta demande.
- **Cite les fichiers et fonctions concernés**: l'agent les retrouve mieux (carte du repo + recherche de symboles).
- **Garde des tâches petites**: un modèle local de 7B réussit moins sur le multi-fichiers. Découpe.
- **Le projet doit avoir un framework de test** (`pytest.ini`, `pyproject.toml`, `package.json`...) pour que les tests soient lancés. Sinon l'étape est ignorée et seules les gates (Python) et le reviewer jugent.
- **Les gates ne couvrent que Python** (syntaxe JSON/JS en plus). Pour le reste, relis le code toi-même.
- **Vérifie le résultat**: "✅ Tâche terminée" signifie gates, tests et reviewer verts, pas que le comportement est celui que tu voulais.

### 7. Problèmes fréquents

| Symptôme | Cause / solution |
|----------|------------------|
| 401 | `apiKey` de Continue ≠ `AGENT_API_KEY` |
| 503 `AGENT_API_KEY non configurée` | variable absente de `.env` |
| 403 `workspace_root hors des racines autorisées` | projet hors de `AGENT_ALLOWED_ROOTS` |
| 429 | trop de requêtes (`RATE_LIMIT_PER_MIN`) ou de runs simultanés (`RUN_MAX_CONCURRENT`): réessaie après `Retry-After` |
| `❌ Échec après 3 retry(s)` | lis "Dernière erreur" dans le résumé; reformule en plus petit, ou augmente `max_retries` (max 5) |
| Plan à une seule tâche floue | le backend LLM gère mal les sorties structurées: essaie un modèle plus fort |
| Run coupé après 15 min | `RUN_TIMEOUT_S`; découpe la tâche |
| Réponse vide ou tronquée | contexte du modèle trop petit (Ollama: `num_ctx` ≥ 8192) |

---

## Utilisation de l'API

```bash
# Lancer un run
curl -X POST http://localhost:8000/agent/run \
  -H "Authorization: Bearer $AGENT_API_KEY" -H "Content-Type: application/json" \
  -d '{"user_request": "Ajoute des tests unitaires pour auth.py",
       "workspace_root": "/chemin/vers/mon-projet", "parallel_mode": false, "max_retries": 3}'
# → {"run_id": "abc12345", "stream_url": "/agent/stream/abc12345"}

# Suivre la progression (SSE)
curl -N -H "Authorization: Bearer $AGENT_API_KEY" http://localhost:8000/agent/stream/abc12345
```

Dans Continue.dev, le chat passe par `/v1/chat/completions`. Limites: `user_request` ≤ 20 000 caractères, `max_retries` entre 0 et 5.

---

## Sécurité

- **Validation avant écriture**: l'agent ne touche qu'une copie. `POST /agent/changes/{run_id}/apply` exige `{"confirm": true}`, vérifie que le projet n'a pas bougé et refuse tout chemin hors du projet. Changements en attente supprimés après 24 h.
- **Auth** par clé API (comparaison à temps constant), fail-closed.
- **Confinement**: tout chemin hors `AGENT_ALLOWED_ROOTS` est refusé; les chemins produits par le LLM ne peuvent pas sortir du workspace.
- **Secrets**: `FREELLMAPI_API_KEY`, `AGENT_API_KEY` et les variables de proxy ne sont jamais transmis aux commandes générées.
- **Sandbox** (`AGENT_SANDBOX=docker`): un conteneur jetable par commande, sans réseau ni capabilities, mémoire/CPU bornés. Image: `docker build -f Dockerfile.sandbox -t dev-agent-sandbox .`
- Sans sandbox, les commandes tournent avec `shell=True` sur la machine de l'agent: ne pas exposer à des tiers.

---

## Production

```bash
# .env: clés + FREELLMAPI_BASE_URL=https://<LLM_HOST>/v1
DOMAIN=agent.example.com LLM_HOST=<LLM_HOST> docker compose up -d
```

- **Caddy**: HTTPS automatique, SSE sans buffering.
- **Isolation réseau**: l'agent est sur un réseau `internal` sans Internet; seul le proxy `egress` (squid, liste blanche = `LLM_HOST`) sort. Le code généré n'a donc ni réseau ni secret.
- **Conteneur durci**: non-root, FS en lecture seule, sans capabilities, ressources bornées, `HEALTHCHECK`.
- **Pour des tiers non fiables**: lancer l'agent sur l'hôte avec `AGENT_SANDBOX=docker AGENT_REQUIRE_SANDBOX=1` (ne jamais monter `docker.sock` dans le conteneur agent).
- **1 seul worker**: limites, files SSE et métriques sont en mémoire (l'agent refuse `WEB_CONCURRENCY>1`). Plusieurs instances = Redis.
- Renouveler toute clé ayant figuré dans l'historique git.

---

## Observabilité et amélioration continue

- **Logs JSON** (`LOG_FORMAT=json`) avec `run_id`, statut, retries, durée.
- **`GET /metrics`** (clé API requise): `runs_total{status}`, `retries_total`, `failures_total{cause}`, `rejected_total{reason}`, `runs_active`.
- **Journal** `runs.jsonl`: une ligne par run (requête tronquée à 500 caractères, statut, retries, `first_try`, durée, causes d'échec). Les causes: `gate:syntax|ruff|mypy|bandit`, `tests`, `review`, `coder_error`, `timeout`, `run_error`. Il contient des extraits de vos requêtes: ne pas le publier.
- **Éval** sur 5 tâches fixes avec tests cachés (succès = tests cachés verts, pas le statut de l'agent):

  ```bash
  python -m evals.run_eval --label baseline --repeat 3
  python -m evals.run_eval --label lessons --repeat 3 --lessons   # compare à baseline
  ```
  Résultats dans `evals/results/<label>.json`: `pass_rate`, `first_try_rate`, `avg_retries`, `avg_duration_s`. Le LLM varie d'un run à l'autre: répéter avant de conclure.
- **Leçons** (`AGENT_LESSONS=1`): les 3 causes les plus fréquentes (≥ 3 occurrences sur les 200 derniers runs) ajoutent une consigne au prompt du coder. À activer seulement si l'éval montre un gain.
- **Réglage**: ce qui s'ajuste — prompts (`agents/nodes.py`), `LESSONS` (`core/obs.py`), modèle (`FREELLMAPI_MODEL`). Changer une chose à la fois et comparer les évals.

---

## Tests et qualité

```bash
pytest tests -q                  # ~75 tests, sans LLM réel
ruff check . && mypy .           # exécutés aussi par le CI (.github/workflows/ci.yml)
FREELLMAPI_LIVE=1 pytest tests/test_live_e2e.py   # run complet contre un vrai LLM
```

---

## Structure

```
main.py                   # FastAPI: auth, limites, SSE, /metrics, /ui, /agent/runs
static/                   # interface web (index.html, app.js, ui.css; styles.css inutilisé)
agents/  nodes.py graph.py gates.py   # nœuds, graphe, gates + contexte repo + édition par blocs
core/    state.py security.py limits.py obs.py staging.py   # état, auth/confinement, limites, logs/journal/leçons, validation avant écriture
tools/   dev_tools.py     # fichiers, commandes (sandbox), recherche, sécurité
config/  llm.py .continue/ # client LLM, config Continue.dev
evals/   tasks.py run_eval.py
tests/
Dockerfile Dockerfile.sandbox docker-compose.yml Caddyfile requirements.lock
```

## Ajouter un outil

```python
# tools/dev_tools.py
from langchain_core.tools import tool

@tool
def mon_outil(param: str) -> str:
    """Description visible par le LLM."""
    return f"résultat: {param}"
```

## Licence

MIT
