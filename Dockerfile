FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
# Dépendances épinglées d'abord (cache de couche), puis le code
COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock
COPY . .
RUN pip install --no-cache-dir --no-deps . && useradd -m agent && mkdir /workspace /data && chown agent /workspace /data
USER agent
ENV HOST=0.0.0.0 AGENT_ALLOWED_ROOTS=/workspace LOG_FORMAT=json RUN_LOG_PATH=/data/runs.jsonl AGENT_STAGING_DIR=/data/staging
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
# 1 seul worker: l'état des runs (files SSE, limites, métriques) est en mémoire
CMD ["python", "main.py"]
