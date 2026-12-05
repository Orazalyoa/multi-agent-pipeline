# Small image on purpose: langgraph is pure Python, there is no model download and
# no CUDA, so the build and the full quality gate finish in well under a minute.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first so the layer is cached across source edits.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .

COPY data ./data
COPY scripts ./scripts

# Nothing here needs to write outside /app.
RUN useradd --create-home --uid 10001 pipeline && chown -R pipeline:pipeline /app
USER pipeline

ENTRYPOINT ["agentpipe"]
CMD ["gate"]
