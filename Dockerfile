FROM python:3.12.4-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

RUN groupadd --system appuser && useradd --system --gid appuser --create-home appuser

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.11.14 /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY tests ./tests
COPY benchmarks ./benchmarks

RUN uv sync --frozen --no-cache --no-editable \
    && mkdir -p /app/reports \
    && chown -R appuser:appuser /app

USER appuser

CMD ["sh", "-c", "pytest -v && amm-eval --health-check && amm-eval"]
