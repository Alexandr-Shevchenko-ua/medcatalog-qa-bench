FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY tests ./tests

RUN uv pip install --system --no-cache ".[dev]"

CMD ["medcatalog", "eval", "--provider", "deterministic", "--label", "docker_baseline"]
