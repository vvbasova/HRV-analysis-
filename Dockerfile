FROM python:3.12.10-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./

RUN uv sync --locked --no-dev

COPY hrv/ ./hrv/

RUN mkdir -p /app/data /app/output

ENTRYPOINT ["/app/.venv/bin/python", "-m", "hrv.hrv_analysis"]