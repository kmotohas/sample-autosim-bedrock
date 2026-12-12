FROM --platform=linux/arm64 python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.9.21 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/env PATH="/opt/env/bin:$PATH" PYTHONPATH=/app/exp MPLBACKEND=Agg
WORKDIR /app/exp
COPY exp/pyproject.toml exp/uv.lock ./
RUN uv sync --frozen --no-dev --extra hybrid && useradd --uid 1001 --create-home runner
COPY exp/ /app/exp/
COPY sim/cfd/ /app/sim/cfd/
COPY containers/exp-tools/entry.py /app/entry.py
USER 1001
ENTRYPOINT ["python", "/app/entry.py"]
