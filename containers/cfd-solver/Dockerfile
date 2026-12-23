# CFD solver for one AWS Batch array child. Build context: repository root.
FROM public.ecr.aws/docker/library/python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /opt/sim
COPY sim/pyproject.toml sim/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY sim/cfd ./cfd
COPY sim/pilot ./pilot
COPY containers/cfd-solver/requirements.txt containers/cfd-solver/entry.py ./
RUN uv pip install --python /opt/venv/bin/python --no-cache -r requirements.txt \
 && useradd --uid 1001 --create-home solver && mkdir -p /work && chown solver /work
USER 1001
ENTRYPOINT ["python", "/opt/sim/entry.py"]
