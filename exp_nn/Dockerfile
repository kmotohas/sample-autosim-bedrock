FROM --platform=linux/amd64 python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.9.21 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv PATH="/opt/venv/bin:$PATH" NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /app
COPY exp_nn/pyproject.toml exp_nn/uv.lock ./
RUN uv sync --frozen --no-dev && /opt/venv/bin/python -c "import torch; assert torch.version.cuda is not None" && useradd --uid 1001 --create-home runner
COPY exp_nn/*.py exp/timing_protocol.py ./
USER 1001
ENTRYPOINT ["python", "entry.py"]
