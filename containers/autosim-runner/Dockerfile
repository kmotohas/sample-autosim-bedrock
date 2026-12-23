# AutoSim + Claude Code (Amazon Bedrock) runner. Build context: repository root.
FROM public.ecr.aws/docker/library/node:22-bookworm-slim
ARG AUTOSIM_VERSION=0.1.1
ARG CLAUDE_CODE_VERSION=2.1.337
ARG CODEX_VERSION=0.175.0
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates bubblewrap ripgrep procps libseccomp2 \
 && rm -rf /var/lib/apt/lists/* \
 && npm install -g --no-fund --no-audit @sakana-ai/autosim@${AUTOSIM_VERSION} @anthropic-ai/claude-code@${CLAUDE_CODE_VERSION} @openai/codex@${CODEX_VERSION} \
 && npm cache clean --force \
 && useradd --uid 1001 --create-home --shell /bin/bash autosim
ENV HOME=/home/autosim UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_LINK_MODE=copy PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/sim-venv
# Tools for the runner itself (dataset assembly, S3 I/O).
WORKDIR /opt/sim
COPY sim/pyproject.toml sim/uv.lock ./
RUN uv python install 3.12 && uv sync --frozen --no-dev --no-install-project
COPY sim/cfd ./cfd
COPY containers/autosim-runner/requirements.txt containers/autosim-runner/runner.py ./
COPY containers/autosim-runner/runner_v2.py exp_autosim/build_app.py exp_autosim/metric.py exp_autosim/predict.py exp_autosim/predict_job.py ./
COPY exp/timing_protocol.py ./
RUN uv pip install --python /opt/sim-venv/bin/python --no-cache -r requirements.txt \
 && mkdir -p /work && chown -R autosim /opt/uv-python /work /home/autosim
USER 1001
# AutoSim evaluator Python environment (recorded under ~/.config/autosim).
RUN autosim setup --python 3.12 --installer uv --json && (autosim doctor --json || true)
COPY --chown=1001 containers/autosim-runner/claude-settings.json /home/autosim/.claude/settings.json
WORKDIR /work
ENTRYPOINT ["/opt/sim-venv/bin/python", "/opt/sim/runner.py"]
