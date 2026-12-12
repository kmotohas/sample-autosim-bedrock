FROM --platform=linux/amd64 ghcr.io/astral-sh/uv:0.9.21 AS uv
FROM --platform=linux/amd64 python:3.12.12-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libxrender1 libgomp1 && rm -rf /var/lib/apt/lists/* && useradd -m -u 1001 runner
WORKDIR /app
COPY sim_xlb /app/sim_xlb
COPY exp/timing_protocol.py /app/exp/
COPY sim/cfd /app/sim/cfd
RUN uv sync --project sim_xlb --frozen --extra gpu --no-dev
ENV PATH="/app/sim_xlb/.venv/bin:$PATH" JAX_PLATFORMS=cuda
USER 1001
ENTRYPOINT ["python","-m","sim_xlb.entry"]
