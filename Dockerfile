# Beyond the Canopy — Ooty Hacks 2026, Mission 02
#
# Targets
#   runtime  (default)  full platform: FastAPI + the built React dashboard
#   ghost               slim image for the 12th-hour bonus mission, tabular only
#
# `runtime` is deliberately the LAST stage: a build with no --target builds the final stage, so
# reordering these would silently change what `docker build .` produces.
#
# Build and run the full platform (starts in fixtures/stub mode, needs no data or weights):
#   docker build -t ooty .
#   docker run --rm -p 8000:8000 ooty            # http://localhost:8000
#
# With real gold data and model weights mounted from the host:
#   docker run --rm -p 8000:8000 \
#     -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" \
#     -e OOTY_API_MODE=gold -e OOTY_MODELS=real ooty
#
# Ghost Population only — small, fast, no ML stack ("core processing must function offline"):
#   docker build --target ghost -t ooty-ghost .
#   docker run --rm -v "$PWD/hackathon_data:/data:ro" -v "$PWD/out:/out" ooty-ghost \
#     python -m ooty_ml ghost --data /data/PS2_THE_GHOST_POPULATION_Datasets_Final --out /out
#
# Python is pinned to 3.12: bioacoustics-model-zoo requires >=3.11,<3.14, and because pip
# resolves all-or-nothing a single incompatible pin aborts the entire install.


# ---------------------------------------------------------------- 1. build the dashboard
FROM node:24-bookworm-slim AS web-build
WORKDIR /web

# pnpm version comes from package.json "packageManager"
RUN corepack enable
COPY frontend/web/package.json frontend/web/pnpm-lock.yaml ./
RUN corepack install && pnpm install --frozen-lockfile

COPY frontend/web/ ./
# `pnpm build` is --mode mock, which bakes the MSW service worker into the bundle: the dashboard
# then answers its own API calls from fixtures and never reaches the FastAPI server in this image,
# even with real gold data mounted. This image ships a working API, so it must be the live build.
#   --build-arg WEB_MODE=mock  -> self-contained fixture demo, no backend needed
ARG WEB_MODE=live
RUN if [ "$WEB_MODE" = "mock" ]; then pnpm build; else pnpm build:api; fi


# ---------------------------------------------------------------- 2. build the python env
# Full image (not -slim): hdbscan, pynndescent and friends compile from source.
FROM python:3.12-bookworm AS py-build

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# requirements.lock carries its own --extra-index-url for the CUDA 12.8 torch wheels.
# For a CPU-only or smaller image, build with:
#   --build-arg REQS=requirements-cpu.txt
ARG REQS=requirements.lock
COPY requirements.lock requirements-cpu.txt requirements.txt ./
RUN pip install --upgrade pip && pip install -r "$REQS"


# ---------------------------------------------------------------- 3. ghost (bonus mission)
# Deliberately does NOT install torch or any encoder. Proves the bonus mission's
# "core processing must function offline" claim and builds in a fraction of the time.
FROM python:3.12-slim-bookworm AS ghost

ENV PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

RUN pip install --no-cache-dir \
      numpy==2.5.5 \
      pandas==3.1.2 \
      scipy==1.18.1 \
      scikit-learn==1.10.0

WORKDIR /app
COPY ooty_ml/__init__.py ooty_ml/__main__.py ooty_ml/cli.py ./ooty_ml/
COPY ooty_ml/ghost/ ./ooty_ml/ghost/

RUN useradd --create-home --uid 10001 ooty && chown -R ooty:ooty /app
USER ooty

ENTRYPOINT ["python", "-m", "ooty_ml"]
CMD ["ghost", "--help"]


# ---------------------------------------------------------------- 4. runtime (default stage)
FROM python:3.12-slim-bookworm AS runtime

# ffmpeg is a BINARY dependency, not a pip package: audio decoding needs it, and without it
# 4 tests in backend/tests/audio/test_embed.py fail.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# PYTHONUTF8: read and write text as UTF-8 regardless of the container locale. Reports and
# JSON files contain non-ASCII; a legacy code page raises UnicodeEncodeError.
# OOTY_OFFLINE=1: model loaders read /app/models and never reach the network. A missing weight
# becomes a clear error instead of a container that hangs trying to download. Override with
# -e OOTY_OFFLINE=0 if you want the image to fetch weights on first run.
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/backend \
    OOTY_OFFLINE=1 \
    HF_HOME=/app/models/hf \
    TORCH_HOME=/app/models/torch

COPY --from=py-build /opt/venv /opt/venv

WORKDIR /app
COPY backend/ ./backend/
COPY ooty_ml/ ./ooty_ml/
COPY config/ ./config/
COPY Makefile pyproject.toml requirements.lock requirements.txt ./
COPY --from=web-build /web/dist ./frontend/web/dist

# data/ and models/ are git-ignored and never baked in; mount them at run time.
RUN mkdir -p data models

# Run as a non-root user. Note: backend/tests/api/test_gold_readonly.py checks that the API
# never writes to gold, which only means anything for a non-root user.
RUN useradd --create-home --uid 10001 ooty && chown -R ooty:ooty /app
USER ooty

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status==200 else 1)"

# One worker: the ML models are loaded once per process (RULES section 7.5).
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
