# syntax=docker/dockerfile:1.6
#
# LEAF Prompt-Kaban POC container.
#
# Multi-stage build:
#   1. `builder` — installs Python + native build deps (gcc, cargo) and resolves
#      all wheels into a virtualenv. arrowspace requires a Rust toolchain;
#      pytrec-eval-terrier and a few transitives require a C compiler.
#   2. `runtime` — slim image that copies the prepared virtualenv. Smaller and
#      no toolchain leaks into the final image.
#
# Build args:
#   INSTALL_NLP=1  Install the [nlp] extra (sentence-transformers + CPU torch).
#                  Default: 1 (NL search works out of the box).
#   INSTALL_NOTEBOOK=0  Install [notebook] extras. Default: 0 (server only).
#
# The torch wheels are pulled from the CPU index so we don't drag in ~1.5GB
# of CUDA runtime that the POC doesn't use.
#
# DEMO CORPUS EMBEDDING
# ---------------------
# The container bundles a Zarr copy of the 256-d nomic corpus embeddings so
# /api/prompts/* works out of the box without a separate volume mount.
#
# The .zarr directory is NOT committed to git (it is ~160 MB of binary data).
# You must generate it locally before building the image:
#
#   uv run scripts/convert_npy_to_zzarr.py \
#       data/nomic_embs/embeddings_nomic_structured_256d_raw.npy \
#       embeddings_nomic_structured_256d_raw.zarr
#
# See data/README.md for the full corpus regeneration guide.
# If the .zarr file is absent, the build will fail at the COPY step below
# with a clear error — regenerate it using the command above.

ARG PYTHON_VERSION=3.12

# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — builder
# ─────────────────────────────────────────────────────────────────────────────
FROM docker.io/library/python:${PYTHON_VERSION}-slim AS builder

ARG INSTALL_NLP=1
ARG INSTALL_NOTEBOOK=0

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore \
    CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    PATH=/usr/local/cargo/bin:/opt/venv/bin:$PATH

# Build toolchain:
#   - build-essential / gcc: pytrec-eval-terrier C extension, scientific wheels
#     compiled from source on non-amd64 archs.
#   - cargo + rustc: arrowspace (maturin/pyo3) — pip's puccinialin fallback
#     fails when `cc` is absent, so we install the toolchain explicitly.
#   - curl, ca-certificates: rustup bootstrap.
#   - pkg-config, libssl-dev: a few transitive Rust crates link OpenSSL.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        g++ \
        curl \
        ca-certificates \
        pkg-config \
        libssl-dev \
        git \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --profile minimal --default-toolchain stable \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Create the runtime virtualenv up-front so every pip install lands in it
# and we can copy a single tree into the runtime stage.
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip setuptools wheel

# Copy build inputs. hatchling needs README, LICENSE, and the frontend/ dir
# (declared as shared-data); src/ is the package itself.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY frontend ./frontend
COPY scripts ./scripts

# Install dependencies.
#   - Use the PyTorch CPU index for torch wheels so we don't pull 1.5GB of
#     CUDA libraries the POC will never load.
#   - Compose the extras list from build args.
RUN set -eux; \
    EXTRAS="zarr,arrow,dev"; \
    if [ "${INSTALL_NLP}" = "1" ]; then EXTRAS="${EXTRAS},nlp"; fi; \
    if [ "${INSTALL_NOTEBOOK}" = "1" ]; then EXTRAS="${EXTRAS},notebook"; fi; \
    /opt/venv/bin/pip install \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        ".[${EXTRAS}]"

# ── Demo corpus embedding ────────────────────────────────────────────────────
# Copy whichever form of the corpus embedding is available on the build host:
#   Option A (preferred): a pre-built .zarr directory (fast, no conversion needed).
#   Option B: the raw .npy file — the builder converts it to Zarr on the fly.
#
# The COPY instructions below use the optional `--chown` flag that is a no-op
# when the source is absent, allowing the image to build without the corpus
# (prompt routes will return 503 until a volume with embeddings is mounted).
#
# To prepare the corpus before building, run from the repo root:
#   Option A:  uv run scripts/convert_npy_to_zzarr.py \
#                  data/nomic_embs/embeddings_nomic_structured_256d_raw.npy \
#                  embeddings_nomic_structured_256d_raw.zarr
#   Option B:  (just have the .npy in place; the RUN step below handles conversion)
COPY data/nomic_embs/embeddings_nomic_structured_256d_raw.npy* /tmp/corpus_npy/

# If the .npy was supplied (Option B), convert it to Zarr now.
# If neither .npy nor .zarr is available the conversion is skipped and the
# server will boot without prompt-search support (503 on /api/prompts/*).
RUN set -eux; \
    if [ -f /tmp/corpus_npy/embeddings_nomic_structured_256d_raw.npy ]; then \
        echo "Converting .npy corpus to Zarr..."; \
        /opt/venv/bin/python scripts/convert_npy_to_zzarr.py \
            /tmp/corpus_npy/embeddings_nomic_structured_256d_raw.npy \
            /app_build/embeddings_nomic_structured_256d_raw.zarr; \
    else \
        echo "No .npy corpus found — skipping conversion (prompt search will be unavailable)."; \
        mkdir -p /app_build; \
    fi

# Copy the pre-built Zarr from the build host if available (takes priority over
# the conversion result, because Option A is faster and should be used when
# the .zarr already exists locally).
# FIX: Explicitly target the directory name so Docker doesn't flatten the contents.
COPY embeddings_nomic_structured_256d_raw.zarr* /app_build_zarr/embeddings_nomic_structured_256d_raw.zarr/

# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — runtime
# ─────────────────────────────────────────────────────────────────────────────
FROM docker.io/library/python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH=/opt/venv/bin:$PATH \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp1 is needed by sklearn/torch OpenMP backends at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Bring the populated virtualenv across.
COPY --from=builder /opt/venv /opt/venv

# Application files.
#
# Reproducibility — two complementary mechanisms for the corpus embedding:
#   • Build-time: the builder stage above accepts either a .npy or a pre-built
#     .zarr from the build host and stages the result at /app_build* so the
#     runtime image ships with embeddings whenever the build host has them.
#   • Run-time:   scripts/container_entrypoint.sh inspects /app/data on every
#     start and converts any .npy mounted by the user (via -v) into Zarr,
#     providing defense-in-depth for the case where the image was built on a
#     machine without the corpus.  See data/README.md for the full layout.
#
# If neither path yields a Zarr the server still boots and every non-prompt
# route works; /api/prompts/* returns 503 until embeddings become available.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY frontend ./frontend
COPY scripts ./scripts
# notebooks/db.json (the PromptKaban corpus provided by LEAF) is NOT included in
# this repository: place it in notebooks/ before building.
# notebooks/db.json provides the prompt text + id alignment that the engine
# uses to populate salience metadata when dataset.json is absent.  Without it,
# PromptSearchEngine's dataset fallback raises FileNotFoundError and the
# /api/prompts/* routes never start.
COPY notebooks/db.json ./notebooks/db.json
# data/ ships only the layout README + .gitkeep markers; binary artefacts are
# expected to be mounted at runtime.  Keeping the skeleton here documents the
# expected paths even in a fresh container.
COPY data ./data

# Install zarr at the runtime stage too — the entrypoint's npy→zarr conversion
# uses it directly (independent of the [zarr] extra installed in the builder).
# numpy is already present transitively but listed for clarity.
# This is a no-op when the builder venv already ships them.
RUN /opt/venv/bin/pip install --no-deps --quiet "zarr>=3.0" "numpy" || true

# ── Demo corpus embedding ────────────────────────────────────────────────────
# Pull the Zarr corpus from the builder stage.  The builder either:
#   • converted a .npy file to Zarr   (Option B, /app_build/)
#   • received a pre-built .zarr dir  (Option A, /app_build_zarr/)
# We copy both possible locations; whichever directory was populated will
# land at /app/embeddings_nomic_structured_256d_raw.zarr in the runtime image.
# If neither exists the COPY is a no-op and the runtime entrypoint will try
# to materialise the .zarr from a mounted .npy on container start.
COPY --from=builder /app_build/embeddings_nomic_structured_256d_raw.zarr* \
     ./embeddings_nomic_structured_256d_raw.zarr/
COPY --from=builder /app_build_zarr/embeddings_nomic_structured_256d_raw.zarr* \
     ./embeddings_nomic_structured_256d_raw.zarr/

# PromptSearchEngine looks for nomic_embs/*.npy inside ARRO_SERVER_PROMPT_DATA_DIR
# first, then transparently falls back to the .zarr at the repo root above.
# .cache/huggingface is pre-created so the named volume mounted at this path
# inherits appuser ownership on first up; otherwise the volume would be owned
# by root and EmbedderService would log "Permission denied" on warm-up.
RUN mkdir -p /app/data/nomic_embs /app/.cache/huggingface \
    && chmod +x /app/scripts/container_entrypoint.sh

# Drop to a non-root user.
RUN adduser --disabled-password --gecos "" appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

ENV ARRO_SERVER_HOST=0.0.0.0 \
    ARRO_SERVER_PORT=8000 \
    ARRO_SERVER_SERVE_FRONTEND=true \
    ARRO_SERVER_PROMPT_DATA_DIR=/app/data \
    ARRO_SERVER_INDEX_STORE=/app/arrowspace_index \
    ARRO_SERVER_MAX_WINDOW=25000 \
    ARRO_SERVER_EMB_DIM=256 \
    ARRO_SERVER_ARROWSPACE_SEED=42 \
    HF_HOME=/app/.cache/huggingface

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0) if urllib.request.urlopen('http://localhost:8000/api/health', timeout=3).status==200 else sys.exit(1)" \
    || exit 1

ENTRYPOINT ["/app/scripts/container_entrypoint.sh"]