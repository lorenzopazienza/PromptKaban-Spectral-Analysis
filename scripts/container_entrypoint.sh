#!/usr/bin/env bash
# Container entrypoint for arro-server.
#
# Ensures the PromptSearchEngine has a usable embedding artefact before the
# FastAPI app boots.  The engine's resolution order is:
#   1. ${ARRO_SERVER_PROMPT_DATA_DIR}/nomic_embs/embeddings_nomic_structured_${DIM}d_raw.npy
#   2. <repo_root>/embeddings_nomic_structured_${DIM}d_raw.zarr
#   3. ${ARRO_SERVER_PROMPT_DATA_DIR}/embeddings_nomic_structured_${DIM}d_raw.zarr
#
# This script honours that order:
#   * If a .npy file is present in ${PROMPT_DATA_DIR}/nomic_embs/ we leave it
#     alone — the engine loads it directly.
#   * Otherwise, if a .npy is mounted at the top of ${PROMPT_DATA_DIR} (or
#     somewhere obvious), we convert it to .zarr via
#     scripts/convert_npy_to_zzarr.py so the engine's Zarr fallback succeeds.
#   * If neither .npy nor .zarr is reachable, we log a warning and start the
#     server anyway — /api/prompts/* will return 503, every other route works.
#
# Container images themselves never ship embeddings (they are large and
# regenerated locally by scripts/nomic_corpus_embs.py).  See data/README.md.

set -euo pipefail

DIM="${ARRO_SERVER_EMB_DIM:-768}"
PROMPT_DATA_DIR="${ARRO_SERVER_PROMPT_DATA_DIR:-/app/data}"
REPO_ROOT="/app"
ZARR_NAME="embeddings_nomic_structured_${DIM}d_raw.zarr"
NPY_NAME="embeddings_nomic_structured_${DIM}d_raw.npy"

log() { printf '[entrypoint] %s\n' "$*"; }

mkdir -p "${PROMPT_DATA_DIR}/nomic_embs"

# Path 1: .npy already present in the canonical sub-dir — nothing to do.
if [[ -f "${PROMPT_DATA_DIR}/nomic_embs/${NPY_NAME}" ]]; then
    log "Found ${PROMPT_DATA_DIR}/nomic_embs/${NPY_NAME}; PromptSearchEngine will load .npy directly."
    exec python -m arro_server
fi

# Path 2: .zarr already exists at repo root or in the data dir.
for candidate in "${REPO_ROOT}/${ZARR_NAME}" "${PROMPT_DATA_DIR}/${ZARR_NAME}"; do
    if [[ -d "${candidate}" ]]; then
        log "Found existing Zarr at ${candidate}; using it via the engine's fallback."
        exec python -m arro_server
    fi
done

# Path 3: .npy present somewhere recognisable — convert it to .zarr at repo root.
for npy_candidate in \
        "${PROMPT_DATA_DIR}/${NPY_NAME}" \
        "${PROMPT_DATA_DIR}/data_raw/corpus_embs/nomic_embs_raw/${NPY_NAME}" \
        "${REPO_ROOT}/${NPY_NAME}"; do
    if [[ -f "${npy_candidate}" ]]; then
        log "Converting ${npy_candidate} -> ${REPO_ROOT}/${ZARR_NAME}"
        python "${REPO_ROOT}/scripts/convert_npy_to_zzarr.py" \
            "${npy_candidate}" \
            "${REPO_ROOT}/${ZARR_NAME}"
        log "Conversion complete."
        exec python -m arro_server
    fi
done

# Path 4: nothing to load — boot the server in degraded mode.
log "WARNING: no embedding artefact found under ${PROMPT_DATA_DIR} or ${REPO_ROOT}."
log "         /api/prompts/* will return 503 until you mount one of:"
log "           - ${PROMPT_DATA_DIR}/nomic_embs/${NPY_NAME} (+ _ids.npy)"
log "           - ${REPO_ROOT}/${ZARR_NAME}"
log "         Regenerate locally via:  python scripts/nomic_corpus_embs.py --dims ${DIM}"
log "         Then re-run with:        -v \$(pwd)/data:${PROMPT_DATA_DIR}"
exec python -m arro_server
