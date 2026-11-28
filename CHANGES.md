# CHANGES

This file documents all modifications made to the upstream
[`Genefold/arro-server`](https://github.com/Genefold/arro-server)
as required by the Apache License 2.0, Section 4(b).

Original work: Copyright 2026 GENEFOLD AI LTD, licensed under Apache-2.0.
This derivative work: PromptKaban spectral search engine, developed as a LUISS group project.

---

## v0.1.1 — 2026-05-15

### Bug fixes & reproducibility improvements

| File | Change |
|---|---|
| `Containerfile` | Fixed broken `COPY embeddings_nomic_structured_768d_raw.zarr` (the file had been deleted from the repo). The builder stage now accepts either (a) a pre-built `.zarr` directory or (b) the raw `.npy` file, converting it on the fly via `scripts/convert_npy_to_zzarr.py`. Prompt search gracefully degrades to 503 if neither is present. |
| `src/arro_server/settings.py` | Added `arrowspace_seed: int = 42` setting. Controls the seed passed to `ArrowSpaceBuilder.with_seed()` at index-build time. Set `ARRO_SERVER_ARROWSPACE_SEED=-1` to restore non-deterministic behaviour. |
| `src/arro_server/search_engine.py` | `PromptSearchEngine.__init__` now reads `Settings.arrowspace_seed` and calls `.with_seed()` on the builder, making the graph-Laplacian structure reproducible across server restarts and consistent with the eval script (which already used `.with_seed(42)`). |
| `.env.example` | Documented `ARRO_SERVER_ARROWSPACE_SEED=42`. |
| `scripts/embeddings_ablation/embeddings_val/eval_embeddings_arrowspace.py` | Fixed `MODEL_CONFIGS`: removed duplicate `'emb_v1'` key (Python silently kept only the last definition) and replaced the stale `'emb_v3'` key with `'emb_v2'` to match `CORPUS_FILES` and `get_embeddings_06.py`. Added a startup assertion that raises `KeyError` if any `CORPUS_FILES` key is missing from `MODEL_CONFIGS`, preventing silent skips. |
| `data/README.md` | New file. Documents the full `data/` directory layout and step-by-step instructions to regenerate every corpus embedding from scratch (process_json → nomic_corpus_embs → get_embeddings_06 → convert_npy_to_zzarr). |
| `data/*/.gitkeep` | New files. Track the empty `data/` subdirectory skeleton so cloners get the correct folder structure without any binary artefacts. |
| `.gitignore` | Added `!data/README.md` and `!data/**/.gitkeep` negation rules so the skeleton files above survive the broad `data/` ignore pattern. |

---

## v0.1.0 — 2026-05-12

### New files (not present in upstream)

| File | Description |
|---|---|
| `src/arro_server/search_engine.py` | `PromptSearchEngine` singleton — ArrowSpace-backed semantic search over the LEAF prompt corpus using MMR re-ranking and saliency weighting |
| `src/arro_server/embedder.py` | `EmbedderService` singleton — lazy-loaded `nomic-embed-text-v1.5` sentence-transformer for natural-language query embedding |
| `frontend/app.js` | Vanilla-JS single-page frontend: dataset explorer, manifold canvas, tensor viewer, hybrid search UI |
| `frontend/index.html` | HTML shell for the frontend |
| `frontend/styles.css` | CSS stylesheet for the frontend |
| `CHANGES.md` | This file (Apache-2.0 §4(b) modification record) |

### Modified files (relative to upstream `Genefold/arro-server`)

| File | Changes |
|---|---|
| `src/arro_server/settings.py` | Added `prompt_data_dir` and `embedder_model` settings fields for LEAF Kaban data path and HuggingFace model configuration |
| `src/arro_server/api/routes.py` | Added `/api/prompts/*` route group: `health`, `warm`, `lambdas`, `graph_laplacian`, `audit`, `search` (vector), `nl_search` (natural-language); updated `/api/health` to report `prompt_engine_ready` and `embedder_ready` |
| `src/arro_server/api/schemas.py` | Added `PromptSearchRequest`, `NLSearchRequest`, `PromptSearchResponse`, `PromptSearchResult` Pydantic models |
| `pyproject.toml` | Added optional `[nlp]` dependency group (`sentence-transformers`, `torch`); bumped version to `0.1.0` |
| `.gitignore` | Added entries for `**/.DS_Store`, `*.zarr/`, `_arrowspace_index/`, `arrowspace_index/`; refined `data/` rules to track the directory skeleton + README while ignoring binary artefacts |

## v0.1.1 — 2026-05-15 (reproducibility patch)

Reproducibility patch.

### New files

| File | Description |
|---|---|
| `data/README.md` | Documents the canonical `data/` layout, every script's output location, and the end-to-end reproduction recipe for both the server demo and the embedding ablation benchmark |
| `scripts/container_entrypoint.sh` | Container entrypoint that resolves the embedding artefact at start-up: prefers a mounted `.npy`, falls back to `.zarr`, transparently converts `.npy` → `.zarr` via `scripts/convert_npy_to_zzarr.py` when needed, and degrades gracefully when neither is present |

### Modified files

| File | Changes |
|---|---|
| `Containerfile` | Removed the broken `COPY embeddings_nomic_structured_768d_raw.zarr` (the file had been deleted from the repo, causing the build to fail). Added `COPY scripts ./scripts` and `COPY data ./data` so the entrypoint and the documented layout are present in the image. Set `ENTRYPOINT` to the new entrypoint script. Exported `ARRO_SERVER_BUILD_SEED=42` and `ARRO_SERVER_EMB_DIM=768` so production builds are deterministic |
| `src/arro_server/search_engine.py` | Added `DEFAULT_BUILD_SEED = 42` and `_resolve_build_seed()`; `PromptSearchEngine.__init__` now calls `ArrowSpaceBuilder.with_seed(seed)` by default, matching `eval_embeddings_arrowspace.py`. Seed is overridable via `ARRO_SERVER_BUILD_SEED` (int, or `none` to disable) |
| `scripts/embeddings_ablation/embeddings_val/eval_embeddings_arrowspace.py` | Fixed `emb_v2` silent skip: removed duplicate `emb_v1` entry, added the missing `emb_v2` config (and removed the orphan `emb_v3` that had no corpus file). Added an import-time `CORPUS_FILES ↔ MODEL_CONFIGS` consistency check that fails loudly instead of skipping unknown keys |
| `.gitignore` | Tracks `data/README.md` and `.gitkeep` markers so the layout is visible on a fresh clone while keeping every `.npy` / `.zarr` artefact ignored |
