# PromptKaban spectral search engine

Semantic search over a corpus of 20,000 AI prompts that blends cosine similarity with spectral scores from a graph Laplacian (ArrowSpace), served through a FastAPI backend with a lightweight web UI.

Group project, Artificial Intelligence Techniques (Prof. Alessio Martino), Luiss Guido Carli University, Rome, academic year 2025/2026, on a case provided by the partner company LEAF. The full write-up is in [`report/technical_report.pdf`](report/technical_report.pdf) ([Markdown version](report/report.md)).

**Team:** Tommaso Moriondo, Lorenzo Pazienza, and Eleonora Raimondo

## What it does

- Embeds prompts with [nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) and stores them as Zarr v3 arrays.
- Builds an ArrowSpace graph-Laplacian index over the embedding space, with graph parameters chosen by Bayesian optimization.
- Ranks candidates by a blend of cosine similarity and spectral (Rayleigh energy) scores, then reranks them with Maximal Marginal Relevance and an engagement-based salience signal.
- Exposes the pipeline through a REST API and a browser UI with spectral diagnostics (eigenvalue distribution, Fiedler value, 2D manifold view).

## Main result

In the embedding ablation (scripts in `scripts/embeddings_ablation/`, results in `benchmark_output/`), Nomic embeddings truncated to 256 dimensions gave the highest Taumode NDCG@25 (about 0.86, measured against the cosine ranking) and the shortest index build time, while the 768-dimensional version scored about 0.55. The final system therefore uses 256 dimensions. See Section 3 of the report for the full comparison and its limitations.

## Data

The PromptKaban corpus belongs to LEAF and is **not** included in this repository. To run the pipeline, place your own `dataset.json` in `data/` (and, for the container, `db.json` in `notebooks/`), following the layout described below.

---

## 🚀 Quick Start (Fresh Clone)

```bash
# 1. Clone the repository
git clone https://github.com/lorenzopazienza/PromptKaban-Spectral-Analysis.git
cd PromptKaban-Spectral-Analysis

# 2. Create virtualenv and install all dependencies
uv venv
uv sync --extra full
# Note: For CPU-only torch (saves ~1.5 GB), use:
# uv sync --extra full --extra-index-url https://download.pytorch.org/whl/cpu

# 3. Configure environment
cp .env.example .env

# 4. Add the dataset (not included, see "Data" above)
mkdir -p data
# Copy your dataset.json into ./data/
```

---

## 🛠️ Core Workflows

Choose the workflow that matches your current goal.

### Workflow A: Run the Notebook Demo

This will generate the necessary embeddings and launch the Jupyter environment to explore the search engine interactively.

```bash
# 1. Generate corpus embeddings
uv run scripts/nomic_corpus_embs.py 

# 2. Generate query embeddings
# NOTE: This loads pplx-embed (gated HF model): ensure you run `huggingface-cli login` first
uv run scripts/generate_query_embeddings.py

# 3. Launch the notebook
uv run jupyter notebook notebooks/search_engine_demo.ipynb

```

### Workflow B: Run the Web App / Docker Demo

This builds the necessary `.zarr` artifacts and spins up the FastAPI server and UI via Docker.

```bash
# 1. Generate the Zarr files required for the container
uv run scripts/convert_npy_to_zzarr.py data/data_raw/corpus_embs/nomic_embs_raw/embeddings_nomic_structured_256d_raw.npy

# 2. Build and run the containers
docker compose up --build  # the first build takes about 15 minutes

http://localhost:8000/ui #for front end

```

Once running, access the services here:

* **API Root:** `http://localhost:8000/`
* **Web UI (LEAF Kaban):** `http://localhost:8000/ui/`
* **Swagger Docs:** `http://localhost:8000/docs`

### Workflow C: Run Embeddings Evaluation (Ablation)

Run these scripts to generate the ablation embeddings and evaluate their performance within the ArrowSpace index.

```bash
# 1. Generate all variant embeddings
uv run scripts/embeddings_ablation/embs/get_embeddings_01.py
uv run scripts/embeddings_ablation/embs/get_embeddings_02.py
uv run scripts/embeddings_ablation/embs/get_embeddings_05.py
uv run scripts/embeddings_ablation/embs/get_embeddings_06.py --variant all
uv run scripts/embeddings_ablation/embs/get_embeddings_nomic.py
# 2. Run the evaluation tests 
# NOTE: Must be run from the repository root
uv run scripts/embeddings_ablation/embeddings_val/eval_embeddings_arrowspace.py

```

Outputs will be saved directly to the `benchmark_output/` directory.

---

## 📦 Install Options

If you aren't using the full Quick Start setup, you can install specific modules:

```bash
# API server only (no NL embedding, no notebook deps)
uv pip install -e .

# + NL search layer (sentence-transformers + torch)
uv pip install -e '.[nlp]'

# + Jupyter / demo notebook dependencies
uv pip install -e '.[notebook]'

# + dev / test toolchain
uv pip install -e '.[dev]'

# Everything at once
uv pip install -e '.[full]'

```

> **Before building the wheel** (`hatch build` / `pip install -e .`) make sure
> the `frontend/` directory exists: hatchling raises `FileNotFoundError`
> otherwise: `mkdir -p frontend`

---

## 📂 Project Layout

```text
src/arro_server/
  app.py                  # FastAPI application factory + lifespan warmup
  settings.py             # pydantic-settings configuration
  slicing.py              # numpy-style slice/window parsing
  errors.py               # HTTPException subclasses
  arrowspace_adapter.py   # pyarrowspace + sidecar JSON adapters
  search_engine.py        # PromptSearchEngine (ArrowSpace + MMR + salience)
  embedder.py             # EmbedderService (nomic-embed-text-v1.5)
  storage/
    base.py               # StorageBackend protocol
    zarr_fs.py            # filesystem Zarr v3 backend
    registry.py           # multi-backend multiplexer
  api/
    routes.py             # /api/* endpoints
    schemas.py            # Pydantic request/response models
    serializers.py        # ndarray -> JSON helpers
frontend/                 # vanilla HTML/CSS/JS viewer (create dir if missing)
notebooks/                # search_engine_demo.ipynb + tuner results
tests/                    # pytest suite
scripts/                  # Generation, conversion, and evaluation scripts
Containerfile
compose.yaml

```

---

## 🌐 Endpoints

All routes live under `/api`. Dataset IDs use `<root_label>/<path>`.

### Dataset (Zarr) routes

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness + optional dep status + engine readiness |
| `GET` | `/api/datasets` | List discovered datasets |
| `GET` | `/api/datasets/{id}/metadata` | Shape, dtype, chunks, attrs |
| `GET` | `/api/datasets/{id}/data?offset=0&limit=100` | Row-window over leading axis |
| `GET` | `/api/datasets/{id}/slice?spec=0:10,2:5` | NumPy-style multi-axis slice |
| `GET` | `/api/datasets/{id}/manifold` | ArrowSpace manifold JSON |
| `GET` | `/api/datasets/{id}/stats` | Basic + ArrowSpace statistics |
| `GET` | `/api/datasets/{id}/search?q=...` | Keyword search (sidecar or pyarrowspace) |
| `POST` | `/api/datasets/{id}/index` | Build ArrowSpace graph-Laplacian index |
| `GET` | `/api/datasets/{id}/lambdas` | Eigenvalue distribution |
| `GET` | `/api/datasets/{id}/graph_laplacian` | Graph-Laplacian metadata |
| `GET` | `/api/datasets/{id}/items` | All indexed items |
| `GET` | `/api/datasets/{id}/items/{n}` | Single indexed item |
| `POST` | `/api/datasets/{id}/search` | Spectral vector search |
| `POST` | `/api/datasets/{id}/search/energy` | Energy vector search |
| `POST` | `/api/datasets/{id}/search/hybrid` | Hybrid (spectral + linear) search |
| `POST` | `/api/datasets/{id}/search/linear` | Linear sorted search |
| `POST` | `/api/datasets/{id}/search/batch` | Batch spectral search |
| `GET` | `/api/datasets/{id}/spot/motives/eigen` | Eigen motives |
| `GET` | `/api/datasets/{id}/spot/motives/energy` | Energy motives |
| `GET` | `/api/datasets/{id}/spot/subgraphs/centroids` | Subgraph centroids |
| `GET` | `/api/datasets/{id}/spot/subgraphs/motives` | Subgraph motives |

### LEAF Kaban: Prompt search routes

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/api/prompts/health` | Engine + embedder readiness |
| `GET` | `/api/prompts/warm` | Confirm index is hot; returns index stats |
| `GET` | `/api/prompts/lambdas` | Eigenvalue distribution for prompt corpus |
| `GET` | `/api/prompts/graph_laplacian` | Graph-Laplacian metadata for prompt corpus |
| `GET` | `/api/prompts/audit` | Degree stats + Fiedler value + PCA 2D scatter |
| `POST` | `/api/prompts/search` | Semantic search: caller supplies 768-d vector |
| `POST` | `/api/prompts/nl_search` | **Primary frontend endpoint**: plain-text query, server embeds it |

#### `POST /api/prompts/nl_search`: example

```bash
curl -X POST http://localhost:8000/api/prompts/nl_search \
  -H 'Content-Type: application/json' \
  -d '{"query": "write a Python function that sorts a list", "k": 5}'

```

```json
{
  "query": "write a Python function that sorts a list",
  "k": 5,
  "tau": 0.75,
  "lam": 0.7,
  "result_count": 5,
  "results": [
    {
      "id": "pk_00042",
      "title": "Python sorting helper",
      "content": "Write a Python function that ...",
      "tags": ["python", "sorting"],
      "score": 0.912,
      "salience": 0.741,
      "tau": 0.75
    }
  ]
}

```

#### `POST /api/prompts/search`: request body

```json
{
  "vector": [0.012, -0.034], 
  "k": 10,       
  "tau": 0.75,   
  "alpha": 0.6,  
  "lam": 0.7     
}

```

---

## ⚙️ Configuration

All variables are prefixed `ARRO_SERVER_` and can also be set in a `.env` file.

| Variable | Default | Notes |
| --- | --- | --- |
| `ARRO_SERVER_DATA_ROOTS` | `[]` | Comma-separated `path` or `label=path` entries |
| `ARRO_SERVER_PROMPT_DATA_DIR` | (none) | Directory containing `dataset.json` and `nomic_embs/`. **Required for LEAF Kaban.** |
| `ARRO_SERVER_FRONTEND_DIR` | `None` | Explicit path to the `frontend/` directory. Required in Docker deployments. |
| `ARRO_SERVER_EMBEDDER_MODEL` | `nomic-ai/nomic-embed-text-v1.5` | HuggingFace model ID used by the `EmbedderService`. |
| `ARRO_SERVER_INDEX_STORE` | `./arrowspace_index` | Directory where graph-Laplacian Zarr arrays are persisted. |
| `ARRO_SERVER_CORS_ORIGINS` | `*` | Comma-separated allowed origins. Set explicitly in production. |
| `ARRO_SERVER_DEFAULT_WINDOW` | `100` | Default `/data` page size |
| `ARRO_SERVER_MAX_WINDOW` | `10000` | Hard cap on per-request elements |
| `ARRO_SERVER_SERVE_FRONTEND` | `true` | Mount `frontend/` at `/ui` |
| `ARRO_SERVER_HOST` | `0.0.0.0` | Uvicorn bind host |
| `ARRO_SERVER_PORT` | `8000` | Uvicorn bind port |
| `ARRO_SERVER_RELOAD` | `false` | Uvicorn hot-reload (dev only) |

See `.env.example` for a ready-to-copy template.

---

## 🧩 ArrowSpace Integration

`arrowspace_adapter.py` picks the best backend at runtime:

1. **`pyarrowspace`** if importable (preferred).
2. **Sidecar JSON** under `<dataset>/_arrowspace/` (`manifold.json`, `stats.json`, `index.json`): works without the package.

The sidecar layout means a dataset can advertise ArrowSpace metadata even when the Python package is unavailable.

---

## 🧠 LEAF Kaban: How it Works

```text
User NL query
     │
     ▼
EmbedderService          (nomic-embed-text-v1.5 via sentence-transformers)
     │  768-d float64 vector
     ▼
PromptSearchEngine
  ├─ ArrowSpace spectral search   (graph-Laplacian tau-mode)
  │    returns top-3k candidates with cosine scores
  └─ MMR reranker                 (diversity + salience boost)
       salience = f(upvotes, likes, author_reputation, views)
       returns top-k final results
     │
     ▼
PromptSearchResponse     (typed Pydantic, score/salience/tau per result)

```

**Startup warmup:** both `EmbedderService` and `PromptSearchEngine` are initialised at server startup inside the FastAPI lifespan. If `ARRO_SERVER_PROMPT_DATA_DIR` is not set, the server still boots: prompt routes return `503` until configured.

---

## 🏗️ Extending & Limitations

* **New storage backends** (S3/GCS, Parquet, Iceberg): implement `storage.base.StorageBackend` and register in `storage.registry.get_registry()`.
* **Larger payloads**: add Arrow IPC / Parquet response branches in `api/serializers.py` and a content-type negotiator in `api/routes.py`.
* **Auth**: add a `Depends` guard on every route or wrap the router in middleware. The scaffold is deliberately auth-free.
* **Data responses** are JSON previews: fine for windowed spreadsheet browsing, unsuitable for very wide rows or huge slices. Element budget is enforced via `ARRO_SERVER_MAX_WINDOW`.
* The sidecar keyword search is a naive substring match. Use `/api/prompts/nl_search` for semantic search over the prompt corpus.

---

## 🧪 Tests & Linting

```bash
# Tests
pytest -q

# Pre-commit / Linting
uv run pre-commit install
uv run pre-commit run --all-files

```

Every `git commit` runs `ruff check --fix` then `ruff format`. Settings live in `[tool.ruff]` inside `pyproject.toml`.
