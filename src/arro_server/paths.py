# src/arro_server/paths.py
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent

DATA_DIR = ROOT_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "data_raw"

CORPUS_EMBS_DIR = DATA_RAW_DIR / "corpus_embs"
NOMIC_RAW_DIR = CORPUS_EMBS_DIR / "nomic_embs_raw"
QUERY_EMBS_DIR = DATA_RAW_DIR / "query_embs"

# Source files
DATASET_JSON_PATH = DATA_DIR / "dataset.json"

# Ensure essential directories exist when this module is imported
for d in [DATA_DIR, DATA_RAW_DIR, CORPUS_EMBS_DIR, NOMIC_RAW_DIR, QUERY_EMBS_DIR]:
    d.mkdir(parents=True, exist_ok=True)