#!/usr/bin/env python3
"""
nomic_corpus_embs.py

Reads pre-processed doc_strings (or raw JSON dataset), generates Matryoshka embeddings
using nomic-ai/nomic-embed-text-v1.5, and persists both .npy arrays and an
id-to-row index in a dedicated TinyDB registry for bullet-proof ID matching.

Outputs per requested dim (under data_raw/corpus_embs/nomic_embs_raw/):
    embeddings_nomic_structured_{dim}d_raw.npy   float32  (N, dim)
    embeddings_nomic_structured_{dim}d_ids.npy   unicode  (N,)

TinyDB registry (embeddings_registry.json):
    one record per (id, dim) → {id, dim, row_idx, npy_path}

For the notebook demo:

    python scripts/nomic_corpus_embs.py --dims 256 --output-dir data/data_raw/corpus_embs/nomic_embs_raw/
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from tinydb import Query, TinyDB

ROOT = Path(__file__).resolve().parent
while (
    not (ROOT / "data").exists() and not (ROOT / "pyproject.toml").exists() and ROOT.parent != ROOT
):
    ROOT = ROOT.parent

if not (ROOT / "data").exists():
    ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "data_raw"
CORPUS_EMBS_DIR = DATA_RAW_DIR / "corpus_embs"
NOMIC_RAW_DIR = CORPUS_EMBS_DIR / "nomic_embs_raw"


NOMIC_RAW_DIR.mkdir(parents=True, exist_ok=True)


DEFAULT_SOURCE_DB = DATA_DIR / "db.json"
if not DEFAULT_SOURCE_DB.exists() and (DATA_DIR / "dataset.json").exists():
    DEFAULT_SOURCE_DB = DATA_DIR / "dataset.json"

MODEL_ID = "nomic-ai/nomic-embed-text-v1.5"
BATCH_SIZE = 256
ALL_DIMS = [768, 512, 256]

# Prefix required by nomic-embed-text-v1.5 for document embeddings
DOC_PREFIX = "search_document: "


def clean(text: str) -> str:
    """Remove {{placeholder}} tokens, collapse whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"\{\{[^}]+\}\}", "", text)).strip()


def is_weak_title(el: dict) -> bool:
    """True when title has ≤4 words or shares no token with its own tags/category."""
    t = el["title"].lower()
    signals = el.get("tags", []) + [el.get("category", ""), el.get("subcategory", "")]
    has_signal = any(s.lower().replace("-", " ") in t for s in signals if s)
    return len(el["title"].split()) <= 4 or not has_signal


def extract_structured(el: dict) -> str:
    """
    Richest form: explicit field labels + full content.
    Named fields (Title:, Category:, Tags:) guide nomic attention to distribute
    semantic load evenly across ALL Matryoshka bands.
    Primary fix for Type-A failures (branding, coaching, communication, audit):
    engine is completely blind — needs every contextual signal available.
    """
    title  = el["title"].strip()
    tags   = ", ".join(el.get("tags", []))
    body   = clean(el["content"])
    cat    = el.get("category", "General")
    subcat = el.get("subcategory", "")
    diff   = el.get("difficulty", "general")
    ph     = el.get("placeholders", [])
    ph_str = f"Variables: {', '.join(ph)}.\n" if ph else ""

    return (
        DOC_PREFIX
        + f"Title: {title}\n"
          f"Category: {cat} > {subcat}\n"
          f"Difficulty: {diff}\n"
          f"Tags: {tags}\n"
        + ph_str
        + body
    ).strip()


def load_records(db_path: Path) -> tuple[list[str], list[str]]:
    """
    Opens the source JSON file, validates every record, applies structured extraction,
    deduplicates, and returns (ids, texts) sorted by id for fully deterministic row order.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"Source DB not found: {db_path}")

    with open(db_path, encoding="utf-8") as f:
        data = json.load(f)
        
    if not isinstance(data, list):
        raise ValueError("Source file is not a JSON list")

    raw = data

    if not raw:
        raise ValueError(f"Source DB is empty: {db_path}")

    for i, rec in enumerate(raw):
        if "id" not in rec:
            raise KeyError(f"Record at DB index {i} is missing 'id': {rec}")

        # Apply the structured extraction logic
        rec["doc_string"] = extract_structured(rec)

        if not isinstance(rec["doc_string"], str) or not rec["doc_string"].strip():
            raise ValueError(f"Record id={rec['id']!r} has empty doc_string")

    # sort by id → same row order every run, regardless of insertion order
    raw.sort(key=lambda r: r["id"])

    ids = [r["id"] for r in raw]
    texts = [r["doc_string"] for r in raw]

    # duplicate ID guard
    if len(set(ids)) != len(ids):
        dupes = [i for i, n in Counter(ids).items() if n > 1]
        raise ValueError(f"Duplicate IDs detected in source DB: {dupes}")

    return ids, texts


def encode_corpus(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """
    Encodes all texts in batches → unnormalised float32 (N, 768).
    Full 768d is produced once; each Matryoshka dim is sliced from it.
    """
    t0 = time.perf_counter()
    print(f"  Encoding {len(texts):,} documents...", flush=True)
    vecs = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=False,
        convert_to_numpy=True,
    )
    elapsed = time.perf_counter() - t0
    print(f"  Done in {elapsed:.1f}s   shape={vecs.shape}", flush=True)
    return vecs.astype(np.float32)


def matryoshka_slice(vecs: np.ndarray, d: int) -> np.ndarray:
    return vecs[:, :d].astype(np.float32, copy=True)


def save_and_register(
    ids: list[str],
    raw_vecs: np.ndarray,
    d: int,
    output_dir: Path,
    registry: TinyDB,
) -> None:
    """
    1. Slices the (N, 768) array to (N, d).
    2. Saves the embedding .npy AND a parallel IDs .npy in the same row order.
    3. Round-trip verifies both files before touching the registry.
    4. Bulk-replaces the registry records for this dim.
    """
    n = len(ids)
    sliced = matryoshka_slice(raw_vecs, d)
    ids_arr = np.array(ids, dtype="U64")

    emb_path = output_dir / f"embeddings_nomic_structured_{d}d_raw.npy"
    ids_path = output_dir / f"embeddings_nomic_structured_{d}d_ids.npy"

    np.save(emb_path, sliced)
    np.save(ids_path, ids_arr)

    loaded_emb = np.load(emb_path)
    loaded_ids = np.load(ids_path)

    assert loaded_emb.shape == (n, d), (
        f"Embedding shape mismatch after save: expected ({n}, {d}), " f"got {loaded_emb.shape}"
    )
    assert (
        len(loaded_ids) == n
    ), f"ID array length mismatch after save: expected {n}, got {len(loaded_ids)}"
    assert list(loaded_ids) == ids, (
        "ID round-trip FAILED — saved IDs do not match source IDs. " "Do NOT use these files."
    )
    assert np.allclose(
        loaded_emb, sliced, atol=0
    ), "Embedding round-trip FAILED — values changed after save."

    print(f"  {emb_path.name}   shape={sliced.shape}   dtype={sliced.dtype}")
    print(f"  {ids_path.name}   entries={len(ids_arr)}   verified ✓")

    Rec = Query()
    registry.remove(Rec.dim == d)
    registry.insert_multiple(
        [
            {
                "id": pid,
                "dim": d,
                "row_idx": idx,
                "npy_path": str(emb_path.resolve()),
                "ids_path": str(ids_path.resolve()),
            }
            for idx, pid in enumerate(ids)
        ]
    )
    print(f"  Registry updated: {n:,} records for dim={d}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Matryoshka embeddings.")
    p.add_argument(
        "--dims",
        default="all",
        help="Matryoshka dims to produce: 768 | 512 | 256 | all (default: all)",
    )
    p.add_argument(
        "--source-db",
        default=str(DEFAULT_SOURCE_DB),
        help=f"Path to source DB or JSON (default: {DEFAULT_SOURCE_DB})",
    )
    p.add_argument(
        "--output-dir",
        default=str(NOMIC_RAW_DIR),
        help=f"Output directory for .npy files and registry (default: {NOMIC_RAW_DIR})",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dims_list = ALL_DIMS if args.dims == "all" else [int(args.dims)]
    src_db = Path(args.source_db)
    out_dir = Path(args.output_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'━'*60}")
    print(f"  SOURCE DB : {src_db}")
    print(f"  OUTPUT DIR: {out_dir}")
    print(f"  DIMS      : {dims_list}")
    print(f"{'━'*60}\n")

    if not src_db.exists():
        print(f"ERROR: Source dataset not found at: {src_db}")
        sys.exit(1)

    print("Reading source DB...", flush=True)
    ids, texts = load_records(src_db)
    print(f"  {len(ids):,} records loaded (sorted by id)\n")

    print("  Sample record:")
    print(f"    id   = {ids[0]!r}")
    print(f"    text = {texts[0][:140]!r}...\n")

    print(f"Loading {MODEL_ID} ...", flush=True)
    model = SentenceTransformer(MODEL_ID, trust_remote_code=True)
    print("  Model ready.\n")

    print("Encoding corpus at full...", flush=True)
    raw_vecs = encode_corpus(model, texts)
    print()

    print("Saving embeddings & updating registry...\n", flush=True)
    registry_path = out_dir / "embeddings_registry.json"
    registry = TinyDB(registry_path)

    for d in dims_list:
        print(f"  dim = {d}d", flush=True)
        save_and_register(ids, raw_vecs, d, out_dir, registry)
        print()

    registry.close()

    print(f"{'━'*60}")
    print("  All done.")
    print(f"  Registry : {registry_path}")
    print(f"{'━'*60}\n")
    print("IMPORTANT — when loading into ArrowSpaceBuilder always cast to float64:")
    for d in dims_list:
        print(
            f"  embs = np.load('{out_dir.name}/embeddings_nomic_structured_{d}d_raw.npy').astype(np.float64)"
        )
        print(f"  ids  = np.load('{out_dir.name}/embeddings_nomic_structured_{d}d_ids.npy')")
        print()


if __name__ == "__main__":
    main()