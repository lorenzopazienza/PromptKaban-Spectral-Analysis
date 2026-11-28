"""
generate_query_embeddings.py 

Generates query embeddings for the 40 test queries using all the models
that produced the corpus embeddings, then saves them to disk.

Corpus → Model mapping (inferred from shapes):
  nomic_256 / nomic_512 / nomic_768  →  nomic-ai/nomic-embed-text-v1.5   (Matryoshka, truncate dim)
  emb_02 / emb_05                    →  sentence-transformers/all-MiniLM-L6-v2  (384d)
  emb_v1 / emb_v2 / emb_v4 /
    emb_v5 / emb_06                  →  perplexity-ai/pplx-embed-v1-0.6b  (1024d) 

Outputs (saved into the benchmark directories):
  data/data_raw/benchmarks/query_embs_nomic/queries_emb_nomic_256d.npy
  data/data_raw/benchmarks/query_embs_nomic/queries_emb_nomic_512d.npy
  data/data_raw/benchmarks/query_embs_nomic/queries_emb_nomic_768d.npy
  data/data_raw/benchmarks/query_embs/queries_emb_384.npy      (all-MiniLM)
  data/data_raw/benchmarks/query_embs/queries_emb_1024.npy     (perplexity)
  data/data_raw/benchmarks/json/benchmark_queries.json         (Index/Text mapping)
"""

import gc
import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parent
while not (ROOT / "data").exists() and not (ROOT / "pyproject.toml").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent

if not (ROOT / "data").exists():
    ROOT = Path(__file__).resolve().parent.parent 

BENCH_DIR = ROOT / "data" / "data_raw" / "benchmarks"
OUT_NOMIC = BENCH_DIR / "query_embs_nomic"
OUT_STD   = BENCH_DIR / "query_embs"
OUT_JSON  = BENCH_DIR / "json"

# Ensure output directories exist
OUT_NOMIC.mkdir(parents=True, exist_ok=True)
OUT_STD.mkdir(parents=True, exist_ok=True)
OUT_JSON.mkdir(parents=True, exist_ok=True)

TEST_QUERIES = [
    # Semantic & Intent-Based
    "I'm having trouble getting my team to adopt the new CRM software, looking for change management tips.",
    "What's the best way to gently tell a client their budget is completely unrealistic?",
    "Our churn rate spiked last month and I need a framework to investigate why.",
    "Looking for ways to improve employee retention without just throwing money at the problem.",
    "I need help mediating a conflict between two senior engineers who strongly disagree on the system architecture.",
    "How can I pitch a high-risk, high-reward marketing campaign to a conservative board of directors?",
    "My startup is running out of runway, what are the immediate steps I should take?",
    "I want to transition from a technical contributor to an engineering manager, what skills am I missing?",
    "We need to re-engage dormant users who haven't logged in for over six months.",
    "Help me figure out why our recent product launch didn't generate the buzz we expected.",
    # Conversational & Colloquial
    "Is it legal for my landlord to keep my deposit for normal wear and tear in New York?",
    "My React app is super laggy on mobile, what am I doing wrong?",
    "Can someone explain Docker to me like I'm 5?",
    "I totally bombed my interview, how do I write a follow-up email that doesn't sound desperate?",
    "Why does my Wi-Fi keep dropping only when I'm on Zoom calls?",
    "Is there a quick way to clean up this messy Excel file without doing it manually?",
    "What happens if I accidentally put regular gas in a premium car?",
    "I think my coworker is stealing my ideas, how do I bring this up to HR?",
    "How do I fix a leaky faucet in my kitchen without calling a plumber?",
    "My dog keeps eating grass and throwing up, should I be worried?",
    # Highly Specific & Technical
    "Configuring BGP routing policies for multi-homed AS with unequal bandwidth links.",
    "Optimizing garbage collection pauses in Java 17 using ZGC for low-latency trading applications.",
    "Implementing a custom loss function in PyTorch for highly imbalanced multi-class image segmentation.",
    "Troubleshooting 502 Bad Gateway errors in Kubernetes NGINX Ingress Controller behind an AWS ALB.",
    "Calculating the aerodynamic drag coefficient using OpenFOAM for a simplified Formula SAE car.",
    "Resolving dependency conflicts between React 18 concurrent mode and legacy Redux middleware.",
    "Using WebGL shaders to implement physically based rendering (PBR) materials.",
    "Designing a microstrip patch antenna for 2.4 GHz using HFSS.",
    "Mitigating SSRF vulnerabilities in a Node.js microservice handling user-provided webhooks.",
    "Configuring a reverse proxy to handle WebSocket connections with mutual TLS authentication.",
    # Task-Oriented / Generative
    "Write a python script to scrape product titles and prices from a Shopify store.",
    "Draft a cold outreach LinkedIn message for a SaaS product targeting HR directors.",
    "Generate a 30-day social media content calendar for a local coffee shop.",
    "Create a standard operating procedure (SOP) for onboarding new freelance writers.",
    "Write a comprehensive prompt to get an AI to act as a rigorous technical interviewer.",
    "Develop a workout plan for a beginner training for a 5k with bad knees.",
    "Outline a five-slide pitch deck for a pre-seed AI health-tech startup.",
    "Write a bash script that backs up a PostgreSQL database and uploads it to an S3 bucket daily.",
    "Create a template for a weekly one-on-one meeting agenda between a manager and a direct report.",
    "Generate a list of 20 creative name ideas for a plant-based dog food brand.",
]


def main():
    print("=" * 80)
    print("BENCHMARK QUERY EMBEDDING GENERATOR")
    print("=" * 80)
    print(f"Total Queries: {len(TEST_QUERIES)}")
    print(f"Output Standard: {OUT_STD}")
    print(f"Output Nomic:    {OUT_NOMIC}")
    print(f"Output JSON:     {OUT_JSON}")

    # 0. Save Query Texts to JSON
    print("\n[0/3] Saving query indices to JSON...")
    
    # Create a dictionary mapping index to text (and category if needed, but keeping it simple here)
    query_mapping = {
        str(idx): {"row_index": idx, "query_text": q} 
        for idx, q in enumerate(TEST_QUERIES)
    }
    
    json_path = OUT_JSON / "benchmark_queries.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(query_mapping, f, indent=4)
    print(f"  Saved → {json_path.name}")


    # 1. Nomic Matryoshka (256d / 512d / 768d)

    print("\n[1/3] Loading nomic-ai/nomic-embed-text-v1.5 ...")
    MODEL_NOMIC = "nomic-ai/nomic-embed-text-v1.5"

    # nomic-embed requires a task prefix for retrieval queries
    prefixed_nomic = [f"search_query: {q}" for q in TEST_QUERIES]

    model_nomic = SentenceTransformer(MODEL_NOMIC, trust_remote_code=True)

    # Encode at full 768d without normalizing
    emb_768 = model_nomic.encode(
        prefixed_nomic,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=False,
    )
    print(f"  Full shape: {emb_768.shape}")

    # Slice and normalize for each dimension
    for dim, fname in [(256, "queries_emb_nomic_256d.npy"),
                       (512, "queries_emb_nomic_512d.npy"),
                       (768, "queries_emb_nomic_768d.npy")]:
        sliced = emb_768[:, :dim].copy()
        
        # Standard Matryoshka practice: re-normalise after slicing
        norms = np.linalg.norm(sliced, axis=1, keepdims=True)
        sliced = sliced / (norms + 1e-12)
        
        out_path = OUT_NOMIC / fname
        np.save(out_path, sliced.astype(np.float32))
        print(f"  Saved {dim}d → {out_path.name}  shape={sliced.shape}")

    del model_nomic
    gc.collect()

    # 2. all-MiniLM-L6-v2 (384d)
    
    print("\n[2/3] Loading sentence-transformers/all-MiniLM-L6-v2 (384d) ...")
    MODEL_384 = "sentence-transformers/all-MiniLM-L6-v2"

    model_384 = SentenceTransformer(MODEL_384)
    emb_384 = model_384.encode(
        TEST_QUERIES,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=False,
    )
    print(f"  Shape: {emb_384.shape}")

    out_384 = OUT_STD / "queries_emb_384.npy"
    np.save(out_384, emb_384.astype(np.float32))
    print(f"  Saved → {out_384.name}")

    del model_384
    gc.collect()

    
    # 3. perplexity-ai/pplx-embed-v1-0.6b (1024d)
    
    print("\n[3/3] Loading perplexity-ai/pplx-embed-v1-0.6b (1024d) ...")
    MODEL_1024 = "perplexity-ai/pplx-embed-v1-0.6b"
    
    model_1024 = SentenceTransformer(MODEL_1024, trust_remote_code=True)  

    emb_1024 = model_1024.encode(
        TEST_QUERIES,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=False,
    )
    print(f"  Shape: {emb_1024.shape}")

    out_1024 = OUT_STD / "queries_emb_1024.npy"
    np.save(out_1024, emb_1024.astype(np.float32))
    print(f"  Saved → {out_1024.name}")

    del model_1024
    gc.collect()

    print("\n" + "="*80)
    print("FINAL OUTPUT SUMMARY")
    print("="*80)
    # Output the JSON mapping
    if json_path.exists():
        print(f"  ✓ {str(json_path.relative_to(ROOT)):<60} JSON Mapping")
        
    # Output the numpy arrays
    for p in sorted(list(OUT_NOMIC.glob("*.npy")) + list(OUT_STD.glob("*.npy"))):
        arr = np.load(p)
        print(f"  ✓ {str(p.relative_to(ROOT)):<60} {arr.shape}")
    print("="*80)


if __name__ == "__main__":
    main()