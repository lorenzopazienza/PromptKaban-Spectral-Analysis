import csv
import gc
import json
import logging
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from arrowspace import ArrowSpaceBuilder, set_debug
from scipy.stats import kendalltau, spearmanr
from sentence_transformers import SentenceTransformer
from sklearn.metrics import ndcg_score

_current_dir = Path.cwd()
_repo_root = _current_dir
while (
    not (_repo_root / "data").exists()
    and not (_repo_root / "pyproject.toml").exists()
    and _repo_root.parent != _repo_root
):
    _repo_root = _repo_root.parent

if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from src.arro_server.paths import CORPUS_EMBS_DIR, ROOT_DIR

logging.basicConfig(level=logging.INFO)
set_debug(False)  # Turn off verbose ArrowSpace logs for the loop


OUTPUT_DIR = ROOT_DIR / "benchmark_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PLOTS_DIR = OUTPUT_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

TAU_COSINE = 1.0
TAU_HYBRID = 0.72
TAU_TAUMODE = 0.42

NDCG_K = 25
RESULTS_K = 25
NEIGHBOUR_K = 30
HEAD_K = 3

HEAD_K_SWEEP = [3, 5, 10]

TAU_DISPLAY = {
    "Cosine": f"Cosine (τ={TAU_COSINE})",
    "Hybrid": f"hybrid (τ={TAU_HYBRID})",
    "Taumode": f"taumode (τ={TAU_TAUMODE})",
}
METHOD_COLORS = {
    "Cosine": "#1f77b4",
    "Hybrid": "#ff7f0e",
    "Taumode": "#2ca02c",
}

graph_params = {
    "eps": 1.31,
    "k": NEIGHBOUR_K,
    "topk": RESULTS_K,
    "p": 1.8,
    "sigma": 0.535,
}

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

CORPUS_FILES = {
    # Nomic Compact Variants
    "nomic_compact_256": CORPUS_EMBS_DIR / "embeddings_nomic_compact_256d_raw.npy",
    "nomic_compact_512": CORPUS_EMBS_DIR / "embeddings_nomic_compact_512d_raw.npy",
    "nomic_compact_768": CORPUS_EMBS_DIR / "embeddings_nomic_compact_768d_raw.npy",
    
    # Nomic Full Variants
    "nomic_full_256": CORPUS_EMBS_DIR / "embeddings_nomic_full_256d_raw.npy",
    "nomic_full_512": CORPUS_EMBS_DIR / "embeddings_nomic_full_512d_raw.npy",
    "nomic_full_768": CORPUS_EMBS_DIR / "embeddings_nomic_full_768d_raw.npy",
    
    # Nomic Structured Variants
    "nomic_struct_256": CORPUS_EMBS_DIR / "embeddings_nomic_structured_256d_raw.npy",
    "nomic_struct_512": CORPUS_EMBS_DIR / "embeddings_nomic_structured_512d_raw.npy",
    "nomic_struct_768": CORPUS_EMBS_DIR / "embeddings_nomic_structured_768d_raw.npy",

    # Perplexity PPLX Models
    "emb_v1": CORPUS_EMBS_DIR / "embeddings_v1.npy",
    "emb_v2": CORPUS_EMBS_DIR / "embeddings_v2.npy",
    "emb_v4": CORPUS_EMBS_DIR / "embeddings_v4.npy",
    "emb_v5": CORPUS_EMBS_DIR / "embeddings_v5.npy",
    "emb_04": CORPUS_EMBS_DIR / "embeddings_04.npy",
    "emb_06": CORPUS_EMBS_DIR / "embeddings_06.npy",

    # MiniLM Baseline
    "emb_02": CORPUS_EMBS_DIR / "embeddings_02.npy",
}

MODEL_CONFIGS = {
    # Nomic Configs
    "nomic_compact_256": {"model": "nomic-ai/nomic-embed-text-v1.5", "dim": 256, "prefix": "search_query: "},
    "nomic_compact_512": {"model": "nomic-ai/nomic-embed-text-v1.5", "dim": 512, "prefix": "search_query: "},
    "nomic_compact_768": {"model": "nomic-ai/nomic-embed-text-v1.5", "dim": 768, "prefix": "search_query: "},
    "nomic_full_256": {"model": "nomic-ai/nomic-embed-text-v1.5", "dim": 256, "prefix": "search_query: "},
    "nomic_full_512": {"model": "nomic-ai/nomic-embed-text-v1.5", "dim": 512, "prefix": "search_query: "},
    "nomic_full_768": {"model": "nomic-ai/nomic-embed-text-v1.5", "dim": 768, "prefix": "search_query: "},
    "nomic_struct_256": {"model": "nomic-ai/nomic-embed-text-v1.5", "dim": 256, "prefix": "search_query: "},
    "nomic_struct_512": {"model": "nomic-ai/nomic-embed-text-v1.5", "dim": 512, "prefix": "search_query: "},
    "nomic_struct_768": {"model": "nomic-ai/nomic-embed-text-v1.5", "dim": 768, "prefix": "search_query: "},


    # Perplexity Configs
    "emb_v1": {"model": "perplexity-ai/pplx-embed-v1-0.6b", "dim": 1024, "prefix": ""},
    "emb_v2": {"model": "perplexity-ai/pplx-embed-v1-0.6b", "dim": 1024, "prefix": ""},
    "emb_v4": {"model": "perplexity-ai/pplx-embed-v1-0.6b", "dim": 1024, "prefix": ""},
    "emb_v5": {"model": "perplexity-ai/pplx-embed-v1-0.6b", "dim": 1024, "prefix": ""},
    "emb_04": {"model": "perplexity-ai/pplx-embed-v1-0.6b", "dim": 1024, "prefix": ""},
    "emb_06": {"model": "perplexity-ai/pplx-embed-v1-0.6b", "dim": 1024, "prefix": ""},

    # MiniLM Configs
    "emb_02": {"model": "sentence-transformers/all-MiniLM-L6-v2", "dim": 384, "prefix": ""},
}


_missing_in_configs = sorted(set(CORPUS_FILES) - set(MODEL_CONFIGS))
_missing_in_corpus = sorted(set(MODEL_CONFIGS) - set(CORPUS_FILES))
if _missing_in_configs or _missing_in_corpus:
    raise RuntimeError(
        "CORPUS_FILES ↔ MODEL_CONFIGS key mismatch. "
        f"In CORPUS_FILES but not MODEL_CONFIGS: {_missing_in_configs}. "
        f"In MODEL_CONFIGS but not CORPUS_FILES: {_missing_in_corpus}. "
        "Update both dicts so every corpus key has a model config."
    )


def get_query_embeddings(queries, config_key):
    cfg = MODEL_CONFIGS[config_key]
    prefixed_queries = [cfg["prefix"] + q for q in queries]
    print(f"  -> Loading model: {cfg['model']} for {config_key}...")
    try:
        model = SentenceTransformer(cfg["model"], trust_remote_code=True)
    except Exception as e:
        print(f"  -> [ERROR] Failed to load {cfg['model']}: {e}")
        return None

    q_embs = model.encode(prefixed_queries, convert_to_numpy=True, show_progress_bar=False)
    if q_embs.shape[1] > cfg["dim"]:
        q_embs_tensor = torch.tensor(q_embs[:, : cfg["dim"]])
        q_embs = F.normalize(q_embs_tensor, p=2, dim=1).numpy()
    return q_embs.astype(np.float64) * 1.2e1


def compute_ndcg(results_pred, results_ref, k=NDCG_K):
    ref_indices = [idx for idx, _ in results_ref[:k]]
    relevance_map = {idx: k - i for i, idx in enumerate(ref_indices)}
    pred_indices = [idx for idx, _ in results_pred[:k]]
    true_relevance = [relevance_map.get(idx, 0) for idx in pred_indices]
    if sum(true_relevance) == 0:
        return 0.0
    try:
        pred_scores = np.array([score for _, score in results_pred[:k]])
        if pred_scores.max() > 0:
            pred_scores = pred_scores / pred_scores.max()
        return float(
            ndcg_score(
                np.array([true_relevance]).reshape(1, -1),
                np.array([pred_scores]).reshape(1, -1),
                k=k,
            )
        )
    except:
        return 0.0


def analyze_tail_distribution(results, k_head=HEAD_K, k_tail=RESULTS_K):
    min_length = len(results)
    actual_k_tail = min(k_tail, min_length)
    if actual_k_tail <= k_head:
        return {"tail_to_head_ratio": 0.0, "tail_cv": 0.0, "tail_decay_rate": 0.0}

    results_segment = results[:actual_k_tail]
    head_scores = [s for _, s in results_segment[:k_head]]
    tail_scores = [s for _, s in results_segment[k_head:actual_k_tail]]
    if not tail_scores or not head_scores:
        return {"tail_to_head_ratio": 0.0, "tail_cv": 0.0, "tail_decay_rate": 0.0}

    tail_mean = float(np.mean(tail_scores))
    head_mean = float(np.mean(head_scores))
    tail_std = float(np.std(tail_scores))
    tail_decay = (
        ((tail_scores[0] - tail_scores[-1]) / len(tail_scores)) if len(tail_scores) > 1 else 0.0
    )

    return {
        "tail_to_head_ratio": tail_mean / head_mean if head_mean > 1e-10 else 0.0,
        "tail_cv": tail_std / tail_mean if tail_mean > 1e-10 else 0.0,
        "tail_decay_rate": float(tail_decay),
    }


def estimate_tolerance_threshold(gt_scores, k):
    scores = list(gt_scores)[:k]
    if len(scores) < 2:
        return 1.0
    max_score = max(scores) if max(scores) > 0 else 1.0
    score_2k3 = scores[max(0, int(2 * k / 3) - 1)]
    score_k = scores[-1]
    return max(0.1, abs(score_2k3 - score_k) / max_score * 100.0)


def compute_tolerant_recall(ret_ids, ret_scores, gt_ids, gt_scores, tol_pct):
    if not gt_ids:
        return 0.0
    gt_score_map = {idx: sc for idx, sc in zip(gt_ids, gt_scores, strict=False)}
    matched_gt = set()
    for ret_idx, ret_score in zip(ret_ids, ret_scores, strict=False):
        if ret_idx in gt_score_map and ret_idx not in matched_gt:
            matched_gt.add(ret_idx)
        else:
            for gt_idx, gt_score in zip(gt_ids, gt_scores, strict=False):
                if gt_idx in matched_gt:
                    continue
                if ret_score >= gt_score * (1.0 - tol_pct / 100.0):
                    matched_gt.add(gt_idx)
                    break
    return len(matched_gt) / len(gt_ids)


# ============================================================================
# Additional Functions Ported from test_17
# ============================================================================


def compute_ranking_metrics(results_a, results_b):
    indices_a = [idx for idx, _ in results_a]
    indices_b = [idx for idx, _ in results_b]
    shared = set(indices_a) & set(indices_b)
    if len(shared) < 2:
        return 0.0, 0.0

    rank_a = [indices_a.index(idx) for idx in shared]
    rank_b = [indices_b.index(idx) for idx in shared]

    spearman_rho, _ = spearmanr(rank_a, rank_b)
    kendall_tau, _ = kendalltau(rank_a, rank_b)

    spearman_rho = 0.0 if np.isnan(spearman_rho) else float(spearman_rho)
    kendall_tau = 0.0 if np.isnan(kendall_tau) else float(kendall_tau)
    return spearman_rho, kendall_tau


def analyze_tail_distribution_17(results_list, labels, k_head=3, k_tail=20):
    min_length = min(len(results) for results in results_list)
    if min_length <= k_head:
        return {}
    actual_k_tail = min(k_tail, min_length)
    metrics = {}

    for results, label in zip(results_list, labels, strict=False):
        results_segment = results[:actual_k_tail]
        head_scores = [score for _, score in results_segment[:k_head]]
        tail_scores = [score for _, score in results_segment[k_head:actual_k_tail]]
        if not tail_scores or not head_scores:
            continue

        tail_mean = float(np.mean(tail_scores))
        tail_std = float(np.std(tail_scores))
        head_mean = float(np.mean(head_scores))

        tail_to_head_ratio = tail_mean / head_mean if head_mean > 1e-10 else 0.0
        tail_cv = tail_std / tail_mean if tail_mean > 1e-10 else 0.0
        tail_decay = (
            ((tail_scores[0] - tail_scores[-1]) / len(tail_scores)) if len(tail_scores) > 1 else 0.0
        )

        metrics[label] = {
            "head_mean": head_mean,
            "tail_mean": tail_mean,
            "tail_std": tail_std,
            "tail_to_head_ratio": float(tail_to_head_ratio),
            "tail_cv": float(tail_cv),
            "tail_decay_rate": float(tail_decay),
            "n_tail_items": len(tail_scores),
            "total_items": actual_k_tail,
        }
    return metrics


def compute_traditional_recall(retrieved_ids, ground_truth_ids):
    if not ground_truth_ids:
        return 0.0
    return len(set(retrieved_ids) & set(ground_truth_ids)) / len(set(ground_truth_ids))


def identify_semantic_neighbors(ground_truth_ids, ground_truth_scores, score_gap_percentile=25.0):
    if not ground_truth_scores:
        return []
    scores = np.array(ground_truth_scores)
    threshold = np.percentile(scores, 100 - score_gap_percentile)
    return [
        idx
        for idx, sc in zip(ground_truth_ids, ground_truth_scores, strict=False)
        if sc >= threshold
    ]


def compute_semantic_recall(retrieved_ids, ground_truth_ids, semantic_neighbor_ids):
    sn_set = set(semantic_neighbor_ids) & set(ground_truth_ids)
    if not sn_set:
        return float("nan")
    return len(set(retrieved_ids) & sn_set) / len(sn_set)


def compute_all_recall_metrics(
    retrieved_ids, retrieved_scores, ground_truth_ids, ground_truth_scores, tol_pct=None
):
    trad = compute_traditional_recall(retrieved_ids, ground_truth_ids)
    sn_ids = identify_semantic_neighbors(ground_truth_ids, ground_truth_scores)
    sem = compute_semantic_recall(retrieved_ids, ground_truth_ids, sn_ids)

    if tol_pct is None:
        tol_pct = estimate_tolerance_threshold(ground_truth_scores, len(ground_truth_ids))

    tol = compute_tolerant_recall(
        retrieved_ids, retrieved_scores, ground_truth_ids, ground_truth_scores, tol_pct
    )
    return {
        "traditional_recall": float(trad),
        "semantic_recall": sem,
        "tolerant_recall": float(tol),
        "n_semantic_neighbors": int(len(sn_ids)),
        "tolerance_pct_used": float(tol_pct),
    }


def run_headk_sweep(queries, all_results, head_k_values):
    rows = []
    for h in head_k_values:
        for qi, query in enumerate(queries):
            res_c, res_h, res_t = all_results[qi]
            min_len = min(len(res_c), len(res_h), len(res_t))
            if min_len <= h or (min_len - h) < 2:
                continue

            tau_labels = [TAU_DISPLAY["Cosine"], TAU_DISPLAY["Hybrid"], TAU_DISPLAY["Taumode"]]
            tail_metrics = analyze_tail_distribution_17(
                [res_c[:min_len], res_h[:min_len], res_t[:min_len]],
                tau_labels,
                k_head=h,
                k_tail=min_len,
            )

            for label in tau_labels:
                if label not in tail_metrics:
                    continue
                m = tail_metrics[label]
                rows.append(
                    {
                        "head_k": h,
                        "query_id": qi + 1,
                        "query_text": query,
                        "tau_method": label,
                        "head_mean": f"{m['head_mean']:.6f}",
                        "tail_mean": f"{m['tail_mean']:.6f}",
                        "tail_std": f"{m['tail_std']:.6f}",
                        "tail_to_head_ratio": f"{m['tail_to_head_ratio']:.6f}",
                        "tail_cv": f"{m['tail_cv']:.6f}",
                        "tail_decay_rate": f"{m['tail_decay_rate']:.6f}",
                        "n_tail_items": m["n_tail_items"],
                        "total_items": m["total_items"],
                    }
                )
    return rows


# ============================================================================
# Plotting Functions Ported from test_17
# ============================================================================


def plot_comparison(queries, all_results, ids, titles, output_file):
    n_queries = len(queries)
    fig, axes = plt.subplots(n_queries, 3, figsize=(18, 6 * n_queries))
    if n_queries == 1:
        axes = axes.reshape(1, -1)

    tau_labels = [TAU_DISPLAY["Cosine"], TAU_DISPLAY["Hybrid"], TAU_DISPLAY["Taumode"]]
    colors = [METHOD_COLORS["Cosine"], METHOD_COLORS["Hybrid"], METHOD_COLORS["Taumode"]]

    for qi, query in enumerate(queries):
        res_c, res_h, res_t = all_results[qi]
        k = min(RESULTS_K, min(len(res_c), len(res_h), len(res_t)))

        for ti, (results, label, color) in enumerate(
            zip([res_c, res_h, res_t], tau_labels, colors, strict=False)
        ):
            ax = axes[qi, ti]
            scores = [score for _, score in results[:k]]
            ranks = list(range(1, k + 1))
            ax.bar(ranks, scores, alpha=0.75, color=color)
            ax.set_xlabel("Rank", fontsize=10)
            ax.set_ylabel("Score", fontsize=10)
            ax.set_title(f"Q{qi + 1}: {label}\n{query[:50]}...", fontsize=9, fontweight="bold")
            ax.grid(axis="y", alpha=0.3)

            for i, (idx, score) in enumerate(results[:k]):
                ax.text(
                    i + 1,
                    score + 0.01 * max(scores) if scores else 0,
                    ids[idx].split("-")[-1],
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    rotation=45,
                )

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()


def plot_tail_comparison(queries, all_results, ids, titles, output_file):
    n_queries = len(queries)
    fig = plt.figure(figsize=(20, 5 * n_queries))
    gs = fig.add_gridspec(n_queries, 4, hspace=0.3, wspace=0.3)

    tau_labels = [TAU_DISPLAY["Cosine"], TAU_DISPLAY["Hybrid"], TAU_DISPLAY["Taumode"]]
    colors = [METHOD_COLORS["Cosine"], METHOD_COLORS["Hybrid"], METHOD_COLORS["Taumode"]]

    for qi, query in enumerate(queries):
        res_c, res_h, res_t = all_results[qi]
        k = min(len(res_c), len(res_h), len(res_t))
        results_trimmed = [res_c[:k], res_h[:k], res_t[:k]]

        ax1 = fig.add_subplot(gs[qi, 0])
        ranks = list(range(1, k + 1))
        for results, label, color in zip(results_trimmed, tau_labels, colors, strict=False):
            scores = [score for _, score in results]
            ax1.plot(
                ranks,
                scores,
                marker="o",
                label=label,
                color=color,
                alpha=0.75,
                markersize=4,
                linewidth=2,
            )
        ax1.axvline(x=HEAD_K + 0.5, color="red", linestyle="--", alpha=0.5, linewidth=2)
        ax1.set_xlabel("Rank", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Score", fontsize=11, fontweight="bold")
        ax1.set_title(
            f"Q{qi + 1}: Score Distribution\n{query[:45]}...", fontsize=10, fontweight="bold"
        )
        ax1.legend(fontsize=8, loc="best")
        ax1.grid(alpha=0.3)

        ax2 = fig.add_subplot(gs[qi, 1])
        if k > HEAD_K:
            tail_ranks = list(range(HEAD_K + 1, k + 1))
            for results, label, color in zip(results_trimmed, tau_labels, colors, strict=False):
                tail_scores = [score for _, score in results[HEAD_K:]]
                ax2.plot(
                    tail_ranks,
                    tail_scores,
                    marker="s",
                    label=label,
                    color=color,
                    alpha=0.75,
                    markersize=5,
                    linewidth=2,
                )
            ax2.set_xlabel("Rank", fontsize=11, fontweight="bold")
            ax2.set_ylabel("Score", fontsize=11, fontweight="bold")
            ax2.set_title(
                f"Q{qi + 1}: Tail (Ranks {HEAD_K + 1}-{k})", fontsize=10, fontweight="bold"
            )
            ax2.legend(fontsize=8, loc="best")
            ax2.grid(alpha=0.3)

        ax3 = fig.add_subplot(gs[qi, 2])
        if k > HEAD_K:
            tail_data = [[score for _, score in r[HEAD_K:]] for r in results_trimmed]
            bp = ax3.boxplot(
                tail_data,
                tick_labels=["Cosine", "hybrid", "taumode"],
                patch_artist=True,
                widths=0.6,
            )
            for patch, color in zip(bp["boxes"], colors, strict=False):
                patch.set_facecolor(color)
                patch.set_alpha(0.6)
            ax3.set_ylabel("Score", fontsize=11, fontweight="bold")
            ax3.set_title(f"Q{qi + 1}: Tail Variability", fontsize=10, fontweight="bold")
            ax3.grid(axis="y", alpha=0.3)

        ax4 = fig.add_subplot(gs[qi, 3])
        if k > HEAD_K:
            tail_metrics = analyze_tail_distribution_17(
                results_trimmed, tau_labels, k_head=HEAD_K, k_tail=k
            )
            metrics_names = ["Tail Mean", "T/H Ratio", "Stability"]
            x_pos = np.arange(len(metrics_names))
            width = 0.25
            for i, (label, color) in enumerate(zip(tau_labels, colors, strict=False)):
                if label in tail_metrics:
                    m = tail_metrics[label]
                    values = [
                        m["tail_mean"],
                        m["tail_to_head_ratio"],
                        1.0 / (1.0 + m["tail_cv"]) if m["tail_cv"] > 0 else 1.0,
                    ]
                    ax4.bar(x_pos + i * width, values, width, label=label, color=color, alpha=0.75)
            ax4.set_ylabel("Value", fontsize=11, fontweight="bold")
            ax4.set_title(f"Q{qi + 1}: Tail Metrics", fontsize=10, fontweight="bold")
            ax4.set_xticks(x_pos + width)
            ax4.set_xticklabels(metrics_names, fontsize=9, rotation=15, ha="right")
            ax4.legend(fontsize=8, loc="best")
            ax4.grid(axis="y", alpha=0.3)

    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()


def plot_semantic_recall_comparison(comparison_metrics, output_file):
    tau_methods = ["Cosine", "Hybrid", "Taumode"]
    tau_display = [TAU_DISPLAY[k] for k in tau_methods]
    method_colors = {"traditional": "#4c72b0", "semantic": "#55a868", "tolerant": "#dd8452"}

    n_methods = len(tau_methods)
    fig, axes = plt.subplots(n_methods, 3, figsize=(20, 6 * n_methods))
    fig.suptitle("Semantic Recall Analysis", fontsize=14, fontweight="bold", y=1.01)

    n_queries = len(comparison_metrics)
    query_ids = list(range(1, n_queries + 1))

    for ti, (tau_key, tau_label) in enumerate(zip(tau_methods, tau_display, strict=False)):
        trad_vals, sem_vals, tol_vals, n_sn_vals, valid_mask = [], [], [], [], []
        for m in comparison_metrics:
            rm = m.get("recall_metrics", {}).get(tau_key)
            if rm:
                trad_vals.append(rm["traditional_recall"])
                sem_raw = rm["semantic_recall"]
                is_nan = isinstance(sem_raw, float) and math.isnan(sem_raw)
                sem_vals.append(0.0 if is_nan else sem_raw)
                tol_vals.append(rm["tolerant_recall"])
                n_sn_vals.append(rm["n_semantic_neighbors"])
                valid_mask.append(not is_nan)
            else:
                trad_vals.append(0.0)
                sem_vals.append(0.0)
                tol_vals.append(0.0)
                n_sn_vals.append(0)
                valid_mask.append(False)

        x = np.arange(n_queries)
        bar_w = 0.28
        ax0 = axes[ti, 0]
        ax0.bar(
            x - bar_w,
            trad_vals,
            bar_w,
            label="Traditional",
            color=method_colors["traditional"],
            alpha=0.85,
        )
        ax0.bar(x, sem_vals, bar_w, label="Semantic", color=method_colors["semantic"], alpha=0.85)
        ax0.bar(
            x + bar_w,
            tol_vals,
            bar_w,
            label="Tolerant",
            color=method_colors["tolerant"],
            alpha=0.85,
        )
        ax0.set_title(f"{tau_label}\nRecall per Query", fontsize=11, fontweight="bold")
        ax0.set_xticks(x)
        ax0.set_xticklabels([f"Q{i}" for i in query_ids], rotation=45, ha="right", fontsize=8)
        ax0.set_ylim(0, 1.15)
        ax0.legend(fontsize=8)
        ax0.grid(axis="y", alpha=0.3)

        ax1 = axes[ti, 1]
        valid_trad = [v for v, ok in zip(trad_vals, valid_mask, strict=False) if ok]
        valid_sem = [v for v, ok in zip(sem_vals, valid_mask, strict=False) if ok]
        valid_sn = [v for v, ok in zip(n_sn_vals, valid_mask, strict=False) if ok]
        if valid_trad:
            sc = ax1.scatter(
                valid_trad,
                valid_sem,
                c=valid_sn,
                cmap="viridis",
                s=60,
                alpha=0.8,
                edgecolors="white",
            )
            plt.colorbar(sc, ax=ax1, label="#Semantic Neighbors", shrink=0.8)
            ax1.plot([0, 1], [0, 1], "r--", linewidth=1, alpha=0.7, label="y = x")
            ax1.set_title(f"{tau_label}\nTraditional vs Semantic", fontsize=11, fontweight="bold")
            ax1.set_xlim(-0.05, 1.1)
            ax1.set_ylim(-0.05, 1.1)
            ax1.grid(alpha=0.3)

        ax2 = axes[ti, 2]
        uplift = [tol - t for tol, t in zip(tol_vals, trad_vals, strict=False)]
        if uplift:
            ax2.hist(
                uplift,
                bins=min(15, len(uplift)),
                color=method_colors["tolerant"],
                alpha=0.8,
                edgecolor="white",
            )
            ax2.axvline(
                np.mean(uplift),
                color="orange",
                linewidth=1.5,
                linestyle="-",
                label=f"Mean: {np.mean(uplift):+.3f}",
            )
            ax2.set_title(f"{tau_label}\nTolerant Uplift", fontsize=11, fontweight="bold")
            ax2.legend(fontsize=8)
            ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()


def plot_metric_deltas(comparison_metrics, output_file):
    n_queries = len(comparison_metrics)
    query_labels = [f"Q{i+1}" for i in range(n_queries)]
    hybrid_t_h_delta, taumode_t_h_delta = [], []
    hybrid_sem_delta, taumode_sem_delta = [], []
    hybrid_tol_delta, taumode_tol_delta = [], []

    for m in comparison_metrics:
        tm = m["tail_metrics"]
        cos_th = tm[TAU_DISPLAY["Cosine"]]["tail_to_head_ratio"]
        hybrid_t_h_delta.append(tm[TAU_DISPLAY["Hybrid"]]["tail_to_head_ratio"] - cos_th)
        taumode_t_h_delta.append(tm[TAU_DISPLAY["Taumode"]]["tail_to_head_ratio"] - cos_th)

        cos_rm = m["recall_metrics"]["Cosine"]
        hyb_rm = m["recall_metrics"]["Hybrid"]
        tau_rm = m["recall_metrics"]["Taumode"]
        cos_sem = np.nan if math.isnan(cos_rm["semantic_recall"]) else cos_rm["semantic_recall"]
        hyb_sem = np.nan if math.isnan(hyb_rm["semantic_recall"]) else hyb_rm["semantic_recall"]
        tau_sem = np.nan if math.isnan(tau_rm["semantic_recall"]) else tau_rm["semantic_recall"]

        hybrid_sem_delta.append(
            (hyb_sem - cos_sem) if not (np.isnan(hyb_sem) or np.isnan(cos_sem)) else 0.0
        )
        taumode_sem_delta.append(
            (tau_sem - cos_sem) if not (np.isnan(tau_sem) or np.isnan(cos_sem)) else 0.0
        )
        hybrid_tol_delta.append(hyb_rm["tolerant_recall"] - cos_rm["tolerant_recall"])
        taumode_tol_delta.append(tau_rm["tolerant_recall"] - cos_rm["tolerant_recall"])

    fig, axes = plt.subplots(3, 1, figsize=(18, 12), sharex=True)
    x = np.arange(n_queries)
    width = 0.36
    panels = [
        ("Δ Tail/Head Ratio vs Cosine", hybrid_t_h_delta, taumode_t_h_delta),
        ("Δ Semantic Recall vs Cosine", hybrid_sem_delta, taumode_sem_delta),
        ("Δ Tolerant Recall vs Cosine", hybrid_tol_delta, taumode_tol_delta),
    ]
    for ax, (title, hyb_vals, tau_vals) in zip(axes, panels, strict=False):
        ax.bar(
            x - width / 2,
            hyb_vals,
            width=width,
            color=METHOD_COLORS["Hybrid"],
            alpha=0.8,
            label="hybrid - Cosine",
        )
        ax.bar(
            x + width / 2,
            tau_vals,
            width=width,
            color=METHOD_COLORS["Taumode"],
            alpha=0.8,
            label="taumode - Cosine",
        )
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.7)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=9)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(query_labels, rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()


def plot_win_loss_heatmap(comparison_metrics, output_file):
    metric_names = ["T/H Ratio", "Tail CV", "Tail Decay", "Semantic Recall", "Tolerant Recall"]
    method_to_value = {"Cosine": 0, "Hybrid": 1, "Taumode": 2}
    n_queries = len(comparison_metrics)
    win_matrix = np.zeros((len(metric_names), n_queries))
    annotations = [["" for _ in range(n_queries)] for _ in range(len(metric_names))]

    for qi, m in enumerate(comparison_metrics):
        tm = m["tail_metrics"]
        rm = m["recall_metrics"]
        values = {
            "T/H Ratio": {
                "Cosine": tm[TAU_DISPLAY["Cosine"]]["tail_to_head_ratio"],
                "Hybrid": tm[TAU_DISPLAY["Hybrid"]]["tail_to_head_ratio"],
                "Taumode": tm[TAU_DISPLAY["Taumode"]]["tail_to_head_ratio"],
            },
            "Tail CV": {
                "Cosine": tm[TAU_DISPLAY["Cosine"]]["tail_cv"],
                "Hybrid": tm[TAU_DISPLAY["Hybrid"]]["tail_cv"],
                "Taumode": tm[TAU_DISPLAY["Taumode"]]["tail_cv"],
            },
            "Tail Decay": {
                "Cosine": tm[TAU_DISPLAY["Cosine"]]["tail_decay_rate"],
                "Hybrid": tm[TAU_DISPLAY["Hybrid"]]["tail_decay_rate"],
                "Taumode": tm[TAU_DISPLAY["Taumode"]]["tail_decay_rate"],
            },
            "Semantic Recall": {
                "Cosine": -1
                if math.isnan(rm["Cosine"]["semantic_recall"])
                else rm["Cosine"]["semantic_recall"],
                "Hybrid": -1
                if math.isnan(rm["Hybrid"]["semantic_recall"])
                else rm["Hybrid"]["semantic_recall"],
                "Taumode": -1
                if math.isnan(rm["Taumode"]["semantic_recall"])
                else rm["Taumode"]["semantic_recall"],
            },
            "Tolerant Recall": {
                "Cosine": rm["Cosine"]["tolerant_recall"],
                "Hybrid": rm["Hybrid"]["tolerant_recall"],
                "Taumode": rm["Taumode"]["tolerant_recall"],
            },
        }
        higher_better = {"T/H Ratio", "Semantic Recall", "Tolerant Recall"}
        for mi, metric in enumerate(metric_names):
            mv = values[metric]
            winner = max(mv, key=mv.get) if metric in higher_better else min(mv, key=mv.get)
            win_matrix[mi, qi] = method_to_value[winner]
            annotations[mi][qi] = winner[0]

    cmap = plt.matplotlib.colors.ListedColormap(
        [METHOD_COLORS["Cosine"], METHOD_COLORS["Hybrid"], METHOD_COLORS["Taumode"]]
    )
    fig, ax = plt.subplots(figsize=(18, 6))
    ax.imshow(win_matrix, aspect="auto", cmap=cmap, vmin=-0.5, vmax=2.5)
    ax.set_xticks(np.arange(n_queries))
    ax.set_xticklabels([f"Q{i+1}" for i in range(n_queries)], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(metric_names)))
    ax.set_yticklabels(metric_names)
    ax.set_title("Per-query metric winners (C=Cosine, H=hybrid, T=taumode)", fontweight="bold")
    for i in range(len(metric_names)):
        for j in range(n_queries):
            ax.text(
                j, i, annotations[i][j], ha="center", va="center", color="white", fontweight="bold"
            )

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            markerfacecolor=METHOD_COLORS["Cosine"],
            markersize=12,
            label="Cosine",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            markerfacecolor=METHOD_COLORS["Hybrid"],
            markersize=12,
            label="hybrid",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            markerfacecolor=METHOD_COLORS["Taumode"],
            markersize=12,
            label="taumode",
        ),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()


def plot_pareto_tradeoff(comparison_metrics, output_file):
    fig, ax = plt.subplots(figsize=(10, 8))
    for method in ["Cosine", "Hybrid", "Taumode"]:
        xs, ys = [], []
        for qi, m in enumerate(comparison_metrics, start=1):
            xs.append(m["tail_metrics"][TAU_DISPLAY[method]]["tail_to_head_ratio"])
            ys.append(m["recall_metrics"][method]["tolerant_recall"])
        ax.scatter(xs, ys, s=70, alpha=0.8, color=METHOD_COLORS[method], label=TAU_DISPLAY[method])
        for i, (x, y) in enumerate(zip(xs, ys, strict=False), start=1):
            ax.text(x, y, f"Q{i}", fontsize=8, alpha=0.75)
    ax.set_xlabel("Tail/Head Ratio", fontweight="bold")
    ax.set_ylabel("Tolerant Recall@k", fontweight="bold")
    ax.set_title("Pareto-style view: ranking-shape quality vs tolerant recall", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()


def plot_headk_sweep(headk_sweep_rows, output_file):
    if not headk_sweep_rows:
        return
    grouped = {}
    for row in headk_sweep_rows:
        h = int(row["head_k"])
        tm = row["tau_method"]
        grouped.setdefault(h, {}).setdefault(
            tm, {"tail_to_head_ratio": [], "tail_cv": [], "tail_decay_rate": []}
        )
        grouped[h][tm]["tail_to_head_ratio"].append(float(row["tail_to_head_ratio"]))
        grouped[h][tm]["tail_cv"].append(float(row["tail_cv"]))
        grouped[h][tm]["tail_decay_rate"].append(float(row["tail_decay_rate"]))

    head_ks = sorted(grouped.keys())
    tau_methods = [TAU_DISPLAY["Cosine"], TAU_DISPLAY["Hybrid"], TAU_DISPLAY["Taumode"]]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    metric_specs = [
        ("tail_to_head_ratio", "Mean Tail/Head Ratio", "higher is better"),
        ("tail_cv", "Mean Tail CV", "lower is better"),
        ("tail_decay_rate", "Mean Tail Decay", "lower is better"),
    ]

    for ax, (metric_key, title, subtitle) in zip(axes, metric_specs, strict=False):
        for tau_method in tau_methods:
            means, stds = [], []
            for h in head_ks:
                vals = grouped.get(h, {}).get(tau_method, {}).get(metric_key, [])
                means.append(np.mean(vals) if vals else np.nan)
                stds.append(np.std(vals) if vals else 0.0)
            means = np.array(means, dtype=float)
            stds = np.array(stds, dtype=float)

            # Capitalize to match METHOD_COLORS keys
            color_key = tau_method.split(" ")[0].capitalize()

            ax.plot(
                head_ks,
                means,
                marker="o",
                linewidth=2,
                color=METHOD_COLORS[color_key],
                label=tau_method,
            )
            ax.fill_between(
                head_ks, means - stds, means + stds, color=METHOD_COLORS[color_key], alpha=0.15
            )
        ax.set_title(f"{title}\n({subtitle})", fontweight="bold")
        ax.set_xlabel("HEAD_K")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Metric value")
    axes[0].legend(fontsize=8, loc="best")
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()


def save_detailed_metrics_to_csv(
    detailed_metrics, output_file=OUTPUT_DIR / "arrowspace_detailed_query_metrics.csv"
):
    if not detailed_metrics:
        return
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(detailed_metrics[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in detailed_metrics:
            writer.writerow(row)
    print(f"  -> Detailed query metrics saved to {output_file}")


def plot_leaderboard_metrics(
    results_summary, output_file=OUTPUT_DIR / "arrowspace_embedding_comparison.png"
):
    if not results_summary:
        return
    embeddings = [r["Embedding"] for r in results_summary]
    scores = [r["Comp_Score_Taumode"] for r in results_summary]
    ndcg = [r["Avg_NDCG_Taumode"] for r in results_summary]
    th_ratio = [r["Avg_T/H_Ratio_Taumode"] for r in results_summary]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].bar(embeddings, scores, color="#4c72b0", alpha=0.85)
    axes[0].set_title("Taumode Composite Score", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(embeddings, ndcg, color="#55a868", alpha=0.85)
    axes[1].set_title("Avg NDCG@25", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].grid(axis="y", alpha=0.3)
    axes[2].bar(embeddings, th_ratio, color="#dd8452", alpha=0.85)
    axes[2].set_title("Average Tail/Head Ratio", fontweight="bold")
    axes[2].tick_params(axis="x", rotation=45)
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> Leaderboard plots saved to {output_file}")


def save_run_metadata(results_summary, output_file=OUTPUT_DIR / "arrowspace_run_metadata.json"):
    payload = {
        "timestamp_unix": time.time(),
        "graph_params": graph_params,
        "tau_cosine": TAU_COSINE,
        "tau_taumode": TAU_TAUMODE,
        "tau_hybrid": TAU_HYBRID,
        "leaderboard_results": results_summary,
    }
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"  -> Metadata saved to {output_file}")


def main():
    print("=" * 80)
    print("ARROWSPACE EMBEDDING EVALUATOR + PLOTS")
    print("=" * 80)

    missing_configs = [k for k in CORPUS_FILES if k not in MODEL_CONFIGS]
    if missing_configs:
        raise KeyError(
            f"MODEL_CONFIGS is missing entries for the following CORPUS_FILES keys: "
            f"{missing_configs}. Add the corresponding model configuration before running."
        )

    results_summary = []
    detailed_metrics = []

    for emb_key, file_path in CORPUS_FILES.items():
        print(f"\n[{emb_key.upper()}] Starting Evaluation...")

        path = Path(file_path)
        if not path.exists():
            print(f"  -> [WARNING] File {file_path} not found. Skipping.")
            continue

        if emb_key not in MODEL_CONFIGS:
            raise RuntimeError(
                f"Corpus key {emb_key!r} has no entry in MODEL_CONFIGS. "
                "Every CORPUS_FILES key must have a matching MODEL_CONFIGS entry."
            )

        q_embs = get_query_embeddings(TEST_QUERIES, emb_key)
        if q_embs is None:
            continue

        print(f"  -> Loading Corpus NPY from {path.name}...")
        try:
            corpus_embs = np.load(path).astype(np.float64)
        except Exception as e:
            print(f"  -> [ERROR] Failed to load {path}: {e}")
            continue

        start_time = time.perf_counter()
        aspace, gl = (
            ArrowSpaceBuilder()
            .with_seed(42)
            .with_dims_reduction(enabled=False, eps=None)
            .with_sampling("simple", 1.0)
        ).build(graph_params, corpus_embs)
        build_time = time.perf_counter() - start_time

        metrics_accumulator = {
            "ndcg_t_c": [],
            "th_ratio_t": [],
            "tol_recall_t": [],
            "tail_cv_t": [],
            "ndcg_h_c": [],
            "th_ratio_h": [],
            "tol_recall_h": [],
            "tail_cv_h": [],
        }

        # For Test 17 specific plots
        all_results_17 = []
        comparison_metrics_17 = []
        tau_labels_17 = [TAU_DISPLAY["Cosine"], TAU_DISPLAY["Hybrid"], TAU_DISPLAY["Taumode"]]

        for qi, q in enumerate(TEST_QUERIES):
            res_cosine = aspace.search(q_embs[qi], gl, tau=TAU_COSINE)[:RESULTS_K]
            res_hybrid = aspace.search(q_embs[qi], gl, tau=TAU_HYBRID)[:RESULTS_K]
            res_taumode = aspace.search(q_embs[qi], gl, tau=TAU_TAUMODE)[:RESULTS_K]

            # Collect for test_17 plotting
            all_results_17.append((res_cosine, res_hybrid, res_taumode))
            min_len = min(len(res_cosine), len(res_hybrid), len(res_taumode))

            # Legacy Eval Embeddings metrics
            ndcg_t_c = compute_ndcg(res_taumode, res_cosine, NDCG_K)
            ndcg_h_c = compute_ndcg(res_hybrid, res_cosine, NDCG_K)
            tail_m_t = analyze_tail_distribution(res_taumode)
            tail_m_h = analyze_tail_distribution(res_hybrid)
            gt_ids = [idx for idx, _ in res_cosine]
            gt_scores = [sc for _, sc in res_cosine]

            # Extended Test 17 metrics collection
            spear_c_h, kendall_c_h = compute_ranking_metrics(res_cosine, res_hybrid)
            spear_c_t, kendall_c_t = compute_ranking_metrics(res_cosine, res_taumode)
            spear_h_t, kendall_h_t = compute_ranking_metrics(res_hybrid, res_taumode)

            tail_metrics_17 = analyze_tail_distribution_17(
                [res_cosine, res_hybrid, res_taumode],
                tau_labels_17,
                k_head=HEAD_K,
                k_tail=RESULTS_K,
            )

            recall_metrics_per_tau = {}
            for t_key, r_res in [
                ("Cosine", res_cosine),
                ("Hybrid", res_hybrid),
                ("Taumode", res_taumode),
            ]:
                r_ids = [idx for idx, _ in r_res]
                r_scores = [sc for _, sc in r_res]
                recall_metrics_per_tau[t_key] = compute_all_recall_metrics(
                    retrieved_ids=r_ids,
                    retrieved_scores=r_scores,
                    ground_truth_ids=gt_ids,
                    ground_truth_scores=gt_scores,
                )

            # Using tolerant recall from compute_all_recall_metrics for main accumulators to avoid re-computation
            tol_rec_t = recall_metrics_per_tau["Taumode"]["tolerant_recall"]
            tol_rec_h = recall_metrics_per_tau["Hybrid"]["tolerant_recall"]

            comparison_metrics_17.append(
                {
                    "query": q,
                    "min_length": min_len,
                    "spearman": (spear_c_h, spear_c_t, spear_h_t),
                    "kendall": (kendall_c_h, kendall_c_t, kendall_h_t),
                    "ndcg": (ndcg_h_c, ndcg_t_c, compute_ndcg(res_taumode, res_hybrid, NDCG_K)),
                    "tail_metrics": tail_metrics_17,
                    "recall_metrics": recall_metrics_per_tau,
                }
            )

            # Append to standard eval aggregators
            metrics_accumulator["ndcg_t_c"].append(ndcg_t_c)
            metrics_accumulator["th_ratio_t"].append(tail_m_t["tail_to_head_ratio"])
            metrics_accumulator["tail_cv_t"].append(tail_m_t["tail_cv"])
            metrics_accumulator["tol_recall_t"].append(tol_rec_t)

            metrics_accumulator["ndcg_h_c"].append(ndcg_h_c)
            metrics_accumulator["th_ratio_h"].append(tail_m_h["tail_to_head_ratio"])
            metrics_accumulator["tail_cv_h"].append(tail_m_h["tail_cv"])
            metrics_accumulator["tol_recall_h"].append(tol_rec_h)

            detailed_metrics.append(
                {
                    "embedding": emb_key,
                    "query_id": qi + 1,
                    "query_text": q,
                    "ndcg_taumode_vs_cosine": f"{ndcg_t_c:.6f}",
                    "tail_to_head_ratio_taumode": f"{tail_m_t['tail_to_head_ratio']:.6f}",
                    "tail_cv_taumode": f"{tail_m_t['tail_cv']:.6f}",
                    "tail_decay_rate_taumode": f"{tail_m_t.get('tail_decay_rate', 0.0):.6f}",
                    "tolerant_recall_taumode": f"{tol_rec_t:.6f}",
                    "ndcg_hybrid_vs_cosine": f"{ndcg_h_c:.6f}",
                    "tail_to_head_ratio_hybrid": f"{tail_m_h['tail_to_head_ratio']:.6f}",
                    "tail_cv_hybrid": f"{tail_m_h['tail_cv']:.6f}",
                    "tail_decay_rate_hybrid": f"{tail_m_h.get('tail_decay_rate', 0.0):.6f}",
                    "tolerant_recall_hybrid": f"{tol_rec_h:.6f}",
                }
            )

        avg_ndcg_t = np.mean(metrics_accumulator["ndcg_t_c"])
        avg_th_ratio_t = np.mean(metrics_accumulator["th_ratio_t"])
        avg_tol_rec_t = np.mean(metrics_accumulator["tol_recall_t"])
        avg_tail_cv_t = np.mean(metrics_accumulator["tail_cv_t"])

        avg_ndcg_h = np.mean(metrics_accumulator["ndcg_h_c"])
        avg_th_ratio_h = np.mean(metrics_accumulator["th_ratio_h"])
        avg_tol_rec_h = np.mean(metrics_accumulator["tol_recall_h"])
        avg_tail_cv_h = np.mean(metrics_accumulator["tail_cv_h"])

        comp_score_t = (
            (avg_ndcg_t * 100)
            + (avg_tol_rec_t * 100)
            + (avg_th_ratio_t * 50)
            - (avg_tail_cv_t * 10)
        )
        comp_score_h = (
            (avg_ndcg_h * 100)
            + (avg_tol_rec_h * 100)
            + (avg_th_ratio_h * 50)
            - (avg_tail_cv_h * 10)
        )

        results_summary.append(
            {
                "Embedding": emb_key,
                "Dims": MODEL_CONFIGS[emb_key]["dim"],
                "Avg_NDCG_Taumode": avg_ndcg_t,
                "Avg_NDCG_Hybrid": avg_ndcg_h,
                "Avg_Tol_Recall_Taumode": avg_tol_rec_t,
                "Avg_Tol_Recall_Hybrid": avg_tol_rec_h,
                "Avg_T/H_Ratio_Taumode": avg_th_ratio_t,
                "Avg_T/H_Ratio_Hybrid": avg_th_ratio_h,
                "Avg_Tail_CV_Taumode": avg_tail_cv_t,
                "Avg_Tail_CV_Hybrid": avg_tail_cv_h,
                "Comp_Score_Taumode": comp_score_t,
                "Comp_Score_Hybrid": comp_score_h,
                "Build_Time_s": build_time,
            }
        )

        # --- Generate Embedding-Specific Test 17 Plots ---
        print(f"  -> Generating extended visualizations for {emb_key.upper()}...")
        emb_plot_dir = PLOTS_DIR / f"plots_{emb_key}"
        emb_plot_dir.mkdir(parents=True, exist_ok=True)

        # Mocking IDs/Titles since they aren't loaded in eval_embeddings_arrowspace
        dummy_ids = [str(i) for i in range(len(corpus_embs))]
        dummy_titles = [f"Doc {i}" for i in range(len(corpus_embs))]

        plot_comparison(
            TEST_QUERIES,
            all_results_17,
            dummy_ids,
            dummy_titles,
            output_file=emb_plot_dir / "top25_comparison.png",
        )
        plot_tail_comparison(
            TEST_QUERIES,
            all_results_17,
            dummy_ids,
            dummy_titles,
            output_file=emb_plot_dir / "tail_analysis.png",
        )
        plot_semantic_recall_comparison(
            comparison_metrics_17, output_file=emb_plot_dir / "semantic_recall_comparison.png"
        )
        plot_metric_deltas(comparison_metrics_17, output_file=emb_plot_dir / "metric_deltas.png")
        plot_win_loss_heatmap(
            comparison_metrics_17, output_file=emb_plot_dir / "win_loss_heatmap.png"
        )
        plot_pareto_tradeoff(
            comparison_metrics_17, output_file=emb_plot_dir / "pareto_tradeoff.png"
        )

        headk_sweep_rows = run_headk_sweep(TEST_QUERIES, all_results_17, HEAD_K_SWEEP)
        plot_headk_sweep(headk_sweep_rows, output_file=emb_plot_dir / "headk_sweep.png")

        # Cleanup
        del aspace, gl, corpus_embs, q_embs
        gc.collect()

    if not results_summary:
        print("No valid results computed. Check file paths and models.")
        return

    results_summary = sorted(results_summary, key=lambda x: x["Comp_Score_Taumode"], reverse=True)

    print("\n" + "=" * 80)
    print("EXPORTING FULL REPORT (Leaderboard)")
    print("=" * 80)

    csv_path = OUTPUT_DIR / "arrowspace_embedding_leaderboard.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results_summary[0].keys())
        writer.writeheader()
        writer.writerows(results_summary)
    print(f"  -> Leaderboard summary saved to {csv_path}")

    save_detailed_metrics_to_csv(detailed_metrics)
    plot_leaderboard_metrics(results_summary)
    save_run_metadata(results_summary)

    print("\n" + "=" * 80)
    print(" FINAL LEADERBOARD (Sorted by Taumode)")
    print("=" * 80)
    for i, res in enumerate(results_summary):
        print(
            f"#{i+1:<4} | {res['Embedding']:<12} | {res['Dims']:<5} | TAUMODE SCORE: {res['Comp_Score_Taumode']:>7.2f} | HYBRID SCORE: {res['Comp_Score_Hybrid']:>7.2f}"
        )


if __name__ == "__main__":
    main()
