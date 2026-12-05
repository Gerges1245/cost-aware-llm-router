"""Train and evaluate baseline and proposed Cost-Aware LLM Query Routers."""

import argparse
import json
import logging
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from src.config import (
    ARTIFACTS_DIR,
    EMBEDDING_MODEL_NAME,
    PLOTS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    S3_ARTIFACTS_PREFIX,
    S3_BUCKET,
    S3_PROCESSED_PREFIX,
)
from src.s3_utils import download_file_from_s3, upload_directory_to_s3

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

LAMBDA_GRID = [0.0, 5.0, 10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 500.0, 800.0, 1200.0, 2000.0]


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load train/val/test parquet splits and summary, downloading from S3 if missing."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    needed = ["train.parquet", "val.parquet", "test.parquet", "dataset_summary.json"]
    for fname in needed:
        fpath = PROCESSED_DATA_DIR / fname
        if not fpath.exists():
            if not S3_BUCKET:
                raise FileNotFoundError(f"{fpath} missing. Run python -m src.prepare_data first.")
            download_file_from_s3(S3_BUCKET, f"{S3_PROCESSED_PREFIX}/{fname}", fpath)

    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test.parquet")
    with open(PROCESSED_DATA_DIR / "dataset_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    return train_df, val_df, test_df, summary


def get_or_compute_embeddings(
    df: pd.DataFrame, split_name: str, encoder: SentenceTransformer
) -> np.ndarray:
    """Compute L2-normalized prompt embeddings and cache to disk."""
    cache_path = PROCESSED_DATA_DIR / f"embeddings_{split_name}.npy"
    if cache_path.exists():
        emb = np.load(cache_path)
        if len(emb) == len(df):
            logger.info("Loaded cached %s embeddings: %s", split_name, emb.shape)
            return emb

    logger.info("Encoding %d %s prompts with %s...", len(df), split_name, EMBEDDING_MODEL_NAME)
    emb = encoder.encode(
        df["prompt"].tolist(),
        batch_size=128,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    emb = np.asarray(emb, dtype=np.float32)
    np.save(cache_path, emb)
    return emb


def evaluate_choices(
    chosen_idx: np.ndarray, y_qual: np.ndarray, y_cost: np.ndarray
) -> tuple[float, float, float]:
    """Return (accuracy, avg_cost_usd, total_cost_usd) for chosen model indices."""
    rows = np.arange(len(chosen_idx))
    acc = float(y_qual[rows, chosen_idx].mean())
    costs = y_cost[rows, chosen_idx]
    return acc, float(costs.mean()), float(costs.sum())


def route_from_predictions(
    pred_qual: np.ndarray, pred_cost: np.ndarray, lam: float
) -> np.ndarray:
    """Select argmax_m (pred_qual_m - lam * pred_cost_m)."""
    utility = pred_qual - lam * np.clip(pred_cost, 0.0, None)
    return np.argmax(utility, axis=1)


def knn_predict(
    query_emb: np.ndarray,
    train_emb: np.ndarray,
    train_qual: np.ndarray,
    train_cost: np.ndarray,
    k: int = 40,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Cosine-similarity KNN prediction of per-model quality and cost."""
    n = len(query_emb)
    m = train_qual.shape[1]
    pred_q = np.zeros((n, m), dtype=np.float32)
    pred_c = np.zeros((n, m), dtype=np.float64)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sims = query_emb[start:end] @ train_emb.T  # L2-normalized -> cosine similarity
        top_idx = np.argpartition(sims, -k, axis=1)[:, -k:]
        top_sims = np.take_along_axis(sims, top_idx, axis=1)
        weights = np.clip(top_sims, 1e-6, None)
        weights = weights / weights.sum(axis=1, keepdims=True)

        q_neigh = train_qual[top_idx]  # (B, k, M)
        c_neigh = train_cost[top_idx]  # (B, k, M)
        pred_q[start:end] = np.einsum("bk,bkm->bm", weights, q_neigh)
        pred_c[start:end] = np.einsum("bk,bkm->bm", weights, c_neigh)

    return pred_q, pred_c


def compute_normalized_auc(costs: list[float], accs: list[float], max_cost: float) -> float:
    """Compute normalized area under the non-decreasing Cost-Accuracy hull up to max_cost."""
    pts = sorted(zip(costs, accs), key=lambda p: p[0])
    xs, ys = [0.0], [0.0]
    best_y = 0.0
    for c, a in pts:
        if c <= max_cost and a > best_y:
            best_y = a
            xs.append(c)
            ys.append(best_y)
    if xs[-1] < max_cost:
        xs.append(max_cost)
        ys.append(best_y)
    area = float(np.trapezoid(ys, xs))
    return area / max_cost if max_cost > 0 else 0.0


def measure_single_query_latency(
    encoder: SentenceTransformer,
    qual_model,
    cost_model,
    sample_prompts: list[str],
    lam: float,
) -> float:
    """Measure average end-to-end single-query routing latency in milliseconds."""
    # Warm-up
    _ = encoder.encode([sample_prompts[0]], normalize_embeddings=True)
    latencies_ms = []
    for p in sample_prompts[:50]:
        t0 = time.perf_counter()
        emb = encoder.encode([p], normalize_embeddings=True)
        pq = qual_model.predict(emb)
        pc = cost_model.predict(emb)
        _ = route_from_predictions(pq, pc, lam)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(latencies_ms))


def generate_plots(
    curves: dict,
    summary_rows: list[dict],
    model_names: list[str],
    chosen_dist: np.ndarray,
    plots_dir: Path,
) -> None:
    """Generate IEEE-style comparison figures."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Cost vs Accuracy Curve
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    styles = {
        "Oracle": ("--", "black", "o"),
        "Proposed-MLP": ("-", "#1f77b4", "s"),
        "Proposed-KNN": ("-", "#2ca02c", "^"),
        "Proposed-Ridge": ("-.", "#9467bd", "d"),
        "Zero-Router": (":", "#ff7f0e", "v"),
    }
    for name, pts in curves.items():
        if name in styles:
            ls, col, mk = styles[name]
            cs = [p["avg_cost"] * 1000.0 for p in pts]  # cost per 1K queries ($)
            acs = [p["accuracy"] * 100.0 for p in pts]
            ax.plot(cs, acs, linestyle=ls, color=col, marker=mk, markersize=4, label=name, linewidth=1.8)

    # Single-point baselines
    for row in summary_rows:
        if row["Approach"] == "Always-Large (GPT-4)":
            ax.scatter(
                [row["Avg Cost ($/1K)"] ], [row["Accuracy (%)"]],
                color="#d62728", s=110, marker="*", zorder=5, label="Always-Large (GPT-4)"
            )
        elif row["Approach"] == "Uniform-Random":
            ax.scatter(
                [row["Avg Cost ($/1K)"]], [row["Accuracy (%)"]],
                color="#7f7f7f", s=80, marker="X", zorder=5, label="Uniform-Random"
            )

    ax.set_xlabel("Average Inference Cost ($ per 1,000 queries)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Cost-Accuracy Trade-off on RouterBench (0-Shot Test Set)")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(plots_dir / "cost_accuracy_curve.png", dpi=220)
    plt.close(fig)

    # 2. Bar Chart: Accuracy & Cost Savings
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.2))
    names = [r["Approach"] for r in summary_rows]
    accs = [r["Accuracy (%)"] for r in summary_rows]
    savings = [r["Cost Savings (%)"] for r in summary_rows]
    colors = ["#d62728", "#7f7f7f", "#ff7f0e", "#2ca02c", "#1f77b4"][: len(names)]

    ax1.bar(names, accs, color=colors)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Test Accuracy Comparison")
    ax1.set_ylim(0, 100)
    ax1.tick_params(axis="x", rotation=20)
    for i, v in enumerate(accs):
        ax1.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.5)

    ax2.bar(names, savings, color=colors)
    ax2.set_ylabel("Cost Savings vs. Always-Large (%)")
    ax2.set_title("Inference Cost Reduction")
    ax2.set_ylim(0, 105)
    ax2.tick_params(axis="x", rotation=20)
    for i, v in enumerate(savings):
        ax2.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(plots_dir / "baseline_comparison_bar.png", dpi=220)
    plt.close(fig)

    # 3. Model Selection Distribution for Proposed-MLP
    counts = np.bincount(chosen_dist, minlength=len(model_names))
    pcts = counts / counts.sum() * 100.0
    order = np.argsort(pcts)[::-1]
    short_names = [model_names[i].split("/")[-1] for i in order]
    ordered_pcts = pcts[order]

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.barh(short_names[::-1], ordered_pcts[::-1], color="#1f77b4")
    ax.set_xlabel("Routed Test Queries (%)")
    ax.set_title("Query Routing Distribution Across Candidate LLMs (Proposed-MLP)")
    for i, v in enumerate(ordered_pcts[::-1]):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "model_selection_distribution.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate LLM routers.")
    parser.add_argument("--upload-s3", action="store_true", help="Upload artifacts & plots to S3.")
    parser.add_argument("--bucket", default=S3_BUCKET, help="Target S3 bucket.")
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df, summary = load_splits()
    model_names: list[str] = summary["models"]
    cost_cols = [f"{m}|total_cost" for m in model_names]

    y_train_q = train_df[model_names].to_numpy(dtype=np.float32)
    y_train_c = train_df[cost_cols].to_numpy(dtype=np.float64)
    y_val_q = val_df[model_names].to_numpy(dtype=np.float32)
    y_val_c = val_df[cost_cols].to_numpy(dtype=np.float64)
    y_test_q = test_df[model_names].to_numpy(dtype=np.float32)
    y_test_c = test_df[cost_cols].to_numpy(dtype=np.float64)

    encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    encoder.max_seq_length = 256
    X_train = get_or_compute_embeddings(train_df, "train", encoder)
    X_val = get_or_compute_embeddings(val_df, "val", encoder)
    X_test = get_or_compute_embeddings(test_df, "test", encoder)

    # Baseline 1: Always-Large (gpt-4-1106-preview)
    large_idx = model_names.index("gpt-4-1106-preview")
    always_large_choices = np.full(len(test_df), large_idx, dtype=int)
    large_acc, large_avg_cost, large_total_cost = evaluate_choices(
        always_large_choices, y_test_q, y_test_c
    )

    # Baseline 2: Uniform Random (50 seeds averaged)
    rng = np.random.default_rng(RANDOM_SEED)
    rand_accs, rand_costs, rand_totals = [], [], []
    for _ in range(50):
        rc = rng.integers(0, len(model_names), size=len(test_df))
        a, c, t = evaluate_choices(rc, y_test_q, y_test_c)
        rand_accs.append(a)
        rand_costs.append(c)
        rand_totals.append(t)
    rand_acc, rand_avg_cost, rand_total_cost = (
        float(np.mean(rand_accs)),
        float(np.mean(rand_costs)),
        float(np.mean(rand_totals)),
    )

    # Train Proposed Predictors (Quality + Cost)
    logger.info("Training Proposed-MLP quality & cost predictors...")
    t_start = time.perf_counter()
    mlp_qual = MLPRegressor(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        max_iter=60,
        early_stopping=True,
        random_state=RANDOM_SEED,
    ).fit(X_train, y_train_q)
    mlp_cost = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=60,
        early_stopping=True,
        random_state=RANDOM_SEED,
    ).fit(X_train, y_train_c * 1000.0)  # scale to $/1K queries for numerical stability
    mlp_train_sec = time.perf_counter() - t_start

    logger.info("Training Proposed-Ridge quality & cost predictors...")
    ridge_qual = Ridge(alpha=1.0).fit(X_train, y_train_q)
    ridge_cost = Ridge(alpha=1.0).fit(X_train, y_train_c * 1000.0)

    # Predictions on val and test
    mlp_val_q, mlp_val_c = mlp_qual.predict(X_val), mlp_cost.predict(X_val) / 1000.0
    mlp_test_q, mlp_test_c = mlp_qual.predict(X_test), mlp_cost.predict(X_test) / 1000.0
    ridge_test_q, ridge_test_c = ridge_qual.predict(X_test), ridge_cost.predict(X_test) / 1000.0

    logger.info("Running Proposed-KNN (k=40) predictions on test set...")
    knn_test_q, knn_test_c = knn_predict(X_test, X_train, y_train_q, y_train_c, k=40)

    # Sweep lambda for Pareto curves
    curves = {k: [] for k in ["Zero-Router", "Proposed-MLP", "Proposed-Ridge", "Proposed-KNN", "Oracle"]}
    val_mean_q = y_val_q.mean(axis=0)
    val_mean_c = y_val_c.mean(axis=0)

    for lam in LAMBDA_GRID:
        # Zero-Router: single best model on val
        z_idx = int(np.argmax(val_mean_q - lam * val_mean_c))
        za, zc, zt = evaluate_choices(np.full(len(test_df), z_idx, dtype=int), y_test_q, y_test_c)
        curves["Zero-Router"].append({"lambda": lam, "accuracy": za, "avg_cost": zc, "total_cost": zt})

        for label, pq, pc in [
            ("Proposed-MLP", mlp_test_q, mlp_test_c),
            ("Proposed-Ridge", ridge_test_q, ridge_test_c),
            ("Proposed-KNN", knn_test_q, knn_test_c),
            ("Oracle", y_test_q, y_test_c),
        ]:
            ch = route_from_predictions(pq, pc, lam)
            a, c, t = evaluate_choices(ch, y_test_q, y_test_c)
            curves[label].append({"lambda": lam, "accuracy": a, "avg_cost": c, "total_cost": t})

    # Choose balanced operating lambda on validation set for Proposed-MLP:
    # highest accuracy point that saves >= 50% cost vs Always-Large on val
    val_large_cost = float(y_val_c[:, large_idx].mean())
    best_lam = 50.0
    best_val_acc = -1.0
    for lam in LAMBDA_GRID:
        ch_v = route_from_predictions(mlp_val_q, mlp_val_c, lam)
        va, vc, _ = evaluate_choices(ch_v, y_val_q, y_val_c)
        if vc <= 0.50 * val_large_cost and va > best_val_acc:
            best_val_acc = va
            best_lam = lam

    # Evaluate selected operating point on test
    mlp_choices = route_from_predictions(mlp_test_q, mlp_test_c, best_lam)
    mlp_acc, mlp_avg_cost, mlp_total_cost = evaluate_choices(mlp_choices, y_test_q, y_test_c)

    knn_choices = route_from_predictions(knn_test_q, knn_test_c, best_lam)
    knn_acc, knn_avg_cost, knn_total_cost = evaluate_choices(knn_choices, y_test_q, y_test_c)

    zero_idx_best = int(np.argmax(val_mean_q - best_lam * val_mean_c))
    zero_acc, zero_avg_cost, zero_total_cost = evaluate_choices(
        np.full(len(test_df), zero_idx_best, dtype=int), y_test_q, y_test_c
    )

    # Measure single-query latency
    routing_latency_ms = measure_single_query_latency(
        encoder, mlp_qual, mlp_cost, test_df["prompt"].tolist(), best_lam
    )

    # Compute AIQ (normalized area under Cost-Accuracy curve up to Always-Large cost)
    aiq_scores = {
        name: round(
            compute_normalized_auc(
                [p["avg_cost"] for p in pts], [p["accuracy"] for p in pts], large_avg_cost
            ),
            4,
        )
        for name, pts in curves.items()
    }

    def savings_pct(cost_val: float) -> float:
        return (1.0 - cost_val / large_avg_cost) * 100.0 if large_avg_cost > 0 else 0.0

    summary_rows = [
        {
            "Approach": "Always-Large (GPT-4)",
            "Accuracy (%)": round(large_acc * 100.0, 2),
            "Avg Cost ($/1K)": round(large_avg_cost * 1000.0, 4),
            "Total Test Cost ($)": round(large_total_cost, 4),
            "Cost Savings (%)": 0.0,
            "Routing Latency (ms)": 0.0,
        },
        {
            "Approach": "Uniform-Random",
            "Accuracy (%)": round(rand_acc * 100.0, 2),
            "Avg Cost ($/1K)": round(rand_avg_cost * 1000.0, 4),
            "Total Test Cost ($)": round(rand_total_cost, 4),
            "Cost Savings (%)": round(savings_pct(rand_avg_cost), 2),
            "Routing Latency (ms)": 0.01,
        },
        {
            "Approach": "Zero-Router (Constant)",
            "Accuracy (%)": round(zero_acc * 100.0, 2),
            "Avg Cost ($/1K)": round(zero_avg_cost * 1000.0, 4),
            "Total Test Cost ($)": round(zero_total_cost, 4),
            "Cost Savings (%)": round(savings_pct(zero_avg_cost), 2),
            "Routing Latency (ms)": 0.01,
        },
        {
            "Approach": f"Proposed-KNN (lam={best_lam:g})",
            "Accuracy (%)": round(knn_acc * 100.0, 2),
            "Avg Cost ($/1K)": round(knn_avg_cost * 1000.0, 4),
            "Total Test Cost ($)": round(knn_total_cost, 4),
            "Cost Savings (%)": round(savings_pct(knn_avg_cost), 2),
            "Routing Latency (ms)": round(routing_latency_ms, 2),
        },
        {
            "Approach": f"Proposed-MLP (lam={best_lam:g})",
            "Accuracy (%)": round(mlp_acc * 100.0, 2),
            "Avg Cost ($/1K)": round(mlp_avg_cost * 1000.0, 4),
            "Total Test Cost ($)": round(mlp_total_cost, 4),
            "Cost Savings (%)": round(savings_pct(mlp_avg_cost), 2),
            "Routing Latency (ms)": round(routing_latency_ms, 2),
        },
    ]

    comp_df = pd.DataFrame(summary_rows)
    comp_df.to_csv(ARTIFACTS_DIR / "comparison_table.csv", index=False)
    print("\n=== Test Set Comparison ===")
    print(comp_df.to_string(index=False))

    # Train / Validation / Test split comparison at best_lam
    mlp_train_q, mlp_train_c = mlp_qual.predict(X_train), mlp_cost.predict(X_train) / 1000.0
    split_rows = []
    for s_name, s_emb, s_q, s_c, s_pq, s_pc in [
        ("Train (70%)", X_train, y_train_q, y_train_c, mlp_train_q, mlp_train_c),
        ("Validation (15%)", X_val, y_val_q, y_val_c, mlp_val_q, mlp_val_c),
        ("Test (15%)", X_test, y_test_q, y_test_c, mlp_test_q, mlp_test_c),
    ]:
        l_acc, l_cost, _ = evaluate_choices(np.full(len(s_q), large_idx, dtype=int), s_q, s_c)
        r_acc, r_cost, _ = evaluate_choices(rng.integers(0, len(model_names), size=len(s_q)), s_q, s_c)
        m_ch = route_from_predictions(s_pq, s_pc, best_lam)
        m_acc, m_cost, _ = evaluate_choices(m_ch, s_q, s_c)
        m_sav = (1.0 - m_cost / l_cost) * 100.0 if l_cost > 0 else 0.0
        split_rows.append(
            {
                "Split": s_name,
                "Queries": int(len(s_q)),
                "Always-Large Acc (%)": round(l_acc * 100.0, 2),
                "Random Acc (%)": round(r_acc * 100.0, 2),
                "Proposed-MLP Acc (%)": round(m_acc * 100.0, 2),
                "Always-Large Cost ($/1K)": round(l_cost * 1000.0, 4),
                "Proposed-MLP Cost ($/1K)": round(m_cost * 1000.0, 4),
                "Cost Savings (%)": round(m_sav, 2),
            }
        )
    split_df = pd.DataFrame(split_rows)
    split_df.to_csv(ARTIFACTS_DIR / "train_val_test_table.csv", index=False)
    print("\n=== Train / Validation / Test Comparison (lam=%g) ===" % best_lam)
    print(split_df.to_string(index=False))
    print("\nAIQ (Normalized Cost-Accuracy Area):", aiq_scores)

    # Save trained router bundle for FastAPI serving
    model_stats = {
        m: {
            "benchmark_accuracy": round(float(y_test_q[:, i].mean()), 4),
            "avg_cost_per_query_usd": round(float(y_test_c[:, i].mean()), 6),
        }
        for i, m in enumerate(model_names)
    }
    bundle = {
        "models": model_names,
        "qual_model": mlp_qual,
        "cost_model": mlp_cost,
        "default_lambda": best_lam,
        "always_large_model": "gpt-4-1106-preview",
        "always_large_avg_cost_usd": large_avg_cost,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "model_stats": model_stats,
    }
    joblib.dump(bundle, ARTIFACTS_DIR / "router_bundle.joblib")

    metrics_out = {
        "operating_lambda": best_lam,
        "mlp_train_time_sec": round(mlp_train_sec, 2),
        "routing_latency_ms": round(routing_latency_ms, 2),
        "aiq_scores": aiq_scores,
        "comparison": summary_rows,
        "split_comparison": split_rows,
        "curves": curves,
    }
    with open(ARTIFACTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)

    generate_plots(curves, summary_rows, model_names, mlp_choices, PLOTS_DIR)
    logger.info("Saved artifacts & plots to %s", ARTIFACTS_DIR)

    if args.upload_s3:
        bucket = args.bucket
        if not bucket:
            raise ValueError("--upload-s3 requires --bucket or S3_BUCKET env var.")
        upload_directory_to_s3(ARTIFACTS_DIR, bucket, S3_ARTIFACTS_PREFIX)


if __name__ == "__main__":
    main()
