"""
Experiment 3 — Procrustes Alignment + Residual Drift.

Separates the base->finetuned shift into:
  (a) a meaningless global rotation of the whole 1024-d space, and
  (b) genuine per-item reshaping that survives the rotation.

Method
------
1. Orthogonal Procrustes: find R minimizing ||base - finetuned @ R||_F.
     M = finetuned.T @ base ; M = U S Vt ; R* = U @ Vt   (R orthogonal)
2. Per-item drift:
     raw_i      = 1 - cos(base_i, finetuned_i)
     residual_i = 1 - cos(base_i, (finetuned @ R*)_i)
   The gap raw - residual is the global-rotation component.
3. Explain the residual: OLS on log1p(popularity), avg_rating, title length,
   one-hot top_category; correlate with Exp-2 base->finetuned Jaccard.

Reads embeddings + the latest exp2_knn_shift Jaccard; writes experiments/exp3_procrustes/run_XXX/.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression

from seqrec_xai.paths import EMB_DIR, latest_run_dir, new_run_dir


def _unit(x: np.ndarray) -> np.ndarray:
    """Row-normalise to exactly unit length (base norms are ~1.0009, not 1.0)."""
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def procrustes_rotation(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, float]:
    """Orthogonal R minimising ||A - B @ R||_F.  Returns (R, det(R))."""
    M = B.T @ A                      # (d, d)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    return R, float(np.linalg.det(R))


def run() -> None:
    print("=" * 60)
    print("Experiment 3 — Procrustes Alignment + Residual Drift")
    print("=" * 60)

    out_dir = new_run_dir("exp3_procrustes")
    print(f"Output dir: {out_dir}")

    # --- load embeddings + metadata ---
    base = _unit(np.load(EMB_DIR / "base.npy").astype(np.float64))
    fine = _unit(np.load(EMB_DIR / "finetuned.npy").astype(np.float64))
    item_ids = np.load(EMB_DIR / "item_ids.npy")
    meta = pd.read_csv(EMB_DIR / "metadata.csv").set_index("asin").reindex(item_ids)
    print(f"  base {base.shape}  finetuned {fine.shape}")

    # --- 1. solve the global rotation ---
    R, detR = procrustes_rotation(base, fine)
    aligned = fine @ R
    print(f"\nProcrustes R: shape {R.shape}  det(R) = {detR:+.4f} "
          f"({'pure rotation' if detR > 0 else 'includes reflection'})")

    # --- 2. raw vs residual drift (1 - cosine; rows are unit-norm) ---
    raw = 1.0 - np.sum(base * fine, axis=1)
    residual = 1.0 - np.sum(base * aligned, axis=1)
    gap = raw - residual

    print(f"\n{'metric':<18}{'mean':>9}{'median':>9}{'std':>9}{'p05':>9}{'p95':>9}")
    for nm, v in (("raw_drift", raw), ("residual_drift", residual), ("gap", gap)):
        print(f"{nm:<18}{v.mean():>9.4f}{np.median(v):>9.4f}{v.std():>9.4f}"
              f"{np.percentile(v, 5):>9.4f}{np.percentile(v, 95):>9.4f}")

    rotation_share = 1.0 - residual.mean() / raw.mean()
    print(f"\nGlobal rotation explains {rotation_share*100:.1f}% of the mean raw drift.")
    assert residual.mean() < raw.mean(), "residual >= raw: R is inverted, use R.T"

    # --- 3a. regression of residual drift on item properties ---
    title_len = meta["title"].fillna("").str.split().apply(len).to_numpy(dtype=float)
    feats = pd.DataFrame({
        "log1p_pop": np.log1p(meta["popularity"].fillna(0).to_numpy(dtype=float)),
        "avg_rating": meta["avg_rating"].fillna(0).to_numpy(dtype=float),
        "title_len": title_len,
    })
    # standardise numeric features so coefficients are directly comparable
    num_cols = list(feats.columns)
    feats_std = (feats - feats.mean()) / feats.std()
    cat = pd.get_dummies(meta["top_category"].fillna("UNK"), prefix="cat", dtype=float)
    X = pd.concat([feats_std.reset_index(drop=True), cat.reset_index(drop=True)], axis=1)

    reg = LinearRegression().fit(X.to_numpy(), residual)
    r2 = reg.score(X.to_numpy(), residual)
    coef = dict(zip(X.columns, reg.coef_))
    print(f"\nOLS  residual ~ properties   R^2 = {r2:.4f}")
    print("  standardised numeric coefficients (drift per +1 SD):")
    for c in num_cols:
        print(f"    {c:<14} {coef[c]:+.5f}")

    # per-category mean residual (raw signal, easiest to read)
    cat_tbl = (pd.DataFrame({"top_category": meta["top_category"].values, "residual": residual})
               .groupby("top_category").agg(n=("residual", "size"),
                                            mean_residual=("residual", "mean"))
               .query("n >= 30").sort_values("mean_residual"))
    print("\n  mean residual drift by category (n>=30):")
    print(cat_tbl.to_string())

    # --- 3b. correlate residual with Exp-2 Jaccard ---
    knn_dir = latest_run_dir("exp2_knn_shift")
    jac = pd.read_csv(knn_dir / "exp2_jaccard.csv").set_index("asin").reindex(item_ids)
    corr = {}
    print("\nResidual drift vs Exp-2 base->finetuned Jaccard (expect negative):")
    for k in (10, 50):
        j = jac[f"jaccard_base__finetuned_k{k}"].to_numpy(dtype=float)
        pr = pearsonr(residual, j)
        sp = spearmanr(residual, j)
        corr[f"k{k}"] = {"pearson": float(pr.statistic), "spearman": float(sp.statistic)}
        print(f"  k={k:<3} pearson={pr.statistic:+.3f}  spearman={sp.statistic:+.3f}")

    # --- save artifacts ---
    np.save(out_dir / "procrustes_R.npy", R)
    per_item = pd.DataFrame({
        "asin": item_ids, "raw_drift": raw, "residual_drift": residual, "gap": gap,
        "popularity": meta["popularity"].values, "avg_rating": meta["avg_rating"].values,
        "top_category": meta["top_category"].values, "title_len": title_len,
    })
    per_item.to_csv(out_dir / "drift_per_item.csv", index=False)
    cat_tbl.to_csv(out_dir / "residual_by_category.csv")

    stats = {
        "det_R": detR,
        "raw_drift": {"mean": float(raw.mean()), "median": float(np.median(raw)), "std": float(raw.std())},
        "residual_drift": {"mean": float(residual.mean()), "median": float(np.median(residual)), "std": float(residual.std())},
        "rotation_share_of_mean": float(rotation_share),
        "ols_r2": float(r2),
        "ols_numeric_coef": {c: float(coef[c]) for c in num_cols},
        "residual_vs_jaccard": corr,
    }
    with open(out_dir / "exp3_procrustes.json", "w") as f:
        json.dump(stats, f, indent=2)

    # --- plot: raw vs residual drift distributions + residual-vs-jaccard scatter ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ax = axes[0]
    ax.hist(raw, bins=80, alpha=0.6, color="#7fb3d3", label="raw drift", density=True)
    ax.hist(residual, bins=80, alpha=0.6, color="#e67e22", label="residual drift", density=True)
    ax.axvline(raw.mean(), color="#7fb3d3", ls="--"); ax.axvline(residual.mean(), color="#e67e22", ls="--")
    ax.set_xlabel("1 - cosine"); ax.set_ylabel("Density")
    ax.set_title(f"Raw vs Residual Drift\n(rotation explains {rotation_share*100:.0f}% of mean)")
    ax.legend()

    ax2 = axes[1]
    j10 = jac["jaccard_base__finetuned_k10"].to_numpy(dtype=float)
    ax2.scatter(residual, j10, s=4, alpha=0.15, color="#2c3e50")
    ax2.set_xlabel("Residual drift (item-specific reshaping)")
    ax2.set_ylabel("Jaccard k=10 (neighbor survival)")
    ax2.set_title(f"Residual vs Neighbor Survival\npearson={corr['k10']['pearson']:+.2f}")

    plt.tight_layout()
    plt.savefig(out_dir / "exp3_procrustes.png", dpi=150, bbox_inches="tight")
    print(f"\nSaved artifacts + plot to {out_dir}")


if __name__ == "__main__":
    run()
