"""
Experiment 2 (compute) — KNN Shift: build kNN graphs + Neighborhood Jaccard.

This script ONLY computes and saves. Analysis (stratification by category /
popularity / rating) lives in exp2_analyze.py so we never recompute graphs.

Saves to experiments/exp2_knn_shift/run_XXX/:
  knn_idx_{space}_k{K}.npy   — (N, K) int32 neighbor indices per space
  knn_sim_{space}_k{K}.npy   — (N, K) float32 neighbor cosine sims per space
  exp2_jaccard.csv           — per-item Jaccard for each space pair, at each K

The kNN graphs are reused by Experiments 3, 5, 6 — build once, read everywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from seqrec_xai.paths import EMB_DIR, new_run_dir

SPACES = {
    "base": "base.npy",
    "finetuned": "finetuned.npy",
    "finetuned_rated": "finetuned_rated.npy",
}
KS = [10, 50]
# Pairs of spaces we want to compare neighborhoods between.
PAIRS = [
    ("base", "finetuned"),
    ("finetuned", "finetuned_rated"),
    ("base", "finetuned_rated"),
]


def build_knn(embs: np.ndarray, k: int, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k cosine neighbors (excluding self), computed in row chunks.

    Returns (idx, sim): both (N, k). idx[i] = indices of i's k nearest neighbors,
    sim[i] = their cosine similarities, sorted descending.
    """
    n = len(embs)
    idx_out = np.empty((n, k), dtype=np.int32)
    sim_out = np.empty((n, k), dtype=np.float32)

    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        # (chunk, N) cosine sims — embeddings are unit-norm so dot = cosine
        S = embs[start:end] @ embs.T
        # Exclude self by setting the diagonal entry to -inf
        for local_i, global_i in enumerate(range(start, end)):
            S[local_i, global_i] = -np.inf
        # Top-k via argpartition (O(N) per row), then sort just those k
        part = np.argpartition(-S, kth=k - 1, axis=1)[:, :k]
        rows = np.arange(end - start)[:, None]
        part_sims = S[rows, part]
        order = np.argsort(-part_sims, axis=1)
        idx_out[start:end] = part[rows, order]
        sim_out[start:end] = part_sims[rows, order]

    return idx_out, sim_out


def jaccard_rows(a_idx: np.ndarray, b_idx: np.ndarray) -> np.ndarray:
    """Per-row Jaccard overlap of two (N, k) neighbor-index arrays."""
    n = a_idx.shape[0]
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        sa = set(a_idx[i].tolist())
        sb = set(b_idx[i].tolist())
        inter = len(sa & sb)
        union = len(sa | sb)
        out[i] = inter / union if union else 0.0
    return out


def run() -> None:
    print("=" * 60)
    print("Experiment 2 — KNN Shift (compute)")
    print("=" * 60)

    run_dir = new_run_dir("exp2_knn_shift")
    print(f"Output dir: {run_dir}")

    item_ids = np.load(EMB_DIR / "item_ids.npy")

    # --- build & save kNN graphs for each space at each K ---
    knn_idx: dict[tuple[str, int], np.ndarray] = {}
    for name, fname in SPACES.items():
        embs = np.load(EMB_DIR / fname).astype(np.float32)
        for k in KS:
            print(f"\nBuilding kNN  space={name}  k={k} ...")
            idx, sim = build_knn(embs, k=k)
            knn_idx[(name, k)] = idx
            np.save(run_dir / f"knn_idx_{name}_k{k}.npy", idx)
            np.save(run_dir / f"knn_sim_{name}_k{k}.npy", sim)
            print(f"  saved knn_idx_{name}_k{k}.npy  {idx.shape}")

    # --- per-item Jaccard for each pair, each K ---
    print("\nComputing Neighborhood Jaccard ...")
    df = pd.DataFrame({"asin": item_ids})
    summary: list[str] = []
    for a, b in PAIRS:
        for k in KS:
            col = f"jaccard_{a}__{b}_k{k}"
            j = jaccard_rows(knn_idx[(a, k)], knn_idx[(b, k)])
            df[col] = j
            line = f"  {col:<42}  mean={j.mean():.4f}  median={np.median(j):.4f}"
            print(line)
            summary.append(line.strip())

    out_csv = run_dir / "exp2_jaccard.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved per-item Jaccard to {out_csv}  ({len(df)} rows)")

    with open(run_dir / "summary.txt", "w") as f:
        f.write("Experiment 2 — KNN Shift\n")
        f.write("\n".join(summary) + "\n")


if __name__ == "__main__":
    run()
