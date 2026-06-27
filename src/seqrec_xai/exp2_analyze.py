"""
Experiment 2 (analyze) — stratify KNN-shift Jaccard by category & popularity,
compute cross-category neighbor purity, and dump the full readable 50-neighbor table.

Reads the latest exp2_knn_shift run; writes analysis into experiments/exp2_analysis/run_XXX/.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from seqrec_xai.paths import EMB_DIR, latest_run_dir, new_run_dir

SPACES = ["base", "finetuned", "finetuned_rated"]


def load_inputs():
    knn_dir = latest_run_dir("exp2_knn_shift")
    item_ids = np.load(EMB_DIR / "item_ids.npy")
    meta = pd.read_csv(EMB_DIR / "metadata.csv")
    jac = pd.read_csv(knn_dir / "exp2_jaccard.csv")

    # Align metadata to the embedding/knn index order (item_ids).
    meta_by_asin = meta.set_index("asin").reindex(item_ids)
    knn_idx = {
        (s, k): np.load(knn_dir / f"knn_idx_{s}_k{k}.npy")
        for s in SPACES for k in (10, 50)
    }
    return knn_dir, item_ids, meta, meta_by_asin, jac, knn_idx


import re

_STOP = {
    "the", "a", "an", "of", "for", "with", "and", "in", "to", "by", "on",
    "oz", "ml", "fl", "pack", "set", "size", "count", "ct", "pcs", "pc",
}


def tokenize_title(title: str) -> set[str]:
    """Lowercase word tokens, drop stopwords / pure-number / unit tokens."""
    if not isinstance(title, str):
        return set()
    toks = re.findall(r"[a-z0-9]+", title.lower())
    return {t for t in toks if t not in _STOP and not t.isdigit() and len(t) > 1}


def neighbor_signals(
    knn_idx: np.ndarray,
    cat_codes: np.ndarray,
    ratings: np.ndarray,
    token_sets: list[set],
) -> dict[str, np.ndarray]:
    """Per-item neighborhood homogeneity along three axes.

    cat_purity      : fraction of neighbors sharing the item's top_category
    rating_mad      : mean |rating - neighbor_rating| (neighbors w/ rating>0 only)
    title_overlap   : mean lexical Jaccard of title token sets to neighbors
    """
    n, k = knn_idx.shape
    cat_purity = np.full(n, np.nan, dtype=np.float32)
    rating_mad = np.full(n, np.nan, dtype=np.float32)
    title_overlap = np.full(n, np.nan, dtype=np.float32)

    for i in range(n):
        nbrs = knn_idx[i]

        # category purity
        ci = cat_codes[i]
        if ci >= 0:
            cat_purity[i] = np.mean(cat_codes[nbrs] == ci)

        # rating homogeneity (skip items / neighbors with unknown rating=0)
        ri = ratings[i]
        if ri > 0:
            nb_r = ratings[nbrs]
            valid = nb_r > 0
            if valid.any():
                rating_mad[i] = np.mean(np.abs(nb_r[valid] - ri))

        # title-word overlap (lexical Jaccard)
        ti = token_sets[i]
        if ti:
            overlaps = []
            for nb in nbrs:
                tn = token_sets[nb]
                if tn:
                    inter = len(ti & tn)
                    union = len(ti | tn)
                    overlaps.append(inter / union if union else 0.0)
            if overlaps:
                title_overlap[i] = float(np.mean(overlaps))

    return {
        "cat_purity": cat_purity,
        "rating_mad": rating_mad,
        "title_overlap": title_overlap,
    }


def run() -> None:
    print("=" * 60)
    print("Experiment 2 — KNN Shift (analyze)")
    print("=" * 60)

    knn_dir, item_ids, meta, meta_by_asin, jac, knn_idx = load_inputs()
    out_dir = new_run_dir("exp2_analysis")
    print(f"Inputs from: {knn_dir}")
    print(f"Output dir : {out_dir}")

    # Merge per-item Jaccard with metadata
    df = jac.merge(meta, on="asin", how="left")
    JCOL = "jaccard_base__finetuned_k10"   # primary shift metric
    JCOL50 = "jaccard_base__finetuned_k50"

    # ---------------------------------------------------------------- popularity
    # Equal-sized deciles via rank (popularity has many ties at low counts).
    rank = df["popularity"].rank(method="first")
    df["pop_decile"] = pd.qcut(rank, 10, labels=range(1, 11)).astype(int)
    pop_tbl = df.groupby("pop_decile").agg(
        n=("asin", "size"),
        pop_min=("popularity", "min"),
        pop_max=("popularity", "max"),
        jaccard_k10=(JCOL, "mean"),
        jaccard_k50=(JCOL50, "mean"),
    ).reset_index()
    print("\n--- Jaccard (base→finetuned) by popularity decile ---")
    print(pop_tbl.to_string(index=False))
    pop_tbl.to_csv(out_dir / "jaccard_by_popularity.csv", index=False)

    # ---------------------------------------------------------------- category
    cat_tbl = df[df["top_category"].notna() & (df["top_category"] != "")].groupby("top_category").agg(
        n=("asin", "size"),
        jaccard_k10=(JCOL, "mean"),
        jaccard_k50=(JCOL50, "mean"),
    ).reset_index()
    cat_tbl = cat_tbl[cat_tbl["n"] >= 30].sort_values("jaccard_k10")
    print("\n--- Jaccard (base→finetuned) by category (n>=30) ---")
    print(cat_tbl.to_string(index=False))
    cat_tbl.to_csv(out_dir / "jaccard_by_category.csv", index=False)

    # ---------------------------------------------------------------- neighbor signals
    cat_series = meta_by_asin["top_category"].fillna("")
    cat_codes = pd.Categorical(cat_series).codes.copy()
    cat_codes[cat_series.values == ""] = -1   # unknown category
    ratings = meta_by_asin["avg_rating"].fillna(0).to_numpy(dtype=float)
    token_sets = [tokenize_title(t) for t in meta_by_asin["title"].values]

    print("\n--- Neighborhood homogeneity by space (category / rating / title-words) ---")
    print(f"  {'space':<16} {'k':>3}  {'cat_purity':>11} {'rating_MAD':>11} {'title_overlap':>14}")
    sig_rows = []
    per_item_k50: dict[str, np.ndarray] = {}
    for s in SPACES:
        for k in (10, 50):
            sig = neighbor_signals(knn_idx[(s, k)], cat_codes, ratings, token_sets)
            row = {
                "space": s, "k": k,
                "cat_purity": float(np.nanmean(sig["cat_purity"])),
                "rating_mad": float(np.nanmean(sig["rating_mad"])),
                "title_overlap": float(np.nanmean(sig["title_overlap"])),
            }
            sig_rows.append(row)
            print(f"  {s:<16} {k:>3}  {row['cat_purity']:>11.4f} "
                  f"{row['rating_mad']:>11.4f} {row['title_overlap']:>14.4f}")
            if k == 50:
                for key, arr in sig.items():
                    per_item_k50[f"{key}_{s}_k50"] = arr
    pd.DataFrame(sig_rows).to_csv(out_dir / "neighbor_signals.csv", index=False)

    # per-item neighbor signals (k=50) merged with metadata, for later stratification
    per_item_df = pd.DataFrame({"asin": item_ids, **per_item_k50})
    per_item_df = per_item_df.merge(meta, on="asin", how="left")
    per_item_df.to_csv(out_dir / "neighbor_signals_per_item_k50.csv", index=False)

    # ---------------------------------------------------------------- full 50-NN table
    print("\nBuilding full readable 50-neighbor table (all items, all spaces) ...")
    titles = meta_by_asin["title"].values
    cats = meta_by_asin["top_category"].values
    long_rows = []
    K = 50
    for s in SPACES:
        idx = knn_idx[(s, K)]
        sim = np.load(knn_dir / f"knn_sim_{s}_k{K}.npy")
        for i in range(len(item_ids)):
            for rank_j in range(K):
                nb = idx[i, rank_j]
                long_rows.append((
                    item_ids[i], titles[i], cats[i], s, rank_j + 1,
                    item_ids[nb], titles[nb], cats[nb], float(sim[i, rank_j]),
                ))
    nn_df = pd.DataFrame(long_rows, columns=[
        "item_asin", "item_title", "item_category",
        "space", "rank", "neighbor_asin", "neighbor_title",
        "neighbor_category", "cosine_sim",
    ])
    nn_path = out_dir / "neighbors_k50_full.csv.gz"
    nn_df.to_csv(nn_path, index=False, compression="gzip")
    print(f"  saved {nn_path}  ({len(nn_df):,} rows)")


if __name__ == "__main__":
    run()
