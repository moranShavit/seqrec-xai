"""
Experiment 3 (analyze) — visualise residual drift against item properties and
find which title words mark the most-reshaped products.

Reads the latest exp3_procrustes run (drift_per_item.csv) + metadata; writes
plots and word/bin tables to experiments/exp3_analysis/run_XXX/.

Word-residual marginal
----------------------
For each word w:  mean_residual(w) = mean{ residual_i : w in title_i }
High  -> w marks products fine-tuning genuinely reshuffled (rotation removed).
Low   -> w marks products the base model already placed well.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from seqrec_xai.paths import EMB_DIR, latest_run_dir, new_run_dir
from seqrec_xai.exp2_analyze import tokenize_title

MIN_WORD_COUNT = 25   # min occurrences for a word's mean to be stable
TOP_N = 20            # movers / stable words to print
PLOT_N = 30           # movers / stable words in the dedicated word figure


def _binned_mean(x: np.ndarray, y: np.ndarray, bins) -> pd.DataFrame:
    """Mean +/- SEM of y within quantile bins of x (ignores NaN/zero-x rows)."""
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    d = d[d["x"] > 0] if (d["x"] <= 0).any() else d
    d["bin"] = pd.qcut(d["x"].rank(method="first"), bins, labels=False)
    g = d.groupby("bin").agg(x_mid=("x", "median"), y_mean=("y", "mean"),
                             y_sem=("y", "sem"), n=("y", "size")).reset_index()
    return g


def run() -> None:
    print("=" * 60)
    print("Experiment 3 — Residual Drift (analyze)")
    print("=" * 60)

    src = latest_run_dir("exp3_procrustes")
    out_dir = new_run_dir("exp3_analysis")
    print(f"Inputs from: {src}")
    print(f"Output dir : {out_dir}")

    df = pd.read_csv(src / "drift_per_item.csv")
    meta = pd.read_csv(EMB_DIR / "metadata.csv")[["asin", "title"]]
    df = df.merge(meta, on="asin", how="left")
    residual = df["residual_drift"].to_numpy(dtype=float)
    global_mean = residual.mean()
    print(f"\nGlobal mean residual = {global_mean:.4f}  (n={len(df)})")

    # ---------------------------------------------------------------- binned trends
    pop_bin = _binned_mean(np.log1p(df["popularity"].to_numpy(dtype=float)), residual, 10)
    rate_bin = _binned_mean(df["avg_rating"].to_numpy(dtype=float), residual, 8)
    cat_tbl = (df.groupby("top_category")
               .agg(n=("residual_drift", "size"), mean_residual=("residual_drift", "mean"),
                    sem=("residual_drift", "sem"))
               .query("n >= 30").sort_values("mean_residual"))
    pop_bin.to_csv(out_dir / "residual_by_popularity_bin.csv", index=False)
    rate_bin.to_csv(out_dir / "residual_by_rating_bin.csv", index=False)
    cat_tbl.to_csv(out_dir / "residual_by_category.csv")

    # ---------------------------------------------------------------- word residuals
    print("\nComputing per-word mean residual + category concentration ...")
    from collections import Counter
    word_res: dict[str, list] = {}
    word_cat: dict[str, Counter] = {}
    cats = df["top_category"].fillna("UNK").values
    for title, r, c in zip(df["title"].values, residual, cats):
        for w in tokenize_title(title):
            word_res.setdefault(w, []).append(r)
            word_cat.setdefault(w, Counter())[c] += 1

    rows = []
    for w, v in word_res.items():
        if len(v) < MIN_WORD_COUNT:
            continue
        a = np.asarray(v)
        cc = word_cat[w]
        dom_cat, dom_n = cc.most_common(1)[0]
        rows.append((w, len(v), float(a.mean()), float(a.std()),
                     float(a.std() / np.sqrt(len(a))), dom_cat,
                     dom_n / len(v), len(cc)))
    wdf = pd.DataFrame(rows, columns=[
        "word", "n", "mean_residual", "std_residual", "sem",
        "dominant_category", "cat_purity", "n_categories"])
    wdf["delta_vs_global"] = wdf["mean_residual"] - global_mean
    wdf = wdf.sort_values("mean_residual", ascending=False).reset_index(drop=True)
    wdf.to_csv(out_dir / "word_residual.csv", index=False)
    print(f"  {len(wdf)} words with >= {MIN_WORD_COUNT} occurrences")

    movers = wdf.head(TOP_N)
    stable = wdf.tail(TOP_N).iloc[::-1]
    cols = ["word", "n", "mean_residual", "std_residual", "dominant_category", "cat_purity"]
    print(f"\nTop {TOP_N} MOVER words (most reshaped products):")
    print(movers[cols].to_string(index=False))
    print(f"\nTop {TOP_N} STABLE words (least reshaped products):")
    print(stable[cols].to_string(index=False))

    # --- test: do cross-category (low-purity) words drift more? ---
    from scipy.stats import pearsonr, spearmanr
    pr = pearsonr(wdf["cat_purity"], wdf["mean_residual"])
    sp = spearmanr(wdf["cat_purity"], wdf["mean_residual"])
    print(f"\nWord cat_purity vs mean_residual (expect negative = generic words move):")
    print(f"  pearson={pr.statistic:+.3f}  spearman={sp.statistic:+.3f}")

    # --- top mover / stable words WITHIN each category ---
    print("\nPer-category word residuals (min 15 occ. in category):")
    cat_word_rows = []
    for cat in sorted(set(cats)):
        if cat == "UNK":
            continue
        sub = df[df["top_category"] == cat]
        wr: dict[str, list] = {}
        for title, r in zip(sub["title"].values, sub["residual_drift"].values):
            for w in tokenize_title(title):
                wr.setdefault(w, []).append(r)
        cw = pd.DataFrame(
            [(w, len(v), float(np.mean(v))) for w, v in wr.items() if len(v) >= 15],
            columns=["word", "n", "mean_residual"])
        if cw.empty:
            continue
        cw = cw.sort_values("mean_residual", ascending=False)
        cw["category"] = cat
        cat_word_rows.append(cw)
        top = ", ".join(cw.head(6)["word"]); bot = ", ".join(cw.tail(6)["word"].iloc[::-1])
        print(f"  [{cat:<20}] movers: {top}")
        print(f"  {'':<20}   stable: {bot}")
    if cat_word_rows:
        pd.concat(cat_word_rows).to_csv(out_dir / "word_residual_by_category.csv", index=False)

    # ---------------------------------------------------------------- plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.errorbar(pop_bin["x_mid"], pop_bin["y_mean"], yerr=pop_bin["y_sem"],
                marker="o", color="#2980b9", capsize=3)
    ax.axhline(global_mean, ls="--", color="grey", label=f"global {global_mean:.3f}")
    ax.set_xlabel("log1p(popularity)  [bin median]"); ax.set_ylabel("Mean residual drift")
    ax.set_title("Residual vs Popularity"); ax.legend()

    ax = axes[0, 1]
    ax.errorbar(rate_bin["x_mid"], rate_bin["y_mean"], yerr=rate_bin["y_sem"],
                marker="o", color="#27ae60", capsize=3)
    ax.axhline(global_mean, ls="--", color="grey")
    ax.set_xlabel("avg_rating  [bin median]"); ax.set_ylabel("Mean residual drift")
    ax.set_title("Residual vs Avg Rating")

    ax = axes[1, 0]
    ax.barh(cat_tbl.index, cat_tbl["mean_residual"], xerr=cat_tbl["sem"],
            color="#8e44ad", alpha=0.8, capsize=3)
    ax.axvline(global_mean, ls="--", color="grey")
    ax.set_xlabel("Mean residual drift"); ax.set_title("Residual by Category")

    ax = axes[1, 1]
    # word cat_purity vs residual: the cross-category test, sized by occurrence
    ax.scatter(wdf["cat_purity"], wdf["mean_residual"],
               s=3 + 4 * np.log1p(wdf["n"]), alpha=0.35, color="#16a085")
    ax.axhline(global_mean, ls="--", color="grey")
    ax.set_xlabel("Word category purity (frac in dominant category)")
    ax.set_ylabel("Mean residual drift")
    ax.set_title(f"Generic words move more\npearson={pr.statistic:+.2f} (size ~ log occ.)")

    plt.tight_layout()
    plt.savefig(out_dir / "exp3_residual_drivers.png", dpi=150, bbox_inches="tight")

    # --- dedicated word figure: PLOT_N movers + PLOT_N stable, SEM error bars, n annotated ---
    show = pd.concat([movers_plot := wdf.head(PLOT_N), stable_plot := wdf.tail(PLOT_N).iloc[::-1]])
    colors = ["#e74c3c"] * PLOT_N + ["#3498db"] * PLOT_N
    fig2, axw = plt.subplots(figsize=(10, 0.32 * len(show) + 1))
    y = np.arange(len(show))
    axw.barh(y, show["mean_residual"], xerr=show["sem"], color=colors, alpha=0.85, capsize=2)
    axw.set_yticks(y)
    axw.set_yticklabels([f"{w}  (n={n})" for w, n in zip(show["word"], show["n"])], fontsize=8)
    axw.invert_yaxis()
    axw.axvline(global_mean, ls="--", color="grey", label=f"global {global_mean:.3f}")
    axw.set_xlabel("Mean residual drift  (+/- SEM)")
    axw.set_title(f"Title words by residual: top {PLOT_N} movers (red) vs {PLOT_N} most stable (blue)")
    axw.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "exp3_word_movers.png", dpi=150, bbox_inches="tight")
    print(f"\nSaved plots + tables to {out_dir}")


if __name__ == "__main__":
    run()
