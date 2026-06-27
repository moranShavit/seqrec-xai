"""
Experiment 7 — delta plot + brand-labelled top-15 tables.

Normalized word effect per space (effect / space mean), delta = nft - nbase.
The change's uncertainty combines BOTH spaces' variability (sum of variances ->
a wider, honest CI):  comb_std = sqrt(nstd_base^2 + nstd_ft^2),  SE = comb_std/sqrt(n),
95% CI = 1.96*SE. Plots the top-10 positive (gainers) and top-10 negative (losers).
Brands labelled data-driven from the Amazon 'brand' field.

Writes into a fresh exp7_analysis run.
"""
from __future__ import annotations

import ast
import gzip
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seqrec_xai.paths import EMB_DIR, latest_run_dir, new_run_dir
from seqrec_xai.exp2_analyze import tokenize_title

MIN_OCC = 25
META = "/home/mshav/projects/seqrec/raw_data/amazon/meta_Beauty.json.gz"


def brand_tokens(item_ids):
    brand = {}
    with gzip.open(META, "rt") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                try:
                    d = ast.literal_eval(line)
                except Exception:
                    continue
            a = d.get("asin")
            if a:
                brand[a] = d.get("brand", "") or ""
    toks = set()
    for a in item_ids:
        b = brand.get(a, "")
        if isinstance(b, str) and b.strip():
            toks |= tokenize_title(b)
    return toks


def run() -> None:
    src = latest_run_dir("exp7_token_mask")
    out = new_run_dir("exp7_analysis")
    ids = list(np.load(EMB_DIR / "item_ids.npy"))
    bt = brand_tokens(ids)

    p = pd.read_csv(src / "word_effect_per_pair.csv.gz")
    mb, mf = float(p.effect_base.mean()), float(p.effect_finetuned.mean())
    g = pd.read_csv(src / "word_effect_by_word.csv")
    g = g[g.n >= MIN_OCC].copy()
    g["nbase"] = g.eff_base / mb
    g["nft"] = g.eff_ft / mf
    g["nstd_base"] = g.std_base / mb
    g["nstd_ft"] = g.std_ft / mf
    g["delta"] = g.nft - g.nbase
    g["comb_std"] = np.sqrt(g.nstd_base ** 2 + g.nstd_ft ** 2)   # both spaces combined
    g["ci95"] = 1.96 * g.comb_std / np.sqrt(g.n)
    g["brand"] = g.word.isin(bt)
    g.sort_values("delta", ascending=False).to_csv(out / "word_delta_ci.csv", index=False)

    def tbl(title, by, asc, cols):
        s = g.sort_values(by, ascending=asc).head(15)
        print(f"\n{title}")
        print(s[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    tbl("=== BASE — top 15 most-affecting (normalized) ===", "nbase", False,
        ["word", "n", "nbase", "brand"])
    tbl("=== FINETUNED — top 15 most-affecting (normalized) ===", "nft", False,
        ["word", "n", "nft", "brand"])
    tbl("=== GAINERS — top 15 (+Δ, small base -> big finetuned) ===", "delta", False,
        ["word", "n", "nbase", "nft", "delta", "ci95", "brand"])
    tbl("=== LOSERS — top 15 (-Δ, big base -> small finetuned) ===", "delta", True,
        ["word", "n", "nbase", "nft", "delta", "ci95", "brand"])

    # --- delta plot: top 10 gainers + top 10 losers with combined 95% CI ---
    pos = g.sort_values("delta", ascending=False).head(10)
    neg = g.sort_values("delta").head(10)
    show = pd.concat([pos, neg])
    colors = ["#e74c3c"] * 10 + ["#3498db"] * 10
    fig, ax = plt.subplots(figsize=(9.5, 8))
    y = np.arange(len(show))
    ax.barh(y, show.delta, xerr=show.ci95, color=colors, alpha=0.85,
            error_kw=dict(ecolor="#444", capsize=3, lw=1))
    ax.set_yticks(y)
    ax.set_yticklabels([f"{w}  (n={n}{', brand' if b else ''})"
                        for w, n, b in zip(show.word, show.n, show.brand)], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color="grey")
    ax.set_xlabel("Δ normalized word effect  (finetuned − base)  ±95% CI")
    ax.set_title("Token masking: words fine-tuning relies on MORE (red) vs LESS (blue)\n"
                 "error bar = combined ±95% CI of the change (base & finetuned variance pooled)")
    plt.tight_layout()
    plt.savefig(out / "exp7_delta.png", dpi=150, bbox_inches="tight")
    print(f"\nSaved plot + table to {out}")


if __name__ == "__main__":
    run()
