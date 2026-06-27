"""
Experiment 7 (analyze) — normalize word effects by each space's average change.

The finetuned space moves ~1.7x more per mask overall, so raw effects aren't
comparable across spaces. We divide every word's effect by its SPACE's mean
mask effect (over all pairs):  norm = effect / space_mean. norm=1 means "an
average word-mask"; norm=5 means "moves the embedding 5x more than the typical
word in that space". Now base vs finetuned and the shift between them are fair.

Reports (>=MIN_OCC occurrences, with normalized mean/std + sample size):
  - most-affecting words in each space (by normalized effect)
  - biggest gainers: small normalized effect in base, large in finetuned
    (words fine-tuning came to rely on, relative to each space's scale)
  - biggest losers: large in base, small in finetuned

Reads latest exp7_token_mask run; writes experiments/exp7_analysis/run_XXX/.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seqrec_xai.paths import latest_run_dir, new_run_dir

MIN_OCC = 25


def run() -> None:
    print("=" * 60)
    print("Experiment 7 (analyze) — normalized word effects")
    print("=" * 60)
    src = latest_run_dir("exp7_token_mask")
    out_dir = new_run_dir("exp7_analysis")
    print(f"Inputs from: {src}")

    pair = pd.read_csv(src / "word_effect_per_pair.csv.gz")
    g = pd.read_csv(src / "word_effect_by_word.csv")

    # space average change = mean mask effect over ALL pairs (the true space scale)
    mean_base = float(pair["effect_base"].mean())
    mean_ft = float(pair["effect_finetuned"].mean())
    print(f"\nSpace average change (mean over all {len(pair):,} masks):")
    print(f"  base={mean_base:.4f}   finetuned={mean_ft:.4f}   (ratio ft/base={mean_ft/mean_base:.2f})")

    # normalize per-word mean & std by the space scale
    g["nbase"] = g["eff_base"] / mean_base
    g["nft"] = g["eff_ft"] / mean_ft
    g["nstd_base"] = g["std_base"] / mean_base
    g["nstd_ft"] = g["std_ft"] / mean_ft
    g["delta_norm"] = g["nft"] - g["nbase"]          # >0: relatively more important after fine-tuning
    gs = g[g["n"] >= MIN_OCC].copy()
    print(f"{len(gs)} words with >= {MIN_OCC} occ\n")

    def show(title, df, val, std):
        print(title)
        t = df[["word", "n", val, std]].copy()
        t.columns = ["word", "n", f"{val} (norm)", f"{std} (norm)"]
        print(t.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        print()

    show("=== MOST-affecting in BASE (normalized) ===",
         gs.sort_values("nbase", ascending=False).head(15), "nbase", "nstd_base")
    show("=== MOST-affecting in FINETUNED (normalized) ===",
         gs.sort_values("nft", ascending=False).head(15), "nft", "nstd_ft")

    # gainers: small in base, large in finetuned
    print("=== BIGGEST GAINERS: small in base, large in finetuned (Δnorm desc) ===")
    gain = gs.sort_values("delta_norm", ascending=False).head(20)
    print(gain[["word", "n", "nbase", "nft", "delta_norm"]].to_string(
        index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n=== BIGGEST LOSERS: large in base, small in finetuned (Δnorm asc) ===")
    loss = gs.sort_values("delta_norm").head(20)
    print(loss[["word", "n", "nbase", "nft", "delta_norm"]].to_string(
        index=False, float_format=lambda x: f"{x:.2f}"))

    gs.sort_values("delta_norm", ascending=False).to_csv(out_dir / "word_effect_normalized.csv", index=False)

    # --- plot ---
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.5))
    ax[0].scatter(gs.nbase, gs.nft, s=8, alpha=0.3, color="#2c3e50")
    lim = max(gs.nbase.max(), gs.nft.max()) * 1.05
    ax[0].plot([0, lim], [0, lim], "--", color="grey")
    for _, r in pd.concat([gain.head(8), loss.head(8)]).iterrows():
        ax[0].annotate(r["word"], (r.nbase, r.nft), fontsize=7, alpha=0.8)
    ax[0].set_xlabel("normalized effect — base (×space avg)")
    ax[0].set_ylabel("normalized effect — finetuned (×space avg)")
    ax[0].set_title(f"Normalized word effect ({len(gs)} words ≥{MIN_OCC} occ)\nabove line = relatively more important after fine-tuning")

    movers = pd.concat([gain.head(15), loss.head(15)])
    colors = ["#e74c3c"] * 15 + ["#3498db"] * 15
    ax[1].barh(range(len(movers)), movers["delta_norm"], color=colors, alpha=0.85)
    ax[1].set_yticks(range(len(movers)))
    ax[1].set_yticklabels([f"{w} (n={n})" for w, n in zip(movers.word, movers.n)], fontsize=8)
    ax[1].invert_yaxis(); ax[1].axvline(0, color="grey")
    ax[1].set_xlabel("Δ normalized effect (finetuned − base)")
    ax[1].set_title("Gainers (red) / losers (blue), normalized")
    plt.tight_layout()
    plt.savefig(out_dir / "exp7_normalized.png", dpi=150, bbox_inches="tight")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    run()
