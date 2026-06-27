"""
Experiment 1 — Anisotropy (The Cone Problem)

Measures how spread out embeddings are across the 1024-d space.
Outputs: printed stats + histogram plot saved to results/exp1_anisotropy.png
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from seqrec_xai.paths import EMB_DIR, new_run_dir

SPACES = {
    "base": "base.npy",
    "finetuned": "finetuned.npy",
    "finetuned_rated": "finetuned_rated.npy",
}
COLORS = {"base": "#7fb3d3", "finetuned": "#e67e22", "finetuned_rated": "#2ecc71"}


def mean_pairwise_cosine(embs: np.ndarray, sample: int = 2000, seed: int = 42) -> float:
    """Estimate mean pairwise cosine on a random sample (exact is 12094² = 146M pairs)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(embs), size=min(sample, len(embs)), replace=False)
    sub = embs[idx]
    S = sub @ sub.T                        # (sample, sample) cosine sim matrix
    mask = np.triu(np.ones_like(S, dtype=bool), k=1)
    return float(S[mask].mean())


def effective_rank(embs: np.ndarray) -> float:
    """Effective rank via entropy of normalised singular values."""
    _, s, _ = np.linalg.svd(embs, full_matrices=False)
    s_norm = s / s.sum()
    entropy = -np.sum(s_norm * np.log(s_norm + 1e-12))
    return float(np.exp(entropy))


def run() -> None:
    print("=" * 60)
    print("Experiment 1 — Anisotropy")
    print("=" * 60)

    out_dir = new_run_dir("exp1_anisotropy")
    print(f"Output dir: {out_dir}")

    stats: dict[str, dict] = {}
    all_sims: dict[str, np.ndarray] = {}

    for name, fname in SPACES.items():
        embs = np.load(EMB_DIR / fname)
        print(f"\n[{name}]  shape={embs.shape}")

        # Verify L2 norm
        norms = np.linalg.norm(embs, axis=1)
        print(f"  L2 norm — mean: {norms.mean():.6f}  std: {norms.std():.6f}")

        mean_cos = mean_pairwise_cosine(embs, sample=len(embs))
        eff_rank = effective_rank(embs)
        print(f"  Mean pairwise cosine : {mean_cos:.4f}")
        print(f"  Effective rank       : {eff_rank:.1f}  (out of {embs.shape[1]})")

        stats[name] = {"mean_cos": mean_cos, "eff_rank": eff_rank}

        # Full sample of off-diagonal cosines for histogram
        S = (embs @ embs.T).ravel()
        S = S[S < 0.9999]                  # remove diagonal (self-similarity = 1.0)
        all_sims[name] = S

    # Summary
    print("\n--- Summary ---")
    print(f"{'Space':<20} {'Mean cosine':>14} {'Effective rank':>16}")
    for name, s in stats.items():
        print(f"{name:<20} {s['mean_cos']:>14.4f} {s['eff_rank']:>16.1f}")

    # Save stats to JSON so we never need to rerun just to check numbers
    import json
    results_path = out_dir / "exp1_anisotropy.json"
    with open(results_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Stats saved to {results_path}")

    # Save sampled pairwise cosines for each space (reusable for re-plotting)
    for name, sims in all_sims.items():
        np.save(out_dir / f"exp1_pairwise_cosines_{name}.npy", sims)
    print(f"Pairwise cosine samples saved to {out_dir}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # Left: cosine similarity histograms
    ax = axes[0]
    for name, sims in all_sims.items():
        ax.hist(sims, bins=80, alpha=0.6, color=COLORS[name], label=name, density=True)
    ax.set_xlabel("Pairwise cosine similarity")
    ax.set_ylabel("Density")
    ax.set_title("Pairwise Cosine Distribution\n(2 000-item sample)")
    ax.legend()

    # Right: bar charts for summary stats
    ax2 = axes[1]
    names = list(stats.keys())
    x = np.arange(len(names))
    mean_cos_vals = [stats[n]["mean_cos"] for n in names]
    bars = ax2.bar(x, mean_cos_vals, color=[COLORS[n] for n in names], alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=12)
    ax2.set_ylabel("Mean pairwise cosine similarity")
    ax2.set_title("Anisotropy: lower = more spread out")
    for bar, val in zip(bars, mean_cos_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=10)

    # Annotate effective rank
    ax2_twin = ax2.twinx()
    eff_rank_vals = [stats[n]["eff_rank"] for n in names]
    ax2_twin.plot(x, eff_rank_vals, "D--", color="#8e44ad", linewidth=1.5,
                  markersize=8, label="Effective rank")
    ax2_twin.set_ylabel("Effective rank", color="#8e44ad")
    ax2_twin.legend(loc="upper right")

    plt.tight_layout()
    out_path = out_dir / "exp1_anisotropy.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to {out_path}")


if __name__ == "__main__":
    run()
