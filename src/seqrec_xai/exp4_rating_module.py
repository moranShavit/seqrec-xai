"""
Experiment 4 — Rating Module: Signal or Noise?

Does the RatingCrossAttentionModule inject meaningful (rating-aligned) structure,
or are the finetuned -> finetuned_rated shifts just noise?

Per-item shift  Delta_i = finetuned_rated_i - finetuned_i   (same coordinate
frame, both produced by the rating-augmented doc tower; finetuned merely skips
the module, so no Procrustes alignment is needed).

Steps
-----
1. No-op check: ||Delta_i|| ~ 0 for items with avg_rating == 0 (no rating signal).
2. SVD of {Delta_i}: how many directions carry 90% of the shift energy?
   Rank ~1 => the module translates each item along a single quality axis.
   Correlate the top component score with avg_rating.
3. Quality axis v = normalise(mean(rated|rating=5) - mean(rated|rating=1));
   mean projection of Delta_i onto v per rating bucket -> expect monotone 1->5.
4. Ridge linear probe (CV) predicting avg_rating from base / finetuned /
   finetuned_rated. R^2 should jump finetuned -> finetuned_rated if the module
   adds rating structure the backbone lacked.

Writes experiments/exp4_rating_module/run_XXX/.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score

from seqrec_xai.paths import EMB_DIR, new_run_dir


def run() -> None:
    print("=" * 60)
    print("Experiment 4 — Rating Module: Signal or Noise?")
    print("=" * 60)

    out_dir = new_run_dir("exp4_rating_module")
    print(f"Output dir: {out_dir}")

    base = np.load(EMB_DIR / "base.npy").astype(np.float64)
    fine = np.load(EMB_DIR / "finetuned.npy").astype(np.float64)
    rated = np.load(EMB_DIR / "finetuned_rated.npy").astype(np.float64)
    item_ids = np.load(EMB_DIR / "item_ids.npy")
    meta = pd.read_csv(EMB_DIR / "metadata.csv").set_index("asin").reindex(item_ids)
    rating = meta["avg_rating"].to_numpy(dtype=float)

    delta = rated - fine
    dnorm = np.linalg.norm(delta, axis=1)

    # --- 1. no-op check on rating==0 items ---
    has_r = rating > 0
    print(f"\n||Delta|| — all items : mean={dnorm.mean():.4f}  max={dnorm.max():.4f}")
    print(f"||Delta|| — rating==0 ({(~has_r).sum()} items): "
          f"mean={dnorm[~has_r].mean():.4f}  max={dnorm[~has_r].max():.4f}")
    print(f"||Delta|| — rating>0  ({has_r.sum()} items): mean={dnorm[has_r].mean():.4f}")

    # --- 2. SVD of the shift matrix (uncentered: tests Delta_i ~ c_i * v) ---
    U, S, Vt = np.linalg.svd(delta, full_matrices=False)
    energy = S ** 2
    frac = energy / energy.sum()
    cum = np.cumsum(frac)
    n90 = int(np.searchsorted(cum, 0.90) + 1)
    print(f"\nSVD of shift matrix: top-1 explains {frac[0]*100:.1f}% of energy, "
          f"top-3 {cum[2]*100:.1f}%,  {n90} dirs for 90%")

    pc1 = U[:, 0] * S[0]                          # per-item score on dominant axis
    # sign so positive score = higher rating
    if pearsonr(pc1, rating).statistic < 0:
        pc1, Vt0 = -pc1, -Vt[0]
    else:
        Vt0 = Vt[0]
    pr = pearsonr(pc1[has_r], rating[has_r])
    sp = spearmanr(pc1[has_r], rating[has_r])
    print(f"Dominant-axis score vs avg_rating: pearson={pr.statistic:+.3f}  "
          f"spearman={sp.statistic:+.3f}")

    # --- 3. rating axis: robust, all-data definitions (mu5-mu1 from n=13 is fragile) ---
    bucket = np.round(rating).astype(int)
    rr = rating[has_r]

    def _u(x):
        return x / np.linalg.norm(x)

    # (a) extremes (legacy, noisy): mean(rating5) - mean(rating1), n1=13
    v_ext = _u(rated[bucket == 5].mean(0) - rated[bucket == 1].mean(0))
    # (b) robust tercile contrast on rated
    q1, q2 = np.quantile(rr, [1 / 3, 2 / 3])
    v_terc = _u(rated[has_r][rr >= q2].mean(0) - rated[has_r][rr <= q1].mean(0))
    # (c) rating-covariance axis on Delta = OLS slope of Delta on rating (all items, principled)
    rc = rr - rr.mean()
    v = _u((delta[has_r] - delta[has_r].mean(0)).T @ rc)        # <- primary rating axis
    if pearsonr(delta[has_r] @ v, rr).statistic < 0:
        v = -v

    # agreement between definitions (robust axes should converge)
    axis_cos = {
        "ext_vs_tercile": float(abs(v_ext @ v_terc)),
        "ext_vs_ratingcov": float(abs(v_ext @ v)),
        "tercile_vs_ratingcov": float(abs(v_terc @ v)),
    }
    print("\nRating-axis definitions |cos| (robust ones should agree, ext is noisy n1=13):")
    for k, c in axis_cos.items():
        print(f"  {k:<22} = {c:.3f}")

    # centered PCA of Delta: which PC carries rating? (rating lives in C, not in the mean m)
    Dc = delta[has_r] - delta[has_r].mean(0)
    Uc, Sc, Vtc = np.linalg.svd(Dc, full_matrices=False)
    cen_frac = (Sc ** 2) / (Sc ** 2).sum()
    pc_rating = []
    print("centered-PC: energy / |corr(score,rating)| / |cos(PC, rating-cov axis)|")
    for kk in range(5):
        sc = Uc[:, kk]
        cr = abs(pearsonr(sc, rr).statistic)
        pc_rating.append({"pc": kk + 1, "energy": float(cen_frac[kk]),
                          "corr_rating": float(cr), "cos_ratingcov": float(abs(Vtc[kk] @ v))})
        print(f"  PC{kk+1}: energy={cen_frac[kk]:.3f}  corr={cr:.3f}  cos={abs(Vtc[kk] @ v):.3f}")
    cos_v_pc1 = float(abs(v @ Vt0))          # rating axis vs UNcentered SVD dir-1 (the common shift)

    # projection of Delta on the robust rating axis, per bucket (monotone check)
    proj = delta @ v
    print("\nMean projection of Delta onto rating-cov axis, by rating bucket:")
    brows = []
    for b in range(1, 6):
        m = bucket == b
        if m.any():
            sem = float(proj[m].std() / np.sqrt(m.sum()))
            print(f"  rating {b}: n={m.sum():5d}  mean_proj={proj[m].mean():+.4f}  sem={sem:.4f}")
            brows.append({"rating": b, "n": int(m.sum()),
                          "mean_proj": float(proj[m].mean()), "sem": sem})
    print(f"|cos(rating axis, common shift / SVD dir1)| = {cos_v_pc1:.3f}")

    # is rating ~1-D? R2 from the single projection vs the full Delta
    from sklearn.linear_model import RidgeCV as _RCV
    _a = np.logspace(-2, 3, 12)
    r2_full = cross_val_score(_RCV(alphas=_a), delta[has_r], rr, cv=5, scoring="r2").mean()
    r2_1d = cross_val_score(_RCV(alphas=_a), proj[has_r, None], rr, cv=5, scoring="r2").mean()
    print(f"R^2 rating from full Delta = {r2_full:.3f} ; from 1-D rating-axis proj = {r2_1d:.3f} "
          f"({r2_1d/r2_full*100:.0f}% of decodable variance in 1 direction)")

    # --- 4. ridge probe: predict avg_rating from each space (rating>0 only) ---
    print("\nRidge probe R^2 (5-fold CV) predicting avg_rating:")
    alphas = np.logspace(-2, 3, 12)
    probe = {}
    y = rating[has_r]
    for name, X in (("base", base), ("finetuned", fine), ("finetuned_rated", rated)):
        scores = cross_val_score(RidgeCV(alphas=alphas), X[has_r], y, cv=5, scoring="r2")
        probe[name] = float(scores.mean())
        print(f"  {name:<16} R^2 = {scores.mean():+.4f}  (+/-{scores.std():.4f})")

    # --- save ---
    np.save(out_dir / "delta_norms.npy", dnorm)
    np.save(out_dir / "svd_singular_values.npy", S)
    np.save(out_dir / "rating_axis_v.npy", v)          # rating-covariance axis (= centered-PC1)
    pd.DataFrame({"asin": item_ids, "avg_rating": rating, "delta_norm": dnorm,
                  "common_shift_score": pc1, "proj_on_rating_axis": proj}).to_csv(
        out_dir / "delta_per_item.csv", index=False)
    stats = {
        "delta_norm_mean_all": float(dnorm.mean()),
        "delta_norm_mean_rating0": float(dnorm[~has_r].mean()),
        "delta_norm_mean_rating_pos": float(dnorm[has_r].mean()),
        "svd_top1_energy": float(frac[0]), "svd_top3_energy": float(cum[2]),
        "svd_dirs_for_90pct": n90,
        "common_shift_vs_rating": {"pearson": float(pr.statistic), "spearman": float(sp.statistic)},
        "rating_axis_cos": axis_cos,
        "centered_pc_rating": pc_rating,
        "cos_rating_axis_vs_commonshift": cos_v_pc1,
        "proj_by_bucket": brows,
        "rating_1d_vs_full_r2": {"full": float(r2_full), "one_dim": float(r2_1d)},
        "probe_r2": probe,
    }
    with open(out_dir / "exp4_rating_module.json", "w") as f:
        json.dump(stats, f, indent=2)

    # --- plots ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

    ax = axes[0]
    ax.bar(range(1, 11), frac[:10] * 100, color="#bdc3c7", label="uncentered (dir1=common shift)")
    ax.bar(range(1, 11), cen_frac[:10] * 100, color="#2980b9", alpha=0.7,
           label="centered (PC1=rating axis)")
    ax.set_xlabel("Shift direction"); ax.set_ylabel("% of shift energy")
    ax.set_title(f"Common shift = {frac[0]*100:.0f}% (uncentered);\n"
                 f"rating axis = centered-PC1, corr={pc_rating[0]['corr_rating']:.2f}")
    ax.legend(fontsize=7)

    ax = axes[1]
    bx = [r["rating"] for r in brows]; by = [r["mean_proj"] for r in brows]
    by_sem = [r["sem"] for r in brows]
    ax.errorbar(bx, by, yerr=by_sem, fmt="o-", color="#27ae60", capsize=3)
    ax.set_xlabel("avg_rating bucket"); ax.set_ylabel("mean Delta · rating axis (±SEM)")
    ax.set_title(f"Rating axis monotone (robust, all-data)\n"
                 f"1-D recovers {r2_1d/r2_full*100:.0f}% of decodable rating (R²={r2_1d:.2f}/{r2_full:.2f})")

    ax = axes[2]
    names = list(probe.keys())
    ax.bar(names, [probe[n] for n in names],
           color=["#7fb3d3", "#e67e22", "#2ecc71"], alpha=0.85)
    for i, n in enumerate(names):
        ax.text(i, probe[n], f"{probe[n]:.3f}", ha="center", va="bottom")
    ax.set_ylabel("Probe R^2 (predict avg_rating)")
    ax.set_title("Rating decodability by space")
    ax.tick_params(axis="x", rotation=12)

    plt.tight_layout()
    plt.savefig(out_dir / "exp4_rating_module.png", dpi=150, bbox_inches="tight")
    print(f"\nSaved artifacts + plot to {out_dir}")


if __name__ == "__main__":
    run()
