"""
Experiment 6b — Unsupervised clustering vs co-purchase support.

The blind counterpart to Exp 5: cluster each space with KMeans (never seeing the
co-purchase graph), then ask whether the geometry's OWN clusters line up with
co-purchase (PPMI graph from exp5_concepts).

k is chosen, not assumed: swept over a grid and selected via silhouette (cosine)
+ elbow (Kneedle on inertia), CH as a cross-check. A COMMON k is used for a fair
base-vs-finetuned head-to-head; the full robustness curve covers every k.

Two complementary co-purchase measures per cluster (both built from the PPMI edges):
  - edge-density enrichment  : (supported-pair density in cluster)/(global density).
        Binary "how MANY of the cluster's pairs are co-purchase links", vs random.
  - occurrence-weighted lift : geometric mean of exp(PPMI) over the cluster's links.
        exp(PMI)=c(a,b)*total/(c(a)c(b)) is the classic pair lift (popularity-corrected
        via the item marginals), so this is "how STRONG the within-cluster links are".
  + intra_frac : fraction of total PPMI weight with both endpoints in one cluster
        (random ~ 1/k) — the global "does the partition respect co-purchase".

Writes experiments/exp6b_cluster_support/run_XXX/.
"""
from __future__ import annotations

import json
from math import comb

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, silhouette_score

from seqrec_xai.paths import EMB_DIR, latest_run_dir, new_run_dir

SPACES = ["base", "finetuned", "finetuned_rated"]
KGRID = [5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 300]
ENRICH_T = 5.0     # "co-purchase-coherent" cluster: edge density >= 5x random
MIN_SIZE = 10
SIL_SAMPLE = 3000
SEED = 42
COLORS = {"base": "#7fb3d3", "finetuned": "#e67e22", "finetuned_rated": "#2ecc71"}


def knee_k(ks, inertia):
    """Kneedle: k at max distance from the line joining the inertia curve endpoints."""
    x = (np.array(ks) - ks[0]) / (ks[-1] - ks[0])
    y = (inertia - inertia[0]) / (inertia[-1] - inertia[0])
    return int(ks[int(np.argmax(np.abs(y - x)))])


def copurchase_metrics(labels, C, total_w, total_pairs, sup_global):
    """Return (aggregate dict, per-cluster DataFrame) from the PPMI edges C (COO)."""
    intra = labels[C.row] == labels[C.col]
    intra_w = C.data[intra]                       # PPMI values on within-cluster edges
    intra_frac = float(intra_w.sum() / total_w)
    n_intra_edges = int(intra.sum())
    # occurrence-weighted lift: exp(PMI)=pair lift; geometric mean = exp(mean PMI)
    mean_ppmi_within = float(intra_w.mean()) if n_intra_edges else 0.0
    typical_lift = float(np.exp(mean_ppmi_within))

    k = int(labels.max()) + 1
    sizes = np.bincount(labels, minlength=k)
    lab_row = labels[C.row][intra]                # cluster of each intra edge
    edge_cnt = np.bincount(lab_row, minlength=k)              # = 2 * unique pairs (symmetric)
    sup_pairs = edge_cnt / 2.0
    ppmi_sum = np.bincount(lab_row, weights=intra_w, minlength=k)
    mean_ppmi_c = np.divide(ppmi_sum, edge_cnt, out=np.zeros(k), where=edge_cnt > 0)
    typ_lift_c = np.exp(mean_ppmi_c)                          # per-cluster geometric-mean lift (1.0 if no links)

    d0 = sup_global / total_pairs
    pairs = np.array([comb(int(s), 2) for s in sizes])
    dens = np.divide(sup_pairs, pairs, out=np.zeros(k), where=pairs > 0)
    enrich = dens / d0                                        # edge-density enrichment
    hi = (enrich >= ENRICH_T) & (sizes >= MIN_SIZE)

    cdf = pd.DataFrame({"cluster": np.arange(k), "size": sizes,
                        "supported_pairs": sup_pairs.astype(int), "edge_density": dens,
                        "edge_enrichment": enrich, "mean_ppmi": mean_ppmi_c,
                        "typical_lift": typ_lift_c})
    agg = {"intra_frac": intra_frac,
           "edge_enrichment": float((enrich * sizes).sum() / sizes.sum()),   # size-weighted
           "typical_lift": typical_lift, "mean_ppmi_within": mean_ppmi_within,
           "n_high_support": int(hi.sum()), "coverage_high_support": int(sizes[hi].sum())}
    return agg, cdf


def run() -> None:
    print("=" * 60)
    print("Experiment 6b — Unsupervised clusters vs co-purchase support")
    print("=" * 60)
    out_dir = new_run_dir("exp6b_cluster_support")

    src = latest_run_dir("exp5_concepts")
    C = sparse.load_npz(src / "copurchase_ppmi.npz").tocoo()
    n = C.shape[0]
    total_w = float(C.data.sum()); total_pairs = comb(n, 2); sup_global = C.nnz / 2.0
    print(f"PPMI graph: {n} items, supported pairs={int(sup_global):,}, "
          f"global edge density={sup_global/total_pairs:.2e}\n")

    embs = {sp: (lambda E: E / np.linalg.norm(E, axis=1, keepdims=True))(
        np.load(EMB_DIR / f"{sp}.npy").astype(np.float32)) for sp in SPACES}

    rows = []
    labels_cache = {}
    for sp in SPACES:
        for k in KGRID:
            km = KMeans(n_clusters=k, n_init=5, random_state=SEED).fit(embs[sp])
            lab = km.labels_
            labels_cache[f"{sp}_k{k}"] = lab.astype(np.int32)
            sil = float(silhouette_score(embs[sp], lab, metric="cosine",
                                         sample_size=SIL_SAMPLE, random_state=SEED))
            ch = float(calinski_harabasz_score(embs[sp], lab))
            agg, _ = copurchase_metrics(lab, C, total_w, total_pairs, sup_global)
            rows.append({"space": sp, "k": k, "inertia": float(km.inertia_),
                         "silhouette": sil, "calinski_harabasz": ch, "random": 1.0 / k, **agg})
        print(f"  {sp}: swept k={KGRID}")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cluster_sweep.csv", index=False)
    np.savez_compressed(out_dir / "kmeans_labels.npz", **labels_cache)

    # --- k-selection per space ---
    print("\n=== k-selection per space ===")
    sel = {}
    for sp in SPACES:
        d = df[df.space == sp].sort_values("k")
        k_sil = int(d.loc[d.silhouette.idxmax(), "k"])
        k_ch = int(d.loc[d.calinski_harabasz.idxmax(), "k"])
        k_elb = knee_k(d.k.to_numpy(), d.inertia.to_numpy())
        sel[sp] = {"silhouette": k_sil, "elbow": k_elb, "calinski_harabasz": k_ch}
        print(f"  {sp:<16} k*_silhouette={k_sil:<4} k*_elbow={k_elb:<4} k*_CH={k_ch}")
    # silhouette has no interior peak (monotone to grid edge) for finetuned -> anchor on the
    # consistent elbow (75 across all spaces) as the common k.
    common_k = int(round(np.median([sel[sp]["elbow"] for sp in SPACES])))
    common_k = min(KGRID, key=lambda k: abs(k - common_k))
    print(f"\n==> COMMON k = {common_k} (elbow consensus; silhouette is monotone so unreliable here)")

    # --- headline at common k ---
    print(f"\n=== Co-purchase support at common k={common_k} ===")
    head = df[df.k == common_k].set_index("space")
    cols = ["intra_frac", "random", "edge_enrichment", "typical_lift",
            "n_high_support", "coverage_high_support"]
    print(head[cols].to_string())
    cdf_main = {}
    for sp in SPACES:
        _, cdf = copurchase_metrics(labels_cache[f"{sp}_k{common_k}"], C, total_w, total_pairs, sup_global)
        cdf_main[sp] = cdf
        cdf.sort_values("edge_enrichment", ascending=False).to_csv(
            out_dir / f"clusters_{sp}_k{common_k}.csv", index=False)

    json.dump({"selection": sel, "common_k": common_k,
               "headline": head[cols].to_dict("index")},
              open(out_dir / "cluster_support_summary.json", "w"), indent=2)

    # --- figure 1: k-selection diagnostic ---
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
    for sp in SPACES:
        d = df[df.space == sp].sort_values("k")
        ax[0].plot(d.k, d.silhouette, "o-", color=COLORS[sp], label=sp)
        ax[1].plot(d.k, d.inertia, "o-", color=COLORS[sp], label=sp)
        ax[1].axvline(sel[sp]["elbow"], ls=":", color=COLORS[sp], alpha=0.7)
        ax[2].plot(d.k, d.calinski_harabasz, "o-", color=COLORS[sp], label=sp)
    for a, t in zip(ax, ["Silhouette (cosine) — monotone (no interior peak)",
                         "Inertia / elbow (dotted = knee = 75)", "Calinski-Harabasz"]):
        a.set_xlabel("k"); a.set_title(t); a.legend()
    ax[0].axvline(common_k, ls="--", color="k", alpha=0.5)
    fig.suptitle("Exp 6b — k-selection diagnostic", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_dir / "exp6b_kselection.png", dpi=150, bbox_inches="tight")

    # --- figure 2: co-purchase robustness across all k ---
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
    for sp in SPACES:
        d = df[df.space == sp].sort_values("k")
        ax[0].plot(d.k, d.intra_frac, "o-", color=COLORS[sp], label=sp)
        ax[1].plot(d.k, d.edge_enrichment, "o-", color=COLORS[sp], label=sp)
        ax[2].plot(d.k, d.n_high_support, "o-", color=COLORS[sp], label=sp)
    ax[0].plot(KGRID, [1.0 / k for k in KGRID], "k--", alpha=0.5, label="random (1/k)")
    for a, t in zip(ax, ["Intra-cluster co-purchase fraction", "Edge-density enrichment (size-weighted)",
                         f"# high-support clusters (enrich>={ENRICH_T:g}, size>={MIN_SIZE})"]):
        a.set_xlabel("k"); a.set_title(t); a.axvline(common_k, ls="--", color="k", alpha=0.5); a.legend()
    fig.suptitle(f"Exp 6b — co-purchase support across k (dashed = common k={common_k})", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_dir / "exp6b_robustness.png", dpi=150, bbox_inches="tight")

    # --- figure 3: occurrence-weighted lift (the interesting one) ---
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    # (a) typical (geometric-mean) lift of within-cluster links vs k
    for sp in SPACES:
        d = df[df.space == sp].sort_values("k")
        ax[0].plot(d.k, d.typical_lift, "o-", color=COLORS[sp], label=sp)
    ax[0].axhline(1.0, ls="--", color="grey"); ax[0].axvline(common_k, ls="--", color="k", alpha=0.5)
    ax[0].set_xlabel("k"); ax[0].set_ylabel("typical lift = exp(mean PPMI within)")
    ax[0].set_title("Occurrence-weighted lift of within-cluster links"); ax[0].legend()
    # (b) edge-density enrichment vs typical lift — two views, same common k
    for sp in SPACES:
        d = df[df.space == sp].sort_values("k")
        ax[1].plot(d.edge_enrichment, d.typical_lift, "o-", color=COLORS[sp], label=sp, alpha=0.8)
    ax[1].set_xlabel("edge-density enrichment (how many links)")
    ax[1].set_ylabel("typical lift (how strong)")
    ax[1].set_title("How-many vs how-strong (each point = one k)"); ax[1].legend()
    # (c) per-cluster typical-lift distribution at common k (links-only clusters)
    data = [cdf_main[sp].query("supported_pairs > 0 and size >= @MIN_SIZE")["typical_lift"].values
            for sp in SPACES]
    parts = ax[2].violinplot(data, showmedians=True)
    for pc, sp in zip(parts["bodies"], SPACES):
        pc.set_facecolor(COLORS[sp]); pc.set_alpha(0.6)
    ax[2].set_xticks([1, 2, 3]); ax[2].set_xticklabels(SPACES, rotation=10)
    ax[2].set_ylabel("per-cluster typical lift"); ax[2].set_yscale("log")
    ax[2].set_title(f"Per-cluster link strength at k={common_k}")
    fig.suptitle("Exp 6b — occurrence-weighted co-purchase lift", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_dir / "exp6b_lift.png", dpi=150, bbox_inches="tight")

    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    run()
