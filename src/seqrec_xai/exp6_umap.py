"""
Experiment 6 — UMAP visualization (category vs co-purchase community).

Fit UMAP (cosine) separately on each space and colour the 2-D map two ways:
  - top_category  (textual structure the base already has)
  - co-purchase community from exp5_concepts (behavioral structure fine-tuning learns)

Visual only — no metric is read off the 2-D coords. The quantitative anchor is a
silhouette score on the FULL embeddings (cosine), for each label set per space:
co-purchase silhouette should rise base -> finetuned (clusters tighten); category
should stay ~flat (already there). Mirrors Exp 5.

Writes experiments/exp6_umap/run_XXX/.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from matplotlib.lines import Line2D
from sklearn.metrics import silhouette_score

from seqrec_xai.paths import EMB_DIR, latest_run_dir, new_run_dir

SPACES = ["base", "finetuned", "finetuned_rated"]
N_NEIGHBORS = 15
MIN_DIST = 0.1
SEED = 42


def run() -> None:
    print("=" * 60)
    print("Experiment 6 — UMAP (category vs co-purchase)")
    print("=" * 60)
    out_dir = new_run_dir("exp6_umap")

    item_ids = list(np.load(EMB_DIR / "item_ids.npy"))
    idx = {a: i for i, a in enumerate(item_ids)}
    meta = pd.read_csv(EMB_DIR / "metadata.csv").set_index("asin").reindex(item_ids)

    # category labels
    cat = meta["top_category"].fillna("").to_numpy()
    cats = [c for c in pd.unique(cat) if c]

    # co-purchase community labels (-1 = not in any community)
    src = latest_run_dir("exp5_concepts")
    cp = json.load(open(src / "copurchase_concepts.json"))
    comm = np.full(len(item_ids), -1, dtype=int)
    for cid, (name, asins) in enumerate(cp.items()):
        for a in asins:
            comm[idx[a]] = cid
    n_comm = len(cp)
    print(f"category labels: {len(cats)}   co-purchase communities: {n_comm}  "
          f"(labeled {int((comm>=0).sum()):,}/{len(item_ids):,})")

    cat_cmap = plt.cm.tab10
    cat_color = {c: cat_cmap(i) for i, c in enumerate(cats)}
    comm_cmap = plt.cm.tab20

    sil = {}
    coords = {}
    for sp in SPACES:
        E = np.load(EMB_DIR / f"{sp}.npy").astype(np.float32)
        E = E / np.linalg.norm(E, axis=1, keepdims=True)
        print(f"\n[{sp}] fitting UMAP ...")
        reducer = umap.UMAP(n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST,
                            metric="cosine", random_state=SEED)
        XY = reducer.fit_transform(E)
        coords[sp] = XY
        np.save(out_dir / f"umap_{sp}.npy", XY)

        # silhouette anchor (cosine, subsampled for speed)
        m = comm >= 0
        sil_cp = float(silhouette_score(E[m], comm[m], metric="cosine",
                                        sample_size=3000, random_state=SEED))
        cm = cat != ""
        sil_cat = float(silhouette_score(E[cm], cat[cm], metric="cosine",
                                         sample_size=3000, random_state=SEED))
        sil[sp] = {"copurchase": sil_cp, "category": sil_cat}
        print(f"  silhouette  co-purchase={sil_cp:+.3f}  category={sil_cat:+.3f}")

    json.dump(sil, open(out_dir / "silhouette.json", "w"), indent=2)

    # ---- figure: rows = coloring (category, co-purchase), cols = spaces ----
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    for j, sp in enumerate(SPACES):
        XY = coords[sp]
        # row 0: category
        ax = axes[0, j]
        for c in cats:
            mk = cat == c
            ax.scatter(XY[mk, 0], XY[mk, 1], s=2, alpha=0.4, color=cat_color[c])
        ax.set_title(f"{sp}\nby category   (silhouette {sil[sp]['category']:+.3f})", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        # row 1: co-purchase community
        ax = axes[1, j]
        other = comm < 0
        ax.scatter(XY[other, 0], XY[other, 1], s=1, alpha=0.12, color="lightgray")
        for cid in range(n_comm):
            mk = comm == cid
            ax.scatter(XY[mk, 0], XY[mk, 1], s=3, alpha=0.55, color=comm_cmap(cid % 20))
        ax.set_title(f"{sp}\nby co-purchase community   (silhouette {sil[sp]['copurchase']:+.3f})",
                     fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])

    cat_handles = [Line2D([0], [0], marker="o", ls="", color=cat_color[c], label=c) for c in cats]
    axes[0, 0].legend(handles=cat_handles, fontsize=7, loc="best", framealpha=0.6)
    fig.suptitle("UMAP per space — does fine-tuning condense co-purchase communities?", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(out_dir / "exp6_umap.png", dpi=140, bbox_inches="tight")

    print("\nSilhouette summary (cosine, full embeddings):")
    print(f"  {'space':<16}{'co-purchase':>13}{'category':>11}")
    for sp in SPACES:
        print(f"  {sp:<16}{sil[sp]['copurchase']:>13.3f}{sil[sp]['category']:>11.3f}")
    print(f"\nSaved UMAP coords + figure to {out_dir}")


if __name__ == "__main__":
    run()
