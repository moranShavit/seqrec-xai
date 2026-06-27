"""
Experiment 5 (analyze) — TCAV: do the spaces encode co-purchase concepts?

For each concept (co-purchase community from exp5_concepts, and category as the
textual baseline) and each space (base / finetuned / finetuned_rated):

  K-fold CV:
    - fit a linear classifier on TRAIN members (+ matched random negatives);
      CAV = normalised weight vector.
    - on the HELD-OUT fold, measure cosine to the CAV:
        cos_pos = mean cos(held-out member, CAV)
        cos_neg = mean cos(held-out negative, CAV)
        dcos    = cos_pos - cos_neg          (concept alignment)
      and AUC (threshold-free) on held-out pos vs neg.

Same negative pool and same folds across the three spaces, so base vs finetuned
is a like-for-like comparison. The headline is the alignment GAIN
(finetuned - base): large for co-purchase concepts (fine-tuning's job),
small for category concepts (text the base already had).

Reads embeddings + latest exp5_concepts run; writes experiments/exp5_tcav/run_XXX/.
"""
from __future__ import annotations

import json

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.svm import LinearSVC

from seqrec_xai.paths import EMB_DIR, latest_run_dir, new_run_dir

SPACES = ["base", "finetuned", "finetuned_rated"]
K = 5
MAX_POS = 400        # cap concept size for balanced, fast CAV fitting
SEED = 42
CLF = os.environ.get("TCAV_CLF", "logreg").lower()   # "logreg" (default) or "svc"
C_VAL = float(os.environ.get("TCAV_C", "1.0"))       # soft-margin strength (smaller = softer)


def _make_clf():
    if CLF == "svc":
        return LinearSVC(C=C_VAL, max_iter=5000)
    return LogisticRegression(C=C_VAL, max_iter=1000)


def _unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def eval_concept(members, embs, rng):
    """K-fold CV CAV; returns mean auc, cos_pos, cos_neg over folds (per space dict-ready)."""
    members = np.array(members)
    if len(members) > MAX_POS:
        members = rng.choice(members, MAX_POS, replace=False)
    npos = len(members)
    non = np.setdiff1d(np.arange(len(next(iter(embs.values())))), members, assume_unique=False)
    negs = rng.choice(non, npos, replace=False)            # matched negatives, shared across spaces

    kf = KFold(n_splits=K, shuffle=True, random_state=SEED)
    pos_folds = list(kf.split(members))
    neg_folds = list(kf.split(negs))

    out = {}
    for sp, E in embs.items():
        aucs, cps, cns = [], [], []
        for (ptr, pte), (ntr, nte) in zip(pos_folds, neg_folds):
            Xtr = np.vstack([E[members[ptr]], E[negs[ntr]]])
            ytr = np.r_[np.ones(len(ptr)), np.zeros(len(ntr))]
            clf = _make_clf().fit(Xtr, ytr)
            w = clf.coef_[0]; w = w / np.linalg.norm(w)     # CAV
            vpos, vneg = E[members[pte]], E[negs[nte]]
            cps.append(float((vpos @ w).mean()))
            cns.append(float((vneg @ w).mean()))
            scores = np.r_[vpos @ w, vneg @ w]
            labels = np.r_[np.ones(len(pte)), np.zeros(len(nte))]
            aucs.append(roc_auc_score(labels, scores))
        out[sp] = {"auc": float(np.mean(aucs)),
                   "cos_pos": float(np.mean(cps)), "cos_neg": float(np.mean(cns)),
                   "dcos": float(np.mean(cps) - np.mean(cns)), "n": npos}
    return out


def run() -> None:
    print("=" * 60)
    print("Experiment 5 (analyze) — TCAV concept alignment")
    print(f"classifier = {CLF}")
    print("=" * 60)
    src = latest_run_dir("exp5_concepts")
    out_dir = new_run_dir("exp5_tcav")
    print(f"Concepts from: {src}")

    item_ids = list(np.load(EMB_DIR / "item_ids.npy"))
    id_to_idx = {iid: i for i, iid in enumerate(item_ids)}
    meta = pd.read_csv(EMB_DIR / "metadata.csv").set_index("asin").reindex(item_ids)
    embs = {sp: _unit(np.load(EMB_DIR / f"{sp}.npy").astype(np.float64)) for sp in SPACES}

    # co-purchase concepts (behavioral)
    copurchase = json.load(open(src / "copurchase_concepts.json"))
    concepts = {f"[CP] {k}": [id_to_idx[a] for a in v] for k, v in copurchase.items()}
    cp_names = list(concepts)
    # category concepts (textual baseline)
    cat_names = []
    for cat, grp in meta.groupby("top_category"):
        if cat and len(grp) >= 30:
            name = f"[CAT] {cat}"
            concepts[name] = [id_to_idx[a] for a in grp.index]
            cat_names.append(name)

    rng = np.random.default_rng(SEED)
    rows = []
    print(f"\n{'concept':<26}{'space':<16}{'AUC':>7}{'cos_pos':>9}{'cos_neg':>9}{'dcos':>8}")
    for name, members in concepts.items():
        res = eval_concept(members, embs, rng)
        for sp in SPACES:
            r = res[sp]
            rows.append({"concept": name, "family": "copurchase" if name.startswith("[CP]") else "category",
                         "space": sp, **r})
        for sp in SPACES:
            r = res[sp]
            print(f"{name if sp==SPACES[0] else '':<26}{sp:<16}{r['auc']:>7.3f}"
                  f"{r['cos_pos']:>9.3f}{r['cos_neg']:>9.3f}{r['dcos']:>8.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "tcav_per_concept.csv", index=False)

    # --- aggregate per family x space ---
    print("\n" + "=" * 50)
    print("AGGREGATE: mean over concepts (the headline)")
    agg = df.groupby(["family", "space"]).agg(auc=("auc", "mean"), dcos=("dcos", "mean"),
                                              n_concepts=("concept", "nunique")).reset_index()
    print(agg.to_string(index=False))
    agg.to_csv(out_dir / "tcav_aggregate.csv", index=False)

    # alignment gain finetuned - base
    print("\nAlignment GAIN (finetuned - base):")
    gains = {}
    for fam in ["copurchase", "category"]:
        b = agg[(agg.family == fam) & (agg.space == "base")]
        f = agg[(agg.family == fam) & (agg.space == "finetuned")]
        gd = float(f["dcos"].iloc[0] - b["dcos"].iloc[0])
        ga = float(f["auc"].iloc[0] - b["auc"].iloc[0])
        gains[fam] = {"dcos_gain": gd, "auc_gain": ga}
        print(f"  {fam:<12} Δdcos = {gd:+.3f}   ΔAUC = {ga:+.3f}")
    json.dump({"aggregate": agg.to_dict("records"), "gain": gains},
              open(out_dir / "tcav_summary.json", "w"), indent=2)

    # --- plot: dcos by family x space ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title in zip(axes, ["dcos", "auc"],
                                 ["Concept alignment Δcos (held-out)", "Concept AUC (held-out)"]):
        x = np.arange(2); wbar = 0.25
        for i, sp in enumerate(SPACES):
            vals = [agg[(agg.family == fam) & (agg.space == sp)][metric].iloc[0]
                    for fam in ["copurchase", "category"]]
            ax.bar(x + i * wbar, vals, wbar, label=sp,
                   color=["#7fb3d3", "#e67e22", "#2ecc71"][i])
        ax.set_xticks(x + wbar); ax.set_xticklabels(["co-purchase\n(behavioral)", "category\n(textual)"])
        ax.set_ylabel(metric); ax.set_title(title); ax.legend()
        if metric == "auc":
            ax.axhline(0.5, ls="--", color="grey")
    plt.tight_layout()
    plt.savefig(out_dir / "exp5_tcav.png", dpi=150, bbox_inches="tight")
    print(f"\nSaved TCAV results + plot to {out_dir}")


if __name__ == "__main__":
    run()
