"""
Experiment 8 — Brand concept vectors (does fine-tuning make brand products cluster?).

Like the TCAV concept test (Exp 5), but the group is a BRAND. For each of the top
brands (by Exp-7 finetuned masking effect), the concept vector is the held-out
**centroid** of that brand's products; we then measure cosine of held-out brand
products vs random non-brand products to it, in base and finetuned. If fine-tuning
organizes the space by brand, brand products should sit tightly around their
prototype (high in-brand cosine, clean separation) far more in finetuned than base.

base + finetuned only. Writes experiments/exp8_brand_concepts/run_XXX/.
"""
from __future__ import annotations

import ast
import gzip
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from seqrec_xai.paths import EMB_DIR, latest_run_dir, new_run_dir
from seqrec_xai.exp2_analyze import tokenize_title

SPACES = ["base", "finetuned"]
N_TOP = 5
MIN_N = 30
K = 5
NEG_MULT = 10        # random negatives per held-out positive
SEED = 42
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
    print("=" * 60)
    print("Experiment 8 — Brand concept vectors")
    print("=" * 60)
    out_dir = new_run_dir("exp8_brand_concepts")

    ids = list(np.load(EMB_DIR / "item_ids.npy"))
    meta = pd.read_csv(EMB_DIR / "metadata.csv").set_index("asin").reindex(ids)
    toks = [tokenize_title(t) for t in meta["title"].fillna("")]
    embs = {sp: (lambda E: E / np.linalg.norm(E, axis=1, keepdims=True))(
        np.load(EMB_DIR / f"{sp}.npy").astype(np.float64)) for sp in SPACES}

    # word set to test: either an explicit override (EXP8_WORDS="olay,opi,...")
    # or the default top-N brands by Exp-7 finetuned masking effect.
    override = os.environ.get("EXP8_WORDS", "").strip()
    toks_all = [set(t) for t in toks]
    if override:
        wanted = [w.strip().lower() for w in override.split(",") if w.strip()]
        brands = [w for w in wanted if sum(w in ts for ts in toks_all) >= MIN_N]
        dropped = [w for w in wanted if w not in brands]
        print(f"EXP8_WORDS override -> {len(brands)} words with n>={MIN_N}: {brands}")
        if dropped:
            print(f"  dropped (fewer than {MIN_N} products): {dropped}")
        print()
    else:
        # default: top-N brands (is_brand, n>=MIN_N) by finetuned effect
        bt = brand_tokens(ids)
        g = pd.read_csv(latest_run_dir("exp7_token_mask") / "word_effect_by_word.csv")
        g = g[(g.word.isin(bt)) & (g.n >= MIN_N)].sort_values("eff_ft", ascending=False)
        brands = g.head(N_TOP)["word"].tolist()
        print(f"top-{N_TOP} brands (by finetuned masking effect, n>={MIN_N}): {brands}\n")
    n_top = len(brands)

    rng = np.random.default_rng(SEED)
    rows, dist = [], {}
    for brand in brands:
        pos = np.array([i for i, ts in enumerate(toks) if brand in ts])
        non = np.setdiff1d(np.arange(len(ids)), pos)
        dist[brand] = {}
        for sp in SPACES:
            E = embs[sp]
            kf = KFold(K, shuffle=True, random_state=SEED)
            cin, cout = [], []
            for tr, te in kf.split(pos):
                c = E[pos[tr]].mean(0)
                c /= np.linalg.norm(c)                       # brand prototype (held-out)
                cin.extend((E[pos[te]] @ c).tolist())
                neg = rng.choice(non, size=len(te) * NEG_MULT, replace=False)
                cout.extend((E[neg] @ c).tolist())
            cin, cout = np.array(cin), np.array(cout)
            auc = roc_auc_score([1] * len(cin) + [0] * len(cout), np.r_[cin, cout])
            dist[brand][sp] = (cin, cout)
            rows.append({"brand": brand, "n": len(pos), "space": sp,
                         "cos_in": float(cin.mean()), "cos_out": float(cout.mean()),
                         "gap": float(cin.mean() - cout.mean()), "auc": float(auc)})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "brand_concept_metrics.csv", index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # --- plot: per brand, cosine to prototype — in-brand vs random, base vs finetuned ---
    fig, axes = plt.subplots(1, n_top, figsize=(3.4 * n_top, 5), sharey=True)
    axes = np.atleast_1d(axes)
    pos_c = {"base": "#7fb3d3", "finetuned": "#e67e22"}
    for ax, brand in zip(axes, brands):
        data, labels, box_colors = [], [], []
        for sp in SPACES:
            cin, cout = dist[brand][sp]
            data += [cout, cin]
            labels += [f"{sp}\nrandom", f"{sp}\nin-brand"]
            box_colors += ["lightgray", pos_c[sp]]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
        for patch, col in zip(bp["boxes"], box_colors):
            patch.set_facecolor(col); patch.set_alpha(0.8)
        ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels, fontsize=7)
        n = df[df.brand == brand].n.iloc[0]
        ab = df[(df.brand == brand) & (df.space == "base")].auc.iloc[0]
        af = df[(df.brand == brand) & (df.space == "finetuned")].auc.iloc[0]
        ax.set_title(f"{brand} (n={n})\nAUC {ab:.2f}→{af:.2f}", fontsize=10)
        ax.axhline(0, color="grey", lw=0.6)
    axes[0].set_ylabel("cosine to brand prototype")
    fig.suptitle("Brand concept vectors: are a brand's products close to its prototype?\n"
                 "in-brand cosine (colored) vs random (gray) — base vs finetuned", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_dir / "exp8_brand_concepts.png", dpi=150, bbox_inches="tight")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    run()
