"""
Experiment 6c — Co-purchase retrieval: does fine-tuning rank co-purchased items higher?

Bridges the Exp-6b geometry to recommendation quality. Treat each embedding space
as an item-item retriever: for every anchor item, rank all others by cosine and
measure how well its true co-purchase partners (PPMI edges from exp5_concepts)
are retrieved. This is the statistical "does it recommend better?" test.

Metrics per space (mean over anchors with >=1 partner):
  Recall@1/@10/@50  : fraction of partners in the top-k  (|topk ∩ R| / |R|)
  Hit@1/@10         : at least one partner in top-k
  NDCG@10           : PPMI-weighted, rewards ranking strong partners high
  AUC               : P(partner ranks above non-partner)  (Mann-Whitney)

Prediction (from Exp 6b breadth<->strength): finetuned wins @10/@50/NDCG/AUC
(breadth); base may stay competitive at Recall@1 (its few strong obvious links).

Writes experiments/exp6c_copurchase_retrieval/run_XXX/.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from scipy.stats import rankdata

from seqrec_xai.paths import EMB_DIR, latest_run_dir, new_run_dir

SPACES = ["base", "finetuned", "finetuned_rated"]
KS = [1, 10, 50]
CHUNK = 512
COLORS = {"base": "#7fb3d3", "finetuned": "#e67e22", "finetuned_rated": "#2ecc71"}


def run() -> None:
    print("=" * 60)
    print("Experiment 6c — Co-purchase retrieval")
    print("=" * 60)
    out_dir = new_run_dir("exp6c_copurchase_retrieval")

    src = latest_run_dir("exp5_concepts")
    W = sparse.load_npz(src / "copurchase_ppmi.npz").tocsr()   # symmetric PPMI graph
    n = W.shape[0]
    deg = np.asarray((W > 0).sum(1)).ravel()
    anchors = np.where(deg > 0)[0]
    print(f"{len(anchors):,}/{n:,} items have >=1 co-purchase partner")

    embs = {sp: (lambda E: (E / np.linalg.norm(E, axis=1, keepdims=True)).astype(np.float32))(
        np.load(EMB_DIR / f"{sp}.npy").astype(np.float32)) for sp in SPACES}

    results = {}
    for sp in SPACES:
        E = embs[sp]
        rec = {k: [] for k in KS}
        hit = {1: [], 10: []}
        ndcg10, aucs = [], []
        for s in range(0, len(anchors), CHUNK):
            idx = anchors[s:s + CHUNK]
            S = E[idx] @ E.T                         # (chunk, n) cosine
            S[np.arange(len(idx)), idx] = -np.inf    # exclude self
            # top-50 once (covers all KS); full ranks only for AUC via rankdata
            top = np.argpartition(-S, 50, axis=1)[:, :50]
            order = np.argsort(-S[np.arange(len(idx))[:, None], top], axis=1)
            top = top[np.arange(len(idx))[:, None], order]   # sorted top-50 ids
            for r, a in enumerate(idx):
                row = W.getrow(a)
                partners = row.indices
                rel = row.data                        # PPMI weights
                pset = set(partners.tolist())
                npart = len(pset)
                tk = top[r]
                for k in KS:
                    inter = sum(1 for j in tk[:k] if j in pset)
                    rec[k].append(inter / npart)
                hit[1].append(1.0 if tk[0] in pset else 0.0)
                hit[10].append(1.0 if any(j in pset for j in tk[:10]) else 0.0)
                # NDCG@10 (PPMI gain)
                relmap = {int(j): float(w) for j, w in zip(partners, rel)}
                dcg = sum(relmap.get(int(tk[i]), 0.0) / np.log2(i + 2) for i in range(10))
                ideal = sorted(rel, reverse=True)[:10]
                idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
                ndcg10.append(dcg / idcg if idcg > 0 else 0.0)
                # AUC via Mann-Whitney on full row
                sims = S[r].copy(); sims[a] = -np.inf
                ranks = rankdata(sims)               # higher sim -> higher rank
                rp = ranks[partners]
                npos = npart; nneg = n - 1 - npos
                aucs.append((rp.sum() - npos * (npos + 1) / 2) / (npos * nneg))
        results[sp] = {f"recall@{k}": float(np.mean(rec[k])) for k in KS}
        results[sp].update({"hit@1": float(np.mean(hit[1])), "hit@10": float(np.mean(hit[10])),
                            "ndcg@10": float(np.mean(ndcg10)), "auc": float(np.mean(aucs))})
        print(f"  {sp:<16} " + "  ".join(f"{m}={v:.4f}" for m, v in results[sp].items()))

    json.dump(results, open(out_dir / "retrieval_metrics.json", "w"), indent=2)

    # --- plot ---
    metrics = ["recall@1", "recall@10", "recall@50", "ndcg@10", "auc"]
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(metrics)); w = 0.25
    for i, sp in enumerate(SPACES):
        vals = [results[sp][m] for m in metrics]
        b = ax.bar(x + i * w, vals, w, color=COLORS[sp], label=sp)
        ax.bar_label(b, fmt="%.3f", fontsize=7, padding=1)
    ax.axhline(0.5, ls=":", color="grey", alpha=0.6)   # AUC chance
    ax.set_xticks(x + w); ax.set_xticklabels(metrics)
    ax.set_ylabel("score"); ax.set_title("Co-purchase retrieval by space (higher = better recommender)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "exp6c_retrieval.png", dpi=150, bbox_inches="tight")

    print("\n=== Summary ===")
    print(f"{'metric':<12}" + "".join(f"{sp:>16}" for sp in SPACES))
    for m in metrics + ["hit@1", "hit@10"]:
        print(f"{m:<12}" + "".join(f"{results[sp][m]:>16.4f}" for sp in SPACES))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    run()
