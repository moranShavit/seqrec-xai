"""
Experiment 5 (build) — co-purchase behavioral concepts via Louvain communities.

Builds a symmetric, popularity-corrected item-item co-purchase graph from user
purchase histories (training window only, leakage-safe) and partitions it into
behavioral communities = concepts for the TCAV analysis (exp5_tcav.py).

Recipe
------
  all-pairs within each user's training history (window=0, distinct items)
  -> symmetric co-buyer counts  W[a,b] = #users who bought both a and b
  -> drop pairs with count < MIN_COUNT      (noise floor)
  -> positive PMI weights                    (freq-sensitive + popularity-corrected)
  -> Louvain communities                     (weighted modularity)
  -> keep communities with >= MIN_COMM items as concepts

Aligned to embeddings/item_ids.npy so concept membership lines up with the vectors.
Writes experiments/exp5_concepts/run_XXX/.
"""
from __future__ import annotations

import json
from collections import Counter
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse

from seqrec.data import (
    build_eval_catalog,
    build_user_sequences,
    load_interactions,
    load_item_texts,
)

from seqrec_xai.config import XAIConfig
from seqrec_xai.paths import EMB_DIR, new_run_dir

MIN_COUNT = 2      # a pair must share >= 2 buyers to get an edge
MIN_COMM = 30      # min community size to be a usable concept
RESOLUTION = 1.0   # Louvain resolution (higher -> more, smaller communities)
SEED = 42


def ppmi(M: sparse.csr_matrix) -> sparse.csr_matrix:
    """Positive PMI of a symmetric count matrix."""
    total = float(M.sum())
    rs = np.asarray(M.sum(axis=1)).ravel()
    cs = np.asarray(M.sum(axis=0)).ravel()
    C = M.tocoo()
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.log((C.data.astype(np.float64) * total) / (rs[C.row] * cs[C.col]))
    v = np.maximum(v, 0.0)
    out = sparse.coo_matrix((v.astype(np.float32), (C.row, C.col)), shape=M.shape).tocsr()
    out.eliminate_zeros()
    return out


def run() -> None:
    print("=" * 60)
    print("Experiment 5 (build) — co-purchase Louvain concepts")
    print("=" * 60)
    out_dir = new_run_dir("exp5_concepts")
    cfg = XAIConfig()

    item_ids = list(np.load(EMB_DIR / "item_ids.npy"))
    id_to_idx = {iid: i for i, iid in enumerate(item_ids)}
    n = len(item_ids)

    # --- load purchase histories (same pipeline as extract.py) ---
    item_to_text = load_item_texts(dataset_name=cfg.dataset_name, root=str(cfg.data_root),
                                   download_if_missing=True, max_title_words=cfg.max_title_words,
                                   include_category=cfg.include_category)
    interactions = load_interactions(dataset_name=cfg.dataset_name, root=str(cfg.data_root),
                                     download_if_missing=True, rating_score=cfg.rating_score,
                                     valid_item_ids=set(item_to_text.keys()))
    user_sequences = build_user_sequences(interactions)
    # sanity: catalog matches our saved ids
    catalog = build_eval_catalog(item_to_text, interactions, eval_catalog="interacted")
    assert sorted(catalog.keys()) == sorted(item_ids), "catalog mismatch vs saved item_ids"

    # --- all-pairs co-buyer counts over the training window ---
    print(f"\nBuilding co-purchase pairs over {len(user_sequences):,} users (window=0) ...")
    pair_counts: Counter = Counter()
    for seq in user_sequences.values():
        train_seq = seq[:-2] if len(seq) >= 2 else seq
        items = {id_to_idx[x.item_id] for x in train_seq if x.item_id in id_to_idx}
        for a, b in combinations(sorted(items), 2):
            pair_counts[(a, b)] += 1

    pairs = np.array([(a, b, c) for (a, b), c in pair_counts.items() if c >= MIN_COUNT])
    print(f"  {len(pair_counts):,} raw pairs -> {len(pairs):,} with count >= {MIN_COUNT}")
    r, c, d = pairs[:, 0].astype(int), pairs[:, 1].astype(int), pairs[:, 2].astype(float)
    # symmetric matrix
    W = sparse.coo_matrix((np.r_[d, d], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
    Wp = ppmi(W)
    print(f"  PPMI graph: nnz={Wp.nnz:,}  items with any edge={int((np.asarray(Wp.sum(1)).ravel()>0).sum()):,}")

    # --- Louvain communities ---
    G = nx.from_scipy_sparse_array(Wp)
    comms = nx.community.louvain_communities(G, weight="weight", resolution=RESOLUTION, seed=SEED)
    comms = sorted(comms, key=len, reverse=True)
    big = [sorted(cm) for cm in comms if len(cm) >= MIN_COMM]
    cov = sum(len(cm) for cm in big)
    print(f"\nLouvain: {len(comms)} communities; {len(big)} with >= {MIN_COMM} items "
          f"(cover {cov:,}/{n:,} = {cov/n:.0%})")
    print("  top community sizes:", [len(cm) for cm in big[:12]])

    # --- save concepts ---
    meta = pd.read_csv(EMB_DIR / "metadata.csv").set_index("asin").reindex(item_ids)
    concepts = {}
    rows = []
    for cid, members in enumerate(big):
        asins = [item_ids[i] for i in members]
        concepts[f"copurchase_{cid}"] = asins
        # dominant category of the community (to describe it)
        topcat = meta.iloc[members]["top_category"].mode()
        topcat = topcat.iloc[0] if len(topcat) else ""
        cat_purity = float((meta.iloc[members]["top_category"] == topcat).mean())
        for i in members:
            rows.append({"asin": item_ids[i], "concept": f"copurchase_{cid}"})
        print(f"  copurchase_{cid}: n={len(members):4d}  dom_cat={topcat:<20} purity={cat_purity:.2f}")

    with open(out_dir / "copurchase_concepts.json", "w") as f:
        json.dump(concepts, f, indent=2)
    pd.DataFrame(rows).to_csv(out_dir / "concept_membership.csv", index=False)
    sparse.save_npz(out_dir / "copurchase_ppmi.npz", Wp)
    summary = {"n_items": n, "n_users": len(user_sequences), "min_count": MIN_COUNT,
               "min_community": MIN_COMM, "resolution": RESOLUTION,
               "n_communities_total": len(comms), "n_concepts": len(big),
               "coverage": cov / n, "community_sizes": [len(cm) for cm in big]}
    with open(out_dir / "exp5_concepts_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {len(big)} co-purchase concepts to {out_dir}")


if __name__ == "__main__":
    run()
