"""
Quick sanity check: for a few sample products, show top-5 nearest neighbors
in each of the three embedding spaces and the cosine drift between spaces.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

EMB_DIR = Path(__file__).parents[2] / "embeddings"

base           = np.load(EMB_DIR / "base.npy")
finetuned      = np.load(EMB_DIR / "finetuned.npy")
finetuned_rated = np.load(EMB_DIR / "finetuned_rated.npy")
item_ids       = np.load(EMB_DIR / "item_ids.npy")
meta           = pd.read_csv(EMB_DIR / "metadata.csv").set_index("asin")

def top5_neighbors(embs: np.ndarray, idx: int) -> list[tuple[str, float]]:
    scores = embs @ embs[idx]          # cosine sim (all L2-normalised)
    scores[idx] = -1                   # exclude self
    top = np.argsort(scores)[-5:][::-1]
    return [(item_ids[i], float(scores[i])) for i in top]

def short_title(asin: str, max_words: int = 7) -> str:
    title = meta.loc[asin, "title"] if asin in meta.index else asin
    words = str(title).split()
    return " ".join(words[:max_words]) + ("…" if len(words) > max_words else "")

def drift(a: np.ndarray, b: np.ndarray, idx: int) -> float:
    return float(1 - a[idx] @ b[idx])

# Pick a handful of products that are interesting to compare
# Sample: highest rated, lowest rated, most popular, random
avg_ratings = meta["avg_rating"].reindex(item_ids).values
popularity  = meta["popularity"].reindex(item_ids).values

sample_indices = {
    "highest rated":  int(np.argmax(avg_ratings)),
    "lowest rated":   int(np.argmin(avg_ratings[avg_ratings > 0])),
    "most popular":   int(np.argmax(popularity)),
    "least popular":  int(np.argmin(popularity)),
    "random":         42,
}

spaces = {
    "BASE      ": base,
    "FINETUNED ": finetuned,
    "RATED     ": finetuned_rated,
}

for label, idx in sample_indices.items():
    asin = item_ids[idx]
    print(f"\n{'='*70}")
    print(f"PRODUCT  [{label}]  {asin}")
    print(f"Title    : {short_title(asin, max_words=12)}")
    print(f"Avg rating: {meta.loc[asin, 'avg_rating'] if asin in meta.index else 'N/A'}  "
          f"Popularity: {meta.loc[asin, 'popularity'] if asin in meta.index else 'N/A'}")
    print(f"Drift  base→finetuned : {drift(base, finetuned, idx):.4f}")
    print(f"Drift  finetuned→rated: {drift(finetuned, finetuned_rated, idx):.4f}")
    print(f"Drift  base→rated     : {drift(base, finetuned_rated, idx):.4f}")
    print()

    for space_name, embs in spaces.items():
        neighbors = top5_neighbors(embs, idx)
        print(f"  {space_name} top-5 neighbors:")
        for rank, (n_asin, sim) in enumerate(neighbors, 1):
            print(f"    {rank}. [{sim:.3f}] {short_title(n_asin, max_words=10)}")
        print()
