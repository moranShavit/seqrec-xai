"""
Experiment 7 (scoping) — map the title vocabulary to size the masking run.

Token masking re-encodes one masked variant per (product, word). Total forward
passes = sum over products of (# distinct words in its title). This script counts
that, plus the vocabulary and per-word support, and prints GPU time estimates so
we can decide: mask every content word, or only a supported subset.

CPU only — no model loaded.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from seqrec_xai.paths import EMB_DIR, new_run_dir
from seqrec_xai.exp2_analyze import tokenize_title

# encode throughput guesses (products/sec) for a 0.6B model on RTX 3090, batched
THROUGHPUTS = [50, 100, 200]


def run() -> None:
    print("=" * 60)
    print("Experiment 7 (scoping) — title vocabulary map")
    print("=" * 60)
    out_dir = new_run_dir("exp7_vocab_map")

    meta = pd.read_csv(EMB_DIR / "metadata.csv")
    titles = meta["title"].fillna("").tolist()
    n = len(titles)

    raw_tok_per = []          # whitespace tokens per title (what the model literally sees)
    content_per = []          # distinct content words per title (mask targets)
    vocab = Counter()         # content-word -> # products containing it
    for t in titles:
        raw_tok_per.append(len(t.split()))
        words = tokenize_title(t)          # set: lowercased content words, stopwords/units dropped
        content_per.append(len(words))
        for w in words:
            vocab[w] += 1

    raw_tok_per = np.array(raw_tok_per)
    content_per = np.array(content_per)
    total_masks = int(content_per.sum())          # forward passes for content-word masking
    total_raw = int(raw_tok_per.sum())

    print(f"\nProducts: {n:,}")
    print(f"Distinct content words (vocabulary): {len(vocab):,}")
    print(f"Content words / title:  mean={content_per.mean():.1f}  median={int(np.median(content_per))}  "
          f"max={content_per.max()}  (whitespace tokens mean={raw_tok_per.mean():.1f})")
    print(f"\nTotal mask forward passes:")
    print(f"  content words (distinct/title): {total_masks:,}")
    print(f"  all whitespace tokens         : {total_raw:,}")

    # vocabulary support thresholds (how many words have enough occurrences for a stable per-word effect)
    occ = np.array(sorted(vocab.values(), reverse=True))
    print("\nVocabulary by minimum product-occurrence (for stable per-word mean effect):")
    print(f"  {'min_occ':>8}{'#words':>10}{'#masks covered':>16}")
    word_items = sorted(vocab.items(), key=lambda kv: -kv[1])
    for thr in [2, 5, 10, 25, 50, 100]:
        words_thr = [w for w, c in word_items if c >= thr]
        masks_thr = sum(c for w, c in word_items if c >= thr)
        print(f"  {thr:>8}{len(words_thr):>10}{masks_thr:>16,}")

    # time estimates (×2 spaces: base + finetuned)
    print("\nGPU time estimate to mask ALL content words, base+finetuned (×2):")
    print(f"  {'prod/sec':>10}{'minutes':>12}")
    for tp in THROUGHPUTS:
        minutes = 2 * total_masks / tp / 60
        print(f"  {tp:>10}{minutes:>12.1f}")
    print("  (calibrate `prod/sec` with one timed batch on the GPU node before the full run)")

    # save vocab for the masking experiment to reuse
    vdf = pd.DataFrame(word_items, columns=["word", "n_products"])
    vdf.to_csv(out_dir / "title_vocabulary.csv", index=False)
    pd.DataFrame({"asin": meta["asin"], "n_content_words": content_per,
                  "n_raw_tokens": raw_tok_per}).to_csv(out_dir / "words_per_product.csv", index=False)
    import json
    json.dump({"n_products": n, "vocab_size": len(vocab),
               "total_content_masks": total_masks, "total_raw_masks": total_raw,
               "content_words_per_title_mean": float(content_per.mean())},
              open(out_dir / "exp7_vocab_summary.json", "w"), indent=2)
    print(f"\nSaved vocabulary + per-product counts to {out_dir}")


if __name__ == "__main__":
    run()
