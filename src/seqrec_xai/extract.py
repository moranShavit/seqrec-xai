"""
Extract three sets of item embeddings for explainability analysis.

Three variants:
  1. base          — Qwen3-Embedding-0.6B, no fine-tuning
  2. finetuned     — seqrec fine-tuned backbone; RatingCrossAttentionModule auto-skips
                     when no rating_values are injected (pass-through by design)
  3. finetuned_rated — full doc-tower: fine-tuned backbone + RatingCrossAttentionModule
                     with each item's training-set average rating injected

All embeddings are L2-normalised unit vectors of shape (N, 1024).

Outputs written to config.output_dir:
  base.npy               (N, 1024)
  finetuned.npy          (N, 1024)
  finetuned_rated.npy    (N, 1024)
  item_ids.npy           (N,)   — ASIN strings
  metadata.csv           — asin, title, avg_rating, popularity, top_category
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# The checkpoint's modules.json references 'rating_fusion.RatingCrossAttentionModule'
# as a top-level module (how it was saved during training). Add the seqrec package
# directory to sys.path so sentence_transformers can find it at load time.
import seqrec as _seqrec
sys.path.insert(0, str(Path(_seqrec.__file__).parent))

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from seqrec.data import (
    build_eval_catalog,
    build_user_sequences,
    compute_item_avg_ratings,
    compute_item_popularity,
    load_interactions,
    load_item_categories,
    load_item_texts,
)
from seqrec.rating_fusion import encode_documents_with_rating

from seqrec_xai.config import XAIConfig


def _encode_plain(model: SentenceTransformer, texts: list[str], batch_size: int) -> np.ndarray:
    """Encode texts without injecting rating_values.

    When called on the fine-tuned model this intentionally triggers the
    RatingCrossAttentionModule's no-op branch (features.get('rating_values') is None
    → identity pass-through), so we get purely the fine-tuned backbone output.
    """
    return model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )


def run(cfg: XAIConfig) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # ------------------------------------------------------------------ data
    print("\n=== Loading data ===")
    item_to_text = load_item_texts(
        dataset_name=cfg.dataset_name,
        root=str(cfg.data_root),
        download_if_missing=True,
        max_title_words=cfg.max_title_words,
        include_category=cfg.include_category,
    )
    interactions = load_interactions(
        dataset_name=cfg.dataset_name,
        root=str(cfg.data_root),
        download_if_missing=True,
        rating_score=cfg.rating_score,
        valid_item_ids=set(item_to_text.keys()),
    )

    user_sequences = build_user_sequences(interactions)
    item_avg_ratings = compute_item_avg_ratings(user_sequences)   # train-window only
    item_popularity = compute_item_popularity(user_sequences)      # train-window only

    # Restrict to the interacted catalog (same as seqrec eval, 12 094 items for Beauty)
    catalog = build_eval_catalog(item_to_text, interactions, eval_catalog="interacted")
    item_ids: list[str] = sorted(catalog.keys())
    item_texts: list[str] = [catalog[iid] for iid in item_ids]
    print(f"Catalog size: {len(item_ids):,} items")

    # ------------------------------------------------------------------ metadata
    item_to_cats = load_item_categories(
        dataset_name=cfg.dataset_name,
        root=str(cfg.data_root),
        download_if_missing=True,
    )
    meta_rows = []
    for iid in item_ids:
        cats = item_to_cats.get(iid, ())
        meta_rows.append({
            "asin": iid,
            "title": catalog[iid].removeprefix("Item: "),
            "avg_rating": item_avg_ratings.get(iid, 0),
            "popularity": item_popularity.get(iid, 0),
            "top_category": cats[0] if cats else "",
            "category_path": " > ".join(cats) if cats else "",
        })
    metadata = pd.DataFrame(meta_rows)

    # ------------------------------------------------------------------ models
    print("\n=== Loading models ===")
    base_model_name = "Qwen/Qwen3-Embedding-0.6B"
    print(f"Base model: {base_model_name}")
    base_model = SentenceTransformer(base_model_name, device=device)

    checkpoint = str(cfg.checkpoint_dir)
    print(f"Fine-tuned checkpoint: {checkpoint}")
    trained_model = SentenceTransformer(checkpoint, device=device)
    trained_model.eval()

    # ------------------------------------------------------------------ encode
    print("\n=== Encoding: base model ===")
    base_embs = _encode_plain(base_model, item_texts, cfg.batch_size)

    print("\n=== Encoding: fine-tuned backbone (no rating fusion) ===")
    finetuned_embs = _encode_plain(trained_model, item_texts, cfg.batch_size)

    print("\n=== Encoding: fine-tuned + rating fusion (doc-tower with avg rating) ===")
    finetuned_rated_embs = encode_documents_with_rating(
        model=trained_model,
        item_ids=item_ids,
        texts=item_texts,
        item_to_avg_rating=item_avg_ratings,
        batch_size=cfg.batch_size,
    )

    # ------------------------------------------------------------------ save
    print(f"\n=== Saving to {cfg.output_dir} ===")
    np.save(cfg.output_dir / "base.npy", base_embs)
    np.save(cfg.output_dir / "finetuned.npy", finetuned_embs)
    np.save(cfg.output_dir / "finetuned_rated.npy", finetuned_rated_embs)
    np.save(cfg.output_dir / "item_ids.npy", np.array(item_ids))
    metadata.to_csv(cfg.output_dir / "metadata.csv", index=False)

    print(f"Saved base.npy            {base_embs.shape}")
    print(f"Saved finetuned.npy       {finetuned_embs.shape}")
    print(f"Saved finetuned_rated.npy {finetuned_rated_embs.shape}")
    print(f"Saved item_ids.npy        ({len(item_ids)},)")
    print(f"Saved metadata.csv        ({len(metadata)} rows)")
    print("\nDone.")


def main():
    parser = argparse.ArgumentParser(description="Extract seqrec item embeddings for XAI analysis")
    parser.add_argument("--checkpoint-dir", type=Path, help="Path to trained model checkpoint")
    parser.add_argument("--data-root", type=Path, help="Path to seqrec raw_data directory")
    parser.add_argument("--output-dir", type=Path, help="Where to save .npy files")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    cfg = XAIConfig()
    if args.checkpoint_dir:
        cfg.checkpoint_dir = args.checkpoint_dir
    if args.data_root:
        cfg.data_root = args.data_root
    if args.output_dir:
        cfg.output_dir = args.output_dir
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
    if args.batch_size:
        cfg.batch_size = args.batch_size

    run(cfg)


if __name__ == "__main__":
    main()
