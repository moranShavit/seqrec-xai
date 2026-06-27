"""
Experiment 4 (mechanism) — why is the rating-module shift a rating-free common adapter?

Key trick: the doc-tower input to the rating module IS the saved `fine` embedding
(pipeline = Transformer -> Pooling -> Normalize -> RatingModule). So we can load
just the 11 MB rating module and reconstruct `delta` for ANY counterfactual rating
on CPU, without the 600M backbone.

Findings reproduced (see RESULTS.md Exp 4 Finding 5):
  - doc-side attention is degenerate (single rating token => attn_out item-independent),
  - the common shift is ~rating-independent (cos(m(0), m(5)) ~ 0.97),
  - ~89% of each item's shift is present even with rating unknown.

Writes experiments/exp4_mechanism/run_XXX/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import seqrec as _seqrec
sys.path.insert(0, str(Path(_seqrec.__file__).parent))
from rating_fusion import RatingCrossAttentionModule  # noqa: E402

from seqrec_xai.config import XAIConfig  # noqa: E402
from seqrec_xai.paths import EMB_DIR, new_run_dir  # noqa: E402


def _cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def run() -> None:
    print("=" * 60)
    print("Experiment 4 (mechanism) — counterfactual rating reconstruction")
    print("=" * 60)
    out_dir = new_run_dir("exp4_mechanism")

    ckpt = Path(XAIConfig().checkpoint_dir) / "3_RatingCrossAttentionModule"
    mod = RatingCrossAttentionModule.load(str(ckpt))
    mod.eval()

    fine = np.load(EMB_DIR / "finetuned.npy").astype(np.float32)     # == module input `emb`
    rated_saved = np.load(EMB_DIR / "finetuned_rated.npy").astype(np.float32)
    ids = np.load(EMB_DIR / "item_ids.npy")
    meta = pd.read_csv(EMB_DIR / "metadata.csv").set_index("asin").reindex(ids)
    bucket = meta["avg_rating"].to_numpy(int)                         # already 0-5 integer bucket

    def encode(emb, buckets):
        with torch.no_grad():
            bt = torch.tensor(buckets, dtype=torch.long).reshape(-1, 1)
            feats = {"sentence_embedding": torch.tensor(emb, dtype=torch.float32),
                     "rating_values": bt, "rating_mask": (bt > 0)}
            return mod.forward(feats)["sentence_embedding"].numpy()

    # --- sanity: reconstruct with the real buckets, must match saved finetuned_rated ---
    rec = encode(fine, bucket)
    recon_err = float(np.abs(rec - rated_saved).max())
    print(f"reconstruction max|diff| vs saved finetuned_rated = {recon_err:.2e}")
    assert recon_err < 1e-4, "reconstruction mismatch — mechanism assumption wrong"

    # --- degenerate attention: attn_out item-independent at a fixed bucket? ---
    with torch.no_grad():
        e = torch.tensor(fine[:500], dtype=torch.float32)
        rv = torch.full((500, 1), 5, dtype=torch.long)
        re = mod._rating_encoder.encode(rv).to(e.dtype)
        q = mod.q_proj(e).unsqueeze(1)
        ao, _ = mod.cross_attn(query=q, key=re, value=re)
        attn_std = float(ao.squeeze(1).numpy().std(0).mean())
    print(f"attn_out std across 500 items @bucket5 = {attn_std:.2e}  (~0 => item-independent)")

    # --- common shift at each fixed bucket + cosines ---
    mb = {b: (encode(fine, np.full(len(fine), b)) - fine).mean(0) for b in range(6)}
    norms = {b: float(np.linalg.norm(mb[b])) for b in range(6)}
    cos05 = _cos(mb[0], mb[5]); cos45 = _cos(mb[4], mb[5]); cos15 = _cos(mb[1], mb[5])
    core = np.mean([mb[b] for b in range(1, 6)], axis=0)
    print("\nfixed-bucket common shift ||m(b)||:", {b: round(v, 4) for b, v in norms.items()})
    print(f"cos(m0,m5)={cos05:.3f}  cos(m4,m5)={cos45:.3f}  cos(m1,m5)={cos15:.3f}")
    print(f"||bucket-invariant core||={np.linalg.norm(core):.4f}  "
          f"||m5-m1||={np.linalg.norm(mb[5]-mb[1]):.4f}")

    # --- per-item: how much shift exists with NO rating (bucket 0)? ---
    d0 = encode(fine, np.zeros(len(fine), int)) - fine
    d5 = encode(fine, np.full(len(fine), 5)) - fine
    per_item_cos = float(np.mean(
        np.sum(d0 * d5, axis=1) /
        (np.linalg.norm(d0, axis=1) * np.linalg.norm(d5, axis=1))))
    rating_free_frac = float(np.linalg.norm(d0, axis=1).mean() / np.linalg.norm(d5, axis=1).mean())
    print(f"\nper-item cos(Δ@0, Δ@5) = {per_item_cos:.3f}")
    print(f"||Δ@0||/||Δ@5|| = {rating_free_frac:.3f}  (~89% of shift is rating-free)")

    stats = {
        "reconstruction_max_abs_err": recon_err,
        "attn_out_item_std": attn_std,
        "fixed_bucket_shift_norm": norms,
        "cos_m0_m5": cos05, "cos_m4_m5": cos45, "cos_m1_m5": cos15,
        "bucket_invariant_core_norm": float(np.linalg.norm(core)),
        "rating_spread_m5_m1_norm": float(np.linalg.norm(mb[5] - mb[1])),
        "per_item_cos_d0_d5": per_item_cos,
        "rating_free_norm_fraction": rating_free_frac,
    }
    with open(out_dir / "exp4_mechanism.json", "w") as f:
        json.dump(stats, f, indent=2)
    np.save(out_dir / "fixed_bucket_common_shifts.npy",
            np.stack([mb[b] for b in range(6)]))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    run()
