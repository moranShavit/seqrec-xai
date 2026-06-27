"""
Experiment 7 — Token masking: which title words drive each embedding space?

For every (product, distinct content word) we remove the word from the title,
re-encode, and measure the word's effect = 1 - cos(original, masked) in each
space (base, finetuned). Aggregating per word across its occurrences shows which
words the model leans on — and how fine-tuning changes that (does it stop relying
on literal/brand words, per Exp 2's title_overlap drop?).

base + finetuned only (the rating module doesn't touch title tokens).
NEEDS A GPU — re-encodes ~95k masked titles per space through the 0.6B backbone.

Scope (from exp7_vocab_map): 12,094 products, 9,151 content words, ~94,994 masks.
Set TOKENMASK_LIMIT=N to dry-run on the first N products (calibrate throughput first).

Writes experiments/exp7_token_mask/run_XXX/.
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

# checkpoint's modules.json references top-level 'rating_fusion' — make it importable
import seqrec as _seqrec
sys.path.insert(0, str(Path(_seqrec.__file__).parent))

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from seqrec.data import build_eval_catalog, load_interactions, load_item_texts

from seqrec_xai.config import XAIConfig
from seqrec_xai.paths import EMB_DIR, new_run_dir
from seqrec_xai.exp2_analyze import tokenize_title

BASE_MODEL = "Qwen/Qwen3-Embedding-0.6B"
BATCH = int(os.environ.get("TOKENMASK_BATCH", "128"))
LIMIT = int(os.environ.get("TOKENMASK_LIMIT", "0"))   # 0 = all products
MIN_OCC = 25                                          # support for the stable per-word table


def mask_word(title: str, w: str) -> str:
    """Remove all word-boundary occurrences of content word w from the title."""
    return re.sub(rf"\b{re.escape(w)}\b", " ", title, flags=re.IGNORECASE)


def encode(model, texts, device):
    return model.encode(texts, batch_size=BATCH, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=True, device=device)


def run() -> None:
    print("=" * 60)
    print("Experiment 7 — Token masking (base vs finetuned)")
    print("=" * 60)
    out_dir = new_run_dir("exp7_token_mask")
    cfg = XAIConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  batch={BATCH}  limit={LIMIT or 'all'}")
    if device == "cpu":
        print("WARNING: no GPU — this will be very slow. Set up a GPU node.")

    # --- catalog aligned to saved item_ids ---
    item_to_text = load_item_texts(dataset_name=cfg.dataset_name, root=str(cfg.data_root),
                                   download_if_missing=True, max_title_words=cfg.max_title_words,
                                   include_category=cfg.include_category)
    interactions = load_interactions(dataset_name=cfg.dataset_name, root=str(cfg.data_root),
                                     download_if_missing=True, rating_score=cfg.rating_score,
                                     valid_item_ids=set(item_to_text.keys()))
    catalog = build_eval_catalog(item_to_text, interactions, eval_catalog="interacted")
    item_ids = sorted(catalog.keys())
    assert item_ids == list(np.load(EMB_DIR / "item_ids.npy")), "catalog mismatch vs saved item_ids"
    titles = [catalog[i].removeprefix("Item: ") for i in item_ids]
    if LIMIT:
        item_ids, titles = item_ids[:LIMIT], titles[:LIMIT]

    # --- build mask tasks: (product_idx, word, masked "Item: ..." text) ---
    tasks_pi, tasks_word, masked_texts, orig_texts = [], [], [], []
    for pi, title in enumerate(titles):
        orig_texts.append("Item: " + title)
        for w in sorted(tokenize_title(title)):
            tasks_pi.append(pi)
            tasks_word.append(w)
            masked_texts.append("Item: " + re.sub(r"\s+", " ", mask_word(title, w)).strip())
    tasks_pi = np.array(tasks_pi)
    print(f"products={len(titles):,}  mask tasks={len(masked_texts):,}")

    # --- per space: encode originals + masked, effect = 1 - cos ---
    effects = {}
    for space, path in [("base", BASE_MODEL), ("finetuned", str(cfg.checkpoint_dir))]:
        print(f"\n[{space}] loading {path} ...")
        model = SentenceTransformer(path, device=device)
        model.eval()
        t0 = time.time()
        orig = encode(model, orig_texts, device)                     # (P,1024) unit
        masked = encode(model, masked_texts, device)                 # (M,1024) unit
        dt = time.time() - t0
        eff = 1.0 - np.sum(masked * orig[tasks_pi], axis=1)          # cosine since unit-norm
        effects[space] = eff
        n_enc = len(orig_texts) + len(masked_texts)
        print(f"  encoded {n_enc:,} texts in {dt:.0f}s  ({n_enc/dt:.0f} texts/sec)")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    # --- per-(product,word) effects ---
    pair = pd.DataFrame({"asin": [item_ids[i] for i in tasks_pi], "word": tasks_word,
                         "effect_base": effects["base"], "effect_finetuned": effects["finetuned"]})
    pair["delta_ft_base"] = pair["effect_finetuned"] - pair["effect_base"]
    pair.to_csv(out_dir / "word_effect_per_pair.csv.gz", index=False, compression="gzip")

    # --- per-word aggregate ---
    g = pair.groupby("word").agg(
        n=("effect_base", "size"),
        eff_base=("effect_base", "mean"), eff_ft=("effect_finetuned", "mean"),
        std_base=("effect_base", "std"), std_ft=("effect_finetuned", "std")).reset_index()
    g["delta_ft_base"] = g["eff_ft"] - g["eff_base"]
    g.sort_values("eff_ft", ascending=False).to_csv(out_dir / "word_effect_by_word.csv", index=False)

    gs = g[g["n"] >= MIN_OCC].copy()
    print(f"\nper-word table: {len(g):,} words; {len(gs):,} with >= {MIN_OCC} occ")
    print(f"\nMean word effect (>= {MIN_OCC} occ):  base={gs.eff_base.mean():.4f}  "
          f"finetuned={gs.eff_ft.mean():.4f}")
    print("\nTop 15 words the FINETUNED space leans on most:")
    print(gs.sort_values("eff_ft", ascending=False).head(15)[
        ["word", "n", "eff_base", "eff_ft", "delta_ft_base"]].to_string(index=False))
    print("\nWords fine-tuning STOPPED relying on (most negative Δ):")
    print(gs.sort_values("delta_ft_base").head(15)[
        ["word", "n", "eff_base", "eff_ft", "delta_ft_base"]].to_string(index=False))
    print("\nWords fine-tuning relies on MORE (most positive Δ):")
    print(gs.sort_values("delta_ft_base", ascending=False).head(15)[
        ["word", "n", "eff_base", "eff_ft", "delta_ft_base"]].to_string(index=False))

    # --- plots ---
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    ax[0].scatter(gs.eff_base, gs.eff_ft, s=6, alpha=0.3, color="#2c3e50")
    lim = max(gs.eff_base.max(), gs.eff_ft.max()) * 1.05
    ax[0].plot([0, lim], [0, lim], "--", color="grey")
    ax[0].set_xlabel("word effect — base"); ax[0].set_ylabel("word effect — finetuned")
    ax[0].set_title(f"Per-word masking effect ({len(gs)} words ≥{MIN_OCC} occ)\nbelow line = fine-tuning leans less on the word")
    movers = pd.concat([gs.sort_values("delta_ft_base").head(15),
                        gs.sort_values("delta_ft_base", ascending=False).head(15)])
    colors = ["#3498db"] * 15 + ["#e74c3c"] * 15
    ax[1].barh(range(len(movers)), movers["delta_ft_base"], color=colors, alpha=0.85)
    ax[1].set_yticks(range(len(movers))); ax[1].set_yticklabels(movers["word"], fontsize=8)
    ax[1].invert_yaxis(); ax[1].axvline(0, color="grey")
    ax[1].set_xlabel("Δ effect (finetuned − base)")
    ax[1].set_title("Words fine-tuning relies on less (blue) / more (red)")
    plt.tight_layout()
    plt.savefig(out_dir / "exp7_token_mask.png", dpi=150, bbox_inches="tight")

    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    run()
