# SeqRec XAI — Research Plan

**Goal:** Explain how seqrec fine-tuning transforms the product embedding space — what it learned, what changed, and why.

**Three embedding spaces available:**
- `base` — Qwen3-Embedding-0.6B, no training
- `finetuned` — fine-tuned backbone only (no rating fusion)
- `finetuned_rated` — full doc-tower: fine-tuned + RatingCrossAttentionModule with item avg rating

All embeddings: 12,094 × 1024, L2-normalised.
Metadata: asin, title, avg_rating, popularity, top_category.

---

## Experiment 1 — Anisotropy (The Cone Problem)

**What we are measuring:**
How spread out are the embeddings across the 1024-dimensional space? Pre-trained language models cluster all vectors into a narrow cone — everything looks similar to everything else. Contrastive fine-tuning pushes items apart and should fix this.

**How:**
- Compute mean pairwise cosine similarity across all 12,094 items in each space.
- Compute effective rank: `exp(H(σ̃))` where `σ̃` are the normalised singular values of the embedding matrix.
- Plot the full pairwise cosine similarity distribution (histogram) for all three spaces overlaid.

**What a good result looks like:**
- `base` has high mean cosine (~0.7–0.9) — narrow cone confirmed.
- `finetuned` drops significantly (~0.1–0.3) — training spread the space.
- `finetuned_rated` is close to `finetuned` with a small additional shift.
- Effective rank increases from base → finetuned.

**Why this matters:**
It proves the model is actually using the 1024 dimensions to discriminate products, not assigning similar vectors to everything. It also explains why you cannot compare raw cosine similarity values across spaces — the scales are completely different.

---

## Experiment 2 — KNN Shift (Semantic vs Sequential Neighbors)

**What we are measuring:**
For every item, how much did its neighborhood change between the base and fine-tuned space? In the base space, neighbors are driven by word overlap. In the fine-tuned space, neighbors should reflect co-purchase patterns.

**How:**
- Build exact kNN graphs (k=10, k=50) for all three spaces.
- Per item, compute **Neighborhood Jaccard**:
  `J_i = |kNN_base(i) ∩ kNN_ft(i)| / |kNN_base(i) ∪ kNN_ft(i)|`
  Low J = high shift, high J = neighborhood was stable.
- **Important:** do NOT use raw cosine between `base_i` and `finetuned_i` — those are in different coordinate frames (different global orientations). Neighborhood Jaccard is rotation-invariant and therefore valid.
- Stratify mean `J_i` by: top_category, popularity decile, avg_rating level.
- Show top-10 most-shifted and least-shifted items with their before/after neighbor lists.

**What a good result looks like:**
- High-popularity items shift more (model saw them most in training).
- Items gain cross-category co-purchase neighbors (nail pens → rhinestones).
- Long-tail items barely shift (model had little signal about them).
- Clear monotone relationship between popularity decile and mean shift.

**Why this matters:**
This is the most human-readable proof that the model learned recommendation patterns beyond language. A product's neighbors go from "things with similar words" to "things people buy together."

---

## Experiment 3 — Procrustes Alignment + Residual Drift

**What we are measuring:**
How much of the base→finetuned shift is a meaningless global rotation of the whole space vs genuine per-item reshaping?

**The problem it solves:**
Two independently trained models represent the same semantic content in different orientations of the 1024-d space — like two people drawing the same map on a rotated piece of paper. Measuring raw cosine between `base_i` and `finetuned_i` confounds this global rotation with real change. The ~0.5 drift observed in the sanity check is likely dominated by this rotation.

**How:**
- Solve orthogonal Procrustes: find the rotation matrix `R*` that best aligns the two spaces.
  - Compute SVD of `finetuned.T @ base` = `U Σ Vᵀ`
  - `R* = V Uᵀ`
- Compute aligned residual drift per item: `r_i = 1 − base_i · (finetuned_i @ R*)`
- Compare distribution of raw drift vs residual drift — the gap is the global rotation component.
- Regress `r_i` against `log1p(popularity)`, `avg_rating`, `top_category`, title length.
- Check: does residual drift correlate with Neighborhood Jaccard from Experiment 2? (It should — they are measuring the same underlying thing from different angles.)

**What a good result looks like:**
- Mean residual drift `r_i` is substantially lower than mean raw drift (~0.5) — most of the observed shift was rotation.
- Residual drift correlates with popularity: popular items genuinely reshuffled, rare items stayed put.
- The gap between raw and residual is consistent across all items (a clean global rotation, not item-specific noise).

**Why this matters:**
Without this step, the drift numbers are uninterpretable. This is the methodological contribution that makes the rest of the analysis rigorous.

---

## Experiment 4 — Rating Module: Signal or Noise?

**What we are measuring:**
Does the RatingCrossAttentionModule inject meaningful structure into the embeddings, or are the small shifts (~0.03–0.08) just random noise?

**How:**
- Compute per-item shift vector: `Δ_i = finetuned_rated_i − finetuned_i` (valid: same coordinate frame, no alignment needed).
- First verify: `‖Δ_i‖ ≈ 0` for all items with `popularity == 0` (unknown avg rating → module should be a no-op by design).
- Compute PCA of the `{Δ_i}` matrix:
  - How many PCs explain 90% of variance? Low number = shifts are nearly 1-dimensional = interpretable quality axis.
  - Correlate PC1 with `avg_rating`.
- Define quality direction: `v = normalise(mean(finetuned_rated | rating=5) − mean(finetuned_rated | rating=1))`.
- Plot mean projection of `Δ_i` onto `v` per rating level — expect monotone increase from rating 1 → 5.
- Train a linear probe (ridge regression, CV) to predict `avg_rating` from `finetuned` vs `finetuned_rated`. Compare R².

**What a good result looks like:**
- PC1 is strongly correlated with avg_rating and explains most variance in `{Δ_i}`.
- The shifts are nearly 1-dimensional: the module translates each item along a single quality axis proportional to its rating.
- Linear probe R² increases from finetuned → finetuned_rated: the module injects new rating structure that wasn't already in the backbone.

**Why this matters:**
If the shifts form a clean 1-D quality axis, the rating module is fully interpretable and auditable — you can read off exactly how much a product's rating pushes its vector. If the shifts are high-dimensional and uncorrelated with rating, the module is noise.

---

## Experiment 5 — TCAV (Concept Activation Vectors)

**What we are measuring:**
How well does each embedding space encode human-defined product concepts like category? TCAV finds a direction in the 1024-d space that corresponds to a concept and measures how strongly each item aligns with it.

**How:**
- For each category concept (e.g., "Skincare", "Haircare", "Nail Art", "Fragrance", "Tools"):
  - Positive set: all items in that top_category.
  - Negative set: random sample of equal size from all other categories.
  - Train a linear SVM in each embedding space to separate them.
  - The SVM's normal vector = the **Concept Activation Vector (CAV)** for that concept.
- For each item, compute its projection onto the CAV: `score_i = emb_i · CAV`.
- Measure SVM classification accuracy (leave-out CV) per space: did the fine-tuned space make concepts more linearly separable?
- Compare how much specific items moved along a CAV between base and finetuned space.

**What a good result looks like:**
- SVM accuracy increases from base → finetuned for most categories.
- Some categories become more separable (training reinforced them), others less (they were split across co-purchase clusters).
- You can say: "after training, this moisturizer moved 0.4 units further along the Skincare concept axis."

**Why this matters:**
TCAV translates the embedding space into human-understandable concepts. It lets you explain a product's position in terms a business stakeholder can understand, not raw 1024-d coordinates.

---

## Experiment 6 — UMAP Visualization

**What we are measuring:**
Visual intuition for how each space is structured — cluster shapes, category separation, outliers, and where the high-shift items sit.

**How:**
- Fit UMAP (n_neighbors=15, min_dist=0.1) separately on each of the three spaces.
- Produce panels colored by:
  - `top_category` — do clusters snap to categories after training?
  - `avg_rating` — do high/low rated items separate?
  - `log1p(popularity)` — do popular items form dense cores?
  - Neighborhood Jaccard `J_i` from Experiment 2 — which items shifted most in the landscape?
- **Never compute distance or drift metrics on UMAP coordinates** — 2D projection only, for visualization.

**What a good result looks like:**
- Base space: overlapping blobs, fuzzy category boundaries.
- Finetuned space: tighter clusters, cleaner category separation, visible co-purchase bridges between related categories.
- Drift-colored map: popular items glow bright (high shift), long-tail items at cluster edges are dim.

---

## Experiment 7 — Token Masking (Word Importance Across the Catalog)

**What we are measuring:**
Which words are most important for determining a product's position in the embedding space, and how does that importance change after fine-tuning? We sample by word, not by product — this gives us word-level statistics averaged across every product that contains that word, which is more robust and more interpretable.

**How:**
- Select ~25 target words spanning different semantic types:
  - **Descriptive adjectives**: "waterproof", "organic", "fragrance-free", "sensitive", "moisturizing", "natural", "professional"
  - **Product-type nouns**: "cream", "brush", "spray", "serum", "mascara", "shampoo", "cleanser", "lotion"
  - **Format/size words**: "travel", "mini", "set", "kit"
  - **Quality signals**: "clinical", "luxury", "gentle", "strengthening"
- For each target word:
  - Find all catalog items whose title contains that word (could be 20–200 items).
  - For each of those items, create a masked version (remove the word from the title).
  - Encode both the original and masked title through both the base and fine-tuned models.
  - Compute cosine distance between original and masked embedding.
  - Average this shift across all items containing that word.
- Result: `importance(word, space)` — one number per word per space.
- Compute importance ratio: `ratio(word) = importance(word, finetuned) / importance(word, base)`.
  - ratio > 1: fine-tuning amplified this word's importance.
  - ratio < 1: fine-tuning suppressed it.
- Plot: horizontal bar chart, words sorted by ratio, colored by semantic type (adjective vs noun vs format).

**Expected pattern:**
- Base model: adjectives dominate (model reads descriptions literally).
- Fine-tuned model: product-type nouns gain importance ("cream", "brush", "serum") — the model anchors on what a product IS, not how it's described.
- Descriptive adjectives ("waterproof", "organic") lose relative importance — the model learned these don't predict co-purchases as well as product type does.

**Compute budget:**
- 25 words × avg 80 products per word × 2 models = ~4,000 forward passes.
- On GPU: ~10 minutes. Feasible in a single run.

**Why this matters:**
This is the most human-readable token-level explanation. You can show a bar chart to any audience and say: "after training, the model cares more about the word 'serum' and less about the word 'organic'." It directly reveals what linguistic signal the model learned to rely on for recommendations.

---

## Implementation Order

| # | Experiment | Needs GPU | Est. Time | Needs Model |
|---|---|---|---|---|
| 1 | Anisotropy | No | 30 min | No |
| 2 | KNN Shift | No | 1 hour | No |
| 3 | Procrustes + Residual Drift | No | 1 hour | No |
| 4 | Rating Module Analysis | No | 1 hour | No |
| 5 | TCAV | No | 2 hours | No |
| 6 | UMAP | No | 1 hour | No |
| 7 | Token Masking | Yes | 2 hours | Yes |

Experiments 1–6 run entirely on the saved `.npy` files — no model loaded, no GPU needed.
Experiment 7 is the only one that reloads the model and requires GPU time.
