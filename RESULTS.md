# SeqRec XAI — Experiment Results

Running log of findings. Each experiment summarised here as it completes; full plan in `RESEARCH_PLAN.md`.

**Setup:** 3 embedding spaces (`base`, `finetuned`, `finetuned_rated`), 12,094 Amazon Beauty items, 1024-d L2-normalised vectors.

---

## Experiment 1 — Anisotropy (The Cone Problem)

**Question:** How spread out are the embeddings across the 1024-d space? Did contrastive training break the pre-trained "narrow cone"?

**Metrics:** mean pairwise cosine similarity (full catalog, 12,094 items) + effective rank (entropy of singular values).

**Results:**

| Space | Mean pairwise cosine | Effective rank (of 1024) |
|---|---|---|
| base | 0.573 | 592.7 |
| finetuned | 0.273 | 664.0 |
| finetuned_rated | 0.487 | 628.9 |

**Findings:**
1. **Base model is anisotropic** — mean cosine 0.573, embeddings packed into a cone, only ~593/1024 dimensions carrying meaningful variance.
2. **Fine-tuning spread the space** — cosine dropped to 0.273, effective rank rose to 664. Contrastive loss (`CachedMultipleNegativesRankingLoss`) pushed items apart and activated more dimensions, as theory predicts.
3. **Rating fusion partially re-concentrates the space** — cosine jumped back up to 0.487, effective rank dropped to 629. The RatingCrossAttentionModule pulls items together along a quality/rating structure, trading some spread for rating-aligned grouping. (To be characterised in Experiment 4.)

**Caveat / data-quality note:** base embeddings have L2 norm mean 1.0009 (std 0.0016), not exactly 1.0 — the base Qwen3 model has no explicit Normalize layer, unlike the fine-tuned checkpoints (exactly 1.0). Negligible for cosine but noted for rigor.

**Artifacts (in `experiments/exp1_anisotropy/run_001/`):** `exp1_anisotropy.json`, `exp1_anisotropy.png`, `exp1_pairwise_cosines_{space}.npy`

---

## Experiment 2 — KNN Shift (Semantic → Sequential Neighbors)

**Question:** How much did each item's nearest-neighbor set change between spaces, and what drives the change? Uses **Neighborhood Jaccard** (rotation-invariant, so immune to the coordinate-frame problem that makes raw base↔finetuned cosine invalid).

**Top-level neighborhood overlap** (Jaccard; `≈ shared/k = 20J/(1+J)` at k=10):

| Comparison | k=10 | k=50 | ≈ neighbors shared /10 |
|---|---|---|---|
| base → finetuned | 0.260 | 0.194 | ~4 of 10 |
| finetuned → finetuned_rated | 0.838 | 0.826 | ~9 of 10 |
| base → finetuned_rated | 0.257 | 0.191 | ~4 of 10 |

**Finding 1 — Fine-tuning rebuilt neighborhoods wholesale.** Only ~40% of an item's neighbors survive training; the periphery shifts even more than the core (k=50 Jaccard 0.194 < k=10 0.260). Rating fusion, by contrast, keeps ~9/10 neighbors — a light touch, consistent with Exp 1.

### Stratified by popularity decile (base→finetuned Jaccard, lower = more shift)

| Decile | pop range | n | Jaccard k10 | Jaccard k50 |
|---|---|---|---|---|
| 1 (cold) | 0–3 | 1210 | 0.247 | 0.183 |
| 4–6 (mid) | 5–8 | ~3600 | 0.264–0.274 | 0.194–0.199 |
| 8–9 | 10–27 | ~2400 | 0.278–0.280 | 0.212–0.217 |
| 10 (head) | 27–369 | 1210 | **0.225** | **0.171** |

**Finding 2 — The most popular items are reshaped the most.** Decile 10 has the lowest overlap (most shift) — the model has the richest co-purchase signal for head items and rewrites their neighborhoods hardest. Mid-popularity items (deciles 8–9) are the most stable. Cold items also shift moderately (noisier signal).

### Stratified by category (base→finetuned Jaccard, ascending = most shift)

| Category | n | Jaccard k10 | Jaccard k50 |
|---|---|---|---|
| Skin Care | 3812 | 0.235 | 0.164 |
| Bath & Body | 684 | 0.250 | 0.157 |
| Fragrance | 492 | 0.267 | 0.163 |
| Hair Care | 3259 | 0.270 | 0.186 |
| Tools & Accessories | 1221 | 0.272 | 0.214 |
| Makeup | 2626 | 0.282 | 0.254 |

**Finding 3 — Skin Care reshaped most, Makeup least.** Makeup neighborhoods stay markedly more stable at k=50 (0.254 vs Skin Care 0.164) — makeup items retain their lexical/brand structure; skincare gets the heaviest behavioral rewrite.

### Neighborhood homogeneity — three independent signals

Mean over all items of how homogeneous each item's neighborhood is along category / rating / title-words:

| Space | k | cat_purity ↑ | rating_MAD ↓ | title_overlap |
|---|---|---|---|---|
| base | 10 | 0.809 | 0.591 | 0.264 |
| finetuned | 10 | 0.765 | 0.570 | 0.235 |
| finetuned_rated | 10 | 0.766 | **0.497** | 0.234 |
| base | 50 | 0.735 | 0.615 | 0.166 |
| finetuned | 50 | 0.693 | 0.588 | 0.134 |
| finetuned_rated | 50 | 0.689 | **0.522** | 0.133 |

- **cat_purity** (frac same-category neighbors): fine-tuning *lowers* it (0.81→0.77 at k10) — training builds **cross-category co-purchase bridges**.
- **title_overlap** (lexical Jaccard of titles): fine-tuning *lowers* it (0.264→0.235 at k10, 0.166→0.134 at k50, ~19% relative) — neighbors share **fewer words**. Direct evidence the model relies less on literal language.
- **rating_MAD** (mean |rating−neighbor rating|): the **rating module** is what drives this down (0.591→0.497 at k10) while barely touching category/title — it injects a pure rating signal on top of the backbone.

**Finding 4 — The three modules do separable jobs.** Fine-tuning trades category/lexical homogeneity for behavioral neighbors (cross-category bridges, fewer shared words). Rating fusion adds an orthogonal rating-homogeneity signal without disturbing category or title structure.

### Worked example — the "Therapy" false friend

**Item:** *Crabtree & Evelyn Gardeners Hand Therapy* (Skin Care)

| Rank | base | finetuned |
|---|---|---|
| 5 | Village Naturals **Therapy** Stress Relief (Bath & Body) | Neutrogena Hand Cream (Skin Care) |
| 6 | Pravana Intense **Therapy** Leave-In (Hair Care) | Badger Healing Balm for Hands (Skin Care) |
| 7 | Camille Beckman Hand Therapy (Skin Care) | Herbacin Hand Cream (Skin Care) |

The base model latched onto the literal word **"Therapy"**, pulling in a Bath & Body stress reliever and a Hair Care leave-in. Fine-tuning dropped those lexical false friends and replaced them with actual **hand creams** (Neutrogena, Badger, Herbacin, Nivea) — products the same users actually buy. The model stopped matching the *word* and started matching the *function*. This is the title_overlap drop and the cross-category-purity story in a single item.

**Artifacts (in `experiments/`):**
- `exp2_knn_shift/run_001/` — kNN graphs (`knn_idx/sim_{space}_k{10,50}.npy`, reused by Exp 3/5/6), `exp2_jaccard.csv`
- `exp2_analysis/run_001/` — `jaccard_by_popularity.csv`, `jaccard_by_category.csv`, `neighbor_signals.csv`, `neighbor_signals_per_item_k50.csv`, and the full readable **`neighbors_k50_full.csv.gz`** (1,814,100 rows: every item × 50 neighbors × 3 spaces with titles, categories, cosine sims)

---

## Experiment 3 — Procrustes Alignment + Residual Drift

**Question:** How much of the base→finetuned shift is a meaningless global rotation of the whole 1024-d space vs genuine per-item reshaping? The sanity-check drift of ~0.5 confounds the two — raw base↔finetuned cosine is invalid because two independently trained models orient the same content differently (the "same map on rotated paper" problem).

**Method:** Orthogonal Procrustes — find `R*` minimizing `‖base − finetuned·R‖_F` via SVD of `M = finetunedᵀ·base = UΣVᵀ`, `R* = UVᵀ`. `R` is orthogonal so it can only rotate/reflect the whole cloud, never move an item relative to its neighbors. Drift surviving `R*` is therefore real. Then `raw_i = 1−cos(base_i, finetuned_i)`, `residual_i = 1−cos(base_i, (finetuned·R*)_i)`.

**Drift decomposition:**

| metric | mean | median | std |
|---|---|---|---|
| raw drift | 0.576 | 0.567 | 0.072 |
| **residual drift** | **0.304** | 0.283 | 0.105 |
| gap (rotation component) | 0.272 | 0.280 | 0.063 |

**Finding 1 — The rotation is real but only ~half the story.** The global rotation accounts for **47% of the mean raw drift** — confirming raw base↔finetuned cosine was uninterpretable (the methodological payoff of this experiment). But the remaining **residual 0.30 is genuine item-specific reshaping**: fine-tuning is not mostly a rotation, it really moves items relative to each other. The residual is *more* dispersed across items (std 0.105 > raw 0.072) while the rotation gap is tight (std 0.063) — a clean global rotation sits atop heterogeneous per-item change, exactly the expected signature.

**Methodological note:** `det(R*) = −1` — the optimal orthogonal alignment includes a **reflection**, not a pure rotation. Still a valid Procrustes solution; the residual is the minimum achievable.

**Finding 2 — Popular items genuinely reshuffle most.** OLS of residual on `log1p(pop)`, `avg_rating`, title length + one-hot category gives R²=0.11 (most reshaping is idiosyncratic, not property-driven), but `log1p(popularity)` is the strongest numeric predictor (+0.024 drift per SD). By category, **Skin Care (0.321) & Hair Care (0.319) reshaped most, Fragrance (0.264) & Makeup (0.270) least** — identical ordering to Exp 2's Jaccard shift.

**Finding 3 — Cross-validates Experiment 2.** Residual drift vs Exp-2 base→finetuned neighbor-survival Jaccard (expect negative — more drift ⇒ fewer surviving neighbors):

| k | Pearson | Spearman |
|---|---|---|
| 10 | −0.36 | −0.42 |
| 50 | −0.49 | **−0.60** |

Negative and strengthening with k, as predicted. Procrustes residual (continuous, per-item) and Neighborhood Jaccard (rank-based, set overlap) are two independent measurements of the same underlying reshaping, and they agree.

**Artifacts (in `experiments/exp3_procrustes/run_001/`):** `procrustes_R.npy` (the 1024×1024 alignment), `drift_per_item.csv` (raw/residual/gap + properties per item), `residual_by_category.csv`, `exp3_procrustes.json`, `exp3_procrustes.png`

### Experiment 3 (analyze) — residual drivers + per-word residual

Binned-mean trend plots (residual vs log-popularity, avg-rating, category) plus a **per-word marginal**: for each title word `w`, `mean_residual(w) = mean{ residual_i : w ∈ title_i }` over all occurrences (≥25 occ., global mean = 0.304).

**Finding 5 — Commodity/generic language moves, distinctive-brand language stays.** Per-word mean residual (683 words, ≥25 occ.) splits sharply:

| | Title words (mean residual ± std) |
|---|---|
| **Movers** (residual ≫ 0.30) | mass-market brands `axe` 0.62, `suave`, `dove`, `vaseline`, `tresemme`, `remington`; generic benefit/ingredient terms `hyaluronic`, `aging`, `wrinkles`, `cellulite`, `circles`, `infusion`; marketing filler `best`, `sale`, `your`, `professionals`. High residual **variance** (std ~0.15–0.20). |
| **Stable** (residual ≪ 0.30) | distinctive premium/specialty brands `maybelline` 0.20, `neutrogena`, `nyx`, `proactiv`, `colorstay`, `calvin`/`klein`, `burt`, `paul mitchell`; self-contained tool ecosystems `konad`, `stamping`, `plate`, `clarisonic`. Tight variance (std ~0.03–0.05). |

**Hypothesis tested and rejected — it is *not* a cross-category effect.** Word category-purity (fraction of a word's products in its dominant category) correlates only weakly with residual (**pearson −0.11, spearman −0.15**); many top movers are category-pure (`tresemme` 1.00, `hyaluronic` 0.98, `wrinkles` 0.97). The split is **commodity vs distinctive-brand *within* each category**, confirmed by the per-category word lists:

| Category | Movers | Stable |
|---|---|---|
| Hair Care | dove, suave, infusion, motions | paul mitchell, babyliss, bedhead |
| Skin Care | sale, best, your, ingredients, mud | proactiv, neutrogena, palmer, burt's |
| Fragrance | reg, potion, mist, body, oil | calvin klein, elizabeth arden, eau de toilette |
| Makeup | shany, pro, cnd, shellac | konad, colorburst, maybelline express, too faced |
| Tools | foot, curler, quality, free | konad, stamping, clarisonic |

**Interpretation.** The base text model groups by shared *literal language*. For **commodity mass-market items and generic benefit/marketing words** — high-popularity SKUs the model has abundant co-purchase signal for — fine-tuning overrides the naive literal grouping and re-sorts hard by behavior (**high, high-variance residual**). For **distinctive brand tokens and self-contained tool ecosystems**, the base text embedding already aligns with who-buys-what, so little changes (**low, tight residual**). So *what the model treats as real recommendation signal is brand identity and niche ecosystem*; generic claims and commodity branding it overrides with learned behavior. This refines Exp 2's `title_overlap` drop (it is specifically *generic/commodity* language the model stops trusting) and the popularity trend (movers skew popular).

**Artifacts (in `experiments/exp3_analysis/run_002/`):** `exp3_word_movers.png` (top-30 movers vs 30 stable, ±SEM, n annotated), `exp3_residual_drivers.png` (4-panel: residual vs popularity / rating / category + purity-vs-residual scatter), `word_residual.csv` (683 words: n, mean, std, sem, dominant_category, cat_purity, n_categories), `word_residual_by_category.csv`, `residual_by_{popularity,rating}_bin.csv`

---

## Experiment 4 — Rating Module: Signal or Noise?

**Question:** Does the RatingCrossAttentionModule inject meaningful rating structure, or are the `finetuned → finetuned_rated` shifts noise? Per-item shift `Δ_i = finetuned_rated_i − finetuned_i` (same coordinate frame — both come from the rating-augmented doc tower, `finetuned` just skips the module — so no alignment needed).

**Verdict: signal, decisively.** And the mechanism is more interesting than "small nudge."

**Finding 1 — "Unknown rating" is its own bucket, not a no-op.** The 33 items with `avg_rating==0` still shift substantially (`‖Δ‖` mean 0.278 vs 0.337 overall). The module does **not** pass unrated items through unchanged — bucket-0 has its own learned shift. (Correction to the plan's no-op assumption; a real design fact about the module.)

**Finding 2 — The shift is large but dominated by one shared direction.** `‖Δ‖` ≈ 0.337 is big (unit vectors ⇒ ~19°), yet a single SVD direction carries **78.7% of the total shift energy** (top-3: 82.8%; 23 dirs for 90%). The module moves nearly all items *together* along a common axis. This reconciles the apparent tension with earlier experiments: a large but *shared* translation preserves relative neighborhoods (Exp 2: rating fusion keeps ~90% of neighbors) and re-concentrates the cone (Exp 1: cosine 0.27→0.49) even though the absolute move is large.

**Finding 3 — Rating-specific signal is a clean, ~1-D quality axis, largely orthogonal to the common shift.** *(Axis re-derived robustly — `μ₅−μ₁` relied on only n=13 rating-1 items and was noisy.)* The principled rating axis is the **rating-covariance direction** `v ∝ Σ_i (r_i−r̄)(Δ_i−Δ̄)` (OLS slope of `Δ` on rating, all 12,061 items). Three independent definitions of the axis were compared:

| \|cos\| | tercile | rating-cov |
|---|---|---|
| μ₅−μ₁ (n=13, legacy) | 0.57 | 0.58 |
| tercile (robust) | — | **0.87** |

The two all-data axes agree (cos 0.87); the n=13 extremes axis sits ~0.57 off both — confirming it was a noisy estimate.

**The rating axis is centered-PC1, not PC2/PC3.** Centering `Δ` (removing the common shift `m`) and running PCA:

| centered PC | energy | \|corr with rating\| | \|cos with rating-cov axis\| |
|---|---|---|---|
| PC1 | 13.8% | **0.898** | **0.979** |
| PC2 | 6.4% | 0.009 | 0.007 |
| PC3 | 4.7% | 0.107 | 0.068 |

Rating is concentrated in centered-PC1 (≡ the rating-cov axis, cos 0.98); PC2/PC3 carry no rating. The whole earlier ambiguity was about *centering*: **uncentered** SVD dir-1 = the inert common shift `m`; **centered** PC1 = the rating axis. The rating axis is largely orthogonal to `m` (`|cos| = 0.28`, ~74°) — distinct directions, but not perfectly perpendicular.

Projection of `Δ` on the rating-cov axis is monotone (now with proper bucket sizes, tiny SEM, spearman 0.88):

| rating bucket | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| n | 13 | 165 | 1129 | 6975 | 3779 |
| mean Δ·v | −0.215 | −0.189 | −0.150 | −0.112 | +0.001 |

**Rating is essentially 1-dimensional:** R² predicting rating from the full `Δ` (1024-d) = 0.992; from the single rating-axis projection = 0.870 — **one direction recovers 88% of all decodable rating variance.**

**Finding 4 — Rating becomes near-perfectly decodable (the knockout).** A **linear probe** (ridge regression, L2-penalised, `α` chosen by 5-fold CV) predicts `avg_rating` from each space. We use a deliberately *weak, linear* readout so a high R² credits the representation, not the probe — and because the recommender scores via a linear dot-product, "linearly decodable" = "usable by the model." R² is the fraction of rating variance explained on held-out items:

| space | R² | reading |
|---|---|---|
| base | 0.020 | rating essentially absent |
| finetuned | 0.060 | co-purchase training adds only a trace |
| **finetuned_rated** | **0.853** | module makes rating near-perfectly readable |

The backbone barely encodes rating (R²=0.06 — fine-tuning for co-purchase does *not* learn quality); the module makes `avg_rating` **linearly decodable at R²=0.85** (and R²=0.99 on the isolated shift `Δ`). It injects genuinely new, auditable rating structure rather than amplifying something already present. This is the decisive signal-vs-noise verdict: the structural analysis (Findings 1–3) shows the shift is rating-aligned; the probe quantifies that it *lands as usable information* in the embedding.

**Finding 5 — Mechanism: the common shift is a rating-free doc-tower "adapter," a consequence of the single averaged rating on the document side.** Reconstructing `Δ` from the saved `fine` embeddings + the 11 MB rating-module weights is *exact* (max abs error 3e-7), so we can inject counterfactual ratings cheaply and see what drives the common shift `m`:

- **Doc-side attention is degenerate.** The catalog item carries a *single* avg-rating token; `MultiheadAttention` with one key forces `softmax = 1`, so the item embedding cannot modulate it — `attn_out` is **identical across items** at a fixed bucket (per-dim std 3.4e-7). The rating enters the MLP only as a *constant per-bucket offset*.
- **The shift is ~rating-independent.** Injecting every possible rating into each item: `cos(m(rating=0), m(rating=5)) = 0.972`, `cos(m(4), m(5)) = 0.922`; **per item** `cos(Δ@rating0, Δ@rating5) = 0.976`. The rating-free path (bucket 0, `attn_out=0`) already produces `‖Δ‖ = 0.274` vs `0.307` at 5-star — **~89% of each product's shift is present with no rating at all.**
- **Why it's learned (alignment).** In training, *every query* passes the module with the user's specific ratings over up to 20 history items → non-degenerate cross-attention → genuinely rating/history-dependent query shifts. For positive docs to stay aligned with those shifted queries, docs must move into the same region — but the doc side, with its degenerate single-token attention, can only express a **common repositioning of all docs (the adapter)** plus the small 1-D rating axis (Finding 3). The user-specific rating intelligence lives on the *query* tower, which these item embeddings never expose; the common shift is the doc tower meeting the query tower halfway.
- This re-explains Finding 2's "rating==0 is not a no-op": unrated items get the adapter too (cos 0.97 with 5-star), because the adapter is the emb→MLP path, not the rating token.

**Conclusion.** The rating module is fully interpretable and decomposes cleanly into two parts: (1) a large, rating-independent **doc-tower adapter** that repositions all items together — inert for ranking (Jaccard 0.93), responsible for the Exp-1 cone re-concentration, and a byproduct of the degenerate single-avg-rating doc path; and (2) a small, clean, monotone **1-D quality axis** that makes rating linearly readable (probe R² 0.06→0.85). You can audit exactly how much a product's rating moves its vector — and now also *why* the bulk of the movement is rating-free.

**Artifacts:**
- `experiments/exp4_rating_module/run_002/` — `rating_axis_v.npy` (rating-covariance axis ≡ centered-PC1), `delta_per_item.csv` (norm, common-shift score, rating-axis projection per item), `svd_singular_values.npy`, `delta_norms.npy`, `exp4_rating_module.json` (incl. axis-agreement cosines, centered-PC rating table, 1-D-vs-full R²), `exp4_rating_module.png` (3-panel: centered-vs-uncentered energy / monotone rating axis ±SEM / probe R² by space)
- `experiments/exp4_mechanism/run_001/` (Finding 5, via `exp4_mechanism.py` — reconstructs `Δ` from `fine` + the 11 MB module, recon err 3e-7) — `fixed_bucket_common_shifts.npy` (the 6 per-bucket common shifts), `exp4_mechanism.json` (degenerate-attention std, fixed-bucket cosines, rating-free fraction)

---

## Experiment 5 — TCAV: does fine-tuning align the space with co-purchase behavior?

**Question:** The base Qwen3 model knows *text* (category, words). Fine-tuning was meant to bend the space toward *co-purchase behavior*. Do concept directions confirm it — and is the behavioral gain specific (vs textual concepts the base already had)?

**Concepts (two families):**
- **Co-purchase communities (behavioral)** — built a symmetric, popularity-corrected item-item graph from purchase histories: all-pairs within each user's training window (window=0), `W[a,b]` = #users who bought both, drop pairs with <2 shared buyers, **positive-PMI** edge weights (frequency-sensitive *and* popularity-corrected), then **Louvain** communities → **18 concepts ≥30 items** covering 58% of the catalog. They are category-*mixed* (purity 0.39–0.93), i.e. genuinely behavioral, not category relabelled. *(`exp5_concepts.py`)*
- **Category (textual baseline)** — the 6 `top_category` groups, as the "already in the text model" contrast.

**Concept group counts and sizes:**

| family | # groups | sizes |
|---|---|---|
| **co-purchase** (Louvain, ≥30) | 18 | 1641, 1090, 1044, 1017, 431, 345, 250, 231, 164, 141, 135, 129, 114, 99, 96, 58, 51, 30 (cover 7,066/12,094 = 58%) |
| **category** (top_category, ≥30) | 6 | Skin Care 3812, Hair Care 3259, Makeup 2626, Tools & Accessories 1221, Bath & Body 684, Fragrance 492 |

*(The Louvain run produced 4,672 communities total; 18 reach the ≥30-item threshold to be usable concepts. For the CAV fit, each concept's positive set is capped at 400 randomly-sampled members for balance/speed, with matched random negatives.)*

**Method (TCAV with held-out cosine, `exp5_tcav.py`):** per concept × space, 5-fold CV — fit a linear classifier (logistic regression) on train members + matched random negatives, take the normalised weight as the **CAV**, then on the **held-out** fold measure cosine to the CAV: `Δcos = cos(held-out member, CAV) − cos(held-out negative, CAV)`, plus AUC. Same negatives and same folds across the three spaces ⇒ like-for-like base-vs-finetuned comparison.

**Aggregate (mean over concepts, held-out CV):**

| family | space | AUC | Δcos |
|---|---|---|---|
| category (textual) | base | 0.885 | 0.174 |
| category | finetuned | 0.885 | 0.211 |
| co-purchase (behavioral) | base | 0.851 | 0.166 |
| **co-purchase** | **finetuned** | **0.926** | **0.371** |

**Alignment gain (finetuned − base):**

| family | Δcos gain | AUC gain |
|---|---|---|
| **co-purchase** | **+0.205** | **+0.075** |
| category | +0.037 | +0.000 |

**Finding — fine-tuning injects behavioral structure, specifically.** Held-out cosine alignment to co-purchase concepts **more than doubles** (0.166 → 0.371) and AUC rises +0.075, while **category alignment barely moves and category AUC is flat (+0.000)**. The base text model already encodes categories (AUC 0.78–0.98 with no fine-tuning), so there was nothing to add there; co-purchase is exactly what fine-tuning had to *learn*, and the CAV alignment confirms it did. The co-purchase Δcos gain is ~5× the category gain. Strongest individual communities: `copurchase_9` Δcos 0.23→0.85 (gain +0.62), `copurchase_17` 0.24→0.67 (+0.44), `copurchase_6` 0.29→0.59 (+0.30).

**Two corroborating details:** (1) base co-purchase AUC is already 0.85 because communities are partly category-correlated and the base knows categories — but the *cosine* metric exposes how much tighter fine-tuning packs them. (2) `finetuned_rated` sits slightly *below* `finetuned` (Δcos 0.330 vs 0.371): the rating module's orthogonal quality axis + common shift (Exp 4) mildly perturbs the co-purchase geometry — a small, expected trade.

**Robustness — classifier choice (`LinearSVC` vs LogisticRegression).** Re-ran the whole analysis with a linear SVM (`TCAV_CLF=svc`, run_002). AUC is essentially classifier-invariant (co-purchase finetuned 0.926 both ways) and the contrast is the same or sharper:

| gain (finetuned − base) | LogisticRegression | LinearSVC |
|---|---|---|
| co-purchase ΔAUC | +0.075 | +0.066 |
| category ΔAUC | +0.000 | +0.005 |
| co-purchase Δcos | +0.205 | +0.122 |
| category Δcos | +0.037 | +0.011 |

SVC's max-margin normal yields smaller absolute cosines, but the co-purchase-vs-category gain ratio is ~11× (SVC) vs ~5.5× (LR) — the conclusion does not depend on the classifier.

**Soft-margin sweep** (LinearSVC, varying the soft-margin `C`; `TCAV_C`): the verdict holds at every margin softness and ΔAUC is ~`C`-invariant.

| `C` (soft→stiff) | co-purchase Δcos / ΔAUC | category Δcos / ΔAUC |
|---|---|---|
| 0.05 (very soft) | +0.215 / +0.078 | +0.044 / −0.001 |
| 0.5 | +0.142 / +0.068 | +0.016 / +0.003 |
| 1.0 | +0.122 / +0.066 | +0.011 / +0.005 |
| 10 (stiff) | +0.091 / +0.073 | +0.006 / +0.012 |

The *softest* margin (`C=0.05`, Δcos +0.215) reproduces LogisticRegression (+0.205): a soft margin fits the CAV from the whole class distribution (like LR) → central, representative direction → higher held-out cosine; a stiff margin leans on boundary support vectors → more idiosyncratic direction → smaller held-out cosine (AUC unaffected). For these overlapping communities the soft classifier is the appropriate choice, so LR and soft-SVM agree.

**Artifacts:**
- `experiments/exp5_concepts/run_001/` — `copurchase_concepts.json` (18 communities), `concept_membership.csv`, `copurchase_ppmi.npz` (the PMI graph), `exp5_concepts_summary.json`
- `experiments/exp5_tcav/run_001/` (LogisticRegression) and `run_002/` (LinearSVC robustness) — `tcav_per_concept.csv` (AUC/cos_pos/cos_neg/Δcos per concept × space), `tcav_aggregate.csv`, `tcav_summary.json`, `exp5_tcav.png` (Δcos and AUC by family × space). Classifier selectable via `TCAV_CLF=logreg|svc`.

---

## Experiment 6 — UMAP Visualization (category vs co-purchase)

**Question:** Can we *see* the Exp-5 result — fine-tuning condensing behavioral (co-purchase) structure while loosening textual (category) structure? UMAP (cosine, n_neighbors=15, min_dist=0.1) fit separately per space; **2-D coords are visualization only**. The quantitative anchor is a **silhouette score on the full 1024-d embeddings** (cosine) for each label set.

**Silhouette (full embeddings, cosine; higher = tighter, better-separated clusters):**

| space | co-purchase communities | top_category |
|---|---|---|
| base | **−0.048** | +0.026 |
| finetuned | **+0.034** | +0.014 |
| finetuned_rated | +0.036 | +0.014 |

**Finding — the two structures move in opposite directions, exactly as predicted.**
- **Co-purchase: a sign flip.** Base silhouette is *negative* (−0.048) — the base text model groups co-purchased items *worse than random*; behavioral communities are scattered. Fine-tuning flips it **positive (+0.034)**: communities condense into real clusters. This is the visual twin of Exp 5's held-out Δcos doubling.
- **Category: a slight loosening.** Base already separates categories (+0.026); fine-tuning *lowers* it to +0.014 — the cross-category co-purchase bridges from Exp 2 (cat_purity ↓) made visible. The text model's category structure is partly traded away for behavioral structure.

**In the picture (`exp6_umap.png`):** top row (by category) — base shows clean category blobs (Makeup, Hair Care, Skin Care, an isolated Fragrance cluster); finetuned intermingles them into a mixed core with peripheral spurs. Bottom row (by co-purchase community) — base is a confetti of intermixed colors; finetuned resolves into distinct same-color clusters. Fragrance is the one group tight in *every* space — it's simultaneously a category *and* a co-purchase community (distinctive brand/word structure the base already nails), the exception that proves the rule. The finetuned maps are also visibly more spread (central mass throwing off peripheral clusters), consistent with Exp 1's anisotropy reduction.

**Caveat:** silhouette magnitudes are small (1024-d overlapping clusters; silhouette is conservative there) — the **sign and direction** carry the story, corroborated independently by Exp 5's CV metrics.

**Artifacts (in `experiments/exp6_umap/run_001/`):** `exp6_umap.png` (2 colorings × 3 spaces), `umap_{space}.npy` (2-D coords, reusable for re-coloring by rating/popularity/drift), `silhouette.json`

---

## Experiment 6b — Unsupervised Clustering vs Co-purchase Support

**Question:** The blind counterpart to Exp 5. Cluster each space with KMeans **without ever seeing the co-purchase graph**, then ask whether the geometry's *own* clusters line up with co-purchase. If fine-tuning truly reorganized the space around behavior, its self-chosen clusters should capture far more co-purchase signal and yield more groups with high co-purchase support.

**k chosen, not assumed.** Swept `k ∈ {5…300}`; selected via **silhouette (cosine) + elbow (Kneedle on inertia)**, CH as cross-check:

| space | k\*_silhouette | k\*_elbow | k\*_CH |
|---|---|---|---|
| base | 100 | 75 | 5 |
| finetuned | 300 | 75 | 5 |
| finetuned_rated | 300 | 75 | 5 |

**Silhouette has no usable interior peak** — for finetuned it rises monotonically to the grid edge (k=300), so its "optimum" is a boundary artifact, not a real best-k. CH degenerately favours k=5. The **elbow is the only stable signal and agrees at 75 across all three spaces**, so we anchor the common k there. The full robustness curve covers every `k`, so the choice isn't load-bearing.

**Two complementary co-purchase measures** (both from the PPMI edges; a pair is a "link" if PPMI>0):
- **edge-density enrichment** = (supported-pair density in cluster)/(global density 0.00139) — *how **many** of the cluster's pairs are co-purchase links*, vs random.
- **occurrence-weighted lift** = geometric mean of `exp(PPMI)` over the cluster's links. Since `exp(PMI)=c(a,b)·N/(c(a)c(b))` is the classic popularity-corrected pair lift, this is *how **strong** the within-cluster links are*. (The earlier "mean lift" was really the binary edge-density enrichment — renamed; this is the true occurrence-weighted lift.)

**Headline at common k=75** (random `intra_frac` baseline = 1/k = 0.013):

| space | intra-cluster co-purchase frac | edge-density enrichment (how many) | occurrence-weighted lift (how strong) | # high-support clusters | items covered |
|---|---|---|---|---|---|
| base | 0.181 | 8.5× | **151×** | 36 | 4,578 |
| **finetuned** | **0.396** | **31.4×** | 48× | **50** | **5,816** |
| finetuned_rated | 0.403 | 31.6× | 46× | 49 | 5,690 |

**Finding 1 — fine-tuning captures far more of the co-purchase graph (breadth).** Intra-cluster PPMI weight more than doubles (0.18 → 0.40; 13× → 30× over the random baseline), edge-density enrichment rises 8.5× → 31× (finetuned cluster pairs are co-purchase links 31× more often than random), and there are **more high-support groups** (50 vs 36 clusters at enrichment ≥5, covering 5,816 vs 4,578 items) — the "more item groups, higher support" hypothesis, confirmed unsupervised.

**Finding 2 — but base's *few* captured links are individually *stronger* (a breadth↔strength trade-off).** The occurrence-weighted lift goes the *other* way: base 151× vs finetuned 48×. Base groups by text/brand, so the co-purchase links it keeps inside clusters are the textually-obvious ones — tight same-brand bundles with huge PMI — but it misses the broad structure. Fine-tuning casts a far wider net, pulling in many moderate-strength links, which raises coverage but lowers the *average* per-link strength. The `how-many vs how-strong` plot shows two cleanly separated regimes: **base = few-but-strong (upper-left), finetuned = many-but-moderate (lower-right)** — at *every* k. (Partly mechanical — capturing more of any ranked graph dilutes average strength — but the separation shows base only "sees" the strong textual core while finetuned sees the whole behavioral graph. Per-cluster *median* lift is actually higher for finetuned; base's high aggregate comes from a few dominant brand-core clusters.)

**Finding 3 — k-robust.** Finetuned beats base on breadth (intra_frac, edge enrichment, # high-support) at **every** `k` in 5…300, and the breadth↔strength regime separation holds at every `k`. `k=75` is just a representative point.

**Finding 4 (bonus) — the finetuned space is intrinsically more clusterable.** Silhouette is far higher for finetuned than base at every `k` (base plateaus ≈0.09; finetuned climbs to 0.18). The base anisotropic cone (Exp 1) has no clean clusters; fine-tuning created genuinely separable structure. `finetuned_rated ≈ finetuned` throughout — the rating module's quality axis (Exp 4) doesn't disturb co-purchase clustering.

Together with Exp 5 (supervised separability) and Exp 6 (UMAP + silhouette), this triangulates the conclusion from independent angles: **fine-tuning reorganizes the space around co-purchase behavior** — broadly (capturing the whole graph), where base only locked onto the textually-obvious strong core.

**Artifacts (in `experiments/exp6b_cluster_support/run_002/`):** `cluster_sweep.csv` (every space × k: inertia/silhouette/CH + both co-purchase measures), `kmeans_labels.npz` (all labelings, for cheap re-analysis), `clusters_{space}_k75.csv` (per-cluster size/edge_density/edge_enrichment/mean_ppmi/typical_lift), `cluster_support_summary.json`, `exp6b_kselection.png`, `exp6b_robustness.png` (breadth metrics across k), `exp6b_lift.png` (occurrence-weighted lift: vs-k / how-many-vs-how-strong / per-cluster distribution)

---

## Experiment 6c — Co-purchase Retrieval (does it actually recommend better?)

**Question:** Exp 6b found a breadth↔strength trade-off (base = few-but-strong co-purchase links, finetuned = many-but-moderate). That raises the obvious question: **how does finetuned recommend *better* statistically** if base holds the strongest links? Answer: recommendation is **ranking/recall over the whole catalog**, which rewards *breadth*, not peak link strength.

**Method:** treat each space as an item-item retriever. For every anchor with ≥1 co-purchase partner (7,609 items), rank all others by cosine and measure how well the true PPMI partners are retrieved. Metrics averaged over anchors.

| metric | base | finetuned | finetuned_rated | finetuned vs base |
|---|---|---|---|---|
| Recall@1 | 0.042 | 0.060 | 0.060 | +43% |
| Recall@10 | 0.152 | 0.231 | 0.234 | +52% |
| Recall@50 | 0.250 | 0.405 | 0.410 | +62% |
| NDCG@10 (PPMI-weighted) | 0.158 | 0.254 | 0.255 | +61% |
| Hit@10 | 0.460 | 0.602 | 0.605 | +31% |
| **AUC** | **0.770** | **0.897** | **0.902** | **+0.13** |

**Finding 1 — finetuned recommends better at every depth.** It ranks true co-purchase partners higher on *all* metrics. The cleanest statistic: **AUC 0.77 → 0.90** — a random co-purchase partner out-ranks a random non-partner 90% of the time in the finetuned space vs 77% in base.

**Finding 2 — the advantage widens with depth (the breadth signature).** Relative gain grows +43% (Recall@1) → +52% (@10) → +62% (@50). The deeper the cutoff, the more finetuned's broad co-purchase capture (Exp 6b) pays off — exactly what "many-but-moderate links" predicts for a recall metric.

**Finding 3 — base's "strong links" do *not* win even at Recall@1.** Base's high within-cluster link strength (Exp 6b, lift 151×) does *not* translate to better top-1 retrieval: finetuned wins @1 too (0.060 vs 0.042). Reconciliation: base's strong links are strong *within a cluster*, but base's overall cosine geometry is still **text-dominated**, so for a strongly-co-purchased pair a textual false-friend (the Exp-2 "Therapy" problem) still outranks the true partner. **Strong-but-few clustering ≠ good ranking;** only fine-tuning's broad reorganization ranks real partners higher everywhere. This closes the loop on the Exp-6b trade-off and explains *why* the broad capture is the one that matters for recommendation.

**Finding 4 — rating module slightly helps.** `finetuned_rated` edges out `finetuned` on every retrieval metric (AUC 0.902 vs 0.897), consistent with the rating module adding a small useful signal without disturbing co-purchase structure.

This directly grounds the whole embedding-space story in recommendation quality: the geometric reorganization measured in Exp 1–6b shows up as a **large, statistically clear improvement in co-purchase retrieval** — the model's actual job.

**Artifacts (in `experiments/exp6c_copurchase_retrieval/run_001/`):** `retrieval_metrics.json`, `exp6c_retrieval.png` (recall@1/10/50, NDCG@10, AUC by space)

---

## Experiment 7 — Token Masking (which words drive each space, causally)

**Question:** Exp 2/3 showed fine-tuning relies less on literal title words (correlationally). Token masking tests it **causally**: for every (product, distinct content word) we delete the word, re-encode, and measure `effect = 1 − cos(original, masked)` per space. Aggregating per word over its occurrences shows which words each space leans on. base + finetuned only (rating module doesn't touch tokens). 12,094 products → 94,994 masks/space, on the RTX 3090. (`exp7_token_mask.py`, scoped by `exp7_vocab_map.py`.)

**Normalization.** Finetuned moves ~1.5× more per mask overall (its space is more spread — Exp 1), so raw effects aren't comparable across spaces. Each word's effect is divided by its **space mean** (`norm = effect / space_mean`): scale-free "× the typical word-mask", preserves the natural zero and the amplification signal. Validated against ÷median (Spearman 0.98 — skew doesn't move the ranking), raw-z, and log-z; log-z was rejected (it amplifies the noise floor, surfacing filler like `may`/`each`). Mean word effect (≥25 occ): base 0.032, finetuned 0.054.

**Brands classified data-driven** from the Amazon `brand` field (2,358 brand tokens; 58% of the 683 words ≥25 occ are brands).

### % brand among the top-N words

| set | top 10 | top 50 | top 100 |
|---|---|---|---|
| BASE (by effect) | 80% | 68% | 67% |
| **FINETUNED** (by effect) | 90% | **92%** | **90%** |
| **GAINERS** (by +Δ) | 90% | **96%** | 87% |

Both spaces lean on brands, but **finetuned is overwhelmingly brand-driven (~90% throughout)** while base mixes in product-type words (→67% by top-100). The added reliance (gainers) is **~90%+ brand** — of the top-20 gainers, 19/20 are labelled brands and the 20th (`clarisonic`) is an unlabeled brand, i.e. effectively 100%.

### Top-15 tables (normalized effect; Δ = nft − nbase, ±95% CI)

**BASE most-affecting** | **FINETUNED most-affecting**
| word | n | nbase | | word | n | nft |
|---|---|---|---|---|---|---|
| moroccanoil | 25 | 4.22 | | eminence | 31 | 9.47 |
| eyelashes | 58 | 3.73 | | dermalogica | 31 | 8.57 |
| dermalogica | 31 | 3.71 | | wen | 51 | 8.40 |
| proactiv | 34 | 3.63 | | moroccanoil | 25 | 8.01 |
| aveeno | 40 | 3.57 | | nioxin | 28 | 7.48 |
| nyx | 103 | 3.43 | | fekkai | 35 | 7.44 |
| hairspray | 37 | 3.35 | | clarisonic | 28 | 7.20 |
| nioxin | 28 | 3.30 | | nars | 27 | 6.81 |
| essie | 71 | 3.10 | | sigma | 50 | 6.60 |
| nexxus/sigma/nars… | | ~2.8 | | philosophy/clinique/shany… | | ~6 |

**GAINERS (small base → big finetuned)** | **LOSERS (big base → small finetuned)**
| word | n | nbase→nft | Δ ±CI | | word | n | nbase→nft | Δ ±CI |
|---|---|---|---|---|---|---|---|---|
| eminence | 31 | 1.9→9.5 | +7.6 ±0.7 | | pads | 39 | 2.4→0.3 | −2.1 ±0.4 |
| wen | 51 | 1.7→8.4 | +6.7 ±0.5 | | straightener | 46 | 2.8→0.8 | −2.1 ±0.5 |
| philosophy | 43 | 1.1→6.4 | +5.3 ±0.5 | | dryer | 148 | 2.6→0.5 | −2.0 ±0.2 |
| fekkai | 35 | 2.4→7.4 | +5.1 ±1.2 | | eyelashes | 58 | 3.7→1.8 | −2.0 ±0.8 |
| clarisonic | 28 | 2.2→7.2 | +5.0 ±1.0 | | sponge | 57 | 2.4→0.5 | −1.9 ±0.3 |
| dermalogica | 31 | 3.7→8.6 | +4.9 ±1.0 | | hairspray | 37 | 3.4→1.5 | −1.9 ±0.6 |
| alterna, clinique, nioxin, designer, nars, ogx, anew… | | | +3.8…+4.5 | | curling, mascara (n=218), masque, toner, pencil, soap (n=226)… | | | −1.6…−1.9 |

The Δ ±95% CIs (combined from both spaces' variances) are all well clear of zero, including the high-n losers (`mascara` n=218, `soap` n=226). (`exp7_delta.png`.)

**Finding 1 — fine-tuning shifts reliance from *what the product is* to *what brand it is*.** Every top gainer is a **brand** (`eminence`, `wen`, `philosophy`, `clinique`…); every top loser is a **product-type / form-factor** word (`dryer`, `mascara`, `soap`, `brush`, `straightener`). This is the causal, word-level mechanism behind Exp 2's `title_overlap` drop, Exp 3's per-word residual, and Exp 5/6c's co-purchase structure.

**Finding 2 — why product-type words *lose* (the sequential objective).** The model is trained to predict the **next** item in a purchase sequence — and people rarely buy the *same product type* (or an equivalent) as their next purchase: you don't buy a second mascara right after a mascara. So product-type tokens (`mascara`, `dryer`, `soap`) are **anti-predictive** of the next item — matching on them would retrieve "another mascara," which is *not* what gets bought next. Contrastive training therefore *suppresses* product-type tokens (they create false same-type matches) and *amplifies* brand tokens (brand loyalty / ecosystem co-purchase genuinely predicts the next item). The most-negative deltas being product/object names is exactly this.

**Finding 3 — the least-significant words are coherent noise.** The bottom words in finetuned share a clear subject: **filler / measurement / packaging / encoding fragments** (`amp`, `quot`, `egrave`, `fluid`, `watt`, `reg`, `is`, `or`, `may`, `de`). The model correctly assigns near-zero weight to non-discriminative tokens.

**Frequency note (occurrence distribution + confound).** Word occurrences are heavy-tailed (Zipf): of 9,151 content words the **median appears in just 2 products** (90th pct 18, 95th 38, 99th 148, max 3,417); only 160 words reach n≥100. So many top-effect brands are niche (n≈30 ≈ 92nd pct but tiny absolute coverage). There is a **mild frequency↔effect confound** — rarer words score slightly higher (Spearman corr(n, finetuned effect) = **−0.19**, corr(n, Δ) = **−0.24**; base ≈ 0), so the niche top-gainers are partly rarity-favored. The conclusion survives frequency control, though: among **frequent** words (n≥100/≥200) the gainers are still brands (`opi` 219, `neutrogena` 160, `olay` 144 Δ+1.9, `gelish` 136) plus behavioral-segment words (`men` 250, `organic`, `natural`), while the biggest losers are high-n **product-type** words (`nail` 1064 Δ−1.1, `shampoo` 586, `brush` 493, `soap` 226, `conditioner` 531). The brand→product-type shift is not a rare-word artifact.

**Artifacts:**
- `exp7_vocab_map/run_001/` — vocabulary scope (`title_vocabulary.csv`, per-product word counts)
- `exp7_token_mask/run_001/` — `word_effect_per_pair.csv.gz` (94,994 rows), `word_effect_by_word.csv` (9,151 words), `exp7_token_mask.png`
- `exp7_analysis/run_002/` — `word_delta_ci.csv` (normalized effects + combined 95% CI + brand flag), `exp7_delta.png` (top-10 gainers/losers with combined CI)

---

## Synthesis — what fine-tuning did to the embedding space (Exp 1–7)

One mechanism, triangulated from nine angles: **fine-tuning rebuilds the product embedding space around co-purchase behavior — it stops matching *what a product is* (text: category, product-type words) and starts matching *what brand made it and who buys it together* — and a separable rating module adds an auditable quality axis on top.**

The evidence, end to end:

1. **Geometry coarsens then re-forms.** The base Qwen3 space is an anisotropic cone (mean cosine 0.57); contrastive training spreads it (0.27) and the rating module re-concentrates it (0.49) — *Exp 1*.
2. **Neighborhoods are rewritten wholesale.** Only ~40% of each item's neighbors survive (rotation-invariant Jaccard), trading category/lexical homogeneity for behavioral neighbors — the "Therapy" hand-cream example — *Exp 2*.
3. **The shift is real, not a coordinate artifact.** Procrustes shows ~47% of the apparent drift is a global rotation; the residual 0.30 is genuine per-item reshaping, heaviest on popular items and driven by generic/commodity language — *Exp 3*.
4. **The rating module is a separable, auditable add-on.** Its shift is a large rating-free "adapter" (a degenerate-attention byproduct) plus a clean 1-D quality axis; rating becomes linearly decodable R² 0.06→0.85 — *Exp 4*.
5. **It injects behavioral, not textual, structure.** TCAV held-out cosine: alignment to co-purchase concepts doubles (Δcos +0.205) while category alignment barely moves (+0.037) — *Exp 5*.
6. **You can see it.** UMAP co-purchase silhouette sign-flips (−0.05→+0.03) while category loosens — *Exp 6*. Unsupervised clusters capture far more co-purchase (intra-fraction 0.18→0.40), with a breadth↔strength trade-off (base = few-but-strong textual cores, finetuned = many-but-moderate behavioral) — *Exp 6b*.
7. **It recommends better, and we know why.** As an item-item retriever, finetuned beats base at every depth (AUC 0.77→0.90, recall@10 +52%), the gain widening with depth (breadth) — *Exp 6c*.
8. **The cause, word by word.** Token masking shows fine-tuning shifts reliance from product-type words (`mascara`, `dryer`, `soap` — anti-predictive of the *next* purchase) to brand tokens (~90% of top words; gainers ~96% brand) — *Exp 7*.
9. **The brand shift, as geometry.** Brand concept vectors (held-out brand centroids) confirm it: fine-tuning turns faint textual brand groupings into isolated clusters — the cosine gap between a brand's products and random items ~quadruples (0.18→0.63, random falling from ~0.67 to ~0.28). A frequency control (Part B) shows this is a *brand* effect, not a rare-word artifact: it holds for frequent brands (2.8×) and *reverses* for frequent product-type words (gap flat, AUC drops) — *Exp 8*.

**The thesis in one line:** a generic text embedder, fine-tuned on purchase sequences, learns that **brand identity and co-purchase community — not product category or literal description — predict what a shopper buys next**, and reorganizes its 1024-d geometry accordingly; the optional rating module overlays a clean, separable quality dimension that makes star-rating linearly readable without disturbing the behavioral structure.

---

## Experiment 8 — Brand Concept Vectors (the brand story as geometry)

**Question:** Exp 7 showed fine-tuning leans on brand tokens. This makes it geometric: like the TCAV concept test (Exp 5) but with a **brand** as the group. For each of the top-5 brands (by Exp-7 finetuned masking effect, n≥30: `eminence`, `dermalogica`, `wen`, `fekkai`, `sigma`), the **concept vector = the held-out centroid (prototype) of that brand's products**; we measure cosine of held-out brand products vs random non-brand products to it, in base and finetuned (5-fold CV). base + finetuned only. (`exp8_brand_concepts.py`.)

| brand | space | cos_in | cos_out | gap | AUC |
|---|---|---|---|---|---|
| eminence (31) | base | 0.86 | 0.69 | 0.17 | 1.00 |
| | **finetuned** | 0.94 | **0.27** | **0.68** | 1.00 |
| dermalogica (31) | base | 0.91 | 0.67 | 0.24 | 1.00 |
| | finetuned | 0.92 | 0.31 | 0.61 | 1.00 |
| wen (51) | base | 0.85 | 0.67 | 0.18 | 1.00 |
| | finetuned | 0.93 | 0.32 | 0.61 | 1.00 |
| fekkai (35) | base | 0.86 | 0.67 | 0.19 | 0.99 |
| | finetuned | 0.75 | 0.27 | 0.48 | 1.00 |
| sigma (50) | base | 0.85 | 0.63 | 0.21 | 1.00 |
| | finetuned | 0.92 | 0.29 | 0.63 | 1.00 |

**Finding — fine-tuning turns brands from faint groupings into isolated islands.** Brand products cluster tightly around their prototype in *both* spaces (in-brand cosine ~0.85–0.94), but fine-tuning **~quadruples the contrast** (gap 0.18→~0.63) by pushing *random* products far away: `cos_out` falls from ~0.67 to ~0.28 while in-brand stays high.

**Honest nuance:** AUC is **1.00 in base too** — the base text model already separates same-brand products, because they literally share the brand word in the title. So fine-tuning doesn't *create* brand structure from nothing; it **sharpens low-contrast textual groupings into high-contrast behavioral clusters**. This is the Exp-1 anisotropy story made concrete at the brand level: in the base cone everything is ~0.67-similar so the brand barely stands out; fine-tuning spreads the space so non-brand products drop to ~0.28 and each brand becomes a distinct island. (Outlier: `fekkai` in-brand cosine *drops* 0.86→0.75 — its products spread, likely spanning sub-lines with different co-purchase — but its gap still widens to 0.48.)

This is the geometric, visual capstone of the brand thesis: the Exp-7 "brands drive the embedding" finding *is* tight, isolated brand clusters you can see (`exp8_brand_concepts.png`) — a clean figure for the final report.

**Artifacts (in `experiments/exp8_brand_concepts/run_001/`):** `brand_concept_metrics.csv`, `exp8_brand_concepts.png` (per-brand in-brand vs random cosine, base vs finetuned)

### Part B — is it *brands*, or just *rare words*?

**Question:** the Part-A brands are rare (`eminence`, `wen` ≈ 30–51 products), so the sharpening could be a rare-word / small-sample artifact rather than a genuine *brand* effect. Two controls, same held-out-centroid + 5-fold-CV machinery, only the word set changes (via `EXP8_WORDS`): **(A′)** frequent brands (n = 100–219); **(B)** the Exp-7 *losers* — frequent **product-type** words fine-tuning relies on *less*.

| round | word set (n each) | gap base → finetuned | held-out AUC base → finetuned |
|---|---|---|---|
| A: rare brands (Part A) | eminence…sigma (30–51) | 0.198 → 0.602 (**3.0×**) | 0.998 → 1.000 |
| **A′: frequent brands** | olay, opi, neutrogena, gelish, covergirl (100–219) | 0.157 → 0.437 (**2.8×**) | 0.967 → 0.990 |
| **B: product-types (losers)** | mascara, soap, shampoo, brush, cleanser, nail (218–1064) | 0.148 → 0.189 (1.3×) | **0.981 → 0.863** |

Per-word Round B (`run_003`):

| word | n | gap base → ft | AUC base → ft |
|---|---|---|---|
| mascara | 218 | 0.174 → 0.227 | 0.989 → 0.915 |
| soap | 226 | 0.158 → 0.209 | 0.988 → 0.899 |
| shampoo | 586 | 0.135 → **0.095** | 0.981 → **0.758** |
| brush | 493 | 0.135 → 0.140 | 0.977 → 0.840 |
| cleanser | 259 | 0.157 → **0.119** | 0.978 → 0.791 |
| **nail** *(ecosystem)* | 1064 | 0.128 → **0.344** | 0.975 → 0.978 |
| mean (all 6) | | 0.148 → 0.189 (1.27×) | 0.981 → 0.863 |
| **mean (excl. `nail`)** | | **0.152 → 0.158 (1.04×)** | **0.983 → 0.841** |

**Finding — frequency is not the cause.** Frequent brands (A′) sharpen essentially as much as the rare ones (2.8× vs 3.0×), so the effect tracks *brand-ness*, not rarity. The product-type losers (B) go the **opposite** way: the concept does not tighten, and by the threshold-free metric it *degrades* — held-out AUC drops for 5 of 6 words (`shampoo` 0.98 → 0.76) as each product-type's items scatter apart (`cos_in` shampoo 0.84 → 0.55). The lone exception, `nail`, behaves like a brand because nail-care is a self-contained **co-purchase ecosystem** (Exp 3's "tool ecosystems"), not a generic form-factor — and it single-handedly keeps the Round-B mean positive: drop it and the product-type gap is **flat** (0.152 → 0.158, 1.04×) while AUC falls harder (−0.14). Fine-tuning *dissolves* product-type groupings while it tightens brand groupings — the two halves of the "what → brand" shift made geometric.

**Artifacts:** `experiments/exp8_brand_concepts/run_002/` (frequent brands A′), `run_003/` (product-types B) — each with `brand_concept_metrics.csv` + `exp8_brand_concepts.png`. Re-run any word set with `EXP8_WORDS="w1,w2,..." PYTHONPATH=src python -m seqrec_xai.exp8_brand_concepts`.

---
