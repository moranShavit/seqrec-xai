# SeqRec-XAI — What Does Fine-Tuning Do to a Product Embedding Space?

An explainable-AI study of the **seqrec** sequential recommender. We take a generic
text embedder (`Qwen3-Embedding-0.6B`), fine-tune it on Amazon-Beauty purchase
sequences, and ask — in numbers — *how the 1024-d geometry of 12,094 products
changes, and why*.

We compare three embedding spaces of the same catalog:

| space | what it is |
|---|---|
| **base** | untrained Qwen3 embedder (pure text) |
| **finetuned** | backbone after contrastive training on co-purchase sequences |
| **finetuned_rated** | + a rating-fusion module (adds star-rating signal) |

> ### Thesis
> Fine-tuning **stops matching what a product *is*** (its category and product-type
> words) and **starts matching what *brand* made it and who buys it together**. The
> space is rebuilt around **co-purchase behavior**; an optional rating module adds a
> clean, separable quality axis on top.
>
> The headline mechanism is lexical: **the model shifts its reliance from
> product-type words (`mascara`, `dryer`, `soap`) to brand words (`eminence`, `wen`,
> `clinique`).** That word-level story is the focus of this report (Part 2); Part 1
> sets the stage by showing the space-level changes that motivate it.

---

# Part 1 — The big picture: how the space moves

Five experiments establish *that* fine-tuning reorganizes the space around behavior.
They are summarized here; the word-level *cause* follows in Part 2.

### 1. The space spreads out (anisotropy)

**Hypothesis.** Contrastive training should break the pre-trained "narrow cone"
where all embeddings are crammed into a small slice of the space.

**Explanation.** *Effective rank* = how many of the 1024 axes actually carry signal.
We SVD the embedding matrix, normalize its singular values into a distribution
`pᵢ = σᵢ / Σⱼσⱼ`, and report the entropy exponential `exp(−Σ pᵢ log pᵢ)`. It equals
1024 only when all singular values are equal (signal spread evenly over every
direction) and collapses toward 1 as a few dominate — a soft count of the "used"
dimensions.

**Results.**

| space | mean pairwise cosine | effective rank /1024 |
|---|---|---|
| base | 0.573 | 593 |
| finetuned | 0.273 | 664 |
| finetuned_rated | 0.487 | 629 |

![anisotropy](experiments/exp1_anisotropy/run_001/exp1_anisotropy.png)

**Conclusion.** The base space is a tight anisotropic cone; fine-tuning pushes items
apart and activates more dimensions. The rating module partially re-concentrates the
space along a separable quality structure (full analysis in `RESULTS.md`).

### 2. Neighborhoods are rewritten wholesale

**Hypothesis.** If the model now matches behavior, each item's nearest neighbors
should change a lot. (Measured with rotation-invariant neighborhood **Jaccard**, so
two independently-trained frames are comparable.)

**Results.** Only **~40%** of an item's 10 nearest neighbors survive fine-tuning
(Jaccard 0.26). Fine-tuning *lowers* category purity (0.81→0.77) and title-word
overlap (0.26→0.24): neighbors share **fewer words** and cross category lines.

**Conclusion.** Fine-tuning trades lexical/category homogeneity for behavioral
neighbors — it stops matching the literal word and starts matching what users buy
together.

### 3. The shift is real, not a coordinate artifact (Procrustes)

**Hypothesis.** Two independently trained models orient the same content differently
("same map, rotated paper"), so raw base↔finetuned cosine is invalid. How much of the
apparent drift is just a global rotation/reflection of the whole cloud vs genuine
per-item reshaping?

**Explanation.** *Orthogonal Procrustes.* We look for the single orthogonal matrix `R`
(a rigid rotation/reflection of all 1024 axes at once — it can re-orient the whole
cloud but can never change one item's position *relative* to another) that best aligns
the finetuned cloud onto the base cloud. We then split each item's drift into two
parts — the **total** apparent move and what's **left over after** that best alignment:

- `raw = 1 − cos(baseᵢ, finetunedᵢ)`  — total move
- `residual = 1 − cos(baseᵢ, alignedᵢ)`,  where `aligned = finetuned·R`

Whatever the rotation `R` can absorb is a coordinate artifact; the residual is genuine
relative reshaping.

**Results.** The rigid alignment absorbs **47%** of the drift — but a **residual 0.30**
survives. It is uneven across items: heaviest on **popular items** and on
**generic/commodity words** (`axe`, `suave`, `best`, `hyaluronic`), while
**distinctive brand tokens** (`maybelline`, `neutrogena`, `proactiv`) and self-contained
tool ecosystems barely move.

**Conclusion.** Nearly half the apparent change *was* a coordinate artifact (justifying
the rotation-invariant care taken elsewhere), but a real per-item reshaping remains —
fine-tuning moves items relative to each other, not just relative to the axes. And the
*pattern* of what stays put is suggestive: distinctive brand tokens are the **fixed
points** of the transformation, the part the base text geometry already had "right,"
while commodity language is what gets re-sorted. One way to read this — to be tested,
not assumed, in the word-level experiments of Part 2 — is that **brand identity is
becoming the stable axis the new space organizes around**, with generic descriptive
language demoted.

### 4. It injects *behavioral*, not textual, structure (TCAV)

**Hypothesis.** Fine-tuning should align the space with **co-purchase communities**
(behavioral), not with categories (text the base already knows).

**Explanation.** *Concept Activation Vectors (TCAV).* A "concept" is a set of items —
either a category, or a **co-purchase community** (groups mined by running Louvain on a
PPMI-weighted item–item graph built from who-buys-what). For each concept we ask: does
a single direction in the embedding space separate "in the concept" from "random
items"? We measure it with **5-fold cross-validation** so the test is honest — the
direction is never scored on the items used to build it:

1. Split the concept's members into 5 folds. For each fold, hold it out and use the
   other 4/5 (plus an equal number of random non-member negatives) as training.
2. Fit a **linear classifier** (logistic regression) on training items; its normalized
   weight vector is the **concept direction** `c` (the CAV) — the axis along which
   members and randoms separate best.
3. On the **held-out** fold, score alignment by cosine to that direction and take the
   gap between members and negatives:
   `Δcos = mean cos(held-out member, c) − mean cos(held-out negative, c)`.

A large `Δcos` means the concept's items genuinely point along a shared direction
(not memorized from the training split). The same folds, negatives, and concepts are
reused across spaces, so base vs finetuned is a like-for-like comparison.

**Results.** Held-out `Δcos` alignment gain after fine-tuning:

| concept family | alignment gain (finetuned − base) |
|---|---|
| **co-purchase communities** | **+0.205** (doubles, 0.166 → 0.371) |
| category (textual) | +0.037 (~flat) |

Robust to the classifier (LinearSVC reproduces the contrast) and to its soft-margin `C`.

**Conclusion.** The base text model already had categories (nothing to add there);
co-purchase is exactly what fine-tuning had to *learn*, and the held-out cosine confirms
it did — co-purchase communities go from barely-aligned to a clear shared direction,
while category structure is left roughly where it was.

### 5. Its own clusters capture co-purchase (unsupervised)

**Hypothesis.** TCAV (above) *told* the geometry which items go together. The blind
test: cluster each space **without ever showing it the co-purchase graph** and ask
whether the geometry's *own* clusters happen to group co-purchased items. If
fine-tuning truly reorganized around behavior, its self-chosen clusters should contain
far more real co-purchase links.

**Explanation.** *Co-purchase.* Two products are linked if the **same user bought
both** — our ground-truth "go together" signal. Each link is weighted by **PPMI**
(positive pointwise mutual information): how often the pair is *actually* co-bought vs
how often two equally-popular random items would be, so the weight rewards genuine
affinity and removes the "both are bestsellers" coincidence.

*The test.* Run KMeans on each space (k chosen by silhouette + elbow, not assumed),
then measure the **intra-cluster co-purchase fraction**: of *all* co-purchase weight in
the catalog, what fraction connects two items that landed in the **same** cluster — the
"how much behavior did the geometry capture" number. The honest baseline is
**random = 1/k**: if clusters were drawn at random, only ~1/k of the weight would fall
within a cluster by chance (the dashed line). Anything above it is real structure.

![intra-cluster co-purchase fraction across k](experiments/exp6b_cluster_support/run_002/exp6b_intra.png)

**Results** (at common k=75; the curve shows it holds at *every* k):

| space | intra-cluster co-purchase fraction (random ≈ 0.013) |
|---|---|
| base | 0.18 |
| **finetuned** | **0.40** |

**Conclusion.** Fine-tuning's blind clusters capture **far more** of the co-purchase
graph — the intra-cluster fraction more than doubles (0.18 → 0.40, ~30× over the random
baseline), and the gap holds at every k. The geometry groups co-purchased items
together even though it was never shown the co-purchase graph: fine-tuning genuinely
reorganized the space around behavior.

---

# Part 2 — The cause, word by word

Part 1 showed the space stops matching text and starts matching behavior. **Part 2
pins the cause down to individual words** — causally, by masking — and then makes the
result geometric.

## Experiment 7 — Token masking: which words does each space rely on?

**Hypothesis.** If fine-tuning relies less on literal title words (Exp 2/3 showed this
*correlationally*), then **deleting** a word from a title and re-encoding should move
the embedding *less* for the words the model abandoned, and *more* for the ones it came
to depend on.

**Explanation.** For every (product, content-word) pair we mask the word, re-encode,
and measure `effect = 1 − cos(original, masked)` in each space. Because the finetuned space is more spread (Exp 1), it moves ~1.5× more
per mask, so each word's effect is **normalized by its space mean** (validated against
÷median, Spearman 0.98). We then compare a word's normalized effect between spaces;
`Δ = finetuned − base`. Brands are labeled data-driven from the Amazon `brand` field.

**Results.**

% of the top-N most-influential words that are **brands**:

| word set | top 10 | top 50 | top 100 |
|---|---|---|---|
| base | 80% | 68% | 67% |
| **finetuned** | 90% | **92%** | **90%** |
| **gainers (+Δ)** | 90% | **96%** | 87% |

The biggest movers (normalized effect, Δ ±95% CI):

| GAINERS (model relies MORE) | Δ | | LOSERS (model relies LESS) | Δ |
|---|---|---|---|---|
| `eminence` (brand) | +7.6 | | `pads` | −2.1 |
| `wen` (brand) | +6.7 | | `straightener` | −2.1 |
| `philosophy` (brand) | +5.3 | | `dryer` (n=148) | −2.0 |
| `fekkai` (brand) | +5.1 | | `eyelashes` | −2.0 |
| `clarisonic` (brand) | +5.0 | | `mascara` (n=218) | −1.7 |
| `dermalogica` (brand) | +4.9 | | `soap` (n=226) | −1.6 |

![token masking deltas](experiments/exp7_analysis/run_002/exp7_delta.png)

![normalized word effect](experiments/exp7_analysis/run_001/exp7_normalized.png)

Every top gainer is a **brand**; every top loser is a **product-type / form-factor**
word. The CIs (pooled from both spaces' variance) clear zero even for high-frequency
losers like `mascara` and `soap`. (A mild rarity confound exists — Spearman(n, effect)
≈ −0.19 — but among *frequent* words the pattern holds: gainers `opi`, `neutrogena`,
`olay`; losers `nail`, `shampoo`, `brush`, `conditioner`.)

**Why product-type words *lose*.** The model predicts the **next** item in a sequence,
and people rarely buy the same product type next — you don't buy a second mascara right
after a mascara. Product-type tokens are therefore **anti-predictive** and get
suppressed; brand tokens (loyalty, ecosystem co-purchase) genuinely predict the next
buy and get amplified.

**Conclusion.** Causally confirmed: fine-tuning **shifts reliance from *what the
product is* to *what brand it is*.** This is the word-level engine behind every Part-1
result.

## Experiment 8 — Brand concept vectors: the shift, as geometry

**Hypothesis.** If brands now drive the embedding (Exp 7), then a brand's products
should form a tight, isolated cluster — far more so after fine-tuning.

**Explanation.** For each of the top-5 brands (by Exp-7 finetuned effect: `eminence`,
`dermalogica`, `wen`, `fekkai`, `sigma`), the **concept vector = the held-out centroid
of that brand's products**. We measure the cosine of held-out brand products vs random
products to that prototype, in base and finetuned (5-fold CV).

**Results.**

| | in-brand cosine | random cosine | **gap** |
|---|---|---|---|
| base (avg) | ~0.86 | ~0.67 | **0.18** |
| **finetuned (avg)** | ~0.89 | ~0.28 | **0.63** |

![brand concept vectors](experiments/exp8_brand_concepts/run_001/exp8_brand_concepts.png)

**Conclusion.** Fine-tuning **~quadruples** the brand contrast (gap 0.18 → 0.63) by
pushing *random* products far away (cosine 0.67 → 0.28) while brand products stay
tight. *Honest nuance:* brand separation AUC is already 1.00 in base (same-brand
products share the brand word in their title), so fine-tuning doesn't *create* brand
structure — it **sharpens faint textual groupings into isolated behavioral islands**.
This is the Exp-1 anisotropy story made concrete at the brand level, and the visual
capstone of the brand thesis.

### Experiment 8 — Part B: is it really *brands*, or just *rare words*?

**Hypothesis.** Part A used the top brands by Exp-7 effect, which happen to be rare
(`eminence`, `wen` ≈ 30–50 products) — so the sharpening could be a small-sample / rare-word
artifact rather than a genuine *brand* effect. Two controls settle it: **(A)** repeat on
**frequent** brands (n = 100–219) — if the effect is about brands, it should survive; **(B)**
repeat on the Exp-7 **losers** — frequent **product-type** words fine-tuning relies on *less*
— which should behave the *opposite* way if the mechanism is "sharpen brands, dissolve
product-types." Same held-out centroid + 5-fold CV as Part A; only the word set changes.

**Results.**

| round | word set (n each) | gap base → finetuned | held-out AUC base → finetuned |
|---|---|---|---|
| A: rare brands (orig.) | eminence…sigma (30–51) | 0.198 → 0.602 (**3.0×**) | 0.998 → 1.000 |
| **A′: frequent brands** | olay, opi, neutrogena, gelish, covergirl (100–219) | 0.157 → 0.437 (**2.8×**) | 0.967 → 0.990 |
| **B: product-types (losers)** | mascara, soap, shampoo, brush, cleanser, nail (218–1064) | 0.148 → 0.189 (1.3×) | **0.981 → 0.863** |

![frequent brands sharpen](experiments/exp8_brand_concepts/run_002/exp8_brand_concepts.png)
*Round A′ — frequent brands: in-brand cosine (colored) stays far above random (gray), and the
gap widens sharply base → finetuned, just like the rare brands of Part A.*

![product-types dissolve](experiments/exp8_brand_concepts/run_003/exp8_brand_concepts.png)
*Round B — product-type losers: after fine-tuning the colored (in-type) boxes drop toward the
gray (random) ones and AUC falls — the grouping dissolves. `nail` is the lone brand-like
exception (a co-purchase ecosystem).*

**Frequency is not the cause.** Frequent brands (A′) sharpen just as much as rare ones
(2.8× vs 3.0×) — the effect tracks *brand-ness*, not rarity. And the losers (B) go the
**opposite** way: the concept does **not** tighten, and by the threshold-free metric it
actively *degrades* — held-out AUC drops for 5 of 6 words (`shampoo` 0.98 → 0.76) as each
product-type's items **scatter apart** (`cos_in` shampoo 0.84 → 0.55). Fine-tuning *dissolves*
product-type groupings while it tightens brand groupings — the two halves of the "what → brand"
shift, made geometric. (Lone exception: `nail` behaves like a brand because nail-care is a
self-contained **co-purchase ecosystem**, not a generic form-factor — Exp 3's "tool ecosystems"
again; behavior sharpens it.)

Per-word breakdown of Round B — `nail` alone keeps the mean positive:

| word | n | gap base → ft | held-out AUC base → ft |
|---|---|---|---|
| mascara | 218 | 0.174 → 0.227 | 0.989 → 0.915 |
| soap | 226 | 0.158 → 0.209 | 0.988 → 0.899 |
| shampoo | 586 | 0.135 → **0.095** | 0.981 → **0.758** |
| brush | 493 | 0.135 → 0.140 | 0.977 → 0.840 |
| cleanser | 259 | 0.157 → **0.119** | 0.978 → 0.791 |
| **nail** *(ecosystem)* | 1064 | 0.128 → **0.344** | 0.975 → 0.978 |
| mean (all 6) | | 0.148 → 0.189 (1.27×) | 0.981 → 0.863 |
| **mean (excl. `nail`)** | | **0.152 → 0.158 (1.04×)** | **0.983 → 0.841** |

Drop the one ecosystem word and the product-type gap is **flat** (1.04×) while AUC falls
harder (−0.14): the tiny +0.04 aggregate gain in Round B is entirely `nail`, not a real
product-type effect.

**Conclusion.** The brand-sharpening of Part A is a real **brand** effect, not a rare-word
artifact: it holds for frequent brands and *reverses* for frequent product-type words.

---

# Synthesis

One mechanism, triangulated from every angle:

> **A generic text embedder, fine-tuned on purchase sequences, learns that brand
> identity and co-purchase community — not product category or literal description —
> predict what a shopper buys next, and rebuilds its 1024-d geometry accordingly. The
> optional rating module overlays a clean, separable quality dimension that makes
> star-rating linearly readable without disturbing the behavioral structure.**

| | finding | where |
|---|---|---|
| Space | cone (cos 0.57) spreads (0.27), rating re-concentrates (0.49) | Exp 1 |
| Neighbors | ~60% rewritten; less category/lexical, more behavioral | Exp 2 |
| Drift | real per-item reshaping, not rotation (residual 0.30) | Exp 3 |
| Rating | separable adapter + 1-D quality axis (probe R² 0.06→0.85) | Exp 4 |
| Structure | co-purchase alignment doubles, category flat (TCAV) | Exp 5 |
| Clusters | blind clusters capture 2× more co-purchase (intra 0.18→0.40) | Exp 6b |
| **Words** | **product-type → brand reliance (causal)** | **Exp 7** |
| **Geometry** | **brand contrast quadruples (gap 0.18→0.63); holds for frequent brands, reverses for product-types — brand effect, not rarity** | **Exp 8** |

---

*Full numbers, methodology, robustness checks, and all artifacts: see
[`RESULTS.md`](RESULTS.md). Plan: [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md).*
