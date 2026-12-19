# 02.2. K-fold target encoding (against leakage)

- **Status:** draft
- **Date:** 2026-12-18
- **Dataset / code:** Avazu, `notebooks/2_compare_baselines.ipynb`; no K-fold encoder written yet
- **Related:** `02-target-encoding` (parent, §4.5), `02.1-smoothing`; `documents/document.md` (pCTR x bid ranking)

## 1. Goal
One idea: if the target encoder is fit on the same rows the model trains on, each row's feature contains its own label. K-fold out-of-fold (OOF) encoding removes that, at a small known cost.

## 2. Concept

### 2.1 What leaks

Fit the encoder on all of train, then train the model on those same rows. For a category seen once, the encoding IS the label:

- clicked once → encoding 1.0; never clicked → 0.0

For every rare category the feature is the answer. The model does not learn CTR patterns; it memorizes rows. Classic signature: training loss collapses, validation explodes.

Avazu makes this extreme: 76% of device_ip values appear ≤2 times (parent lesson §3.1), so most of the column is exactly this case.

### 2.2 Smoothing shrinks leakage, it does not remove it

count = 1, α = 1, global CTR 0.17 (hand-computed):

| Own label | Full-fit smoothed encoding | Out-of-fold encoding |
|---|---|---|
| clicked | (1 + 0.17)/2 = 0.585 | prior = 0.17 |
| not clicked | (0 + 0.17)/2 = 0.085 | prior = 0.17 |

The 0.5 gap is still a direct copy of the own label. Only fitting the encoder on *other* rows removes the leak.

### 2.3 The K-fold scheme

Split the **training set** into K folds. For each fold k:

1. Fit the encoder on the other K−1 folds (their labels included).
2. Transform fold k with that fitted encoder; unseen categories → prior.
3. Fit the model on the concatenation of all encoded folds.

### 2.4 Which encoder for which rows

| Rows | Encoder fit on |
|---|---|
| training rows (for model fitting) | the other K−1 folds |
| validation / test | full training set |
| serving (new data) | full training set, frozen |

Training features are deliberately noisier than serving features (each misses one fold). That is the price of an honest estimate, and it errs in the safe direction.

## 3. Why
- **Why OOF:** any statistic computed with a row's own label smuggles the answer into that row's features. The model's training loss stops meaning anything, so every training-based decision (hyperparameters, features, stopping) is made on a fantasy.
- **Why not fit the encoder on train + valid:** the valid labels then leak into the training features too, and the validation score becomes optimistic in the same way. Same rule as lesson 01.1: everything learned from data is fit on train only, frozen, then applied.
- **Why accept the train/serving gap:** the serving encoder saw more data, so it is better than the training one. Validation is mildly conservative — the safe direction for go/no-go decisions.

## 4. Hands-on example (toy, hand-computed)

Train has 10 single-row categories: 5 clicked, 5 not. Global CTR = 0.17.

- **My prediction (before running):** with full-fit encoding, training log-loss ≈ 0 and validation NE far above 1. With OOF encoding, train and valid behave alike.

**Full fit (no smoothing):** the 5 clicked categories encode to 1.0, the 5 others to 0.0 — the feature equals the label, so the model separates these rows perfectly. Training loss ≈ 0 (qualitative).

**The same model on validation:** a row whose category was clicked once in train gets encoding 1.0 too. Suppose the model predicts 0.9 there, while the real CTR of such categories is ~0.17:

$$
-\big(0.17 \times \ln 0.9 + 0.83 \times \ln 0.1\big) = 0.018 + 1.911 = 1.929
$$

Against $H(0.17) = 0.456$ (lesson 01.1): NE ≈ 4.2 — far worse than the constant baseline, while training showed ≈ 0 loss. That gap is the leak.

**With OOF encoding:** those same training rows see 0.17 (the encoder fit on the other folds never saw their category). Nothing to memorize; train and valid behave alike.

- **Was I right? What surprised me:** (fill in after running)

## 5. Pitfalls
- Fitting the encoder on train + valid before the split — the most common variant of this leak.
- Smoothing only shrinks the leak (§2.2); it is not a substitute for OOF.
- Random K folds on time-ordered logs add a second leak: early rows get encodings built partly from *future* clicks. For Avazu the folds should be time blocks (lesson 01), or replace folds with time-ordered encoding entirely (planned next sub-lesson).
- Fold imbalance: a category concentrated in one fold gets a prior-ish encoding on its majority rows. Mostly variance, not bias; smoothing bounds it. See question 7 here.

## 6. Link to the real task
`document.md` ranks by bid × pCTR. A leaky feature passes validation while inflating pCTR exactly on rare, near-unseen traffic — the rows where an ad platform has the least information. OOF encoding buys an honest validation at training time only; serving is a dict lookup, so latency is unaffected.

## 7. Takeaways
- An encoder fit on a row's own labels turns rare categories into label copies; no smoothing fixes that — only out-of-fold fitting does.
- Train rows get OOF encodings; valid/test/serving get the full-train refit, frozen.
- On time-ordered data, the folds themselves must respect time, or the leak returns through the back door.

## 8. Caveats
- §2.2 and §4 numbers are hand-computed; the 0.9 prediction in §4 is an assumption, and training loss ≈ 0 is qualitative, not measured.
- The scheme is pseudocode; `TODO(owner)`: implement it in `src/ads_ml/features/` with a unit test — changing the labels of a held-out fold must not change that fold's encodings.
- The time-ordered variant is planned, not written.
