# 02. Target encoding (mean encoding)

- **Status:** draft
- **Date:** 2026-12-18
- **Dataset / code:** Avazu, `notebooks/2_compare_baselines.ipynb` (one-hot vs hashed; no target-encoding code yet)
- **Related:** `01-split-data-train-test`, `01.1-ne-baseline`; sub-lesson: `02.1-smoothing`; `documents/document.md` (pCTR x bid ranking)

## 1. Goal
Replace high-cardinality categoricals (device_ip, device_id, device_model, app_id) with a fixed-size numeric feature: the empirical CTR of each category, smoothed so rare values do not produce noise.

## 2. Concept

### 2.1 The encoding formula

For a category $c$:

$$
\text{encoding}(c) = \frac{\text{clicks}(c) + \alpha \cdot \text{global\_ctr}}{\text{count}(c) + \alpha}
$$

| Symbol | Meaning |
|--------|---------|
| $\text{clicks}(c)$ | Clicks among impressions where this category appears |
| $\text{count}(c)$ | Impressions of this category |
| $\text{global\_ctr}$ | Overall click rate of the training set |
| $\alpha$ | Smoothing strength (higher = stronger pull toward the prior) |

### 2.2 What it does

- **One number per category**, whatever the vocabulary size: device_ip (~170k unique values in 500k rows) becomes 1 column, not 170k.
- **Smoothed CTR**: rare categories are pulled toward the global prior. A value seen once with a click gets $(1 + \alpha \cdot \text{ctr}) / (1 + \alpha)$ instead of 1.0.
- **Unseen categories** (new IP tomorrow): map to `global_ctr`. No retraining needed.

### 2.3 Why smoothing matters (global CTR = 0.17, α = 1)

| Category | clicks | count | Without smoothing | With α = 1 |
|----------|--------|-------|-------------------|------------|
| seen once, clicked | 1 | 1 | 1.000 | (1 + 0.17)/2 = 0.585 |
| seen twice, clicked once | 1 | 2 | 0.500 | (1 + 0.17)/3 = 0.390 |
| seen 1000 times, 170 clicked | 170 | 1000 | 0.170 | (170 + 0.17)/1001 ≈ 0.170 |

Rare values get regularized toward the prior; the correction fades as counts grow. Deeper dive: `02.1-smoothing` (weight view, Bayesian reading, choosing α).

## 3. Why

### 3.1 What goes wrong with one-hot on device_ip / device_id

| Issue | Consequence |
|-------|-------------|
| Open vocabulary | New IPs appear daily → must retrain or handle unseen values |
| Memory | 170k+ growing binary columns; model size and latency explode |
| Sparsity | 76% of IP values appear ≤2 times (checked on 500k raw rows) → coefficients memorize noise |
| Cold start | A new IP gets coefficient 0 until seen enough |

This is what the duplicated-looking `categorical__device_ip_<value>` rows in the coefficient summary are: one column per value, most of them trained on 1–2 rows.

### 3.2 How target encoding answers each point

1. Fixed feature size: 1 column per high-cardinality feature.
2. Regularization built in: smoothing pulls rare values toward global CTR.
3. Unseen values: use the prior — no model change.
4. Interpretable: the feature is an expected CTR; the model weight adjusts it in log-odds space.
5. Works with the existing logistic regression pipeline.

### 3.3 Why not hashing alone?

Hashing solves vocabulary and memory but not sparsity: rare values still land in buckets with almost no data. Target encoding replaces "which value" with "how often does this value click" — a direct, smoothed signal.

## 4. Hands-on example

### 4.1 Toy calculation (hand-computed)

Train: 100k impressions, 17k clicks → global CTR = 0.17.

| Category | clicks | count | encoding (α = 1) |
|----------|--------|-------|------------------|
| ip_a | 100 | 1000 | (100 + 0.17)/1001 ≈ 0.100 |
| ip_b | 2 | 3 | (2 + 0.17)/4 = 0.543 |
| ip_c | 1 | 1 | (1 + 0.17)/2 = 0.585 |

ip_c seen once with a click: the raw 100% CTR is noise; smoothing pulls it to 0.585.

### 4.2 Implementation sketch

Pseudocode of the idea (~30 lines of real code, `TODO(owner)`: implement as `src/ads_ml/features/target_encoder.py`, sklearn-style `fit`/`transform`):

```text
fit(X, y):
    global_ctr = mean(y)
    for each column:
        stats = group rows by category -> clicks, count
        encoding[category] = (clicks + alpha * global_ctr) / (count + alpha)
        prior = global_ctr
    return self

transform(X):
    for each column:
        out = map category -> encoding, missing -> prior
    return stacked columns
```

Must be `fit` on train only, then applied unchanged to valid/test.

### 4.3 Wiring into preprocessing

`TODO(owner)`: extend `make_preprocess` with a `target_encode=()` argument; route those columns to the new transformer and keep one-hot / hashed branches separate, as the existing code does.

### 4.4 Expected results (predictions, not measured)

| Model | device_ip encoding | Feature count | Expected valid NE |
|-------|--------------------|---------------|-------------------|
| One-hot | binary indicators | ~170k + others | worse: memorizes noise |
| Hashed | 2^16 buckets | 65k + others | middle |
| Target encode | 1 numeric column | 1 + others | best, if CV-encoded |

Fill the NE column with real numbers after running.

### 4.5 The leakage trap (why CV encoding)

If the encoder is fit on all train rows and the model is then fit on those same rows, each row's feature already contains its own label → the model sees a near-perfect hint, validation looks better than production.

Correct pattern (K-fold encoding, pseudocode):

```text
for each fold k:
    fit encoder on all folds except k
    encode fold k with that encoder
fit the model on the concatenated encoded folds
for production:
    refit the encoder on the full train set, freeze, serve
```

Full lesson: `02.2-kfold-encoding` — why this works, what stays noisy, which encoder to use for valid/test.

## 5. Pitfalls

| Pitfall | Why it matters | How to avoid |
|---------|----------------|--------------|
| Target leakage | Encoder fit on the same rows the model trains on inflates validation | K-fold encoding for training; fit-once encoder for serving |
| Rare categories | Even smoothed, count ≤ 2 values carry little signal | Smoothing handles it; optionally floor the count |
| Drift | Encodings go stale as behavior changes | Recompute on a schedule (the paper's freshness point) |
| Double encoding | Target-encoding a column and also one-hotting it wastes columns | Route each column to exactly one branch |

## 6. Link to the real task
`document.md` ranks CPC ads by bid x pCTR. A rare-IP encoding of 1.0 without smoothing would inflate pCTR for near-unseen traffic and win auctions it should lose; smoothing keeps the level honest. Small fixed feature count also serves the latency budget, and prior-fallback covers the daily flood of new IPs.

## 7. Takeaways
- Target encoding turns a high-cardinality column into one numeric column: the smoothed CTR of each value.
- α controls the pull toward the global prior; rare values need it, frequent values barely feel it.
- Encode with K-fold CV during training to avoid leakage; freeze a full-train encoder for serving.

## 8. Caveats
- The pseudocode in 4.2 is untested; check `category_encoders.TargetEncoder` for a reference implementation before writing your own.
- α = 1 is a default, not a tuned value; try a few.
- The NE ordering in 4.4 is a prediction made before running, not a result.
- Global CTR 0.17 and the rarity stats (76% of IPs seen ≤2 times in 500k rows) were measured on raw Avazu rows, not on the notebook's sample.
