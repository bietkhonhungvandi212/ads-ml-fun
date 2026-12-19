# 02.1. Smoothing in target encoding

- **Status:** draft
- **Date:** 2026-12-18
- **Dataset / code:** Avazu; extends `02-target-encoding` §2.3; example below computed by hand (owner)
- **Related:** `02-target-encoding` (parent lesson); `documents/document.md` (pCTR x bid ranking)

## 1. Goal
One idea: the raw per-category CTR cannot be trusted equally for all categories, because counts differ hugely. Additive smoothing is the fix, and it has an exact Bayesian reading.

## 2. Concept

### 2.1 The reliability problem

Two categories in the same feature:

| Category | clicks | impressions | raw CTR |
|---|---|---|---|
| A | 2 | 2 | 100% |
| B | 1000 | 10000 | 10% |

Both are "the CTR of the category", but A is noise: 2 impressions tell us almost nothing. B is a real estimate. Encoding A as 1.0 and B as 0.1 would tell the model that A is 10x better than B, on no evidence.

A rough frequentist view of the same thing: the standard error of a CTR estimate shrinks like $1/\sqrt{n}$. At $p = 0.05$: about $\pm 0.15$ with $n = 2$, about $\pm 0.002$ with $n = 10000$ (hand-computed, rough). Small counts = huge uncertainty.

### 2.2 Additive smoothing

From the parent lesson (`02-target-encoding` §2.1):

$$
\text{encoding}(c) = \frac{\text{clicks}(c) + \alpha \cdot \text{global\_ctr}}{\text{count}(c) + \alpha}
$$

The cleanest way to read it is a weighted average. Rearranged:

$$
\text{encoding}(c) = w \cdot \text{raw\_ctr}(c) + (1 - w) \cdot \text{global\_ctr},
\qquad w = \frac{\text{count}(c)}{\text{count}(c) + \alpha}
$$

- $w$ = the share of trust given to the category's own data.
- $\alpha$ = the share given to the prior, measured **in pseudo-impressions**: smoothing pretends the category also had $\alpha$ impressions at the global CTR.
- Consequence: $w = 50\%$ exactly when $\text{count} = \alpha$. With $\alpha = 100$, a category needs 100 real impressions before its own data counts as half the answer.

### 2.3 The Bayesian view

The formula is the posterior mean of a Beta-Binomial model:

| Piece | What it is |
|---|---|
| Prior | $\mathrm{Beta}(\alpha \cdot p_0,\ \alpha \cdot (1 - p_0))$ over the category's true CTR, centered at the global CTR $p_0$, with strength $\alpha$ pseudo-counts |
| Likelihood | the observed clicks of the category (binomial) |
| Posterior mean | exactly the smoothed formula |

So smoothing asks, per category: "how much do we believe this category's own click rate?" — and the answer is decided by the data volume: little data leans on the prior, much data leans on the observations. (Naming care: the raw category CTR is not the likelihood itself; it is the maximum-likelihood estimate from the likelihood. The intuition survives the correction.)

## 3. Why
Without smoothing, every category with count 1–2 and one click gets an encoding of 1.0. In Avazu, 76% of device_ip values appear at most twice (checked in the parent lesson), so the feature is mostly noise at raw CTR. The model memorizes these rows, validation looks better than production, and — downstream — an inflated pCTR wins auctions it should lose. Smoothing pulls rare categories toward the global CTR automatically, with no thresholds to maintain.

## 4. Hands-on example (owner's example, hand-computed)

Setup: global CTR = 5%, $\alpha = 100$.

- **My prediction (before computing):** the 2/2 category will be pulled hard toward 5%; the 10000-impression category will barely move.

**Case 1: new category, 2 impressions, 2 clicks** (raw CTR = 100%)

$$
\frac{2 + 100 \times 0.05}{2 + 100} = \frac{2 + 5}{102} \approx 6.86\%
$$

Bayesian reading: "only 2 observations — not enough to believe 100%. Stay near the prior of 5%." Weight on own data: $w = 2/102 \approx 2\%$.

**Case 2: old category, 10000 impressions, 600 clicks** (raw CTR = 6%)

$$
\frac{600 + 100 \times 0.05}{10000 + 100} = \frac{600 + 5}{10100} \approx 5.99\%
$$

Bayesian reading: "plenty of data — the prior barely matters. Believe the observed 6%." Weight on own data: $w = 10000/10100 \approx 99\%$.

- **Was I right?** Yes, and the $w$ column shows why: trust in own data is a function of count alone (given $\alpha$).

| Category | Enough data? | After smoothing |
|---|---|---|
| Little data (case 1) | No | pulled strongly toward global CTR |
| Much data (case 2) | Yes | keeps (almost) its own CTR |

**One-sentence summary (owner's):** smoothing is how we combine the initial belief (global CTR) with each category's real data; the less data a category has, the more it must lean on the initial belief.

## 5. Pitfalls
- $\alpha$ is counted in **impressions**, not percent. $\alpha = 100$ with global CTR 17% does not mean "17% prior weight"; it means 100 phantom impressions at 17%.
- One $\alpha$ for all columns is a compromise. `device_ip` (counts ~1–2) needs strong smoothing; `device_model` (top values ~30k) barely any. Tune per column, or upgrade to empirical Bayes. `TODO(owner)`: try $\alpha \in \{1, 10, 100\}$ per column in the notebook.
- The prior and all encodings come from **train only** — same leakage rule as the parent lesson §4.5.
- Smoothing fixes sampling noise, not drift: encodings still go stale.

## 6. Link to the real task
`document.md` ranks CPC ads by bid x pCTR. A rare category with raw CTR 100% and no smoothing predicts pCTR = 1.0 for near-unseen traffic and outbids everyone on no evidence. With smoothing it predicts ~6.9% (owner's example), close to the honest 5%. Same mechanism in production: a brand-new category starts exactly at the prior and earns trust as its count grows.

## 7. Takeaways
- Raw category CTR is only as trustworthy as its count; counts differ by orders of magnitude across categories.
- Additive smoothing = weighted average of raw CTR and global CTR, with weight $\text{count}/(\text{count} + \alpha)$; $\alpha$ acts like $\alpha$ phantom impressions at the prior.
- Bayesian reading: prior = Beta centered at global CTR, likelihood = observed clicks, posterior mean = the smoothed encoding.

## 8. Caveats
- All numbers in §2.1 and §4 are hand-computed (arithmetic checked; the standard-error figures are a rough rule of thumb, and the normal approximation is poor at $n = 2$).
- Global CTR = 5% is the owner's illustrative value; Avazu train CTR is ~17% (parent lesson).
- The Beta-Binomial derivation is from memory; verify against `category_encoders` docs or the "additive smoothing" / "beta-binomial" Wikipedia pages before relying on the distribution parameters.
