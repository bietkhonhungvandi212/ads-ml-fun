# My understanding log: smoothing in target encoding

How I understood the idea, in my own words, then what was off and the corrected version.

> Numbers are hand-calculated. Verify with code. See also `02-target-encoding` (parent lesson).

## 1. Why raw CTR cannot be trusted (my words)

The amount of impressions and targets for each feature compared to other features can be larger or smaller very much. Example:

- Feature A: 2 clicks / 2 impressions → CTR = 100%
- Feature B: 1000 clicks / 10000 impressions → CTR = 10%

We cannot believe the CTR of A. So we must add additive smoothing to each encoding of each categorical feature and pull it down toward the global CTR.

**Agent check:** right. The correction below is about the Bayesian naming, not this conclusion.

## 2. My Bayesian explanation (my words)

If we see it from the Bayesian view we have 2 fields: prior probability and likelihood. The prior is the probability we saw, which is the global CTR, and the likelihood is the probability of the specific feature. Bayes asks us: do we believe this CTR likelihood or not? If not, it pulls down to the prior probability.

**What was right:** data volume decides trust; not enough belief → pulled toward the prior. That is exactly what the formula does.

**What was off (naming):** the "likelihood" is not the feature's CTR. In the Beta-Binomial model:
- prior = a Beta distribution centered at the global CTR, with strength α (pseudo-counts);
- likelihood = the observed clicks of that category (the data);
- the raw feature CTR = the maximum-likelihood **estimate** computed from that likelihood;
- the smoothed formula = the **posterior mean**.

The intuition survives: same pull, same dependence on count.

## 3. My worked example (hand-computed)

Global CTR = 5%, α = 100.

### Case 1: new category, 2 impressions, 2 clicks

Raw CTR = 100%.

$$
\frac{2 + 100 \times 0.05}{2 + 100} = \frac{2 + 5}{102} \approx 6.86\%
$$

Explanation: "I have only seen this 2 times, not enough to believe. Still leaning on the prior of 5%."

### Case 2: old category, 10000 impressions, 600 clicks

Raw CTR = 6%.

$$
\frac{600 + 100 \times 0.05}{10000 + 100} = \frac{600 + 5}{10100} \approx 5.99\%
$$

Explanation: "a lot of data already, the prior almost has no influence. Trust the real data."

**Agent check:** both computations correct. Extra view — the same cases as a weighted average, weight $w = \text{count}/(\text{count} + \alpha)$ on own data:
- Case 1: $w = 2/102 \approx 2\%$ → encoding = $0.02 \times 100\% + 0.98 \times 5\% = 6.86\%$
- Case 2: $w = 10000/10100 \approx 99\%$ → encoding = $0.99 \times 6\% + 0.01 \times 5\% \approx 5.99\%$

So the trust in own data is decided by count vs α alone; α = 100 means "100 phantom impressions at the global CTR", and $w = 50\%$ exactly when count = α = 100.

## 4. Summary in one sentence (my words)

Smoothing is the way to combine the initial belief (global CTR) with the real data of each category. The less data a category has, the more it must lean on the initial belief.

## 5. My case table

| Category | Enough data? | Result after smoothing |
|---|---|---|
| Little data (case 1) | No | pulled strongly toward global CTR |
| Much data (case 2) | Yes | keeps almost its own CTR |

Exactly the meaning of Bayesian smoothing: less data → believe the prior (global CTR) more; more data → believe the category's real data more.

## 6. Still to do

- [ ] Answer `questions.md` of this lesson, prediction first.
- [ ] In the notebook, compare α = 1, 10, 100 on device_ip and device_model (they need different α).
- [ ] Verify the Beta-Binomial parameters against a reference (see caveats in README §8).
