# 01. Split data into train / validation / test

- **Status:** draft (inspection done, split code not written yet)
- **Date:** 2026-12-13
- **Dataset / code:** Avazu `train.gz`, `notebooks/1_inspect_data.ipynb`
- **Related:** next lesson `01.1-ne-baseline`; `documents/document.md` (decision latency, freshness, ranking by pCTR x bid)

## 1. Goal
Decide how to cut the data so the test score tells us how the model will behave on **future** traffic, not on traffic it has already seen.

## 2. Concept
Three common ways to split:

| Split | How | When to use |
|---|---|---|
| Random | Shuffle rows, take 80/20 | Data with no time order and independent rows |
| Grouped | Keep all rows of one user / impression together | No timestamp, but rows of one entity are related (FairJob) |
| Time-based | Train on the past, test on the future | Logs with a timestamp (Avazu). This is what production does. |

For Avazu we use time-based:
- Train: 21-28 Oct 2014
- Validation: 29 Oct (choose models, tune settings)
- Test: 30 Oct (touch once, at the very end)

## 3. Why
- Production predicts tomorrow from yesterday. A random split lets the model see the same hours and same sessions in train and test, so the score is too optimistic.
- Validation and test are separate so that tuning on validation does not leak into the final number.
- A time split exposes **drift**: daily CTR changes, and the model has to cope with that.

## 4. Hands-on example
- **My prediction (before running):** (fill in, e.g. how many days, overall CTR)
- **What I ran:** `1_inspect_data.ipynb`: read `hour` and `click` in chunks of 2M rows, aggregate per hour, then per day.
- **Result (from the notebook output):**

| Day | Rows | CTR |
|---|---|---|
| 21 Oct | 4,122,995 | 0.1742 |
| 22 Oct | 5,337,126 | 0.1572 |
| 23 Oct | 3,870,752 | 0.1822 |
| 24 Oct | 3,335,302 | 0.1747 |
| 25 Oct | 3,363,122 | 0.1824 |
| 26 Oct | 3,835,892 | 0.1830 |
| 27 Oct | 3,225,010 | 0.1816 |
| 28 Oct | 5,287,222 | 0.1522 |
| 29 Oct | 3,832,608 | 0.1566 |
| 30 Oct | 4,218,938 | 0.1693 |

- Total: 40,428,967 impressions, 10 complete days.
- Train CTR (21-28 Oct), counted by hand from the table: about 0.171. Verify with code.
- **Was I right? What surprised me:** (fill in)

Other facts from the notebook:
- The first 100k rows are a single hour (21 Oct 00:00), so the 100k sample is **not representative**: its cardinalities understate the real ones.
- Click rate in that sample is 0.1749.

## 5. Pitfalls
- `nrows=...` takes only the earliest rows. Sample from every day instead (for example `chunk.sample(frac=0.02)` per chunk).
- Daily CTR moves between 15.2% and 18.3%. Part of the test error will come from drift, not from the model (see lesson 01.1).
- High-cardinality IDs such as `device_ip` may repeat between train and test, or not at all. Check the overlap before trusting a gain from them.
- Do not fit encoders, hash-based statistics or target statistics on validation or test rows.
- Do not pick the split after seeing which one gives the best score.

## 6. Link to the real task
The ads system in `documents/document.md` retrains on past events and serves future traffic. A time split is the offline version of that. Testing on several consecutive days later shows how fast the model goes stale (the freshness idea in the Facebook paper).

## 7. Takeaways
- If the data has a timestamp, split by time.
- Keep a validation set for decisions and a test set for one final look.
- A split is part of the model's evidence: write it down and never change it between experiments.

## 8. Caveats
- Table numbers are copied from the owner's notebook output. The train CTR of about 0.171 is my hand calculation.
- The 21-28 / 29 / 30 cut is a proposal, not yet implemented.
- Avazu has no user ID, so grouped leakage by user cannot be checked directly.
