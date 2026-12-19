# MVP: reproduce "Practical Lessons from Predicting Clicks on Ads at Facebook" (He et al., 2014)

> Learning project. Written from memory of the paper; verify numbers (tree counts, NE gains, learning-rate results) against the PDF: https://quinonero.net/Publications/predicting-clicks-facebook.pdf
> Follows `AGENTS.md`: the owner writes the code, the agent guides.

## 1. Goal

Build a small, honest reproduction of the paper's core ideas on **Avazu**, so the owner learns the CTR-modelling workflow needed for `documents/document.md` (pCTR / pApply feeding eCPM ranking).

## 2. MVP scope (must have)

| # | Deliverable | Done when |
|---|---|---|
| 1 | Avazu sample loaded, **time-based split** | Date range of train/test printed and checked; no overlap |
| 2 | **NE** and **calibration ratio** implemented by hand | Unit test passes on a toy example; average-CTR baseline NE is as predicted before running |
| 3 | Baseline: logistic regression on hashed/one-hot features | NE, log-loss, AUC, calibration reported on the test day |
| 4 | **GBDT -> leaf indices -> LR** hybrid | Compared with LR-only and GBDT-only on the same split |
| 5 | Experiment log | Every run has date, change, metrics, conclusion |

The MVP is done when deliverables 1-5 exist and a short note answers: **why feed tree leaves into a linear model instead of using the trees alone?**

## 3. Out of scope for the MVP (stretch)

- Negative downsampling + recalibration
- Historical vs contextual feature comparison
- Data freshness curve (NE vs model age)
- Online learning (SGD, per-coordinate learning rate); Bayesian online probit regression
- Serving, Go export, latency tests

## 4. Plan

### Phase 0: Foundations (2-3 days)
- Read the paper twice; write a half-page summary in your own words.
- Study logistic regression + log-loss, gradient boosting, high-cardinality encoding.

### Phase 1: Baseline (about 1 week)
- Check the date range and label rate; time split (last day = test).
- Implement NE and calibration ratio yourself.
- **Predict first:** what NE does a constant average-CTR model get?
- Train the LR baseline.

### Phase 2: Hybrid model (about 1 week)
- Train a GBDT (LightGBM or XGBoost) and extract per-tree leaf indices (`pred_leaf`; check the docs).
- One-hot the leaves, train LR on top.
- Compare 4 models: LR on raw features, GBDT only, GBDT + LR, LR on hashed features.
- Sweep tree count and depth; does the gain flatten?
- Pitfall to think about: fit trees on one data slice and LR on a later one. Why?

## 5. Stretch phases (after the MVP)

- **Phase 3, data experiments:** negative downsampling with a calibration correction you derive yourself; historical CTR features without future leakage; feature importance and drop tests.
- **Phase 4, freshness and online learning:** train on days 1-3, test on days 4, 5, 6, and plot NE vs model age; SGD LR one example at a time, then a per-coordinate learning rate.
- **Phase 5, link to the real task:** map NE/calibration (pCTR x bid in eCPM), freshness (retraining schedule) and delayed labels (pApply via `ad_click_id`) to `document.md`. Check whether GBDT + LR fits the 50 ms p99 decide budget in the Go `delivery` mode.

## 6. Metrics

NE, calibration ratio (mean predicted CTR / actual CTR), log-loss, AUC. Report all four; AUC alone is not enough because scores are multiplied by bids.

## 7. Working habits

- One change per experiment; fixed seeds; saved configs.
- Look at the data first: shape, nulls, label rate, cardinality, leakage.
- Write a short note after each phase on what surprised you.

## 8. Prerequisites and risks

| Item | Status / mitigation |
|---|---|
| Avazu download | Blocked until the Kaggle competition rules are accepted (403 otherwise); token saved in `~/.kaggle/access_token` |
| Memory | Sample 1-5M rows first; the full file is about 6 GB uncompressed |
| Sample bias | `nrows` takes the earliest rows, so check the date range covers enough days for a time split |
| Paper numbers | Unverified; confirm in the PDF before comparing |
| Avazu vs Facebook data | Different features and scale; expect different absolute numbers, compare trends |

## 9. Resources (names only, not verified)

- Google, "Ad Click Prediction: a View from the Trenches"
- LightGBM / XGBoost docs on leaf-index output
- FuxiCTR / BARS benchmarks, for reference numbers after you build your own

## 10. Next step

After accepting the Avazu rules and downloading the data: write the NE function from the paper's formula and write down your predicted average-CTR baseline value before running it.
