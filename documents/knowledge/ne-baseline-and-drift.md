# Log-loss, NE, baseline NE and drift (with numbers)

> Learning note for the Avazu / Facebook-paper practice. Numbers were computed by hand and some model results are made-up examples. Re-check them with your own code, and confirm the NE definition in the paper PDF: https://quinonero.net/Publications/predicting-clicks-facebook.pdf

## 0. Quick vocabulary

| Term | Meaning |
|---|---|
| `y` | True label of one impression: 1 = click, 0 = no click |
| `p_i` | Probability the model predicts for impression i |
| `p` | Average CTR of the **train** set (the constant baseline's prediction) |
| `q` | Real CTR of the day you are testing on |
| Actual CTR | Counted from the `click` column |
| Predicted CTR | Mean of the model's `p_i` |

## 1. Log-loss: the penalty per impression

Formula:

    LogLoss = -(1/N) * sum( y*ln(p_i) + (1-y)*ln(1-p_i) )

Only one term counts per row:
- click (y=1): penalty = -ln(p_i)
- no click (y=0): penalty = -ln(1-p_i)

| y | predicted p_i | penalty | Why |
|---|---|---|---|
| 1 | 0.9 | 0.105 | right and confident: small penalty |
| 1 | 0.1 | 2.303 | wrong and confident: big penalty |
| 0 | 0.2 | 0.223 | mostly right |
| 0 | 0.9 | 2.303 | wrong and confident: big penalty |

Why log: it punishes confident mistakes heavily, which forces the model to give honest probabilities. That matters because the ad system multiplies pCTR by the bid.

Implementation notes: clip p_i to [1e-15, 1-1e-15] to avoid ln(0); average per impression, not per day; check your own function against `sklearn.metrics.log_loss` in a test.

## 2. The baseline: the "dumbest" model

The constant baseline ignores every feature and always predicts `p`, the average train CTR.

In our data p = 0.17.
- Penalty for a click: -ln(0.17) = 1.772
- Penalty for a non-click: -ln(0.83) = 0.186

On the train set, 17% of rows are clicks:

    0.17 * 1.772 + 0.83 * 0.186 = 0.3012 + 0.1546 = 0.4559

This number is called the **entropy** of p:

    H(p) = -( p*ln(p) + (1-p)*ln(1-p) )

Same number, two names. Entropy measures uncertainty: if you cannot tell in advance whether an impression will be clicked, you lose about 0.4559 nats per impression on average.

Sanity checks: H(0.5) = 0.693 (maximum uncertainty), H(0.01) = 0.056 (very predictable). Imbalanced data has small log-loss, which is why raw log-loss cannot be compared across datasets.

## 3. NE (Normalized Entropy)

    NE = LogLoss of your model / H(p_train)

- The denominator is the score of the dumbest model on train: 0.4559 for p = 0.17.
- NE < 1 means better than always guessing p. Lower is better.
- It is normalised by difficulty, so it can be compared across days and datasets.

Example (the model log-loss is a made-up number): model log-loss = 0.390, so NE = 0.390 / 0.4559 = 0.856. The model loses about 14% less than the dumb baseline.

## 4. Baseline NE on train vs. on a test day

Train set: numerator and denominator are the same number, so baseline NE = 1.000 by construction. Use this as a unit test for your NE function: a constant predictor on train must give 1.0.

Test day: the baseline still predicts p = 0.17 (it cannot know tomorrow's CTR), but the real CTR is q. The denominator stays 0.4559.

| Day | Real CTR q | Baseline log-loss | Baseline NE |
|---|---|---|---|
| Same as train | 0.170 | 0.4559 | 1.000 |
| 28 Oct | 0.152 | 0.152*1.772 + 0.848*0.186 = 0.4273 | 0.4273 / 0.4559 = 0.937 |
| 26 Oct | 0.183 | 0.183*1.772 + 0.817*0.186 = 0.4765 | 0.4765 / 0.4559 = 1.045 |

Why below or above 1: entropy is largest at CTR 0.5. A day with CTR closer to 0.5 is harder to predict (NE above 1). A day with CTR farther from 0.5 is easier (NE below 1). A low NE for the baseline does NOT mean the baseline is good. It means the day is easy.

## 5. Why the denominator is fixed (train p), not that day's CTR

1. A fixed ruler makes days and models comparable. If the denominator changed daily, you could not tell whether NE moved because of the model or the ruler.
2. In production you do not know tomorrow's CTR. The only fair "dumb model" uses past data.
3. Using the test day's own CTR means using test labels. Example for 28 Oct: predict 0.152, log-loss = H(0.152) = 0.4262, NE = 0.4262 / 0.4262 = 1.000. This is always 1 and hides drift.

| Choice of p | 28 Oct | 26 Oct |
|---|---|---|
| p = train CTR (use this) | 0.937 | 1.045 |
| p = that day's CTR (uses test labels, do not use) | 1.000 | 1.000 |

## 6. Compare with the baseline of the same day

The "easy day" effect lowers both the baseline and the model. So never compare a model's NE to 1.0 alone.

28 Oct example (model log-loss 0.390 is made-up):
- Baseline NE = 0.937, model NE = 0.856, gain = 0.081.
- Comparing with 1.0 would claim a gain of 0.144, which overstates it. About 0.063 of it is just an easy day.

A cleaner relative measure divides by the same-day baseline log-loss:

    0.390 / 0.4273 = 0.913   (the model cuts log-loss by about 8.7% vs. the baseline of that day)

Report both: NE (paper standard) and the ratio to the same-day baseline (our own extra, not from the paper).

## 7. Calibration ratio and drift

    Calibration ratio = mean predicted CTR / actual CTR

- 1.0 means the average probability is right.
- Example: the model predicts 17% on average, but the day's real CTR is 15%. Ratio = 0.17 / 0.15 = 1.13: it over-predicts by about 13%.

Individual predictions do NOT have to sit near 17%. A good model can say 2% in one context and 60% in another. Only the average must match. If everything is about 17%, that is just the constant baseline.

**Drift**: the day's CTR or context mix differs from the training period. Avazu daily CTR ranges from about 15.2% to 18.3% (21-30 Oct 2014, from your notebook). So part of any test error can come from the data shifting, not from a bad model.

## 8. How to separate model error from shift error

| Check | What it tells you |
|---|---|
| Baseline on the same day | The constant model suffers the same shift. If your model is clearly better the same day, it learned something real. |
| Calibration ratio by slice (e.g. `banner_pos`, top `site_id`) | Same factor in every slice: day-level shift. Off only in some slices: likely a model problem there. This is a rule of thumb, not proof. |
| AUC | Measures ordering only, so it is less sensitive to a level shift. AUC stable but NE and calibration worse: ordering good, level off. |
| Several test days (28, 29, 30 Oct) | The day-to-day movement of the metrics is your noise floor. An improvement smaller than that is not trustworthy. |

Why it matters for the ads spec (`documents/document.md`): ranking uses pCTR x bid. A model with good AUC but a shifted level still ranks wrongly across ads and pricing models. This is why the paper discusses freshness (frequent retraining) and online learning.

## 9. Exercises (predict first, then compute)

1. Compute baseline NE for each day 21-30 Oct from your `by_day` table, with p = CTR of 21-28 Oct. Which day is highest, which lowest? Guess first.
2. Write `log_loss`, `entropy` and `ne` functions. Unit test: a constant predictor on train gives NE = 1.0.
3. After training LR, make a table: one row per test day (28, 29, 30 Oct), columns baseline NE, LR NE, ratio to same-day baseline, AUC, calibration ratio.
4. If the test day CTR is exactly 0.17, do NE and the same-day ratio agree? Explain why.

## 10. Caveats

- All arithmetic above was done by hand with rounding; verify with code.
- Model results (0.390, 0.856) are illustrative, not measured.
- The NE definition (denominator from the train background CTR) is from memory of the paper. Confirm in the PDF.
