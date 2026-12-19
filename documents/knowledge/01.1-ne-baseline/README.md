# 01.1. Log-loss, NE, baseline NE and drift

- **Status:** draft
- **Date:** 2026-12-15
- **Dataset / code:** Avazu, `notebooks/1_inspect_data.ipynb` (daily CTR table); NE functions not written yet
- **Related:** `01-split-data-train-test`; paper: https://quinonero.net/Publications/predicting-clicks-facebook.pdf; `documents/document.md` (eCPM = bid x pCTR)

## 1. Goal
Build a trustworthy ruler for the model: know what log-loss, NE and the calibration ratio say, and how to tell a bad model from a day that was simply different.

## 2. Concept

| Symbol | Meaning | Changes per row? |
|---|---|---|
| $y_i$ | True label of impression $i$: 1 click, 0 no click | Yes |
| $p_i$ | Probability the **model** predicts for impression $i$ | Yes |
| $p$ | Average CTR of the **train** set, one number | No |
| $q$ | Real CTR of the **test day**, one number per day | No |

**Log-loss** (average penalty per impression):

$$
\text{LogLoss} = -\frac{1}{N}\sum_{i=1}^{N}\Big[\,y_i \ln p_i + (1-y_i)\ln(1-p_i)\,\Big]
$$

A click costs $-\ln p_i$, a non-click costs $-\ln(1-p_i)$. Confident mistakes cost a lot (predict 0.1 for a click: 2.303; predict 0.9 for a click: 0.105).

**The constant baseline** is a model with one parameter, $p$:

$$
p = \frac{\text{clicks in train}}{\text{impressions in train}} = \text{mean of the click column on train}
$$

It ignores every feature and predicts $p$ for every impression, on train and on every test day. $p$ is computed from the train labels only, then frozen.

**Entropy** is the baseline's log-loss on **train**, where the real CTR also equals $p$:

$$
H(p) = -\big[\,p\ln p + (1-p)\ln(1-p)\,\big]
$$

For $p = 0.17$: $0.17 \times 1.772 + 0.83 \times 0.186 = 0.3012 + 0.1546 = 0.4559$.

**Cross-entropy** is the baseline's log-loss on a **test day**, where the real CTR is $q$ but the prediction is still $p$:

$$
\text{CrossEntropy}(q, p) = -\big[\,q\ln p + (1-q)\ln(1-p)\,\big]
$$

Same formula as entropy. Entropy is the special case $q = p$.

**NE (Normalized Entropy):**

$$
\text{NE} = \frac{\text{LogLoss}_{\text{model}}}{H(p_{\text{train}})}
$$

Below 1 is better than the baseline. Lower is better.

**Calibration ratio:** mean predicted CTR divided by actual CTR. 1.0 means the average probability is right.

$$
\text{Calibration} = \frac{\frac{1}{N}\sum_i p_i}{\frac{1}{N}\sum_i y_i}
$$

## 3. Why
- **Why divide by $H(p)$:** raw log-loss depends on how hard the dataset is (CTR 0.5% gives about 0.03, CTR 17% gives about 0.46). Dividing by the baseline's score makes values comparable across days and datasets.
- **Why baseline NE = 1 on train:** the baseline's log-loss on train is $H(p)$ and the denominator is also $H(p)$. It is divided by its own score, so NE = 1 by construction. This is a cheap unit test for your NE function.
- **Why the denominator is fixed (train $p$) and not the test day's CTR:**
  1. One fixed ruler makes days and models comparable.
  2. In production nobody knows tomorrow's CTR. The only fair "dumb model" uses past data.
  3. Using the test day's own CTR means using test labels. The baseline NE would be 1.000 every day, hiding drift.
- **Why fit $p$ on train only:** everything learned from data ($p$, encoders, hash statistics) is fit on train, frozen, then applied to validation and test. If $p$ included test labels, the baseline would peek at the answer, its test NE would be pulled toward 1, and every NE would shift because the denominator changes.
- **Why calibration matters:** the ranker multiplies pCTR by the bid. A model with good ordering but a wrong level still ranks ads wrongly.

## 4. Hands-on example

### 4.1 Toy example: train and one test day
Train: 10 impressions, 2 clicks, so $p = 2/10 = 0.2$. Test day: 10 impressions, 1 click, so $q = 0.1$. The baseline predicts 0.2 on both.

- Penalty for a click: $-\ln 0.2 = 1.609$. Penalty for a non-click: $-\ln 0.8 = 0.223$.
- On train: $0.2 \times 1.609 + 0.8 \times 0.223 = 0.500 = H(0.2)$, so NE = 1.000.
- On the test day, clicks are weighted by $q$ and non-clicks by $1-q$:
  - Clicks: $0.1 \times 1.609 = 0.161$
  - Non-clicks: $0.9 \times 0.223 = 0.201$
  - Baseline log-loss: $0.362$
  - Baseline NE: $0.362 / 0.500 \approx 0.72$

The baseline NE is below 1 although it learned nothing new. The test day is easier, because CTR 0.1 is farther from 0.5 than 0.2 is. Entropy is largest at CTR 0.5, so a low baseline NE means an easy day, not a good baseline.

### 4.2 Avazu numbers (p = 0.17, hand-calculated)

| Day | Real CTR q | Baseline log-loss | Baseline NE |
|---|---|---|---|
| Same as train | 0.170 | 0.4559 | 1.000 |
| 28 Oct | 0.152 | 0.152x1.772 + 0.848x0.186 = 0.4273 | 0.937 |
| 26 Oct | 0.183 | 0.183x1.772 + 0.817x0.186 = 0.4765 | 1.045 |

Using the test day's own CTR instead (do not do this): for 28 Oct, predict 0.152, log-loss $H(0.152) = 0.4262$, NE = 1.000.

### 4.3 Compare with the baseline of the same day
The "easy day" effect lowers both the baseline and the model, so never compare a model's NE to 1.0 alone. Model log-loss 0.390 on 28 Oct (made up):
- Model NE = 0.390 / 0.4559 = 0.856; baseline NE the same day = 0.937; gain = 0.081.
- Comparing with 1.0 would claim 0.144. About 0.063 of that is only an easy day.
- Relative measure: 0.390 / 0.4273 = 0.913, so log-loss is cut by about 8.7% versus the same-day baseline.

### 4.4 A second view: normalize by the test day's own entropy

$$
\text{NE}_{\text{day}} = \frac{\text{LogLoss}_{\text{model}}}{H(q)}
$$

This asks how much better the model is than a constant that already knew the day's CTR. Toy numbers: $p = 0.2$, $q = 0.1$, model log-loss on the test day 0.30 (made up).

| Measure | Denominator | Value |
|---|---|---|
| NE with train entropy | $H(0.2) = 0.500$ | 0.60 |
| NE with day entropy | $H(0.1) = 0.325$ | 0.92 |

The constant baseline gets $0.362 / 0.325 \approx 1.11$ with day entropy, above 1 because it predicted 0.2 when the real CTR was 0.1. Report both measures, plus the drift gap between $p$ and $q$. The train-entropy NE is the fixed ruler (paper style); the day-entropy NE removes day difficulty.

### 4.5 Calibration example
The model predicts 17% on average, the day's real CTR is 15%, so the ratio is 0.17 / 0.15 = 1.13 (over-predicts by about 13%). Individual predictions do not need to sit near 17%. A good model can say 2% in one context and 60% in another. Only the average must match.

### 4.6 Separating model error from shift error

| Check | What it tells you |
|---|---|
| Baseline on the same day | The constant model suffers the same shift. A clear gain over it means the model learned something. |
| Calibration ratio per slice (`banner_pos`, top `site_id`) | Same factor everywhere: day-level shift. Off in only some slices: probably the model. Rule of thumb, not proof. |
| AUC | Measures ordering only. AUC stable but NE and calibration worse: ordering fine, level off. |
| Several test days (28, 29, 30 Oct) | The day-to-day movement is the noise floor. A gain smaller than that is not trustworthy. |

### 4.7 My run
- **My prediction (before running):** (fill in)
- **Result with my own functions:** (fill in)
- **Was I right? What surprised me:** (fill in)

## 5. Pitfalls
- Clip $p_i$ to [1e-15, 1-1e-15] to avoid $\ln 0$.
- Average per impression, not from the daily CTR.
- Do not mix log bases between numerator and denominator.
- Computing the baseline with $p = q$ gives NE = 1 and is label leakage. The same goes for computing $p$ on all days including the test day.
- When computing the baseline on a test day, include both halves: the click part weighted by $q$ and the non-click part weighted by $1-q$.
- Unit tests that catch bugs: a constant predictor on train gives NE = 1.0; `cross_entropy(0.2, 0.2)` equals 0.500.

## 6. Link to the real task
`document.md` ranks CPC ads by bid x pCTR x 1000 and compares them with CPM and CPA ads. If pCTR is biased in one segment, it wins slots it should not. The paper's freshness and online-learning sections respond to exactly this drift.

## 7. Takeaways
- The baseline is a one-parameter model: $p$, the train CTR, fit on train only and frozen.
- Baseline NE is 1 on train by construction. On a test day it equals the cross-entropy $(q, p)$ divided by $H(p)$, so it shows drift and day difficulty, not model quality.
- Judge a model against the baseline of the same day, never against 1.0 alone.

## 8. Caveats
- All arithmetic is by hand and rounded. Verify with code.
- Model values (0.390, 0.856, 0.30) and the 10-impression toy data are illustrative, not measured.
- The NE definition (denominator from the train background CTR) is from memory of the paper. Confirm it in the PDF.
- The ratio to the same-day baseline and $\text{NE}_{\text{day}}$ are extra measures, not from the paper.
