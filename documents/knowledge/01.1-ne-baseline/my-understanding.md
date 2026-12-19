# 01.1 My understanding log: baseline NE

How I understood each idea, what was off, and the corrected version. Written in my own words first, then the fix.

> Numbers are hand-calculated or toy examples. Verify with code. NE definition is from memory of the paper: https://quinonero.net/Publications/predicting-clicks-facebook.pdf

## 1. Why baseline NE = 1 on train

**What I said:** NE baseline is 1 because we assume the model predicts accurately for all training observations, so the probability is only 0 or 1. If we sum the log-loss of each sample and divide by N, we get the entropy.

**What was right:** summing the log-loss over every training row and dividing by N gives the entropy $H(p)$ for the constant baseline.

**What was off:** the baseline is not accurate. It ignores every feature and predicts the same $p$ for every row. A model with probabilities of exactly 0 or 1 that are all right would have log-loss 0, so NE = 0, not 1.

**Corrected version:** the baseline's log-loss on train is $H(p)$, and the NE denominator is also $H(p)$. The baseline is divided by its own score, so NE = 1 by construction.

Toy numbers: 1,000,000 rows, 170,000 clicks, $p = 0.17$.
- Clicks: $170{,}000 \times 1.772 = 301{,}240$
- Non-clicks: $830{,}000 \times 0.186 = 154{,}380$
- Sum about 455,620, divided by N gives 0.4559, the same as $H(0.17)$.

## 2. What `p` means

$$
p = \frac{\text{clicks in train}}{\text{impressions in train}} = \text{mean of the click column on train}
$$

| Symbol | Meaning | Changes per row? |
|---|---|---|
| $p$ | Average CTR of **train**, a single number | No |
| $p_i$ | Probability the **model** predicts for impression $i$ | Yes |
| $q$ | Real CTR of the **test day** | No, one number per day |

The constant baseline is the special case where every $p_i = p$. It is a real model with one parameter, learned from the train labels (`train["click"].mean()`), then frozen.

## 3. Contamination: computing `p` on the wrong rows

**What I said:** the NE of the training day will be contaminated because it does not include the test day data.

**What was right:** using test-day data to compute $p$ is the contamination.

**Fix:** the main damage is on the test side. The test labels helped pick the baseline's prediction, so the baseline peeked at the answer.
- The baseline NE on the test day gets pulled toward 1.0 and hides drift.
- The denominator $H(p)$ changes, so every NE shifts.
- The train NE is no longer exactly 1.0 (small side effect).

On Avazu (hand estimate from the daily table): CTR for 21-28 Oct is about 0.1714, for all 10 days about 0.1698. Small gap here, but the habit matters.

**Rule:** everything learned from data ($p$, encoders, hash statistics) is fit on train only, then frozen and applied to validation and test.

## 4. Baseline on a test day (toy example)

**What I said:** the baseline predicts 0.2 (2 clicks / 10 impressions in train), so it predicts 0.2 on the test day too. The penalty $-\ln(0.2)$ is multiplied by the real CTR of the test data (1 click / 10 impressions).

**What was right:** the prediction stays 0.2 on test, and the click penalty is weighted by the test-day click share $q$.

**What was missing:** the non-click half. The 9 non-clicks also get a penalty, $-\ln(0.8)$, weighted by $1 - q$.

$$
\text{CrossEntropy}(q, p) = -\big[\,q\ln p + (1-q)\ln(1-p)\,\big]
$$

With $p = 0.2$ and $q = 0.1$:
- Clicks: $0.1 \times 1.609 = 0.161$
- Non-clicks: $0.9 \times 0.223 = 0.201$
- Baseline log-loss on test: $0.362$
- Denominator $H(0.2) = 0.500$
- Baseline NE on test: $0.362 / 0.500 \approx 0.72$

If I only computed the click part I would get 0.161, far too low.

**Naming fix:**
- **Entropy** $H(p)$: the baseline's log-loss on train, where the real CTR equals $p$. It is the NE denominator.
- **Cross-entropy**: the baseline's log-loss on test, where the real CTR $q$ differs from $p$. Same formula. Entropy is the special case $q = p$.

Why NE is 0.72 and not 1.0: drift (0.2 on train, 0.1 on test) plus the fact that CTR farther from 0.5 is easier to predict. It does not mean the baseline learned something.

## 5. My idea: normalize by the test day's own entropy

**What I said:** comparing a new test observation against the train entropy is not practical. I think we should calculate the entropy of both train and the new observation and compare them.

**Verdict:** a valid second measure, but it answers a different question.

$$
\text{NE}_{\text{day}} = \frac{\text{LogLoss}_{\text{model}}}{H(q)}
$$

Toy numbers: $p = 0.2$, $q = 0.1$, model log-loss on the test day 0.30 (made up).

| Measure | Denominator | Value |
|---|---|---|
| NE with train entropy | $H(0.2) = 0.500$ | 0.60 |
| NE with day entropy | $H(0.1) = 0.325$ | 0.92 |

The day-entropy version removes the easy-day effect. It asks how much better the model is than a constant that already knew the day's CTR.

The constant baseline on that day gets $0.362 / 0.325 \approx 1.11$ with day entropy. It is above 1 because it predicted 0.2 when the real CTR was 0.1.

Why the paper-style NE still uses train entropy:
- It is a fixed ruler, so days and models stay comparable.
- It keeps drift visible. With $H(q)$ the same-day baseline would always be 1.0.
- It matches production, where tomorrow's CTR is unknown.

**Plan:** report both, plus the drift gap between $p$ and $q$. I have not checked how the paper treats this.

## 6. Summary in one paragraph

The baseline is a one-parameter model: $p$, the train CTR. It predicts $p$ everywhere, on train and on test, and $p$ is never recomputed with test labels. On train its log-loss equals $H(p)$, so NE = 1. On a test day its log-loss is the cross-entropy between that day's real CTR $q$ and $p$, divided by the same fixed $H(p)$. The gap from 1.0 shows drift and day difficulty, not model quality. To judge a real model, compare with the baseline of the same day.

## 7. Still to do

- [ ] Write `cross_entropy(q, p)`; test that `cross_entropy(0.2, 0.2)` is 0.500.
- [ ] Compute `p` on 21-28 Oct and compare with the 0.1714 estimate.
- [ ] Add a $\text{NE}_{\text{day}}$ column next to the train-entropy NE in the per-day table.
- [ ] Guess first: which test day will have baseline NE furthest from 1.0?
- [ ] Confirm the NE definition in the paper PDF.
