# Questions to revisit: 01.1. Log-loss, NE, baseline NE and drift

Status: open | tried | solved. Fill in "My answer" yourself before reading the lesson.

| # | Type | Question | Status | My answer |
|---|---|---|---|---|
| 1 | code | Write `log_loss`, `entropy` and `ne`. Does a constant predictor on train give NE = 1.0? Does your `log_loss` match `sklearn.metrics.log_loss`? | open | |
| 2 | code | Using `by_day` and p = CTR of 21-28 Oct, compute baseline NE for each day. Guess the highest and lowest day first. | open | |
| 3 | why | If p = 0.5, what is the entropy? If p = 0.01, is it larger or smaller than 0.4559? Why does that make raw log-loss hard to compare across datasets? | open | |
| 4 | why | Why is baseline NE below 1 on a low-CTR day, even though the baseline learned nothing? | open | |
| 5 | what-if | If the test day CTR is exactly 0.17, do NE and the ratio to the same-day baseline agree? Why? | open | |
| 6 | code | After training LR, build a table with rows 28, 29, 30 Oct and columns baseline NE, LR NE, ratio to same-day baseline, AUC, calibration ratio. | open | |
| 7 | what-if | A model has AUC 0.75 but calibration ratio 1.3. Which of these matters more for ranking by bid x pCTR, and why? | open | |
| 8 | real-task | In `document.md` the v1 pCTR is the historical CTR per line item x placement. How would you build that baseline from Avazu (for example per `site_id`) and compare its NE with the LR? | open | |
| 9 | check | Open the paper PDF. Is NE defined with the train background CTR in the denominator, as written here? | open | |

## Stuck log
When you tried and failed: date, what you tried, what you think is wrong. Bring it to the next pairing session.
