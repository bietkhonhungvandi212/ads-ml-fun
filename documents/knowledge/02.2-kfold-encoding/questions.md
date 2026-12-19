# Questions to revisit: 02.2. K-fold target encoding (against leakage)

Status: open | tried | solved. Fill in "My answer" yourself. Do not look at the lesson first.

| # | Type | Question | Status | My answer |
|---|---|---|---|---|
| 1 | code | Run full-fit vs K-fold OOF encoding on the notebook sample. Predict first: which shows the bigger train−valid NE gap, and roughly how big? | open | |
| 2 | code | What fraction of device_ip rows in your sample have count ≤ 2? That fraction is how much of the column is exposed to the §2.1 leak. | open | |
| 3 | why | Show with numbers (count = 1, α = 1, prior = 0.17) why smoothing shrinks but does not remove leakage. | open | |
| 4 | what-if | What breaks if the encoder is fit on train + valid together? Which metrics move, and in which direction? | open | |
| 5 | what-if | K = n_rows (leave-one-out): what leaks for tiny categories, and why does keeping the +α smoothing make it safe? | open | |
| 6 | real-task | In `documents/document.md`, a leaky pCTR feature passed validation. What happens to bid ranking and spend in production? | open | |
| 7 | code | A category has 900 of its 1000 rows in fold 1 (α = 100, prior 5%, true CTR 20%). Compute the OOF encoding its rows get in fold 1 vs the other folds. Is this bias or variance? | open | |

## Stuck log
When you tried and failed: date, what you tried, what you think is wrong. Bring this to the next pair-programming session.
