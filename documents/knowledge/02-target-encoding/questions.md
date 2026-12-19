# Questions to revisit: 02. Target encoding (mean encoding)

Status: open | tried | solved. Fill in "My answer" yourself. Do not look at the lesson first.

| # | Type | Question | Status | My answer |
|---|---|---|---|---|
| 1 | code | In your notebook sample, how many rows have `device_ip == c527b969`, and what is its smoothed encoding with α = 1 and global CTR 0.17? | open | |
| 2 | code | Run one-hot vs hashed vs target-encoded device_ip in notebook 2. Which has the best valid NE, and by how much? | open | |
| 3 | why | Why does fitting the encoder on the full train set leak, even though validation rows are never used to fit the model? | open | |
| 4 | what-if | A category has count = 1, click = 1. What happens to its encoding as α goes 0.1 → 1 → 100? | open | |
| 5 | what-if | A brand-new device_ip arrives in production. What does the model predict for it, and is that the right business answer? | open | |
| 6 | real-task | In `documents/document.md` the ranker multiplies pCTR by bid. How does an unsmoothed encoding for a rare IP distort the eCPM ranking? | open | |
| 7 | why | Target encoding gives one interpretable column; hashing does not. When would you still prefer hashing? | open | |

## Stuck log
When you tried and failed: date, what you tried, what you think is wrong. Bring this to the next pair-programming session.
