# Questions to revisit: 02.1. Smoothing in target encoding

Status: open | tried | solved. Fill in "My answer" yourself. Do not look at the lesson first.

| # | Type | Question | Status | My answer |
|---|---|---|---|---|
| 1 | code | Pick 5 device_ip values with different counts in your sample. Compute raw CTR and smoothed encoding for α = 1, 10, 100. Which α moves rare values most, and common values least? | open | |
| 2 | code | For α = 100, at what count does the weight on own data $w = \text{count}/(\text{count}+\alpha)$ reach 50%? Verify by computing w for count = 50, 100, 200. | open | |
| 3 | why | Why is α measured in pseudo-impressions and not as a percentage? | open | |
| 4 | what-if | A category's raw CTR exactly equals the global CTR. What does smoothing do to its encoding, at any α? Show it algebraically. | open | |
| 5 | what-if | What would change if we smoothed toward the average CTR of the column's categories instead of the global CTR? When is that better? | open | |
| 6 | real-task | In `documents/document.md` the ranker multiplies pCTR by bid. Bid = 1000 VND: how much would the ranker overbid a 2/2 category at raw CTR 100% vs smoothed 6.86%? | open | |
| 7 | why | In the Beta-Binomial view, name the prior, the likelihood, and the posterior. Why is the posterior mean exactly the smoothed formula? | open | |

## Stuck log
When you tried and failed: date, what you tried, what you think is wrong. Bring this to the next pair-programming session.
