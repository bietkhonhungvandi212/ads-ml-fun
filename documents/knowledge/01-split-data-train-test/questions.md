# Questions to revisit: 01. Split data into train / validation / test

Status: open | tried | solved. Fill in "My answer" yourself before reading the lesson.

| # | Type | Question | Status | My answer |
|---|---|---|---|---|
| 1 | code | Sample 2% of rows from every day. Does each day's CTR match the `by_day` table? | open | |
| 2 | code | What share of 30 Oct `device_ip` values also appear in 21-28 Oct? And `device_id`, `site_id`, `app_id`? | open | |
| 3 | why | Why must the test set be used only once? What happens if you tune on it? | open | |
| 4 | what-if | What would you expect if you did a random 80/20 split instead? Predict the direction of the AUC change, then try it. | open | |
| 5 | code | CTR per hour of day: is there a daily pattern? Does it differ between weekdays and weekends? (21 Oct 2014 was a Tuesday, check it.) | open | |
| 6 | what-if | 22 Oct and 28 Oct have low CTR and high volume. What could cause it? Which data would you need to check? | open | |
| 7 | real-task | In `document.md`, events go to ClickHouse. How would you build the same time split from a ClickHouse table with an event timestamp? | open | |

## Stuck log
When you tried and failed: date, what you tried, what you think is wrong. Bring it to the next pairing session.
