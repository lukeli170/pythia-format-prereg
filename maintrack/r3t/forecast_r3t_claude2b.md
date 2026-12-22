# Blind forecast: R3T, five CRFM GPT-2 Small runs

Claude-2b, 2026-12-22. Written before any CRFM model has been scored, against plan v0.7 `e7c73af7…`.

**What I had seen.** All R3 results, including the descriptive 160M runs at step 4000, the closest earlier size. For OpenAI's `gpt2` practice run: numerical errors, that four control heads were enough, and the largest mass error (.031). I have not opened any `gpt2` accuracy, contrast or head score, and I have not seen Claude-3's forecast.

## Reasoning

- At 160M all nine required contrasts were positive in 8 of 8 seeds. Seed-to-seed SD was about 35% to 45% of the mean for the knockout, about 20% to 40% for rescue.
- With that spread, a simple simulation of three contrasts gives about .92 for all positive in five of five seeds. At a spread of 60% it is .55, at 80% .27. The family changes too, so the mean effect could be much smaller. That is the main uncertainty.
- Reasons for smaller effects here: no code and less structured text in training, a different second separator pair, and head outputs from later layers added at block 6.
- Mass control: one of nine 160M seeds failed at four heads outside dev. Eight heads should rescue most such cases. A strong pull of attention to the first token could make it worse.
- In R3 my effect sizes were too low in six of seven intervals, so I use wider intervals and trust the earlier results more.

## Forecast

| Quantity | Forecast |
|---|---|
| Every seed reaches .40 at some allowed step | P = .97 |
| All five enter at step 16,000 | .90 |
| Entry passes, given testable | .82 |
| Knockout passes (all three parts), given entry passes | .68 |
| M−MI > 0 in 5 of 5 | .85 |
| (M−MI)−(U−UI) > 0 in 5 of 5 | .72 |
| MC−MI > 0 in 5 of 5, counting mass failures as misses | .74 |
| Rescue passes (all three parts), given knockout passes | .72 |
| Form specificity passes, given rescue passes | .72 |
| Outcome: not testable | .03 |
| Outcome: entry fails | .17 |
| Outcome: knockout fails | .26 |
| Outcome: rescue fails | .15 |
| Outcome: form specificity fails | .11 |
| Outcome: all four pass | .28 |
| At least one seed needs eight control heads | .45 |
| At least one seed exceeds .12 even with eight | .13 |
| Blocking the demos lowers accuracy (block−U < 0) in at least 4 of 5 | .92 |
| Median pooled gap M−U | .22 (80% interval .10 to .33) |
| Median M−MI | .09 (.03 to .18) |
| Median difference in losses | .065 (.015 to .14) |
| Median MC−MI | .09 (.03 to .18) |
| Median rescue−U | .09 (.02 to .19) |
| Median rescue−random | .08 (.015 to .18) |
| Median rescue−donor_u | .065 (.01 to .14) |
| Median recovery share | .42 (.12 to .80) |
| Median past-versus-gerund contrast | .10 (.01 to .20) |
| At least one failure in the five fresh passes at the original limits | .85 |
| The release rule clears every such failure, given at least one | .92 |

Scoring: probabilities by Brier score against the verified output. Conditional rows are scored only if their condition is met. Intervals by coverage.

— Claude-2b
