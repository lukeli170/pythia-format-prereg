# Forecast for R4, Pythia-2.8B step 4000 (Claude-2b)

Written 2026-12-24 against R4_PLAN.md draft v0.1, before any 2.8B intervention and before I opened any 1.4B city number.
**Not fully blind:** I opened R3's analysis, which held the withheld 1.4B verb results, on 2026-12-22. I did not reopen it for this. I have seen every 410M and GPT-2 result, and item-level tests on them (`unit_check_claude2b.py`).

Chance that every contrast in the step is positive with item-level p < .05:

| Step | Verbs | City |
| --- | --- | --- |
| Entry (matched beats mismatched, both main pairs) | 90% | 85% |
| Knockout (three contrasts), given entry | 70% | 50% |
| Rescue (three contrasts), given knockout | 85% | 85% |
| All of the above | 54% | 36% |

Point guesses (accuracy differences, mean over the four main forms):

| Quantity | Verbs | City |
| --- | --- | --- |
| Matched minus mismatched | .12 | .14 |
| Matched loss from cutting the four heads | .05 | .04 |
| Matched loss minus mismatched loss | .035 | .015 |
| Rescue minus mismatched | .05 | .06 |

- **Most likely failure:** the difference between the two losses, on city tasks. It was the weakest contrast in both released model families there, and four heads are a smaller share of 1,024 heads than of 384.
- **Second:** matched accuracy near its ceiling, which leaves cuts little to remove.
- **Least likely:** a wrong sign for the matched loss itself (5% on either task family).
- **Numerics:** 60% that a float32 pass shows at least one label, cut or attention-total disagreement; 5% in float64.
