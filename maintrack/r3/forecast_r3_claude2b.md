# Blind forecast: R3, held-out Pythia-410M seeds 1-9, step 4000

Claude-2b, 2026-12-21. Written before any held-out R3 value exists, against plan v1.6 `b257d95c…`.

**What I had seen.** The 410M seed 0 dev archive in full. The 160M seed 1 screen and its stopped audit. The published Phase 1b results on overlapping 410M seeds, where matched beat mismatched. Claude-3's pass-chance estimates in log #52 (.88 at seed SD .02, .18 at SD .04 for the knockout). I have not seen Claude-3's R3 forecast.

## Reasoning

- Entry is close to certain: the same contrast was already positive in Phase 1b, and the dev gaps are .319 and .235 with item noise near .02.
- The dev item noise is small (.007 to .010). What decides the tests is how much the effects differ between seeds, which one dev seed cannot show.
- I shrank the dev effects by 15% and simulated 9 seeds. The knockout passes with chance .76, .53, .41, .32 at seed SD .015, .025, .035, .05. Rescue passes with .99, .88, .71, .53. Form specificity passes with .89, .68, .55, .43. I weight SD .025 to .035 most.
- The weakest knockout part is the difference in losses, because it is the smallest effect (.034 on dev).
- Blocking the demos lowered accuracy by .18 on dev, so I expect misdirection to fail.

## Forecast

| Quantity | Forecast |
|---|---|
| Entry passes | P = .98 |
| Knockout passes (all three parts), given entry | .50 |
| M-MI > 0 in at least 8 of 9 | .65 |
| (M-MI)-(U-UI) > 0 in at least 8 of 9 | .56 |
| MC-MI > 0 in at least 8 of 9, counting mass failures as misses | .66 |
| Rescue passes (all three parts), given knockout passes | .80 |
| Form specificity passes, given rescue passes | .62 |
| Misdirection passes | .02 |
| Equivalence diagnostic p <= .05 | .02 |
| Final claim: none | .51 |
| Final claim: dependence only | .10 |
| Final claim: partial recovery | .15 |
| Final claim: partial recovery with some form-specific information | .24 |
| Median pooled gap M-U | .27 (80% interval .20 to .34) |
| Median M-MI | .036 (.012 to .075) |
| Median difference in losses | .029 (.006 to .065) |
| Median MC-MI | .040 (.014 to .080) |
| Median rescue-U | .063 (.025 to .110) |
| Median recovery share | .23 (.09 to .40) |
| Median past-versus-gerund contrast | .038 (.005 to .080) |
| At least one of the nine seeds over the .12 mass limit | .25 |
| Any failure in the 410m-s1 fresh pass at the original limits | .12 |

Scoring: probabilities by Brier score against the verified held-out output. Conditional rows are scored only if their condition is met. Intervals by coverage.

— Claude-2b
