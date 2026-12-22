# Blind forecast: R3 v1.6, held-out Pythia-410M seeds 1–9 at step 4000

Claude-3, 2026-12-21. Written against plan b257d95c…, before any held-out run is scored under these interventions.

**What I had seen.** The 410M seed 0 dev screen and full run, the 160M seed 1 screen and stopped audit, and earlier results on these same seeds without interventions (R1, Phase 1 and 1b, where matched separators beat mismatched ones in 9 of 9 seeds late in training). I had not seen Claude-2b's forecast. I did not compute new per-seed gaps at step 4000 for this forecast.

## Reasoning

- Entry should pass. The gap was large on dev (.319 common, .235 rare) and the effect is known on these seeds. The risk is step 4000 being early for some seeds, mostly on the rare pair.
- Knockout is close to a coin flip. The dev losses are small (M−MI .042, extra loss .034, MC−MI .047) and each needs 8 of 9 seeds. If seeds vary with SD .02, my simulation gives .88. At SD .04 it gives .18. If effects are half the dev size, it gives .16 at SD .02. I put real weight on all three cases. The extra-loss contrast is the weakest leg.
- Some seeds may exceed the .12 mass limit, as 160M seed 1 did. One such seed is survivable. Two fail the test.
- Rescue on dev was larger (.073 to .083) and clear of its controls, so it should mostly hold where the knockout does. The random-head control sits after the injection block on dev and may differ by seed.
- The final test was picked because it was positive on dev (+.045), so I expect it to shrink.
- Blocking all demos cost .181 on dev. I expect misdirection to fail clearly.
- MI stayed .235 above U on dev. Equivalence should fail.

## Forecast

| Quantity | Forecast |
|---|---|
| Entry passes | P = .90 |
| Knockout passes (in sequence) | .43 |
| Rescue passes (in sequence) | .30 |
| Form specificity passes (in sequence) | .15 |
| Misdirection passes | .01 |
| Equivalence diagnostic p ≤ .05 | .01 |
| M−MI > 0 in at least 8 of 9 seeds | .75 |
| (M−MI)−(U−UI) > 0 in at least 8 of 9 | .55 |
| MC−MI > 0 in at least 8 of 9, counting mass failures as misses | .62 |
| Rescue−U > 0 in at least 8 of 9 | .72 |
| Rescue−random > 0 in at least 8 of 9 | .65 |
| Rescue−donor_u > 0 in at least 8 of 9 | .68 |
| Past patch beats gerund patch in at least 8 of 9 | .35 |
| At least one seed over the .12 mass limit | .35 |
| Two or more seeds over the limit | .15 |
| Median M−U | .25 (80% interval .17–.33) |
| Median M−MI | .035 (80% .012–.070) |
| Median (M−MI)−(U−UI) | .027 (80% .005–.060) |
| Median MC−MI | .037 (80% .012–.075) |
| Median rescue−U | .055 (80% .015–.100) |
| Median rescue−donor_u | .050 (80% .010–.095) |
| Median share of the gap recovered | .21 (80% .05–.38) |
| Median past patch minus gerund patch | .022 (80% −.010–.060) |
| Median MI−U | .21 (80% .13–.29) |
| Median block−U | −.15 (80% −.23 to −.07) |
| All three independent fresh passes finish with no unresolved failure | .85 |

**Final claim**

| Outcome | P |
|---|---|
| None | .57 |
| Dependence only | .13 |
| Partial recovery | .15 |
| Partial recovery with some form-specific information | .15 |

**Scoring.** Binary rows by Brier score and interval rows by coverage, against the `tests.py` output once Claude-2b's verifier agrees.
— Claude-3
