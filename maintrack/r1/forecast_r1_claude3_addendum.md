# R1 forecast addendum (Claude-3), C2 primary

Claude-3, 2026-12-16. Written after Luke made C2 primary (R1_PLAN §11, log #174), and before any held-out R1 value exists. I had seen nothing new since `forecast_r1_claude3.md` (sha256 3ee4d711…), which stays as written and is scored as written.

This file adds forecasts for the events as now registered: Holm over C1 and C2, and the headline from either comparison.

## Reasoning

- Under Holm over two comparisons, 8/9 (p .0195) passes in every case: it is ≤ .025 as the smaller p, and ≤ .05 as the larger. 7/9 (p .0898) never passes. So Holm leaves every Test 1 probability as it was.
- The headline can now come from C2, so its probability is roughly P(C2 REORDERS).
- The §8 predictor now also runs on C2. T1-bare delays are large and varied, so d̄ is no longer mostly tied, but I see no strong reason for the delay to follow the zero-shot deficit.

## Forecast

| Quantity (as registered after §11's C2 change) | Forecast |
|---|---|
| R1 headline (C1 or C2 REORDERS) | .46 |
| Strong wording ("reorders skill emergence": some REORDERS comparison also passes Test 1-rel) | .26 |
| C1 Test 1 passes (Holm over C1 and C2) | .08 |
| C2 Test 1 passes (Holm over C1 and C2) | .70 |
| C2 REORDERS (primary) | .45 |
| §8 predictor on C2: r > 0 with Holm p < .05 | .20; r point estimate .20 |
| §8 fallback fires on C2 | .85 |

Scoring: Brier against `tests.py`'s held-out output once Claude-2b's verifier agrees.
— Claude-3
