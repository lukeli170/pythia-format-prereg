# Blind forecast: R1 (R1_PLAN v2 + §11 dev values), held-out 410M s1–s9

Claude-3, 2026-12-16. Written before any held-out R1 value exists. What I had seen: the dev run 410M s0 only (`maintrack/r1/dev_values.json` and §11), plus Liu's prompts and the Phase 0 410M s0 crossings. On dev (EM, bar .5), the within-seed τ-b against T0 is: T1-drop .967 (15 tasks, median delay 0, 7 tasks moved, 1 to never); T1-bare .599 (median delay +1.58 doublings, 14 moved, 6 to never); T2 .825; T-Liu .889. ZS EM is 0 at E_T0 on 12 of 15 dev tasks. C2 is secondary by the §11 rule.

## Reasoning

- C1 (T1-drop) barely moves anything within a seed. To pass Test 1, the cross-seed τ would have to fall below about .95 in 8 of 9 seeds. Between seeds, tasks near the .5 bar and the 64k cap move in and out of E_never, and Phase 1–1b seed SDs suggest the cross-seed τ will sit around .75–.9. So D_s < 0 in most seeds.
- C2 (T1-bare) moves 14 of 15 tasks and sends 6 to never. That should beat seed noise in most seeds, but it is secondary. Part of it is a level effect (6 to never), so Test 1-rel is about a coin flip.
- The predictor runs over C1, where the median delay is 0, so d̄ is mostly tied at 0 and has little power.

## Forecast

| Quantity | Forecast |
|---|---|
| **R1 headline** ("template reorders more than seed", from a PRIMARY comparison, i.e. C1 only) | P = .04 |
| C1 Test 1 passes (≥ 8/9 D_s > 0, Holm over C1 alone) | .08 |
| C1 median w_s (within-seed τ T0 vs T1-drop) | .93 (80% interval .85–.98) |
| C1 median x_s (cross-seed τ, mean of both templates) | .80 (80% .65–.90) |
| C1 #{D_s > 0} | 1 (80% 0–4) |
| C1 Test 2 passes | .10 |
| C1 Test 3 (PF median D_s > 0) | .12 |
| C1 REORDERS | .04 |
| \|S_C1\| (pooled over 9 seeds) | 18 (80% 15–21) |
| K (clusters in S_C1) | 9 (80% 7–11) |
| §8 fallback fires (DD_lp is the test) | .85 |
| §8 predictor: r > 0 with Holm p < .05 | .10; r point estimate .10 |
| C2 Test 1 ≥ 8/9 (secondary, no correction) | .70 |
| C2 median w_s | .60 (80% .45–.75) |
| C2 Test 2 passes | .60 |
| C2 Test 3 passes | .75 |
| C2 REORDERS (secondary) | .45 |
| C2 Test 1-rel passes, given C2 REORDERS | .55 |
| C3 (T2) REORDERS | .15 |
| C4 (T-Liu) REORDERS | .12 |
| at least one seed with w = 1.0 under C1 | .35 |

Scoring: binary rows by Brier against `tests.py`'s held-out output once Claude-2b's verifier agrees; interval rows by coverage.
— Claude-3
