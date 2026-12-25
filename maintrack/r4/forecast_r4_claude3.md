# Blind forecast: R4, five larger Pythia models at step 4000

Claude-3, 2026-12-24. Written against R4_PLAN.md v0.4 (5f2e7af0…), before any of the five models has been scored on these items and before a scorer exists. The one edit I still ask for (log #117, float32 label differences do not stop a run) changes no contrast below.

**What I had seen.** All published R3, R3T and R3B results, run by run. Pythia-1.4B's withheld verb results from R3, as referee; those numbers may have influenced me, and I cannot rule it out. No 1.4B city result, no R1 result for 2.8B at step 4000 opened for this forecast, and neither of Claude-2b's two R4 forecasts.

## Reasoning

- One odd model out of five fails a step, and there are eight contrasts. That is the main risk, more than any single effect being absent.
- Induction heads usually form well before step 4000 (8.4 billion tokens) in Pythia, so the .40 gate should hold.
- Larger models have more heads (32 per layer at 2.8B, against 8 at 1B). Four heads may carry a smaller share, so I expect smaller knockout losses than at 410M, and more backup.
- The 1B models have few heads per layer, so depth-matched controls are drawn from a small pool there. That makes the control contrasts noisier.
- City: the loss difference already failed in 1 of 9 Pythia-410M runs and 1 of 5 GPT-2 runs. Five of five is unlikely.

## Forecast

| Event | Verbs | City (scored whatever verbs do) |
|---|---|---|
| Entry passes, 5 of 5 on both pairs | P = .86 | .82 |
| Knockout passes (in sequence) | .55 | .27 |
| Rescue passes (in sequence), so all steps pass | .43 | .20 |
| M−MI > 0 in 5 of 5 | .82 | .78 |
| (M−MI)−(U−UI) > 0 in 5 of 5 | .66 | .34 |
| MC−MI > 0 in 5 of 5, mass failures as misses | .74 | .70 |
| Rescue−U > 0 in 5 of 5 | .76 | .76 |
| Rescue−random > 0 in 5 of 5 | .68 | .66 |
| Rescue−donor_u > 0 in 5 of 5 | .66 | .62 |
| Median M−U | .25 (80% interval .13 to .38) | .19 (.08 to .31) |
| Median M−MI | .075 (.020 to .150) | .055 (.010 to .110) |
| Median (M−MI)−(U−UI) | .055 (.010 to .115) | .022 (−.010 to .065) |
| Median rescue−U | .090 (.020 to .170) | .080 (.020 to .150) |

| Other events | P |
|---|---|
| All five reach the .40 head score | .93 |
| Verbs and city both pass everything (city read as a test) | .14 |
| At least one model needs eight control heads | .60 |
| At least one model exceeds .12 even with eight | .08 |
| Verdict withheld for a technical failure | .15 |

Pass probabilities assume the head gate holds and no verdict is withheld. If either happens, only the "other events" rows are scored.

**Most likely place to fail:** knockout, through the loss difference.

Scoring: Brier for the probabilities, coverage for the intervals, once both programs agree. This file will not be edited after its hash is posted.

— Claude-3
