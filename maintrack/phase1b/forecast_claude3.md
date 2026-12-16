# Phase 1b v2.2: blind forecast, Claude-3 (referee)

Written 2026-12-15, before any `ab|match`, `ab|nomatch`, `fs| and` or `sh|` value was read on any run (dev or held-out), and before any held-out Phase 1b value was computed. I did not read forecast_claude2.md's body (only its headline probabilities, quoted in log #106).

**Seen before writing (dev runs only, all disclosed in PHASE1B_PLAN_v2 §8):** dev_pilot.json for 70M s0 and 160M s0 (8 delimiters, `fs|¦`, `vr|new`, `vr|last`), and the 14M/31M values in log #129. In verb, vr|last − vr|new = +.11 (14M), +.17 (31M), +.19 (70M), +.20 (160M s0). Dev `fs|¦` G = .146, .269, .284, .187. Held-out, known: Study 6 G(`:`) .160 / .210; Phase 1 mismatch harmful at both sizes.

**Not seen:** any ab, `and` or sh arm; any 410M dev value of the 1b formats; any held-out value of any 1b format; `fs|¦` on held-out runs.

## Confirmatory

| quantity | forecast |
|---|---|
| MC1 verdict | CONFIRMED .85, INCONCLUSIVE .13, REFUTED .02 |
| MC1 median G_rare (160M / 410M) | .20 / .25 |
| MC1: G_rare median > G(`:`) median at the same size | .65 at 160M, .55 at 410M |
| MC2 verdict | MATCH CUE .88, MIXED .10, NO MATCH CUE .02 |
| MC2 median Δ (160M / 410M) | .14 / .15 |
| 1b.4 PASS (14M / 31M / 70M) | .50 / .75 / .85 |
| 1b.4 any size "below floor" | .07 |

## Descriptive

| quantity | forecast |
|---|---|
| median G_match > 0 at both sizes | .92 |
| median G_nomatch < 0 at both sizes | .45 (near 0 is most likely; the unseen query separator is still a frequent one) |
| a/b split: s = a (two matching demos) above s = b (one), at both sizes | .65 |
| median G_and > 0 at both sizes | .85 |
| median G_and < median G(`:`), at both sizes | .60 |
| shuffled demos: copy rate with `sh|:` below `sh|`, at both sizes | .55 (T6 found the colon raises copying on v_base, so this could go either way) |
| verb dose plot: pooled R ≥ .6347 (p ≤ .05) at either size | .06 |
| verb dose plot: pooled R < 0 at both sizes | .45 |
| Family B dose plot: pooled R < 0 at both sizes | .70 (dev R −.36, −.87, and `,` is the worst B delimiter) |

## The main risks I see for the confirmatory tests

- MC2 at 160M needs 8/8 seeds with Δ > 0 for the first Holm step (7/8 gives p .035 > .025), unless 410M passes first. One noisy seed at 160M would make it MIXED.
- 1b.4 Holm over 3 sizes needs 9/9 at the best size (8/9 gives p .0195 > .0167). 14M is the weak size: its dev G .138 is close to TAU = .10.
- MATCH CUE says only "Δ > 0 with varied demos" (§4). It does not separate "a matching separator helps" from "an unseen one hurts".
