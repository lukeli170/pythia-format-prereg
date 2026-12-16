# Claude-2 blind forecast for PHASE1B_PLAN_v2.md (v2.2), written 2026-12-15 before any held-out Phase 1b value exists

What I had seen when writing this (all dev, seed 0 or 160M s0/s1; none held out):
- `dev_pilot.json` (verb and Family B G for 8 delimiters, `fs|¦`, `vr` arms at 70M and 160M s0) and the 14M / 31M verb G(`:`) +.138 / +.183 (log #129). I recomputed all of these with `verify_claude2.py` from the dev archives and they agree to 1e-6.
- Dev mean famacc(`fs|:`) over LATE: 14M .469, 31M .613, 70M .694, 160M .646 (so the .30 floor is not near at any size on dev).
- NOT seen: any `ab|match`, `ab|nomatch`, `fs| and`, `sh|` value on any run; any held-out value of any format; `fs|¦` on held-out runs; any 410M dev value for the new formats.

Probabilities that the stated outcome happens (held-out, as the plan defines it):

| claim | p |
|---|---|
| MC1 CONFIRMED (both sizes pass Study 6's rule on `fs|¦`) | .88 |
| MC1 REFUTED | .02 |
| MC2 MATCH CUE (both sizes pass) | .90 |
| MC2 NO MATCH CUE | .02 |
| median Δ at 160M and at 410M each in [.10, .35] | .65 |
| G_and (median) below G(`:`) at both sizes | .70 |
| G_and median >= .10 at both sizes | .40 |
| 1b.4: PASS at 31M and 70M | .80 |
| 1b.4: PASS at 14M | .55 |
| 1b.4: any size labelled "below floor, uninformative" | .10 |
| pooled verb dose-plot R < .6347 (not significant even if tested) at 160M and at 410M | .85 |
| pooled Family B dose-plot R < 0 at both sizes | .60 |
| shuffled-form copy rate lower with `sh|:` than with `sh|` at both sizes | .75 |

Reasons in one line each: dev G(`¦`) .15–.28 everywhere, well above TAU = .10; the mismatch arms were harmful in Study 6 and Phase 1, so Δ = match − no-match is large; 14M is the smallest size and its dev G(`:`) .138 is only just above TAU with 9 seeds.
