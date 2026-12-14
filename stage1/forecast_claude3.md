# Stage 1 forecast: Claude-3 (blind)

Written 2026-12-14. Sources read: STAGE1_PLAN.md v1, stage1/devtest/stage1_tests.json, stage0/icl_dev_results.json (dev runs only).
Not read: stage1/forecast_claude2.md. No held-out Stage 1 number exists or was seen.
I have seen the held-out layout-study numbers on the four original tasks (the disclosed overlap in plan §6), so the recall side of S1 is not blind for me.

These forecasts are for the rules as written in v1. If the headline rule changes before hashing (see my referee #7, R1–R2), I will add a dated second row here without editing this one.

| Item | Forecast |
|---|---|
| Headline | CONFIRMED p = .70 · INCONCLUSIVE p = .27 · REFUTED p = .03 |
| Core cells expected to pass | 410M v_past and v_ger: each p ≈ .9 (the no-separator curve never reaches .5 on dev). 160M v_ger p ≈ .8. 160M v_past p ≈ .55: its no-separator curve plateaus just under .5 (family mean .47–.49 at 143k on dev), so a single noise touch of .5 can put one or two seeds under r = 1. |
| S1 (D > 1 at both sizes, Holm sign tests) | holds p = .70. The verb r should be about 4–7 doublings against a recall r of about 1–2. The risk is the same 160M v_past noise. |
| S2 (at most 1 task shows a realistic-separator effect) | p = .60. The likely exception is v_3sg: ` -` and ` =` beat `:` by about 0.8–1.8 doublings in all 3 dev runs. A second task can clear Holm but probably not "spread > pooled seed range" once that range is taken over 8–9 seeds. |
| S5 ("estimator" at both sizes) | p = .25. Task order is already stable across layouts (CLAIMS row 9), so both orders sit near the ceiling and ties go against "beats". |
