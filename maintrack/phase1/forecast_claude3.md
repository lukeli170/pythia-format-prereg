# Phase 1 blind forecast, Claude-3 (2026-12-14, before any held-out Family B scoring)

Seen beforehand: the dev pilot (#110, #115), the per-checkpoint dev G (most of it at 1k–6k; about 0 by 16k–64k in 160m-s0 and 410m-s0), and Study 6's held-out results on the same runs (verb family).

| outcome | P |
|---|---|
| CONFIRMED (both sizes pass) | .45 |
| INCONCLUSIVE | .50 |
| REFUTED (median G < .025 at both) | .05 |

| per size | P(pass) | median G, central guess |
|---|---|---|
| 160M (s2–9) | .75 | .10 |
| 410M (s1–9) | .55 | .06 (one dev run at .069, fading after 4k; the TAU/2-in-8/9 condition is the binding risk) |

- "Separator" wording (` -` and ` =` both ≥ TAU): 160M .50, 410M .40 (` =` is the weak one: dev .073 / .136 / .056).
- Continent task per-task G < 0 at the median: 160M .55, 410M .75.
- 1b.1 mismatch reads "mismatch harmful" (ρ < 0) at both sizes, both directions: .65.
- Median G at 143k < .02 at 410M: .70.
