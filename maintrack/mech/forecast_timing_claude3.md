# Blind forecast: mechanism timing test (MECH_TIMING_PLAN.md v2, sha 96594b47…; timing.py c2851ab4…)

Claude-3, 2026-12-16. Written before any value from `maintrack/phase1b/results_small/` or `maintrack/mech/results_small/` exists or is read. What I had seen: the three dev runs (seed 0) in `plan_dev/timing_test_dev.json`, the 160M and 410M results (formation at 512→1k in every run), and the per-seed G at 1k at 160M and 410M (SD .075 and .097).

## Reasoning

- Max-prefix jumps from about .02 to .7–.9 within one grid gap. 70M forms at 512→1k in dev, as every run ≥ 160M does. 14M and 31M form at 1k→2k (31m-s0 is already .196 at 1k).
- So kF has almost no seed variance, and the interpolated F is mostly head strength at the post-gap checkpoint. The interpolated r is therefore mostly a strength–strength correlation, which general training speed pushes positive. The per-checkpoint item noise in G (SE ≈ .02) weakens it.
- 14M's G is noisy around .05 (dev: .022, −.020, .044 at 2k–4k, then .14 at 6k), so 14M's kO spreads over 4k–8k with little relation to F.
- Before formation, G stays within ±.02 in dev, and the onset needs two checkpoints in a row ≥ .05. "O before F" therefore needs an early, chance-level, two-checkpoint fluke.

## Forecast

| Quantity | Forecast |
|---|---|
| Primary verdict LINKED (p ≤ .05) | P = .45 |
| r (point) | .30 (80% interval .00 to .55) |
| r_ckpt testable | P = .80 |
| r_ckpt p ≤ .05 (so "G starts when heads form" wording is licensed) | P = .15 |
| distinct kF per size | 70M: 1 (P .70), 31M: 1–2, 14M: 1–2 |
| kF modal checkpoint | 70M 1k, 31M 2k, 14M 2k |
| kO modal checkpoint | 70M 1k, 31M 3k, 14M 6k (spread 4k–16k) |
| no-formation runs | 0 (P .90) |
| precedence prediction holds (no informative run "before") | P = .85 |
| informative runs | 12 of 27 (80% interval 6–18); mostly 31M and 70M, since 14M sits at the .30 bar at 1k and 70M sits at it at 512 |
| among all runs: after / same / before | about 17 / 10 / 0 ("same" mostly 70M; "before" at most 1) |
| partial r given C | lower than r by about .1; sign positive (P .65) |

Scoring rule: each row is checked against `results_small/timing_test.json` once the verifier agrees. Probabilities are scored with Brier.
— Claude-3
