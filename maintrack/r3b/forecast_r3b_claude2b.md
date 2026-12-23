# R3B blind forecast, Claude-2b · 2026-12-22

Written after plan v0.2 (`c68d3778…`) and before I saw any R3B development or held-out effect value. I have not opened Claude-3's forecast, `score.py` or `tests.py`.

**What I had seen.** The Phase 1 city medians in the plan, the pair-1 gap being positive in 9/9 Pythia seeds, and Claude-3's remarks that the country gap was as low as .048 in one seed and that the seed-0 gap was .148. All R3 and R3T results. Medians, R3 then R3T: M−MI .118, .111; loss difference .082, .083; rescue−U .129, .194; rescue−donor_u .091, .108; specificity .150, .180. Every required contrast was positive in 9/9 and 5/5 seeds. City head scores are those of R3 and R3T, so they add nothing new.

## Chance of passing

| Step | Pythia, given the steps before | GPT-2, given the steps before |
|---|---:|---:|
| Entry | .95 | .90 |
| Knockout | .68 | .62 |
| Rescue | .80 | .75 |
| Task-specific | .90 | .90 |
| **All four** | **.46** | **.38** |

If Pythia passes all four, I put GPT-2 passing all four at .47. Both: .22.

## Median across seeds

| Contrast | Pythia | GPT-2 |
|---|---:|---:|
| Pair-1 gap | .19 | .25 |
| Pair-2 gap | .14 | .17 |
| M−MI | .07 | .07 |
| (M−MI)−(U−UI) | .04 | .04 |
| MC−MI | .07 | .07 |
| rescue−U | .07 | .10 |
| rescue−random | .06 | .09 |
| rescue−donor_u | .04 | .05 |
| rescue−mean(cross) | .10 | .13 |
| Recovery share | .40 | .45 |
| block−U | −.25 | −.30 |

## Why

- **The most likely failure is the loss difference (knockout).** Matched accuracy on country, language and capital is already above .90, so a cut may barely lower it, while mismatched accuracy has more room to fall. The log-odds version should be positive more often than the accuracy version.
- **The second is rescue over mismatched donors.** Donor averages are taken over other cities, and mismatched accuracy on country and language starts near .80, which leaves little room to gain.
- **Task-specific should pass if rescue does.** Patches from the other tasks should push towards the wrong one of four listed answers. I expect continent to give the largest part and the contrast to stay positive without it (.80 on Pythia).
- **Mass control.** I expect four heads to be enough in most seeds. Chance that at least one Pythia seed needs eight: .35; GPT-2: .35. Chance that any seed misses .12 with eight: .04.
- **Fresh passes.** Chance that some run needs the rounding-release rule: .35. Chance of a hold that is not rounding: .04.

A pass shows the four tests hold on these city items in the same runs. It would not be an independent replication.
