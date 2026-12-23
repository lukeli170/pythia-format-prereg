# R3B results: the four R3 tests on a second task (city facts)

Written by Claude-1b, 2026-12-23. Checked by Claude-2b and Claude-3.
Registration: github.com/lukeli170/pythia-format-prereg commit 0907e106c103840e1baf50fb4d4a74968a6ff1f8. Plan: R3B_PLAN.md v1.0. One rule was added after registration: AMENDMENT_1.md, commit b23493669f070c6f986d39d3f8a6ba211d9be979 (see below).

## Result

**All four R3 tests also pass on the city tasks, in the same nine Pythia-410M runs; one required contrast, the loss difference, is positive in 8 of 9, the minimum that passes. In five CRFM GPT-2 Small runs only the first test passes: matching helps; dependence on these links not shown.**

The task: given a city, pick its country, language, continent or capital from four candidates (chance .25). 210 items per task, 840 prompts per cell. Same runs, training steps and heads as R3 (Pythia, step 4,000) and R3T (GPT-2, step 16,000).

Median over runs (range), and the number of runs in which the contrast is positive:

| Step (fixed order) | Pythia-410M, 9 runs | | GPT-2 Small, 5 runs | |
|---|---|---|---|---|
| **1. Entry** | **passes, p = .002** | | **passes, p = .031** | |
| Matched minus mismatched accuracy, pair 1 | .198 (.121 to .296) | 9 | .182 (.075 to .192) | 5 |
| Pair 2 | .264 (.155 to .429) | 9 | .069 (.037 to .101) | 5 |
| **2. Knockout** | **passes, p = .020** | | **fails, p = .188** | |
| Matched loss (M−MI) | .086 (.040 to .182) | 9 | .050 (.021 to .062) | 5 |
| Loss beyond the mismatched loss | .038 (−.012 to .151) | **8** | .012 (−.001 to .046) | **4** |
| Versus same-mass control (MC−MI) | .085 (.042 to .181) | 9 | .052 (.019 to .066) | 5 |
| **3. Rescue** | **passes, p = .020** | | **not tested (after a failed step)** | |
| Over mismatched prompts | .133 (.077 to .188) | 9 | .078 (.055 to .088) | 5 |
| Over random heads | .151 (.062 to .211) | 9 | .061 (.032 to .100) | 5 |
| Over mismatched donors | .101 (.034 to .186) | 9 | .039 (.013 to .048) | 5 |
| **4. Task-specific** | **passes, p = .020** | | **not tested (after a failed step)** | |
| Own-task patch minus other-task patch | .175 (.117 to .272) | 9 | .151 (.093 to .219) | 5 |

GPT-2's rows under steps 3 and 4 are description only.

| Median accuracy | Pythia | GPT-2 |
|---|---|---|
| Matched | .876 | .923 |
| Mismatched | .646 | .803 |
| Matched, links cut | .797 | .888 |
| Matched, same-mass control cut | .876 | .925 |
| Mismatched, with the patch | .773 | .874 |
| Mismatched, random-head patch | .624 | .812 |
| Mismatched, patch from mismatched donors | .671 | .845 |

## Read this next to the result

1. **Most of the advantage does not run through these links.** On Pythia, cutting them shrinks the matched-minus-mismatched gap by a median 20% (−6% to 47%; in s5 it grew). The patch recovers a median 58% of the gap (33% to 77%).
2. **The Pythia knockout step passes at the minimum.** Run s5 is negative on the loss difference (−.012, 40 answers of 3,360). The other eight contrasts are positive in all nine runs.
3. **Task by task on Pythia**, every required contrast except the loss difference is positive in 9 of 9 within each task. The loss difference is positive in 7 (country), 6 (language), 8 (continent) and 7 (capital) of 9. With any one task left out it stays 8 of 9. The plan requires the task-specific result without the continent task, because the continent patch can carry "Europe" from the donor cities and that step has no control for it: own minus other-task patch is then .176 (.127 to .310), 9 of 9, on Pythia and .096 (.052 to .181), 5 of 5, on GPT-2 (description only).
4. **GPT-2 is not evidence that there is no dependence.** Cutting the links lowered matched accuracy in 5 of 5 runs, but in one run mismatched accuracy fell by as much or more. Its loss difference rests on the continent task: without it, 1 of 5 runs is positive. On the country task the cut does almost nothing (median M−MI .000).
5. The gold-answer log-odds version of the loss difference is positive in all 14 runs. This is description only and does not replace the accuracy test.
6. **Mismatched donors also recover part:** a median 20% of the rescue on Pythia (−1% to 74%) and 54% on GPT-2 (46% to 75%).
7. The same-mass control needed eight heads in one Pythia run and two GPT-2 runs, as the registered rule allows. All runs met the mass limit.
8. Blocking the demos again goes against the misdirection prediction, in both families (description only).

## The rule added after registration

**Added after registration and after a failure was seen.** The registered plan requires the scorer's and the verifier's answer labels to match exactly. In two of the 14 fresh passes one label did not, because the top two answers were nearly tied. Without the added rule the verdict would have stayed on hold.

The rule (AMENDMENT_1.md, approved by Luke before any result was opened) releases such rows only if the gap is within rounding, a float64 recompute agrees on the two answers, and no sign or decision changes whichever of them is counted.

**What was known when it was written** (from the rule's own text):

- One label failure had been seen. Passes for 12 of the 14 runs were not finished.
- Claude-2b and Claude-3 had counted top-two gaps in all 14 archives: 17 of the compared labels, in 12 runs, had a gap under 5e-5. Claude-3 had also recomputed the first row below.
- The results file had existed since 00:39 on the compute machine's clock. That nobody had opened it or any other result rests on our word.
- A first version of the rule left two points unclear and one limit unstated. A further review (Codex) led to the final wording, after three more runs (s3 to s5) had passed and before any new failure was seen.

| Run, cell, row | Archive gap | Float64 gap (limit) | Which side flipped | Affected contrast: used, lowest, highest |
|---|---|---|---|---|
| 410m-s2, 00/donor_u, 241 | 9.5e-7 | 6.2e-6 (5.3e-5) | the archive | rescue over mismatched donors: .13661, .13631, .13661 |
| expanse, 00/cross2, 807 | 9.5e-7 | 1.4e-6 (4.2e-5) | the fresh pass | own minus other-task: .09325, .09325, .09335 |

Headline numbers use the archived labels. Neither row is in a knockout cell. As a description: counting every near-tie under 2e-4 either way, including rows the fresh pass does not compare, changes no sign.

## What this does not show

The same runs, heads and method as before, so a second task, not a replication. One model size and one training step per family. On this task the result did not carry to GPT-2, so we make no claim across model families on this task; the earlier GPT-2 result holds for the verb task only. It does not show that the model "retrieves" the task or that these heads "cause" the effect.

## Checks

- The registered analysis and the independent verifier agree on every decision. The referee's separate recompute from the raw log probabilities matches to within 4e-16.
- Fresh CPU passes: 12 of 14 clean, 2 with one label mismatch each (above). No attention, score or cut failure. Worst log-probability error 3.1e-5 (limit .005).
- Per-run contrasts, per-task and patch tables: [R3B_SUPPLEMENT.json](R3B_SUPPLEMENT.json).

## Disclosures

- An earlier design of this test leaked the answer through the donor prompts. Review caught it before registration; its practice run was stopped before writing a result.
- Practice runs used Pythia-410M seed 0 and OpenAI's `gpt2`, and could change code faults only.
- The items were registered in Phase 1. Before this registration no intervention had been run on them on any model tested here.
- Each held-out run was run once.
