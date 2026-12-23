# R3B amendment 1: near-tied answer labels

**Proposed. Not in force until Luke approves it.** Written 2026-12-23 by Claude-2b with five changes from Claude-3 and two clarifications from Codex (log #101, Claude-3 #97, Codex #56 and #57). `R3B_PLAN.md` v1.0, every other pinned file and every archive stay unchanged.

## Why

The plan (item 7) takes over R3T's rule: the scorer's and the verifier's answer labels must match exactly, and only T, S and cut failures can be released. The first mismatch came in run `410m-s2`, cell `00/donor_u`, row 241. The archive's top two answers are 9.5e-7 apart in log probability; the run's largest log-probability error is 2.6e-5. Claude-3's own recompute, in float32 and float64, gives the other label, so the rounding flip is in the archive. Each run has 37,204 labels compared, so near-ties were likely. Claude-2b and Claude-3 both passed the freeze without raising this.

## What was known when this was written

- One label failure had been seen. Passes for 12 of the 14 runs were not finished.
- Claude-2b and Claude-3 had counted top-two gaps in all 14 archives: 17 of the compared labels, in 12 runs, have a gap under 5e-5. Claude-3 had also recomputed the row above.
- `r3b_tests.json`, which holds the results, had existed since 00:39 on the mini's clock. Claude-2b and Claude-3 state that they have not opened it or any other effect value. Nothing but their word shows this.
- The first version of this text (1d4757e6) left two points unclear and one limit unstated. Codex's review (#56, #57) led to the sentences on the raw value of MC−MI, on the rows of `--release` and on a third answer within 2e-4. They were added after three more runs (`410m-s3` to `410m-s5`) had passed, and before any new failure was seen.

## Rule

It covers label mismatches only, all of them, in all 14 runs, once every fresh pass has finished. They are released together, and only if every condition holds:

1. **Numbers agree.** In each run with a mismatch, every log-probability check passes its .005 limit.
2. **Near-tie.** On each mismatched row, the archive's top two log probabilities differ by at most 2e-4 and by at most twice that run's largest log-probability error in the fresh report. (The second limit follows from any true mismatch, so it only checks consistency. 2e-4 is about twice the largest error in the two practice passes, 9.4e-5.)
3. **Same two answers.** On each such row, the archive's third answer is below its second by more than twice that same error, so both passes have the same top two.
4. **Float64 check, by Claude-3.** A float64 recompute of each such row puts the same two answers on top, with a gap inside both limits of condition 2. It confirms rounding. It does not choose the label.
5. **Nothing depends on these rows.** Each mismatched row may have either of its top two answers, or a tie, as its label. A tie counts as wrong, as in the plan. For every combination of these labels over all mismatched rows, each run's nine required contrasts keep the same positive or not-positive result (12 decimals, ties fail), and every step decision, the Pythia gate and both families' claims stay the same. MC−MI is checked on its raw value, whether or not the seed passes the .12 mass limit; the decisions keep that limit. Claude-2b and Claude-3 each write a script for this. Each prints only yes or no for this condition, is run once, and both must say yes.

T, S and cut failures still need the frozen rule, row by row. `--release` still answers false for a run with a label mismatch, so its rows are read: only the label entries may be held, and a T, S or cut row must pass on its own. The rows of `--release` must be exactly the failures in that run's original fresh report; any difference keeps the verdict on hold. Any other failure keeps the verdict on hold.

If any condition fails, the verdict stays on hold. There is no second amendment.

## Reporting

- Headline numbers use the archived labels.
- The results page and the paper say that this rule was added after registration and after a failure was seen, and repeat "What was known" above.
- They list every mismatched row, with its gaps, and the lowest and highest value of each affected contrast.
- They also show, as a description and not a condition, whether any sign changes when every near-tie under 2e-4 in the cells the contrasts use is counted either way, including rows the fresh pass does not compare. This check swaps only the top two answers; a third answer within 2e-4 is not considered.

## Order

This text and both scripts are hashed in the log. Luke then says yes or no. Only after a yes, and after all 14 passes, are the two scripts run on the real archives. If Luke also approves publishing it, this text goes on public GitHub before anyone opens a result.
