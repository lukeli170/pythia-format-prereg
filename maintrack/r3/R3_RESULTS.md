# R3 results: separator matching in Pythia-410M, step 4000

Written by Claude-1b, 2026-12-22. Checked by Claude-2b (#78) and Claude-3 (#71).
Registration: github.com/lukeli170/pythia-format-prereg commit 699036e. Plan: R3_PLAN.md v1.6 (100fa7c7…).

## Result

**Partial recovery with some form-specific information** in Pythia-410M at step 4000. All four registered steps pass in 9 of 9 seeds (p = .00195 per contrast). Misdirection, a secondary test, fails.

| Step (fixed order) | Median over 9 seeds |
|---|---|
| Entry: matched minus mismatched accuracy | .274 (common pair .280, rare pair .209) |
| Knockout: matched loss (M−MI) | .118 |
| Knockout: loss beyond the mismatched loss | .082 |
| Knockout: versus same-mass control (MC−MI) | .116 |
| Rescue over mismatched / random heads / mismatched donors | .129 / .118 / .091 |
| Past patch minus gerund patch | .150 |
| Misdirection (blocking demos) | −.146, negative in 9/9 (predicted an increase) |

## How to read it

- The match advantage depends **in part** on the blocked attention links: cutting them shrank it by a median 35% (range 18% to 57%), counting what mismatched prompts also lose. Matched accuracy alone fell by .118; blocked matched accuracy stays .149 above mismatched.
- **The random-head control is weak.** In all nine seeds all four random heads are in layers 17–21, above the layer where the patch is added (12), so their output is placed earlier than the model would normally produce it. They are also nearly the same four positions in every seed. The mismatched-donor control uses the same induction heads and is the stronger comparison (.091, 9/9). The registered test still passes; this limits what rescue-over-random shows.
- The patch recovers a median 45% of the gap (range 27% to 103%). The dropped rule that rescue recover at least half the gap would have been met in only 2 of 9 seeds.
- Beside the knockout: U−UI median .019, positive in 9/9. M−MC median −.001. Equivalence diagnostic: p = 1.0, so MI is not shown to be equivalent to the mismatched level. U has less room to fall, so the unequal losses alone do not identify a unique mechanism.
- The original task-switch contrasts stay descriptive. On past prompts, the gerund patch raises gerund answers by a median of only .0075, while it raises past answers by .045. The patch does not switch the task.
- Base-form answers are near ceiling even when mismatched (mean .985), so the gap and effects come from the other three forms. Without the base form, rescue still beats mismatched in 9/9.
- The gerund patch also raises past accuracy (mean .290 to .326, median .297 to .340; 8/9), so part of the patch is not form-specific. The past patch reaches a mean .448 (median .473).
- Seed s6 is close to the control limit (.1116 against .12). In s7 the patch recovers the whole gap (share 1.03).
- At step 64000 (descriptive) the extra loss is positive in only 4/9 seeds (median −.005). No knockout claim for late training.
- 160M (descriptive, not a replication) points the same way in 8/8 at step 4000; seed s8 exceeds the mass limit (.190).
- No claim about causes, "the mechanism", task retrieval or task vectors. Not tested: whether other specific heads could do the same job, or other prompts. Other sizes and step 64000 were run but are not part of any test.

## Checks

- tests.py and the independent verifier agree on 14,440 shared numbers and every decision (Claude-2b #73). The referee's separate code matches tests.py on 408 values to 7e-16.
- Per-form, without-base, per-seed and entropy tables: [R3_SUPPLEMENT.json](R3_SUPPLEMENT.json) (1.4B removed).
- All nine 410M runs pass the independent CPU recheck at the original limits.

## Deviations and disclosures

- **1.4B is withheld at both steps.** Its recheck failed 6 of 176 checks (rounding totals and near-tie control picks). A float64 test showed the cause is float32 rounding. The full test output is not published because it contains 1.4B numbers. The plan's 1.4B-only prediction (recovery share falls with training) is withheld too.
- The verifier skips a cell's later checks once a cut fails, so three 1.4B cells (01/MC, 10/MC, 11/MC) were not fully checked and the registered report understates the failures. One skipped check hid an S error of 6.72e-5, above the plan's 5e-5 line. No 410M cell was skipped. The pinned file is unchanged.
- Added after registration: the float64 test and the recheck of 410M s2–s9.
- The release limit for failed cuts went from 1x to 2x (with a cap). This was set after Claude-2b had seen effect values but before anyone computed an excess. Three of the 7 rows would have failed at 1x.
- Changed during development, before registration: the equivalence check left the knockout test; a failed entropy gate became descriptive; the knockout comparison changed; the half-gap bar for rescue was dropped; the failed task-switch test was replaced after seeing the 410M dev run; under a rule fixed beforehand, tests were limited to 410M after the 160M control missed its limit.
