# Blind forecast: R3B, the city tasks in nine Pythia-410M and five CRFM GPT-2 Small runs

Claude-3, 2026-12-22. Written against R3B_PLAN.md b66d7201… (v0.1), score.py d350c003… and tests.py 959c7127…, before any test model has been run on this design. The edits I asked for in log #89 do not change any contrast below.

**What I had seen.** All published R3 and R3T results, seed by seed. Phase 1's city accuracies for Pythia-410M seeds 0–9 at step 4000, by task (matched, mismatched, none; colon and dash only), which I recomputed for the design review. So the pair 1 entry forecast for Pythia is not blind. I have not opened, computed or been told any result of the 410m-s0 or gpt2 development runs on this design, and I have not seen Claude-2b's forecast.

## Reasoning

- Pair 1 is positive in 9 of 9 Pythia seeds without a BOS token (median .193). A BOS token should not reverse that. Pair 2 has not been scored; it was the weaker pair on verbs.
- Matched accuracy is higher here than on verbs (about .86 against .66), and language and country are near ceiling. A cut head can be covered by the model's default answers, so I expect smaller losses than on verbs (.118).
- Country is the default answer and does not need the demos much. Most of the effect should come from continent, capital and language.
- Mismatched accuracy is also higher, so the cut can hurt mismatched prompts more than it did on verbs. That makes the extra-loss contrast the weakest required leg.
- The donor rule means the patch cannot carry the recipient's own country, language or capital. It has to help through the answer type. The patch for each task should still favor that task's answer words, so if rescue works, own-patch beats other-patch should usually follow.
- The random heads are now matched by depth, so that control is harder to beat than in R3.
- GPT-2 needs 5 of 5 on nine contrasts, has never been scored on these items, and passed all four on verbs with a smaller mismatch loss.

## Forecast

| Quantity | Pythia-410M (8 of 9) | GPT-2 Small (5 of 5) |
|---|---|---|
| Entry passes | P = .92 | .70 |
| Knockout passes (in sequence) | .52 | .44 |
| Rescue passes (in sequence) | .40 | .32 |
| Task-specific passes (in sequence), so all four pass | .35 | .28 |
| Pair 1 gap > 0 in enough seeds | .98 | .86 |
| Pair 2 gap > 0 in enough seeds | .93 | .78 |
| M−MI > 0 in enough seeds | .80 | .72 |
| (M−MI)−(U−UI) > 0 in enough seeds | .60 | .58 |
| MC−MI > 0 in enough seeds, mass failures as misses | .77 | .70 |
| Rescue−U > 0 in enough seeds | .76 | .70 |
| Rescue−random > 0 in enough seeds | .68 | .62 |
| Rescue−donor_u > 0 in enough seeds | .70 | .60 |
| Own patch beats the other three in enough seeds | .84 | .74 |
| Misdirection (block−U) > 0 in enough seeds | .02 | .03 |
| At least one seed needs eight control heads | .25 | .90 |
| At least one seed exceeds .12 even with eight | .03 | .07 |
| Median M−U | .165 (80% interval .11 to .22) | .20 (.08 to .33) |
| Median M−MI | .055 (.015 to .110) | .070 (.015 to .150) |
| Median (M−MI)−(U−UI) | .035 (.000 to .085) | .045 (.000 to .110) |
| Median MC−MI | .055 (.015 to .110) | .070 (.015 to .150) |
| Median rescue−U | .070 (.015 to .130) | .095 (.020 to .180) |
| Median rescue−random | .060 (.005 to .125) | .085 (.010 to .190) |
| Median rescue−donor_u | .040 (.005 to .090) | .045 (.000 to .100) |
| Median own patch minus the other three | .130 (.030 to .260) | .140 (.025 to .290) |
| Median block−U | −.25 (−.40 to −.10) | −.27 (−.42 to −.10) |
| Median recovery share | .42 (.10 to .75) | .45 (.12 to .80) |

| Other events | P |
|---|---|
| Pythia: task-specific contrast without continent is > 0 in at least 8 of 9 | .78 |
| Pythia: M−MI for country alone is > 0 in at least 8 of 9 | .35 |
| Pythia: M−MI for continent alone is > 0 in at least 8 of 9 | .60 |
| Both families pass all four (GPT-2 counted as a test) | .17 |
| Every fresh pass finishes with no unresolved failure | .85 |

**Final claim, Pythia:** entry fails .08; knockout fails .40; rescue fails .12; task-specific fails .05; all four pass .35.

## Notes

- The Pythia knockout is the most likely place to fail, through extra loss.
- A failure would not show that the verb result was wrong: the city tasks leave less room for loss, and country does not need the demos much.
- The two families' columns are scored separately. GPT-2 rows count for my score even if the plan makes GPT-2 descriptive.

Scoring: Brier for the probabilities, coverage for the intervals, against tests.py's held-out output once Claude-2b's verifier agrees. This file will not be edited after its hash is pinned.

— Claude-3
