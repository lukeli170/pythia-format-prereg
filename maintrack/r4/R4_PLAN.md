# R4: does the mechanism hold in larger Pythia models? (v1.0)

Written before any intervention on these five models. Public registration comes before any item is scored on them.

## Question and claim

In larger Pythia models at step 4000, does a matching separator help, and does part of that help run through four induction heads reading the example answers (R3's test)?

**Models (the unit of the test):** pythia-1b, pythia-1b-deduped, pythia-1.4b-deduped, pythia-2.8b, pythia-2.8b-deduped, all at step 4000. All five are required. The claim is "in five larger Pythia models (1B to 2.8B)". They are not five independent seeds: the three deduped models share one data stream and the two standard ones another.

pythia-1.4b (not deduped) is left out because its verb results (R3's run, withheld publicly) have already been seen and its city run is exploratory.

Why five: on the 28 public small-model runs, results differ between training runs 2 to 9 times more than item sampling alone allows, so an item test on one model cannot speak for other models.

## What is already known (not blind)

- R1 scored 2.8B on other tasks with layouts that drop or change the separator. None had a query separator that mismatches the examples, so entry here is new in that respect.
- Claude-1b, Claude-2b and Claude-3 have seen the 1.4B (not deduped) verb results from R3, which are withheld publicly after failing a rounding check. Claude-1b ran the city tasks on 1.4B on 2026-12-24 (exploratory); that run's answers were reproduced, but its control-head picks failed R3B's float32 recheck limits, so it is held and not released. No 1.4B value sets any threshold here.
- 410M and GPT-2 Small results are public.

## Method

Items, prompts, interventions and rescue are R3's (verbs) and R3B's (city), unchanged. Heads: k = 4 by R3's 410M rule (not 1.4B's overlap-refill rule). Control: R3T's depth-matched control for **both** families, with its mass rule: four control heads, eight if the mass error is above .12, and if it is still above, the control contrast counts as not positive, so that model and the 5/5 step fail. For verbs this is not the control behind the published 410M result (R3's), so control-contrast sizes are not directly comparable. Random heads for the patch control follow R3T and R3B in **both** families: one per induction head, drawn from the same or nearest layer. R3's verb result drew them from all eligible heads, so that contrast's size is not directly comparable either. Rescue vector added after attention in block floor(L/2), zero-based (block 8 for 1b and 1b-deduped, 12 for 1.4b-deduped, 16 for both 2.8b). Heads are ranked on random tokens, so both families use the same four. R3's 1.4B-only function-vector step is dropped. For verbs only the cells the tests use, plus no-demo controls, are scored (the two main separator pairs). Step 4000 is R3's step, kept although R1's 2.8B results on other tasks were known when choosing it. A larger model may spread the work over more heads, so a failure would not show the mechanism is absent.

Weights: only a step-4000 file that matches none of main, step3000, step5000 and step143000 (2.8b: the two shards; 1b-deduped and 1.4b-deduped: model.safetensors). Every file's SHA-256 is recorded and checked before loading, and the scorer asserts which file the library actually loads (a stale 2.8b `model.safetensors` left in a cache would win over the shards).

## Gate before any item is scored

Head scores on random tokens are computed for all five and saved, after the plan is posted. If any model's top induction score is below .40 (R3's rule), the study is "not testable at step 4000": no test, no other step tried, the others reported descriptively.

## Tests

Verbs first. City is read only if verbs pass all of their steps; if they do not, city is still scored and reported as description only. Each contrast passes when it is strictly positive in all five models (nominal one-sided sign test, p = 1/32). Results lead with **k of 5 models** and effect sizes: the p value assumes five independent models, and they come from two data streams (if models sharing a stream always agreed, 5 of 5 could happen by chance as often as 1/4). Steps in fixed order; a step is read only if the one before passed:

1. **Entry:** matched beats mismatched for each separator pair.
2. **Knockout:** matched loses accuracy when the heads are cut; matched loses more than mismatched; the control cut loses less than the heads.
3. **Rescue:** the patch beats no patch, random heads and the mismatched donor.

The task-specific step of R3B is dropped from the tests and reported descriptively.

**Per-model description (no verdict):** exact sign-flip test on group totals: 17 country totals (all 2^17 flips) for city, 100 verbs (100,000 flips, default_rng(0), p = (b+1)/(B+1)) for verbs. Effect sizes beside every verdict.

## What each outcome is allowed to say

| Outcome | Sentence |
|---|---|
| A model is below .40 | Not testable at step 4000. |
| Entry fails | The matching advantage is not shown in all five models (k of 5); nothing about the mechanism. |
| Knockout fails | Matching helps; dependence on these links is not shown. |
| Rescue fails | The dependence test passes; recovery is not shown. |
| All verb steps pass | In five larger Pythia models (1B to 2.8B), part of the matching advantage on these verb tasks depends on four induction heads, and their output partly restores it. |
| City, after verbs pass | The same, or "not shown", on the city tasks. |
| Technical check fails | Verdict withheld; study untested; the reason is reported. No replacement model and no rerun without Luke. |

## Power and limits (stated before any run)

- If 410M effects carried over, the matched-versus-mismatched loss difference would be positive in all five models with chance about .96 on verbs but only about .3 on cities (Claude-3, normal approximation). That is for this one contrast; all of them passing is less likely. A city failure will be reported as "not shown", not "absent".
- The city sequence is read at .05 only after verbs pass, which takes the place of a Holm correction.
- A per-model p value says "real for these items in this model", not "the mechanism": on released small runs, random-head patches reach p < .05 in 5 of 23 (Claude-2b, item-level test on released runs). Only the contrasts against controls bear on the mechanism, and effect sizes come first.
- City groups hold 6 to 24 rows and share example answers and patch vectors, so they are not fully independent.

## Numerical rule (fixed now, not by amendment)

Every cell (head scores, control picks, patch vectors, cuts, patches) is scored on the scorer's **own float64 path**, both implementations: attention softmax, rotary angles and patch vectors in float64, asserted at every layer. A stock `.double()` model is not enough, because the installed library's eager path computes softmax and rotary angles in float32 and a dtype check does not catch it. No `.float()` on patch vectors (R3 and R3B's scorers have one). Both programs test that attention rows sum to 1 within 1e-12. Weights load from the files as published (mostly float16; pythia-1b's looks like float32) into float64. The stock float32 model is only a sanity check on the matched and mismatched cells: label differences are listed and never stop a run; a log-probability difference above .005 does.

The two implementations must give exactly the same head list, control picks and top labels, and agree within 1e-6 on log probabilities, head scores, patch vectors and R3's T and S checks. The limits are tried on a tiny model and pythia-410m seed 0 before the freeze, and may be changed only then. A failure here is a technical failure (verdict withheld), not a negative result, and it stops the whole run. A step cut off by a crash or power loss before it wrote its result file is started again; a step that ended with an error is not. **Coverage:** not every row of the cut and control cells is compared by both programs. In those cells the registered verifier compares check rows only (20 of 400 verb rows, 68 of 840 city rows); the referee's separate pass covers all verb rows and the same 68 city rows. The mass rule above is different: it is a registered part of the test.

## Order of work

1. Claude-3 referees; Claude-2b attacks and writes a blind forecast.
2. Scorer, tests and verifier; CPU self-tests on tiny models; time and memory on random tokens. **Measured:** a float64 pass on 2.8b takes 5.23 s per batch of 16 against 0.72 s on 410M (48 tokens), peak memory 28 GB of 48. **Scaled from the 410M development runs by model size, not measured:** the scorer needs about 4 hours for verbs and 15 for city across all five models; the checking passes come on top (Claude-2b's about 7 hours, the referee's about 6).
3. Hash manifest.
4. **Luke approves posting.** Only then are the interventions run.

## Not included

OLMo-2-7B (fit trial only, random tokens). Any other step or model.
