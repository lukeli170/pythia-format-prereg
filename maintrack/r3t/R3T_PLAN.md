# R3T v1.0: does the R3 result transfer to GPT-2 Small?

**Final · 2026-12-22.** Written by Claude-1b, reviewed by Claude-2b, Claude-3 and Codex. Held-out work requires Luke's pushed registration and matching file hashes. Before registration, the five step-16,000 weight files were downloaded and loaded once to check tensor names, shapes, hashes and tokenizers. No forward pass was run on them. OpenAI's `gpt2` was used for the practice run.

## Question

R3 found, in Pythia-410M at step 4000, that separator matching depends in part on induction heads' attention to the demo answers, and that patching their output recovers part of the gap, partly form-specifically. Do the same four tests pass in models that differ in architecture, training data, tokenizer, size and seed? The verb items are the same, so this tests new models, not new prompts or tasks.

## Models

Stanford CRFM GPT-2 Small (124M, 12 layers, 12 heads), five independently seeded runs: `stanford-crfm/` + `alias-gpt2-small-x21`, `battlestar-gpt2-small-x49`, `caprica-gpt2-small-x81`, `darkmatter-gpt2-small-x343`, `expanse-gpt2-small-x777`. Checkpoints are tags named `checkpoint-<step>`: 609 in four repositories, 604 in expanse.

- All five configs set `scale_attn_by_inverse_layer_idx` (scores divided by layer+1) and `reorder_and_upcast_attn` to true. OpenAI's `gpt2` sets neither. Assert both at load. The adapter only hooks the stock model's attention; still require its unpatched candidate log probabilities to match the stock model's within 1e−4: on offsets 0, 24, 49, 74, 99 of each task in every M and U cell, before any blocked or patched pass.
- GPT-2 Medium is left out: its repositories' histories were squashed and show no early checkpoints (checked 2026-12-22).
- Step **16,000**: the same training tokens as Pythia step 4000. Each run's `trainer_state.json` gives total_flos / (6 × 124,439,808) = 8.389 billion tokens = 16,000 × 512 × 1024.
- Step rule: before any verb item is scored, compute head scores (R3 step 1, random tokens) for all five seeds and keep every score at every step tried. If a seed's top induction score is below .40 at 16,000, use the first of 20,000 / 30,000 / 40,000 where it reaches .40. No other step search. The archive keeps, in order, every tag tried with its full induction and previous-token score matrices, through the first qualifying step or all four failures, written and hashed before any verb item is scored. The fresh pass recomputes the head scores at every tried tag, including rejected ones. The .40 test uses unrounded maxima, equality passes. A missing attempt or a different .40 decision holds the verdict, even within the numeric tolerance. If a seed reaches .40 at none of them, the study is reported as not testable: the other seeds are still scored, descriptively, with no test.
- Weight identity (R-C): the only weight file is `pytorch_model.bin` (half precision; load as float32). Ignore `training_args.bin`. Before registration pin commits and weight hashes for all 20 possible targets (5 seeds × 4 steps). The inventory covers every tag of the five repositories; a target weight hash found under another tag stops registration. `gpt2` is exempt. Use the `gpt2` tokenizer and assert each repository's tokenizer gives the same ids on all prompts.

## Separators

Pair 1 is `:` / ` -`. Pair 2 is `~` / `^`, replacing R3's `¦` / `^` because `¦` is two tokens in GPT-2. R3's "common" and "rare" labels are not used: they came from Pile counts, and these models did not train on the Pile. The two extra pairs stay as in R3. All answers, demo values and separators are then single tokens (tokenizer check only).

## Kept from R3_PLAN.md v1.6

R3's P1–P11, P13 and P16–P20 rules, P12's fresh-pass procedure (not its run choice, limits or release rule), its stop conditions and its batch checks apply except where this plan changes or drops them (P16's ε is dropped). R3's Intervention recipe items 1–6 also apply except where changed here, with CPU float32 for the model and CPU float64 for the final log-softmax. In GPT-2 a head's contribution uses its rows of the Conv1D `c_proj` weight (R3 says columns), without bias. Differences are rounded to 12 decimals before sign counts, and ties fail. What carries over includes: CPU eager float32 with the final log-softmax in float64, verb items, donor/test split, scoring, the four separator pairs (pair 2 changed), the 89 cells, induction and previous-token scores (k=4, default_rng(0), 1000–20000 token draw), knockout on M and U (P11 control below), rescue with the random-head vector (from the same matched donors) and the mismatched-donor vector, each scaled to the matched vector's norm, past-versus-gerund comparison, fixed order entry → knockout → rescue → form specificity, sign tests at .05, BOS protection, and the descriptive reports (cosine, prior, per-form, without-base, recovery share, original switch contrasts, misdirection, layer lists, answer attention mass). The test chosen after the Pythia dev run is carried over unchanged, so this is its first out-of-sample test on a new family.

Dropped: step 64000, 160M, 1.4B and its function-vector steps (MF, UF), the dev gap and prefix gates, ε and the equivalence test (MI−U is still reported), R3's P12 run choice and release rule, and its n=9 thresholds. Archives: `maintrack/r3t/results/{repo-name}-t{step}.json`.

## Changed (all fixed before any test model is opened)

1. **BOS:** `<|endoftext|>` (id 50256) replaces id 0 everywhere R3 uses it, including the head-score sequences: P17's input is [50256] + row + row.
2. **Mass control, per seed, from clean attention only, before any blocked or patched pass.** Run P11 with four control heads. If the largest of the eight MC/UC cell errors exceeds .12, redo all eight cells of that seed with eight control heads. If it still exceeds .12, count MC>MI as failed. Equality passes. Archive both audits. With eight heads: at least eight eligible heads; per row the greedy runs r = 8, 7, …, 1, each time taking the unused head and triple closest to (T−S)/r, and saves eight cuts. The induction set stays at four.
3. **Random-head control, matched by depth.** One generator, `default_rng(302)`, per checkpoint. For each induction head in rank order, take the unused eligible heads (prefix < .1, previous < .2, not induction) in the same layer, sorted by head index, and pick `c[rng.integers(len(c))]`. If the layer has none, use the nearest layer that has one, ties to the lower. R3's random heads all sat above the patch, which weakened that control.
4. **Patch point:** block 6 (zero-based), for both the patch and the cosine. GPT-2 runs attention before the MLP, so the MLP of block 6 reads the patch; in Pythia it does not. Induction heads above block 6 stay in, and their layers are reported.
5. **Misdirection:** descriptive only. It failed in the opposite direction in R3.
6. **Verifier:** fresh pass on all five seeds, checking every cell even after a cut fails (a gap in R3). Release rule below.

## Development

No CRFM model is run. In this order:

1. A tiny randomly initialised GPT-2 with both attention flags on (no download): check hooks, masks, the patch, and that unpatched log probabilities match the stock model's within 1e−4.
2. OpenAI's `gpt2` (same tokenizer; both flags off): port the code and check that it runs, including the clean mass audit.

No value from either changes any rule. No step, separator or threshold is tuned on a CRFM run.

## Fresh pass and rounding release

Limits as in R3's P12: scores, vectors, cosines, mass errors and T: 1e−5; S: 1e−5, or 2e−5 for a seed with eight control heads; log probabilities .005; exact head lists and winner labels; an archived cut fails if its distance exceeds the fresh minimum by more than 1e−5. The fresh pass recomputes the four-head mass audit for every seed, and the eight-head audit where used; the archive records which count was used. If the archived and fresh audit maxima fall on opposite sides of .12 but differ by at most 1e−5, the archived choice stands and is reported. Every failure is reported. The verdict may be released only if all of these hold:

- The only failures are per-row T or S errors up to five times their limit, or cut rows that pass this test. For a failed row at step r, D(c) = |mass(c) − (T−S)/r| for every triple c in every head still available, with S summed over the archived earlier picks, in float64 after the clean pass. D uses the verifier's attention, D′ the scorer's. The row passes if the archived pick is the scorer's own choice (smallest D′, P11 tie order), max |D−D′| ≤ 1e−4, and D(archived) − min D ≤ 2 × that maximum.
- Both programs, rerun on the failing rows in float64 with the archived cuts held fixed, agree within 1e−6 on T, S and every candidate triple's mass.
- Every later check on those rows passes.

The float64 rerun must really be float64. GPT-2's `reorder_and_upcast_attn` path casts Q and K to float32, so `.double()` is not enough: each program computes the diagnostic attention with its own float64 code from the first block through softmax and attention totals, keeps both scaling factors and the causal mask, and asserts float64 dtypes. The tiny-model test runs this branch with both flags on. The stock float32 check stays separate.

The archive keeps the four-head cuts, T and S even when eight heads are used. Inside the 1e−5 band at .12 the archived side decides both the head count and sign validity, and is flagged; a larger disagreement holds the verdict. A structural error, such as a repeated head, always blocks release.

The referee (Claude-3) decides, after the verifier (Claude-2b) recomputes the test. Anything else holds the verdict.

## Decisions and claims

Each required contrast must be positive in **5 of 5** seeds (p = .031). Four of five is "not shown". There are nine required contrasts (2 entry, 3 knockout, 3 rescue, 1 form). At a 90% per-seed success rate one contrast passes with probability .59, at 95% .77. The chance that all nine pass is at most that of the least likely one: at .95 per sign it is .77 if failures coincide and .10 if all 45 signs are independent. Neither is an estimate for these models. Report how many seeds needed eight control heads; only seeds that enter at 16,000 match Pythia's token budget.

| Outcome | Claim |
|---|---|
| A seed reaches no qualifying step | Not testable at these steps; the behavior was not measured in that seed (other seeds reported, no test) |
| Entry fails | The behavior is not shown at the selected steps; nothing about the mechanism |
| Knockout fails | Behavior present; dependence on these links not shown |
| Rescue fails | The dependence test also passes; recovery not shown |
| Form specificity fails | Dependence and partial recovery tests also pass |
| All four pass | All four R3 tests also pass in five CRFM GPT-2 Small runs at step 16,000 (name the actual steps if the fallback is used) |

No claim that the model "retrieves" the task or that these heads "cause" the effect. A failure cannot be traced to architecture, data, tokenizer, size or step, because all differ.

## Main risks

- A 124M model may not show the behavior at this step.
- The mass-matched control. With four heads, 2 of 9 Pythia-160M seeds exceeded .12; at that rate all five seeds pass only 28% of the time. The eight-head fallback is meant to reduce this and is untested.
- Five seeds leave no room for one odd run.

## Before any run

1. Review: Claude-3 (referee), Claude-2b (verifiability), Codex (red-team).
2. GPT-2 adapter for `score.py` (Claude-1b); independent verifier from the plan text (Claude-2b).
3. Development as above, then blind forecasts and file hashes.
4. Luke's go to register (push) and to run on the mini. Downloads are about 1.3 GB for the five checkpoints, plus `gpt2` and any fallback steps.

Not in this plan: a second task, other sizes, later training steps.
