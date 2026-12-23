# R3B v1.0: do the four R3 tests pass on a second task?

**Final · 2026-12-22.** Written by Claude-1b, with rule text from Claude-2b (#96) and Claude-3 (#89); reviewed by Claude-2b, Claude-3 and Codex. Held-out work requires Luke's pushed registration and matching file hashes. Before registration, no CRFM weights were on the mini for this study, and no intervention had been run on city items on any model tested here.

## Question

R3 and R3T found, on verb forms, that separator matching helps, depends in part on induction heads' attention to the demo answers, and is partly recovered by patching their output. Do the same four tests pass when the task is which fact about a city to give: country, language, continent or capital? Only the demos say which. The models, runs, steps and heads are those of R3 and R3T, so this is **a second task in the same runs**, not new models and not an independent replication.

## What is already known

- Phase 1 scored these items behaviorally on Pythia-410M seeds 1–9 (colon and dash; matched, mismatched, none; step 4000 included). The pair-1 matched-minus-mismatched gap is positive in 9/9 seeds, median .193, and in every task. **The entry gate gives no new evidence on Pythia.** Median matched / mismatched accuracy by task: country .921/.840, language .995/.798, continent .614/.343, capital .914/.624.
- No mismatch score for pair 2 on city items exists (Phase 1b scored only matched-format delimiter arms on them).
- R3's 1.4B function-vector step patched heads on 32 corrupted city prompts. No intervention has been run on city items **on any run in this plan**.
- No city score of any kind exists for the GPT-2 runs.
- Phase 1's prompts had no BOS token and these do, so those accuracies are close to, not the same as, the ones this run will give.
- Claude-3, Claude-2b and Claude-1b have seen the Pythia numbers above; forecasts disclose this. No development effect value from this design is used in it.

## Runs and inputs

- **Pythia-410M** (`EleutherAI/pythia-410m-seed1`…`seed9`, step 4000). Revisions and weight hashes as in `maintrack/r3/weight_oids.json`.
- **GPT-2 Small** (the five CRFM runs of R3T, `checkpoint-16000`; all five reached the .40 induction score there in R3T, so there is no step selection). Weights as in `maintrack/r3t/weight_oids.json`; downloaded after registration and hash-checked before load. Repository tokenizers must give the `gpt2` ids on every prompt.
- **Development only:** `pythia-410m` (seed 0) step 4000 and OpenAI `gpt2`.
- **Items:** `maintrack/phase1/items_familyB.json`, unchanged (sha256 `70dc4e3f…`, registered in Phase 1). Tasks in file order: country, language, continent, capital; 210 items each, paired across tasks (same query, demo cities and four candidates, four different answers). **All 210 per task are scored**, 840 prompts per cell. Every inherited rule stated for 400 prompts (100 per task) uses 840 (210 per task), in task order then row order. This covers length groups, batches of 16, the default_rng(307) traversal, mass errors, cosines and entropies. 70 cities, 17 countries, 3 items per city. No item or task is dropped, before or after the development run.

## Everything not listed here

R3_PLAN.md v1.6 applies to Pythia, and R3T_PLAN.md v1.0 to GPT-2 (prompt format, BOS, separator pairs, scoring rule, head scores, knockout, misdirection, patch block, stock-model check, batch check, verifier procedure and stop conditions). In particular: pairs are `:` / ` -` and `¦` / `^` on Pythia, `:` / ` -` and `~` / `^` on GPT-2 (`¦` is two GPT-2 tokens), plus the two extra pairs; BOS 0 / 50256; patch block 12 / 6.

## Changed from R3 and R3T

1. **Items** as above. Cell names are unchanged; `swap` and `swap_random` are replaced by `cross1`, `cross2`, `cross3`.
2. **Donor rule.** Cities share answers, so a donor prompt could show the recipient's own answer. For a recipient of country c, a donor row is any of the 210 rows whose demos (in any of the four tasks) contain none of the recipient's four candidates, and whose query has a different country and a different language. The same rows serve all four tasks and the matched, random-head and mismatched vectors. There is one vector per task and recipient country (mean over the allowed rows of the pre-projection head output, then projected). Every country needs at least 30 rows (actual: 38–143). The donor query may share the recipient's continent: for all 147 European recipients every allowed donor query is also European (86% same-continent on average over all 210). So the continent patch may carry "Europe" from the donor's city. `donor_u` uses the same rows and controls for this in the rescue step; the task-specific step has no such control, so its result without continent is reported beside the main result.
3. **Task-specific test** (replaces past versus gerund). On each task's mismatched recipients, compare the own-task patch with the other three tasks' matched patches for the same country, each at the own vector's norm: `cross k` on a recipient of task i and country c adds the matched induction vector of task (i+k) mod 4 for country c, rescaled to the norm of the matched vector of task i for c. Contrast: own-patch accuracy minus the mean of the three cross-patch accuracies, over all tasks. An effect that is the same whichever task the patch came from cancels. The contrast can be driven by one task's patch, or by the patch promoting that task's answer words. It shows task-specific information, not a task representation. Report each patch task's own part (its own-recipient gain over U minus its mean gain over U on the other three tasks; the four parts average to the contrast) and the contrast without each task, as recipient and as patch. All four tasks are used; country versus language alone was rejected before any run because country is the default answer and is rarely confused with language.
4. **Both families** use R3T's depth-matched random heads and its mass control (four heads; all eight cells of the seed redone with eight if any clean error exceeds .12; if still above, MC>MI counts as failed). So on Pythia the random heads differ from R3's.
5. **Head consistency.** Head scores must match the archived R3 and R3T scores for the same run within 1e-5 and give the same four induction heads (`heads_prior.json`, extracted from those archives).
6. **Check rows** (the inherited offsets 0, 24, 49, 74, 99 are all European cities). `stock_lp`, `single_lp` and the fresh log-probability checks use the first row of each country: 0, 21, 45, 69, 81, 90, 96, 105, 123, 129, 138, 147, 165, 180, 186, 192, 204, in each task (68 rows). For rescue, random, donor_u and cross1 to cross3 the fresh pass checks all 840 rows, so every row's vector assignment is checked.
7. **Fresh pass and release, one rule for both families.** Both families use R3T's fresh-pass limits and its rounding-release rule, including 2e-5 for S with eight control heads and the band at .12. Any seed of either family may use it. In Pythia's float64 rerun all operations from the first block on, the rotary frequencies included, are computed in float64.

## Decisions and claims

Per seed, accuracy is over 840 prompts, averaged over the four core prefixes (pairs 1 and 2, both directions). Contrasts, in fixed order, each family at .05 with a one-sided sign test (round to 12 decimals, ties fail):

| Step | Required contrasts |
|---|---|
| Entry | matched − mismatched, pair 1; same, pair 2 |
| Knockout | M−MI; (M−MI)−(U−UI); MC−MI |
| Rescue | rescue−U; rescue−random; rescue−donor_u |
| Task-specific | rescue − mean(cross1, cross2, cross3) |

**Two families, fixed order.** Pythia first (9 seeds; 8 of 9 needed, p = .0195). GPT-2 (5 seeds; 5 of 5, p = .031) is a test only if Pythia passes all four steps; otherwise it is reported as descriptive.

| Outcome (per family) | Claim, on these city items, in these runs |
|---|---|
| Entry fails | The matching advantage is not shown for both pairs; nothing about the mechanism |
| Knockout fails | Matching helps; dependence on these links not shown |
| Rescue fails | The dependence test also passes; recovery not shown |
| Task-specific fails | Dependence and partial recovery pass; task-specific information not shown |
| All four | All four tests pass on the city tasks |

The second-task headline needs all four on Pythia. No claim that the model "retrieves" the task, that these heads "cause" the effect, or anything about tasks or cities beyond these items. A run whose archive or fresh pass is incomplete leaves its family untested; for Pythia this also makes GPT-2 descriptive. A run that stops before its archive is written (crash, power cut) may be restarted unchanged and is logged. A run that writes an archive is never repeated.

**Descriptive:** misdirection with its sign p; every contrast per task and leaving out each task; gold log-odds versions; the 4×4 task-by-patch accuracy table; recovery share; extra pairs; cosine; layer lists; answer attention mass. No equivalence test.

## Development

Run `410m-s0` and `gpt2` once each to check that the code runs: **they may change code faults only** (fixed in log #249 before the trial). No change of task, items, separator, step, k, block, control rule or contrast on their numbers. A practice run may be restarted after a code change; each restart is logged. A first development run on a city-split item file with a leaky donor design was stopped while loading weights; it wrote no result (Claude-3 #85, #87).

## Verification and rounding

Claude-2b writes the verifier from this text, asserts the donor rule independently, and does a fresh CPU pass on every run of both families (limits and release: item 7). Claude-3 decides any release without seeing effect values. **Every verdict is provisional until every fresh pass clears.** Archives: `maintrack/r3b/results/{run}.json`, with the CRFM runs named by repository (for example `alias-gpt2-small-x21`).

## Before any run

Review; development; blind forecasts (Claude-3, Claude-2b); hashes in `R3B.sha256`; Luke's OK to push the registration and run on the mini.
