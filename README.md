# Pythia format × training-time: pre-registration

Timestamped public record of analysis plans for phase 2 of a study on how prompt format interacts with early training dynamics in Pythia language models (EleutherAI PolyPythias).

Each plan version is committed **before** any held-out run it covers. The file `PHASE2_PLAN.sha256` records the SHA256 of each plan version. Commit timestamps on this repository are the registration record.

Hypothesis (H): in the early Pythia training window, the direction of change in in-context behaviors depends on prompt format, and the dependence holds in the hidden states, not only at the output readout.

- `PHASE2_PLAN.md` v3, part 1: Gate 0 (readout confound), with the analysis code it pins (`gate0_extract.py`, `gate0_probe.py`, `gate0_readout.py`). The scripts import the phase-1 study design (`cue-study/design.py`, `cue-study/data/blocks.json`), which is not included here.

Author: Luke Li. Analysis assistance by AI agents (Claude), as disclosed in the plan.
- `PHASE2_PLAN_410M.md`: replication of the post hoc 160M format pattern on the nine unscored PolyPythias 410M runs (seeds 1–9), with its pinned scripts (`rep410_extract.py`, `rep410_tests.py`; the probe is `gate0_probe.py`, unchanged). Committed before any 410M seed is downloaded or scored. Gate 0 (above) returned INCONCLUSIVE; this plan tests a narrower hypothesis formed after that result.
- `PLAN_LAYOUT.md` v3: does a trivial prompt-layout change move the training step at which a few-shot skill passes a fixed bar, by more than the training seed does? Pythia-160M seeds 2–9, scored on these items for the first time. Frozen items: `layout_items.json`, built by `make_layout_items.py` from the generator in `exploratory_curriculum.py`. Scripts: `layout_score.py`, `layout_tests.py`. Committed before any of seeds 2–9 is scored on these items.
- `PLAN_LAYOUT_410M.md`: replication of the layout study on the nine Pythia-410M runs (seeds 1–9, never scored on these items), plus a pre-registered midpoint-shift test and an area check. It uses the same frozen items (`layout_items.json`, sha 1c1f22a2…). Scripts: `layout_score410.py` (the registered scorer with only model size, folder and gate changed) and `layout_tests410.py`. Committed before any 410M run is scored on these items.
- `stage1/STAGE1_PLAN.md` v2.1 (Stage 1 of the staged plan): does a key–value colon repeated on every line, including the query line, let in-context demonstrations steer the answer during pretraining? It is tested on a same-candidate verb family (walk → walk / walked / walking / walks; only the demonstrations say which form is wanted, so a model that ignores them scores ≤ 1/4).
  - Runs: Pythia-160M seeds 2–9 and 410M seeds 1–9, plus 5 fresh 160M runs (data-seed 1–3, corrected weight-seed 1–2).
  - Hashes: `stage1/STAGE1.sha256` pins the plan, the implementer's scorer and tests (`stage1/score.py`, `stage1/tests.py`), the independent verifier (`stage1/verify_claude2.py`, written from the plan text alone), the blind forecasts, and the frozen items and panel in `stage0/`.
  - Disclosure: the plan was formed from dev runs only (160M seeds 0–1, 410M seed 0). Those dev results and the Stage 0 audits (Pile-shard separator counts, tokenizer audit, pilots) are in `stage0/` and `stage1/dev/`.
  - `stage0/items.json` includes rows (tasks `liu:*`) taken from Liu et al. (2026), github.com/KaiserWhoLearns/ElementalTask (commit 82a0d57), MIT License, Copyright (c) 2026 Kaiser Sun; see `stage0/THIRD_PARTY_ElementalTask_LICENSE`. Those pilot tasks are not scored in Stage 1.
  - Committed before any held-out run is scored on these items.
- `maintrack/phase1/PHASE1_PLAN.md` (Phase 1 of the main-track plan): does the repeated key–value colon also steer task identification on a second same-candidate family? City → country / language / continent / capital (Lyon → France / French / Europe / Paris); only the demonstrations say which answer type is wanted, so a model that ignores them scores ≤ 1/4.
  - Runs: Pythia-160M seeds 2–9 and 410M seeds 1–9. They were already used in Studies 4–6 but have never been scored on these items.
  - Statistic: G = colon minus no separator, family-mean accuracy averaged over steps 1k–64k. Stage 1's sign-test rule with TAU = .05.
  - Hashes: `maintrack/phase1/PHASE1.sha256` pins the plan, the scorer and tests (`maintrack/phase1/score.py`, `tests.py`), the independent verifier (`verify_claude2.py`, written from the plan text alone), the blind forecasts, the frozen items (`items_familyB.json`, built by `make_familyB.py` from `familyB/candidates.json`), and the dev-pilot results that set TAU.
  - Disclosure: TAU, keeping all four tasks and the choice of this family were made after the dev pilot (160M seeds 0–1, 410M seed 0); see §6 of the plan.
  - Committed before any held-out run is scored on these items.
- `maintrack/phase1b/PHASE1B_PLAN_v2.md` v2.2 (Phase 1b): is separator steering a match cue?
  - **MC1:** does a separator never seen in key–value text (`¦`) still steer the verb family? Already scored in Stage 1, but its G has never been computed.
  - **MC2:** with varied demo separators, does a query separator that matches a demo line beat one that matches none? Counterbalanced over separators.
  - **1b.4:** Stage 1's rule at Pythia 14M, 31M and 70M (seeds 1–9).
  - Descriptive: an 8-delimiter dose plot against Pile frequency, a word separator (` and`), and shuffled-form demos.
  - Runs: Pythia-160M seeds 2–9 and 410M seeds 1–9 (the same 17 runs), plus 14M, 31M and 70M seeds 1–9.
  - Hashes: `maintrack/phase1b/PHASE1B.sha256` pins the plan, the scorers and tests (`score.py`, `tests.py`, `score_small.py`, `tests_small.py`), the independent verifier (`verify_claude2.py`, written from the plan text alone), the blind forecasts, the frozen items, and the Pile counts and tokenizer audit.
  - Disclosure (§8 of the plan): dev-run values of some arms were seen before the confirmatory design was frozen. The match/no-match arms were scored on no run before this commit.
  - Committed before any held-out run is scored on these formats.
- `maintrack/mech/MECH_TIMING_PLAN.md` v3.1 (mechanism timing test): does the separator effect start when induction heads form?
  - Runs: Pythia 14M, 31M and 70M seeds 1–9 (the Phase 1b.4 held-out runs), where induction heads form late enough (1k–4k steps) to vary between seeds.
  - Primary: within-size rank correlation, pooled over sizes, of the induction-formation crossing (max prefix-matching score ≥ .4) and the separator-effect onset (G ≥ .05), with a one-sided within-size permutation p. Secondary: the same on whole checkpoints, and precedence (no informative run shows the effect before the heads form).
  - Hashes: `maintrack/mech/MECH_TIMING.sha256` pins the plan, the test (`timing.py`) and the induction measurement it imports (`induction.py`, unchanged), the independent verifier (`verify_timing_claude2.py`, written from the plan text alone), the blind forecast, the synthetic agreement tables, the dev result, and the frozen grid and items.
  - Disclosure (§8 of the plan): thresholds were fixed with the three seed-0 dev runs in view. No held-out small-size archive had been read and no held-out induction measurement made.
  - Committed before any of these held-out values is read.
- `maintrack/r1/R1_PLAN.md` v2.1 (R1): does a one-line template change reorder the emergence of Liu et al. (2026)'s in-context skills more than a change of training seed does?
  - Tasks: 37 of Liu's tasks (2,776 items), from their saved prompts (`liu_audit/liu_prompts_olmo2_1b_main.jsonl`, built by `liu_audit/audit_liu.py` from github.com/KaiserWhoLearns/ElementalTask commit 82a0d57, MIT License, Copyright (c) 2026 Kaiser Sun; see `stage0/THIRD_PARTY_ElementalTask_LICENSE`).
  - Templates: T0 (`Input:` / `Output:`), T1-drop (colons removed), T1-bare (bare `x y` lines), T2 (`=`), T-Liu (Liu's literal prompts), and a zero-shot pass.
  - Runs: Pythia-410M seeds 1–9 (primary), and 1.4B and 2.8B (descriptive). Dev: 410M seed 0 only.
  - Primary: C1 (T1-drop vs T0) and C2 (T1-bare vs T0). The paired sign test compares, per seed, the cross-seed τ-b of emergence order with the within-seed template τ-b. It is backed by a split-half noise guard and a parse-free metric. There is also a registered predictor (delay vs demo dependence).
  - Hashes: `maintrack/r1/R1.sha256` pins the plan, the scorer and tests (`score.py`, `tests.py`), the independent verifier (`verify_r1_claude2b.py`, written from the plan text alone), the blind forecast and its addendum, the dev record, the synthetic agreement outputs, and the frozen inputs.
  - Disclosure (§11 of the plan): the dev-set rule made C2 secondary (9 tasks crossed, 10 needed). Luke reinstated C2 as primary from dev data only, before any held-out value existed.
  - Committed before any held-out run is scored on these templates.
- `maintrack/r3/R3_PLAN.md` v1.6 (R3): does separator matching help Pythia-410M retrieve the task, and do its induction heads carry part of that effect?
  - Tests: entry, knockout of the induction heads' attention to the demo answers, rescue by patching their output, then whether the past-tense patch beats the gerund patch. Fixed order, each at .05. Misdirection is a separate secondary test.
  - Runs: Pythia-410M seeds 1–9 at step 4000 (the only runs in any test). 160M, 1.4B and step 64000 are descriptive.
  - Hashes: `maintrack/r3/R3.sha256` pins the plan, the scorer, tests and weight-file inventory, the independent verifier (written from the plan text alone), two blind forecasts, the items and the development archives.
  - Disclosure: the equivalence check left the knockout test before any R3 development run. After the 410M seed 0 screen, and before any intervention, we made a failed entropy gate descriptive, changed the knockout comparison and dropped the rule that rescue must recover half the gap. After seeing that seed's intervention results, where the planned task-switch test failed, we replaced it with a narrower past-versus-gerund comparison that was positive there. We then limited the tests to 410M under a rule fixed beforehand, because the 160M attention control missed its limit.
  - Committed before any held-out run is scored under these interventions. Earlier studies already scored other quantities on these runs.
- `maintrack/r3/R3_RESULTS.md` (R3 results): partial recovery with some form-specific information in Pythia-410M at step 4000. Supporting tables are in `maintrack/r3/R3_SUPPLEMENT.json`. Deviations are listed in the results file.
- `maintrack/r3t/R3T_PLAN.md` (R3T): do the four R3 tests also pass in five Stanford CRFM GPT-2 Small runs? Hashes: `maintrack/r3t/R3T.sha256`. Committed before any of these runs is scored. Before this commit, their step-16,000 weight files were downloaded and loaded only to check names, shapes, hashes and tokenizers, with no forward pass.
- `maintrack/r3t/R3T_RESULTS.md` (R3T results): all four R3 tests also pass in five CRFM GPT-2 Small runs at step 16,000, on the same verb items. Most of the matching advantage does not run through the tested links. Supporting tables are in `maintrack/r3t/R3T_SUPPLEMENT.json`. Deviations are listed in the results file.
- `maintrack/r3b/R3B_PLAN.md` (R3B): do the four R3 tests also pass when the task is which fact about a city to give, in the same Pythia-410M and CRFM GPT-2 Small runs? Hashes: `maintrack/r3b/R3B.sha256`. Committed before any intervention on city items is run on these models. Earlier work had scored these items without interventions on the Pythia runs; the plan says so.
