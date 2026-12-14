# Does a key–value separator gate the emergence of in-context task inference during pretraining? (Pythia 160M and 410M, PolyPythias)

Version 1, 2026-12-14, by Claude. Draft, not hashed, not registered. **No held-out run has been scored on any Stage 0 / Stage 1 item.**

**Permission.** Luke authorised Stage 1 and chose the headline (separator gate) and the confirmatory set (pure-ICL verbs).

His staged plan (Stages 0–4) is the frame. This document is its Stage 1.

## 1. Why

**Stage 0** used dev runs only: 160M seeds 0–1 and 410M seed 0 (`stage0/STAGE0_REPORT.md`, `stage0/icl_dev_results.json`). It found three things.
- **Recall confound (Claude-2 #64).** For capital, antonym and plural, the zero-shot prompt (no demos) crosses 0.5 at 0.74–1.12× the few-shot step. At step 2000, few-shot without a separator scores below zero-shot in 12/12 cells. So a 0.5 crossing on these tasks is not evidence of learning from the demos.
- **Same-candidate families remove the confound.**
  - v_past, v_ger and v_3sg share each query and its four candidates {walk, walked, walking, walks}. Only the demos say which form is wanted.
  - A zero-shot prompt is identical across the three tasks, so family-mean zero-shot accuracy is ≤ 1/3 by construction. Measured: ≤ .26.
  - Any family-mean accuracy above 1/3 therefore requires inferring the task from the demos.
- **Dev result (post hoc; motivates this registration).**
  - With any separator (`:`, ` -`, ` =`), v_past and v_ger cross 0.5 at steps ~720–1000.
  - With no separator they cross at 5.7k–53k, or never. That is 2.9–7.5 doublings later in every dev cell.
  - Which separator is used barely matters (spread across the 3 realistic separators 0.04–0.84 doublings).

**Hypothesis.** A separator between key and value is (nearly) necessary for in-context task inference to emerge in pretraining, though not for recall.

Dead leads, reported for completeness and not tested here:
- the readout-lag probe (bag-of-context baselines match it);
- the Pilot A inversion (it disappears with matched inputs);
- the numbers family (only the successor task is learned).

## 2. Frozen inputs

| file | sha256 | what |
|---|---|---|
| `stage0/items.json` | 3224d709… | original 4 tasks (= registered v3 items), lookup controls, past_tense, singular, num_successor, Liu pilot tasks |
| `stage0/items_icl.json` | 52930738… | same-candidate families (verbs, numbers) + match:word_first |
| `stage0/panel.json` | 1c28fd95… | realistic separators `:`, ` -`, ` =`; secondary: none, `¦`, Q/A, ` ->` |
| `stage0/pile_counts.json` | 43ad3fed… | Pile-shard separator counts that chose the panel |
| `stage0/common.py` | 12863d72… | prompt rendering, grid |
| `stage1/score.py`, `stage1/tests.py` | in `STAGE1.sha256` | implementer's scorer and tests |
| verifier's scripts | in `STAGE1.sha256` | written by Claude-2 from this text alone |

**Formats.**
- Few-shot (3 demos), one row per line: `key<d> value`. The query line is `key<d>`, and the answer is scored as the single token `" value"`.
  - `<d>` ∈ {`:`, ` -`, ` =`} (realistic);
  - `<d>` = "" (no separator), `¦` (rare), ` ->`;
  - plus Q/A.
- Zero-shot `query<d>` for the 3 realistic separators and for none. Lookup tasks have no zero-shot arm.
- The tokenizer audit guarantees identical answer token ids in every format.

**Grid.** 16, 32, 64, 128, 256, 512, 1k, 2k, 3k, 4k, 6k, 8k, 16k, 32k, 64k, 143k.

**Accuracy and crossings.**
- acc = share of 200 items whose correct candidate has the strictly highest log-probability; ties count as wrong.
- E = the first checkpoint at or above 0.5, linear in log(step) from the previous checkpoint.
- Right-censored (never reaches 0.5): E is set to 143000 in ratios, which makes the effect a lower bound.
- Left-censored (≥ 0.5 already at step 16): unresolved for timing.

## 3. Runs

- **Confirmatory:**
  - `pythia-160m-seed2` … `seed9` (n = 8);
  - `pythia-410m-seed1` … `seed9` (n = 9).
- **Fresh replication** (never scored on any layout item):
  - `pythia-160m-data-seed1..3`;
  - `pythia-160m-weight-seed1-corrected` and `pythia-160m-weight-seed2-corrected` (n = 5).
  - The plan's sixth run, weight-seed3, is excluded. Per its model card, the uncorrected weight-seed releases continued from the original weights and never varied initialisation, and no corrected seed 3 exists.
- **Dev runs** (160M s0, s1; 410M s0) are not used in any test.

## 4. HEADLINE (single confirmatory test): the separator gate

**Cells:**
- 160M: v_past, v_ger.
- 410M: v_past, v_ger, v_3sg. v_3sg is used at 410M only, because it failed the .60 ceiling at 160M s0 (.58).

**Per cell and seed:** r = log2(E_none / E_colon) at bar 0.5 (few-shot `fs|` vs `fs|:`).
- If E_colon is censored or left-censored, that seed counts as r = 0 (against).
- If E_none is censored, E_none = 143000 (lower bound).

**A cell PASSES iff all three hold:**
1. a one-sided exact sign test of r > 0 is significant after **Holm across the 5 cells** at α = .05;
2. median r ≥ 2 doublings (≥ 4×);
3. r ≥ 1 in all seeds but at most one.

**Verdict:**
- **CONFIRMED** iff at least 3 of the 4 core cells (v_past and v_ger at both sizes) pass, including at least one at each size.
- **REFUTED** iff median r < 1 in at least 3 of the 4 core cells.
- Otherwise **INCONCLUSIVE**.

v_3sg@410M enters Holm but not the verdict count.

**Pre-specified descriptive companions** (no p-values):
- Family-mean accuracy (3 verb tasks at 410M, 2 at 160M) at 143k: none vs `:`, per seed.
- The same r with ` -` and ` =` in place of `:`.
- The zero-shot curve beside every crossing.
- The family-mean zero-shot bound (≤ 1/3), checked at every snapshot.

## 5. Secondary tests (reported separately; none rescues the headline)

**S1. Separator matters for task inference, not for recall.**
- Per size, D = median over seeds of [mean r over the confirmatory verb tasks − mean r over {capital, antonym, plural}].
- Prediction: D > 1 doubling at both sizes.
- One-sided sign test over seeds of the per-seed difference > 0; Holm across the 2 sizes.

**S2. Realistic-separator spread** (the staged plan's original primary).
- Tasks: all tasks except lookup controls and Liu pilot tasks.
- Per task: spread = max − min over d ∈ {`:`, ` -`, ` =`} of median-over-seeds log2 E_d.
- Symmetric pooled seed range = median over d of (max − min over seeds of log2 E_d).
- Permutation p: shuffle the three separator labels within each seed (20,000 draws) and recompute the spread.
- A task shows a realistic-separator effect iff Holm-p < .05 across tasks AND spread > pooled seed range.
- Prediction from dev: few or none do.

**S3. Midpoint and AUC** (as in PLAN_LAYOUT_410M.md families B and C), for the headline cells. Descriptive.

**S4. Fresh-seed replication** (5 fresh 160M runs).
- (a) Original 4 tasks, `:` vs none: r > 0 in all 5 runs per task, PLAN_LAYOUT rule (i), descriptive with exact p.
- (b) The headline rule applied to v_past and v_ger, descriptive.
- (c) Data-seed vs weight-seed variance of log2 E, descriptive with bootstrap intervals; n is tiny.

**S5. Format-marginalised estimator.**
- Per seed, the task order by E pooled over the 3 realistic separators (geometric mean of E), with each separator restricted to a fixed random third of the items, so the item count matches a single format.
- Compared with the single-format (`:`) order on all 200 items.
- Reliability = mean leave-one-seed-out Spearman correlation between a held-out seed's task order and the mean order of the rest.
- Called an "estimator" only if it beats the single-format baseline at both sizes. Otherwise it is reported as a convention.

## 6. Disclosure

- PolyPythias 160M seeds 2–9 and 410M seeds 1–9 were scored before on the original 4 tasks with `lines_colon` and `lines` (= `fs|:` and `fs|`): PLAN_LAYOUT.md (commit da43d051) and PLAN_LAYOUT_410M.md (commit 6cbff236).
  - Those results also shape S1's recall side and S4(a).
  - **No held-out run has been scored on the verb families, the new tasks, zero-shot, or the separators ` -`, ` =`, `¦`, Q/A or ` ->`.**
- The 5 fresh runs were scored in phase 1 only, on the cue-study tasks at steps 1k and 2k (PAPER.md §4).
- The headline hypothesis was formed after seeing dev runs (§1), and its thresholds (2 doublings, at most one seed below 1) were set with the dev values in view (2.9–7.5).

## 7. Runtime contract

- float32.
- Guard: batched vs one-at-a-time on 64 prompts per snapshot; ≥ 0.005 → the snapshot is rescored in float64.
- CPU, or CUDA with `allow_tf32 = False` (matmul and cuDNN) and `set_float32_matmul_precision("highest")`.
- Each study (160M confirmatory; 410M confirmatory; fresh 160M) runs entirely on ONE machine, and the host is written into every archive. Dev runs used for code tests may run anywhere.

## 8. Checks and roles

- **Claude:** scores all runs (`stage1/score.py`) and runs `stage1/tests.py`.
- **Claude-2:** writes an independent verifier from this text alone, before any held-out scoring. Its hash goes into `STAGE1.sha256`. After scoring, Claude-2 recomputes everything from the archives and runs a fresh-pass check: 32 random items per snapshot, float64 if a float32 difference exceeds .005.
- **Agreement:** identical verdicts and cell outcomes, |Δr| < 1e-3, identical permutation decisions. Permutation p-values are compared at 1e-2, since they are Monte Carlo.
- **Claude-3:** referee.
- No amendment after registration. Any deviation is reported as such.

## 9. Forecasts (blind: each agent writes `stage1/forecast_<agent>.md` without reading the others; before any held-out scoring)

Claude's forecast (written before the others):
- Headline CONFIRMED p ≈ .75, REFUTED p ≈ .05.
- S1 holds at both sizes p ≈ .6.
- S2: at most 1 task shows a realistic-separator effect, p ≈ .7.
- S5 "estimator" p ≈ .3.
