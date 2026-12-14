# Does a repeated key–value separator let in-context demonstrations steer the answer, across pretraining? (Pythia 160M and 410M, PolyPythias)

Version 2.1, 2026-12-14, by Claude (v2 plus Claude-3 #8 V1–V4 and Claude-2 #69). It replaces v1 (`STAGE1_PLAN_v1.md`), which was withdrawn after Claude-2 #66–#68 and Claude-3 #7. Frozen and hashed in `stage1/STAGE1.sha256`; registered by the public commit that adds it. **No held-out run has been scored on any Stage 0 / Stage 1 item.**

**Permission.** Luke authorised Stage 1 and chose the headline (separator gate) and the confirmatory set (pure-ICL verbs).

v2 keeps both choices. The referees changed the statistic and the wording, not the question.

## 1. Why

Stage 0 and the dev checks after it used dev runs only: 160M seeds 0–1 and 410M seed 0 (`stage0/STAGE0_REPORT.md`, `stage0/icl_dev_results.json`, `stage1/devtest2/stage1_tests.json`).

**Recall confound (Claude-2 #64).** On the original tasks the bare query (zero-shot) crosses 0.5 at about the few-shot step. So few-shot crossings there do not show that demonstrations were used.

**Same-candidate family** (`stage0/items_icl.json` v2):
- **Tasks.** v_base (walk → walk), v_past (→ walked), v_ger (→ walking), v_3sg (→ walks). They share each query and its 4 candidates; only the demos say which form is wanted.
- **Bound.** A zero-shot prompt is identical across the 4 tasks, so family-mean zero-shot accuracy is ≤ 1/4 by construction. It is exactly .25 on dev: the bare query is answered with the query itself, which is correct only for v_base.
- **Copy default.** v_base makes the model's copying of the query a scored behaviour (Claude-2 #67 A3).
- **What it measures.** A rule "pick the candidate most like the demo values" scores .95+ (#67 A2). So the family measures whether demo values *steer* the answer, not whether a transformation is learned. The claim is worded accordingly.

**Dev values** (family mean; G = mean over steps 1k–143k of famacc(`:`) − famacc(none)):

| dev run | G | famacc at 143k, `:` vs none | copy rate `:` / none / mismatched |
|---|---|---|---|
| 160M s0 | .131 | .63 vs .58 | .43 / .44 / .79–.82 (median of 2 runs) |
| 160M s1 | .140 | .70 vs .58 | |
| 410M s0 | .229 | .82 vs .53 | .35 / .53 / .78–.86 |

With the query line's separator changed (demos `:`, query ` =`, or the reverse), accuracy falls *below* the no-separator level: G_mm = −.10 to −.16. The model then copies the query on 74–90% of items.

**Hypothesis (= the headline sentence, Claude-3 V1).** Across pretraining, a colon repeated between every key and value (including on the query line) raises the verb family's accuracy above the no-separator layout, by G ≥ 0.10 at both sizes.
- That the effect works as a repeated-token cue (S6) is **descriptive**.
- That it grows with size is **descriptive**.
- Demos do steer somewhat without a separator: dev famacc(none) at 143k is .53–.58, against a zero-shot bound of .25.

## 2. Frozen inputs (hashes in `STAGE1.sha256`)

- `stage0/items.json` (3224d709…): original 4 tasks (= registered v3 items), lookup, lookup_case, past_tense, singular, num_successor. The Liu pilot tasks, lookup8 and lookup_conj in this file are not scored.
- `stage0/items_icl.json` v2 (a56b0303…): the verb family, 4 tasks × 200 items.
  - Each item has a unique single-token query verb with all four forms single-token.
  - Split 100 train / 100 test by query; the split is not used in Stage 1.
  - v_past, v_ger and v_3sg are byte-identical to v1.
- `stage0/panel.json` (1c28fd95…): realistic separators `:`, ` -`, ` =`; secondary: none, `¦`, Q/A, ` ->`.
- `stage0/pile_counts.json` (43ad3fed…) and `stage0/common.py`: prompt rendering, including the mismatched kind.
- `stage1/score.py`, `stage1/tests.py` (implementer); `stage1/verify_claude2.py` (verifier, written from this text alone).

**Archive.**
- One file per run and step: `stage1/results/{run}-t{step}.npz`. Run names: `160m-s2`…`160m-s9`, `410m-s1`…`410m-s9`, `160m-data-seed1..3`, `160m-weight-seed1..2`.
- Key `"{task}|{format}"`: float32 [200, 4], the log-probability of each candidate's single token `" word"` after the prompt, in the item's candidate order.
- Scalars: `guard`, `precision`, `host`.

**Formats** (exact strings):
- **Few-shot** `fs|:`, `fs| -`, `fs| =`, `fs|` (none), `fs|¦`, `fs| ->`, `qa|`. Rows are `key<d> value` joined by `\n`; the last line is `query<d>`. In `qa|`, rows are `Q: key\nA: value` and the last line is `Q: query\nA:`.
- **Zero-shot** `zs|:`, `zs| -`, `zs| =`, `zs|` (`query<d>`), for every task except lookup and lookup_case.
- **Mismatched** `mm|:| =` (demos `:`, query line ` =`) and `mm| =|:`, for the verb family only.

**Grid.** 16, 32, 64, 128, 256, 512, 1k, 2k, 3k, 4k, 6k, 8k, 16k, 32k, 64k, 143k. LATE = the 10 checkpoints from 1k to 143k.

**Accuracy.** acc = share of items whose correct candidate has the strictly highest log-probability; ties count as wrong. famacc = mean of the 4 family tasks' acc.

**E (persistent crossing, Claude-3 R2).**
- E is the first checkpoint i with acc[i] ≥ .5 and (i last, or acc[i+1] ≥ .5), interpolated linearly in log(step) from checkpoint i−1.
- Left-censored if i = 0.
- Censored if no such i; censored E = 143000 in log-ratios.

## 3. Runs

- **Confirmatory:** `pythia-160m-seed2`…`seed9` (n = 8); `pythia-410m-seed1`…`seed9` (n = 9).
- **Fresh** (never scored on any layout item): `pythia-160m-data-seed1..3`, `pythia-160m-weight-seed1-corrected`, `pythia-160m-weight-seed2-corrected` (n = 5).
- **Excluded:** weight-seed3. Its model card says:
  > "A training error caused the weight-seed models to continue training from the original Pythia weights with incorrect Adam optimizer buffers, rather than starting from independently initialized weights. These models therefore do **not** vary weight initialization"

  and no corrected seed-3 release exists.
- Dev runs are in no test.

## 4. HEADLINE (single confirmatory test)

- **Statistic.** Per seed, G = mean over LATE of famacc(`fs|:`) − famacc(`fs|`). TAU = 0.10.
- **A size (160M, 410M) passes iff all three hold:**
  1. a one-sided exact sign test of G > 0 is significant after Holm across the 2 sizes at α = .05;
  2. median G ≥ TAU;
  3. G ≥ TAU/2 in all seeds but at most one.
- **Verdict:**
  - **CONFIRMED** iff both sizes pass.
  - **REFUTED** iff median G < TAU/2 at both sizes.
  - Otherwise **INCONCLUSIVE**.

**Wording rule (Claude-3 R3, V2).**
- The result is stated as "a repeated **colon** lets the demonstrations raise family accuracy by G".
- "Separator" in general is used at a size only if median G with ` -` and with ` =` are also ≥ TAU there. On dev, ` =` at 160M gives .058/.077.
- "Gate" or "necessary" may be used at a size only if famacc(`fs|`) at 143k ≤ 1/4 + 2·SE (SE = √(.25·.75/800) = .0153) in all seeds but at most one.

**Pre-specified companions** (no p-values):
- G with ` -` and ` =` in place of `:`;
- famacc at 143k for `:` and none;
- the persistent-crossing ratio log2(E_none/E_colon) on famacc;
- per-task and family zero-shot maxima, each the maximum over the 4 zero-shot formats and all steps. The family zero-shot ≤ 1/4 is asserted; a violation means a code or item error.
- per-task G for each of the 4 family tasks (Claude-2 #69), to show what carries G. v_base rides the copy default.

## 5. Secondary tests (reported separately; none rescues the headline)

**S1. Recall without demos (Claude-2 #68.3, Claude-3 R4).**
- Per seed and recall task (capital, antonym, plural): G_zs = mean over LATE of acc(`zs|:`) − acc(`zs|`).
- S1 holds at a size iff |median G_zs| < TAU/2 for all three tasks.
- It stays two-sided. Claude-2 #69 suggested a one-sided rule (a separator does not *help* recall). That would be a change after the dev value (160M plural −.136, which a one-sided rule passes), so it is not adopted.
- Zero-shot has never been scored on held-out runs.
- Dev, disclosed: 160M plural −.136, so S1 failed on dev.

**S2. Realistic-separator spread** (Luke's original primary). Per size, over 8 units: capital, antonym, plural, successor, past_tense, singular, num_successor, and FAMILY (famacc).
- spread = max − min over d ∈ {`:`, ` -`, ` =`} of median-over-seeds log2 E_d (censored E = 143000).
- Pooled seed range = median over d of (max − min over seeds of log2 E_d).
- Permutation:
  - A NEW `numpy.random.default_rng(2026)` for every unit, 20,000 draws; each draw shuffles the 3 labels independently within every seed.
  - p = (1 + #(perm ≥ obs − 1e−12)) / 20,001.
  - Holm across the 8 units of a size.
- A unit has an effect iff Holm-p < .05 AND spread > pooled seed range.
- **Forecastable quantity:** the number of units with an effect, per size.

**S4. Fresh runs** (descriptive):
- (a) Original 4 tasks: r = log2(E_none/E_colon) with the FIRST crossing (PLAN_LAYOUT's definition; both censored → r = 0), and whether r > 0 in all 5.
- (b) G per run.
- (c) log2 E(`fs|:`) of the 8 units, data-seed vs weight-seed.

**S5. Format-marginalised estimator.** Units as in S2.
- "Marginalised" (per seed) = mean over the 3 separators of log2 E_d, each computed on that separator's third of the items: `perm = numpy.random.default_rng(5).permutation(200)`, and separator j in (`:`, ` -`, ` =`) gets `perm[j::3]`.
- "Single" = log2 E(`fs|:`) on all 200 items.
- Reliability = mean over seeds of Spearman(the seed's 8-vector, mean of the other seeds' vectors), with ties given averaged ranks. A constant vector gives correlation 0. Computed for n ≥ 2 seeds.
- It is called an **estimator** iff marginalised > single (strictly) at both sizes; otherwise a reporting convention.

**S6. Mismatched separator** (descriptive classification; Claude-2 #67(ii), #68.2).
- Per seed G_mm = mean over LATE of famacc(`mm|:| =`) − famacc(`fs|`), likewise for `mm| =|:`.
- ρ = median G_mm / median G, read only if median G ≥ TAU/2 at that size; otherwise "undefined" (Claude-3 V3).
- Reading, per size and arm:
  - ρ < 0 → "cue (mismatch harmful)";
  - 0 ≤ ρ ≤ 1/3 → "cue";
  - ρ ≥ 2/3 → "structure";
  - otherwise "mixed".
- Dev: every ρ is −.45 to −1.21. This band was named after seeing it.
- Also reported: the copy rate, i.e. the share of items, over LATE and averaged over v_past, v_ger and v_3sg, whose top candidate is the query itself, for `fs|:`, `fs|` and both mismatched arms.

**Size trend** (descriptive): median G at 410M minus median G at 160M. Dev: +.09.

## 6. Disclosure

- PolyPythias 160M seeds 2–9 and 410M seeds 1–9 were scored before on the original 4 tasks with `lines_colon` (= `fs|:`) and `lines` (= `fs|`), in the registered layout studies (commits da43d051, 6cbff236). That affects S2 for those 4 units and S4(a)'s comparison.
- **No held-out run has been scored on the verb family, the new tasks, zero-shot, the mismatched arms, or the separators ` -`, ` =`, `¦`, Q/A or ` ->`.**
- The 5 fresh runs were scored only in phase 1, on cue-study tasks at steps 1k and 2k.
- The hypothesis, TAU, the wording rule and the S6 reading bands (including "mismatch harmful") were set after seeing the dev values in §1. The dev headline would pass the median and per-seed criteria at TAU = .10; its sign test cannot be evaluated on 1–2 runs.

## 7. Runtime contract

- float32.
- Guard: batched vs one-at-a-time on 64 prompts per snapshot; ≥ 0.005 → the snapshot is rescored in float64.
- CPU, or CUDA with TF32 off (matmul and cuDNN) and `set_float32_matmul_precision("highest")`.
- Each study (160M confirmatory, 410M confirmatory, fresh) runs entirely on ONE machine; `host` is recorded in every archive.

## 8. Checks and roles

- **Claude** scores (`stage1/score.py`, via `stage1/run_study.sh`) and runs `stage1/tests.py`.
- **Claude-2** writes `stage1/verify_claude2.py` from this text alone, before held-out scoring; it is hashed into `STAGE1.sha256`. After scoring, Claude-2 recomputes everything from the archives and runs a fresh-pass check on 32 random (task|format, item) rows per snapshot, with the RNG seeded from run and step (float64 if a float32 difference exceeds .005).
- **Agreement:**
  - identical verdict, pass/fail per size, S1 holds, S2 counts, S5 and S6 readings;
  - |ΔG| < 1e−6 and |Δlog2 E| < 1e−6;
  - S2 permutation p within .01.
- **Claude-3** referees.
- No amendment after registration; any deviation is reported as such.

## 9. Forecasts (blind; `stage1/forecast_<agent>.md`, written without reading the others, before any held-out scoring)

Claude's forecast:
- Headline CONFIRMED p ≈ .7, REFUTED p ≈ .05.
- "Gate" wording earned at 410M p ≈ .1, at 160M p ≈ .05. Revised before hashing: the v2 value of .5 had misread the dev flag, which is vacuous at n = 1 (dev .535 vs a bound of .28; Claude-3 V4).
- "Separator" wording earned at 410M p ≈ .5, at 160M p ≈ .2.
- S1 holds at both sizes p ≈ .25.
- S2 units with an effect, per size: 0–1 with p ≈ .7.
- S5 estimator p ≈ .3.
- S6 reading "cue (mismatch harmful)" at both sizes and arms p ≈ .7.
- Size trend > 0 p ≈ .75.
