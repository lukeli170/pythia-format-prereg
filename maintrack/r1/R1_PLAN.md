# R1 plan: does a template change reorder skill emergence more than a seed change? (v2.1 FROZEN, Claude-1b, 2026-12-16)

Status: FROZEN for registration (2026-12-16). No held-out run has been scored. Values marked **[dev]** are fixed from the dev run (`maintrack/r1/score.py` on 410M seed 0, all 26 checkpoints; §11) before freezing. A verifier must be able to reimplement every statistic from this text alone.

Sources:
- `PLAN_R123.md` §R1;
- Luke's template decision (2026-12-16): T0 wraps every task in Input/Output, and Liu's own prompts are kept as T-Liu.

v1 applies Claude-3 #30 (R1–R5, Q1–Q6) and Claude-2b #24–#26 (V1–V7, B1–B2, P1–P9). v2 applies Claude-3 #31 (F1, F2). The change lists are in §14.

## 1. Question and claim

Liu et al. (2026, arXiv 2604.08510) report that skills emerge in a stable order across models. Their prompts use one layout per task.

**R1 asks:** does a one-template change reorder emergence more than changing the random seed does? Can a task's demo dependence predict which tasks move?

**Allowed headlines** (the wording rule is in §7.5):
- "on Pythia-410M, changing the template reorders skill emergence more than changing the training seed"; or
- "the template changes which skills cross Liu's threshold first".

R1 says nothing about model families; they are descriptive only (§9).

## 2. Runs

| role | runs | HF repo |
|---|---|---|
| dev (all choices fixed here) | 410M s0 | EleutherAI/pythia-410m |
| held-out, primary tests | 410M s1–s9 | EleutherAI/pythia-410m-seed{1..9} |
| held-out, descriptive | 1.4B, 2.8B | EleutherAI/pythia-1.4b, -2.8b |
| secondary, descriptive | OLMo-2-1B early training | allenai/OLMo-2-0425-1B-early-training |
| optional, cut first | 12B | EleutherAI/pythia-12b |

- The scorer refuses every held-out run unless `maintrack/r1/R1.sha256` contains `github.com/lukeli170/pythia-format-prereg/commit/`.
- **Symmetric cap (Claude-3 R4).** Every primary and secondary statistic uses only checkpoints ≤ 64k, in every run. This sits below both weight resets (Phase 0.2a: 410M s3 between 75k and 76k, s4 between 122k and 123k). Step 143k is scored for description only; for s4 it is not reported.

## 3. Checkpoint grid [dev]

- **G (used by every test):** 512; 1k to 20k every 1k (20 steps); 24k, 32k, 48k, 64k. That is 25 checkpoints.
- **Descriptive only:** 143k.
- Every listed step exists in all four Pythia repos (`list_repo_refs`, 2026-12-16: 154 branches each, every 1k to 20k present).
- Why it is dense early: on Liu's grid, 7 of 13 arrow-task crossings at 410M s0 tie at step 6000 (`maintrack/r123/liu410_s0_crossings.txt`).
- Each checkpoint is downloaded once and scored under every template, then deleted.

## 4. Tasks and items

**Frozen input:** `liu_audit/liu_prompts_olmo2_1b_main.jsonl`, Liu's literal saved prompts (8,913 rows: task, prompt, target).

**Rows.** Within a task:
- every copy of a prompt that occurs more than once is dropped. All 4 such prompts are in `simple_icl_translate_fr_eng` and carry two different targets, for example `haut` → high and up.
- Rows with an empty (whitespace-only) target are dropped.

**Eligible tasks.** A task is eligible iff all of these hold:
- (i) every remaining row parses (§4.1) into ≥ 3 demos (x, y) and a query q, each on one line;
- (ii) it has ≥ 20 remaining rows;
- (iii) it is not one of Liu's defective templates (`LIU_AUDIT.md` §2): `string_analogy`, `token_reversal`, `part_of_speech`, `basic_arithmetic`;
- (iv) it is not an aggregate file (`simple`, `compositional`, `textfrct`);
- (v) no two eligible tasks have identical row sets (asserted). `simple_icl` is a row-for-row copy of `simple_icl_country_to_currency` (198/198) and is dropped.

This gives **37 tasks** (4,647 items; 2,776 after the cap):
- 22 `compositional_*` and 9 `simple_icl_*` arrow tasks;
- 6 Input/Output tasks: `copying`, `logical_ops_conjunction`, `logical_ops_negation`, `math`, `multistep_arithmetic_two_step`, `multistep_arithmetic_three_step`.

The list, the n per task and the cluster ids are frozen in `maintrack/r1/tasks.json`.

**Item cap.** N_CAP = 100 per task: the first 100 rows after sorting the task's rows by sha256(prompt). Prompts are unique after the row rules (asserted). The item id is the row's 0-based index in the frozen jsonl.

**Clusters (Claude-3 R3).** Tasks are clustered by the connected components of the graph "two tasks share ≥ 10 distinct parsed query inputs". This gives 14 clusters of sizes 9, 5, 5, 3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1:
- translate eng→fr with plural;
- translate fr→eng;
- translate sp→eng;
- gerund;
- lower;
- upper;
- country;
- 7 singletons.

Arrow tasks in one cluster share queries, so they are not independent units.

### 4.1 Parsing

- **Arrow prompts** (the first line contains ` -> `):
  - lines = prompt.split("\n");
  - demos = each line but the last, split at the first " -> ";
  - q = last line minus its trailing " ->".
- **Input/Output prompts** (start with "Input: "):
  - blocks = prompt.split("\n\n");
  - each demo block is "Input: x\nOutput: y";
  - the last block is "Input: q\nOutput:".
- The target y* is the row's `target`.

## 5. Templates

These are exact strings. Demos are concatenated, followed by the query, with nothing else.

| name | demo k | query |
|---|---|---|
| T0 | `Input: {x}\nOutput: {y}\n\n` | `Input: {q}\nOutput:` |
| T1-drop | `Input {x}\nOutput {y}\n\n` | `Input {q}\nOutput` |
| T1-bare | `{x} {y}\n` | `{q}` |
| T2 | `Input = {x}\nOutput = {y}\n\n` | `Input = {q}\nOutput =` |
| T-Liu | Liu's literal prompt string, unchanged | |
| ZS (0-shot T0) | none | `Input: {q}\nOutput:` |

- For Liu's Input/Output tasks, T-Liu equals T0 (asserted).
- **Primary comparisons:** C1 = T1-drop vs T0, and C2 = T1-bare vs T0.
- **Secondary:** C3 = T2 vs T0, and C4 = T-Liu vs T0.

## 6. Decoding, metrics, archive and the emergence step

### 6.1 Decoding

Liu's decoding:
- greedy, float32;
- the prediction is the first line of the stripped output, `out.strip().split("\n")[0]`;
- generation stops when the output, with leading whitespace removed, contains a newline, or at MAX_NEW = 32 new tokens [dev].

Liu allow 100 tokens. With MAX_NEW = 32 a long first line is cut short, so the stored `pred` can differ from Liu's. EM can differ only if more than 20 punctuation or whitespace tokens come before a target of ≤ 12 tokens (≤ 12 is asserted on all targets). PF uses teacher forcing and does not depend on MAX_NEW. The dev check with MAX_NEW = 100 is in §11.

### 6.2 Per-item correctness

- **EM (primary).** Correct iff there is a k ≥ 0 such that the first k characters of pred all lie in `string.punctuation + string.whitespace`, and `pred[k:].strip() == y*.strip()`. **Case-sensitive.**
  - Only the prediction loses characters; the target never does.
  - Case matters (Claude-3 #31 F1): on 6 tasks (lowercase, uppercase, and the four lower/upper_reverse_first/last tasks) the query differs from the target only in case (`B` → `b`). So under a lowercased match, copying the query scores 26/26.
  - So ": -4" and "-4" are right for the target "-4", and "4" is wrong (Claude-2b B1: 4 `math` targets are negative).
- **EM-strict (Liu's, the replication line).** `pred.lower().strip() == y*.lower().strip()`. It is case-insensitive like Liu's, so the 6 case tasks above are trivially solved by copying under it. That is reported as such.
- **PF, "parse-free" (Claude-3 Q4).** Teacher forcing; case-sensitive (exact tokens).
  - The item is correct iff, for c = " " + y* or for c = ": " + y*, every token of c is rank 0 at its position. Rank r = the number of vocabulary tokens with a strictly higher log-prob.
  - The prompt and c are tokenized separately and concatenated.
  - PF differs from EM only in termination and in the stripped prefix, so it answers the parsing objection and nothing more.
  - PF is scored for every few-shot template. For ZS only the c = " " + y* log-prob is kept (for §8's fallback).

### 6.3 Archive (Claude-2b P1)

One file per checkpoint: `maintrack/r1/results/{run}-t{step}.json`. It holds:
- run, step, device, host and torch version;
- the guard values (§10);
- `rows`: one entry per (template, item id). The keys are exactly `template` (one of `T0`, `T1drop`, `T1bare`, `T2`, `TLiu`, `ZS`), `item` (the 0-based row index in the frozen jsonl), and:
  - `pred`: the raw first line;
  - `ranks_sp` and `ranks_colon`: the per-token ranks for c = " " + y* and c = ": " + y*;
  - `lp_sp` and `lp_colon`: the summed log-probs.
  - For ZS: `pred` and `lp_sp` only.

The verifier recomputes EM, EM-strict and PF from these.

### 6.4 Accuracy and emergence step

- acc(run, task, template, metric, step) is the mean correctness over the task's items. It is raw: no smoothing.
- **Emergence step E (persistent, Claude-3 Q2).** E(run, task, template, metric, bar) is the first step g_i in G with acc(g_i) ≥ bar and acc(g_{i+1}) ≥ bar. The last step of G (64k) needs only itself.
- The primary bar is .5; .8 is secondary.
- If no step qualifies, E = E_never = 80,000: one nominal checkpoint beyond 64k. All never-crossers tie at the bottom.

## 7. Primary test (per comparison C ∈ {C1, C2}; metric EM; bar .5; runs 410M s1–s9)

**Task set S_C (pooled):** the eligible tasks with E < E_never under T0 or under T1 in at least one of the 9 held-out seeds. The set is fixed per comparison and metric and used for every seed.

**Orders.** For a run s and template T, o_T(s) is the vector of log2 E over S_C, in tasks.json order.

**Kendall's τ-b (Claude-2b P2).**
τ(x, y) = Σ_{i<j} sgn(x_i − x_j) sgn(y_i − y_j) / √( Σ_{i<j} sgn(x_i − x_j)² · Σ_{i<j} sgn(y_i − y_j)² ).
τ = 0 if either sum under the root is 0. This equals `scipy.stats.kendalltau(x, y, variant="b")`.

**Median.** The per-task median over seeds is `numpy.median`; with an even count, it is the mean of the middle two.

### 7.1 Test 1 (template vs seed, paired)

For each seed s:
- w_s = τ(o_T0(s), o_T1(s));
- x_s = mean over the 8 seeds s' ≠ s of ½ [τ(o_T0(s), o_T0(s')) + τ(o_T1(s), o_T1(s'))];
- D_s = x_s − w_s.

The statistic is k = #{D_s > 0}; D_s = 0 counts as a failure.
- p1 = P(Bin(9, ½) ≥ k), one-sided. 8/9 gives .0195 and 7/9 gives .0898, so **passing needs 8/9** after Holm.
- Holm over the primary comparisons C1 and C2 (§11: C2 kept primary by Luke's disclosed decision) at α = .05.
- The D_s share seeds through x_s, so they are not independent and p1 is approximate (Claude-3 R5).

### 7.2 Test 2 (noise guard, with a cluster bootstrap)

- M_T = the per-task median over the 9 seeds of log2 E.
- R = the mean, over T ∈ {T0, T1} and over all 126 splits of the 9 seeds into 4 + 5, of τ(per-task median over half A, per-task median over half B).
  - Splits are enumerated as `itertools.combinations(seeds, 4)` = half A, with the rest as half B.
- δ = τ(M_T0, M_T1) − R.
- **Cluster bootstrap:** B = 10,000, `rng = numpy.random.default_rng(20261216)`.
  - Each replicate makes one call, `rng.integers(0, K, K)`, where K = the number of clusters among S_C's tasks.
  - Draw value c denotes the c-th smallest tasks.json cluster id among S_C's tasks (0-based). The resampled set is the concatenation, in draw order, of all S_C tasks in each drawn cluster (in tasks.json order within a cluster), with duplicates kept (Claude-2b #28).
  - δ* is recomputed on that set, with R* computed on the same set.
- **Pass iff** δ < 0 and #{δ* ≥ 0} / B < .05.
- Half medians are noisier than 9-seed medians, so R is biased low and the guard is conservative.

### 7.3 Test 3 (the parse-free metric agrees)

Compute D_s as in Test 1 with metric PF. PF uses its own S_C, built by the same rule from PF crossings. **Pass iff** the median of the 9 D_s is > 0. There is no sign test.

### 7.4 Verdict

Per comparison, **REORDERS** iff Test 1 (Holm), Test 2 and Test 3 all pass. Otherwise **NOT SHOWN**.

### 7.5 Wording rule: level vs curriculum (Claude-3 R2, option b)

An absolute bar lets a uniform accuracy penalty read as reordering. Flat-curve tasks are delayed a lot, and tasks near .5 fall to E_never. So, for each comparison that REORDERS, also run **Test 1-rel**:
- Test 1 with E computed at a relative bar: .5 × the max of acc over G for that (run, task, template), with the persistent rule.
- If that max is < .1, E = E_never.
- S_C is rebuilt by the same rule. Passing needs 8/9 with D_s > 0; no Holm (it is a wording gate, not a test).

The claim is chosen by this table:

| result | allowed claim |
|---|---|
| REORDERS and Test 1-rel passes | "reorders skill emergence" |
| REORDERS and Test 1-rel fails | only "the template changes which skills cross Liu's threshold first", not "reorders the curriculum" |

## 8. Registered predictor (separate family; Holm over the same primary comparisons as §7.1)

For each task in S_C (EM, bar .5) and each seed s:
- **Delay:** d = log2 E_T1 − log2 E_T0.
- **Demo dependence:** DD = .5 − acc(s, task, ZS, EM, step E_T0(s)). When E_T0 = E_never, use step 64k.

Take seed medians per task: d̄, DD̄, and ē0 = the median log2 E_T0.

**Fallback, registered (Claude-3).** If more than half of S_C's tasks have DD̄ = .5 exactly (zero-shot EM is 0 at emergence), DD is replaced by DD_lp = −(the mean over items of lp_sp / L, under ZS at step E_T0(s)). L is the number of tokens of " " + y* under the run's own tokenizer (`AutoTokenizer.from_pretrained(repo).encode(" " + y*)`; Pythia's adds no special tokens), so the measure is per token (Claude-3 #31 F2): the zero-shot log-prob deficit. The same rule applies to the seed medians. Both are reported; the one this rule picks is the test.

**Statistic:** the partial Spearman of d̄ and DD̄ given ē0. Rank each variable (average ranks for ties), take the Pearson correlations of the ranks, then r = (r_dD − r_de r_De) / √((1 − r_de²)(1 − r_De²)).

**p-value:** 10,000 permutations, `rng = default_rng(20261217)`.
- Per iteration: `perm = rng.permutation(n)`, apply it to DD̄, re-rank, and recompute r*.
- p = (1 + #{r* ≥ r}) / 10,001, one-sided.

**Prediction:** r > 0 with Holm-adjusted p < .05.

## 9. Secondary and descriptive (labeled as such; no claims from them)

- The share of task pairs in S_C whose order flips by ≥ 2 checkpoints (seed medians).
- The disattenuated ratio τ(M_T0, M_T1) / R, which can exceed 1.
- C3 (T2 vs T0) and C4 (T-Liu vs T0) by the §7 rules, with no correction.
- EM-strict curves (the replication line); everything at bar .8; everything without tasks of n < 50 (Claude-3 Q3).
- **1.4B, 2.8B and OLMo-2-1B:** w = τ(o_T0, o_T1) per run, placed against the 410M cross-seed τ distribution. Cross-family: w against Liu's ρ range, with the caveat that ρ ≠ τ-b.
- Step 143k accuracies.
- The rate of T1-drop outputs that begin with `:` (pooled over G only).
- The EM/PF disagreement rate per template (pooled over G only).
- Dependence among tasks in one cluster also affects how τ should be read (Claude-3 R3).

## 10. Runtime contract and checks

- float32 on MPS (or CPU), with log-softmax in float64 on CPU. One machine per model size.
- **Per checkpoint:** batched generation must equal one-prompt-at-a-time generation on 48 evenly spaced prompts, and the summed log-probs must agree within .005. If either fails, the checkpoint is rescored on CPU in float32 at batch 1.
- **Claude-2b fresh pass (P7):** per held-out run, one checkpoint, index = int(sha256(run).hexdigest()[:8], 16) mod 25 into G. It is rescored on CPU; every flip in EM or PF is reported item by item.

## 11. Dev-fixed values (to be filled from the dev run before freezing)

Filled 2026-12-16 from the 26 dev archives `maintrack/r1/results/410m-s0-t*.json` (every guard passed; largest log-prob gap 3.1e-04, at 143k) by `maintrack/r1/dev_values.py`, which writes `maintrack/r1/dev_values.json`.

- **MAX_NEW = 32 is kept.** Dev 410M s0 steps 512, 6000 and 64000 were rescored with MAX_NEW = 100 (16,656 rows each). `pred` differs in 273, 75 and 23 rows (long first lines that 32 tokens cut short). EM differs in 0 rows, and the ranks differ in 0 rows. Guards 48/48.
- **Grid.** 15 tasks cross .5 under T0 on G. One more, `simple_icl_translate_sp_eng`, is ≥ .5 only at 143k. G is kept.
- **C2 status (Q1, agreed by Claude-3).** The rule was: C2 is primary only if ≥ 10 eligible tasks cross .5 under T1-bare on dev 410M s0. **Result: 9 tasks cross**, one short of the rule. **Deviation, disclosed: Luke reinstated C2 as primary on 2026-12-16, before freezing and before any held-out value existed.** Reason: on dev 410M s0 the within-seed τ-b against T0 is .967 for T1-drop and .599 for T1-bare, so the dev evidence puts the template effect in C2. The decision used dev data only. Claude-3 (#32) recommended keeping the rule. So C2 is primary: Holm in §7.1 and §8 runs over C1 and C2 (`C2_PRIMARY = True` in tests.py and in the verifier). With two primaries, 8/9 still passes Test 1 after Holm (2 × .0195 = .039).
  - Crossings under EM on dev: T0 15, T1-drop 14, T1-bare 9, T2 14, T-Liu 15 (PF gives the same counts).
- **T1-drop leading `:`** (G only, not 143k). 2 of 69,400 outputs (2,776 items × 25 steps; 2.9e-05).
- **EM/PF disagreement,** pooled over G only (not 143k): T0 .14%, T1-drop .17%, T1-bare .45%, T2 .20%, T-Liu .32%.
- **ZS EM at E_T0.** On the dev C1 task set (15 tasks), ZS EM is exactly 0 on 12. **So §8's fallback is expected to fire: DD_lp is expected to be the test.** Only `logical_ops_conjunction` (.30) is far from 0.
- **Cost, measured at 410M s0 step 2000 on MPS:** 14,980 generations (412 s) plus 30,536 teacher-forced passes (440 s), about 14.5 min per checkpoint. That is about 6.5 h per 410M run over 26 checkpoints, and about 2.5 days of the Mac for 410M s1–s9.
  - Levers for Luke are in §13.

## 12. Files to hash at registration

- This plan; `maintrack/r1/tasks.json`; `maintrack/r1/score.py`; `maintrack/r1/tests.py`;
- Claude-2b's verifier `maintrack/r1/verify_r1_claude2b.py`; Claude-3's blind forecast `forecast_r1_claude3.md` and its dated addendum `forecast_r1_claude3_addendum.md` (written after the C2 decision, still before any held-out value);
- the dev record: `dev_values.py`, `dev_values.json`, `maxnew_check.txt`;
- the synthetic check: `synth_r1.py` and its outputs `synth_reorder/r1_tests.json`, `synth_same/r1_tests.json` (the verifier agrees on both);
- the frozen inputs `liu_audit/liu_prompts_olmo2_1b_main.jsonl` (built by Claude-3's `liu_audit/audit_liu.py` from `stage0/ext/ElementalTask` commit 82a0d57, MIT License).

## 13. Open for Luke

- **Cost** (Claude-3: do not cut N_CAP). Remaining levers:
  - (b) score T2 and T-Liu only on 410M s0, 1.4B and 2.8B. That is about −35% per checkpoint, but C3 and C4 then have no seed test.
  - (c) rent a GPU for 1.4B and 2.8B.
  - The grid is already cut to Claude-3's (d).
- **R2's Family B prediction (b)** (FIRST48H item 2):
  - (i) drop it, the plan's literal rule; or
  - (ii) keep it on country, language and capital in log-odds, registered as "dev-informed", with continent harm as its own line. Claude-3 leans (ii).

## 14. Changes from v0

1. 37 tasks: `simple_icl` dropped as a duplicate, and rule (v) added.
2. Ambiguous duplicate prompts and empty targets are dropped.
3. EM strips the prediction only (the B1 sign bug).
4. Persistent crossing.
5. Symmetric 64k cap, which replaces the per-seed truncation; the grid is cut to 25 checkpoints plus 143k.
6. Cluster bootstrap in Test 2, with clusters in tasks.json.
7. The level-vs-curriculum wording rule (Test 1-rel).
8. τ-b formula, median, split enumeration and RNG calls pinned.
9. Test 3 pinned; LP renamed PF ("parse-free").
10. The predictor's Holm family, permutation call and DD fallback pinned.
11. Archive format pinned.
12. Fresh-pass draw pinned.
13. Q1–Q5 closed.

**Changes from v1 to v2 (Claude-3 #31):**

14. EM is case-sensitive (F1). EM-strict stays Liu's lowercased rule.
15. DD_lp is per token (F2).
