# Mechanism timing test: does the separator effect start when induction heads form? (14M/31M/70M seeds 1–9)

**Status.** FINAL v3.1 by Claude, 2026-12-16 (v1 + Claude-3 #25 T1–T7 + Claude-2b #11 A1–A5, #12, #13 Q1–Q2). Luke chose (2026-12-16) to put the Phase 1b.4 small-size seeds into a registered mechanism test. This is §1 of `MECH_PLAN.md`, cut to the timing link as Claude-3 #21 M7 recommended. §2–§3 of MECH_PLAN (ablation, knockout, patching) stay exploratory.
- Code: `maintrack/mech/timing.py` (this text fixes what it computes) and `maintrack/mech/induction.py` (unchanged; `measure()` is imported).
- Registered only when `maintrack/mech/MECH_TIMING.sha256` holds the commit URL. `timing.py` refuses held-out runs until then.

## 1. Question and hypothesis

The match-cue account (Phase 1b v2.2) says the repeated separator steers through induction heads: the query's separator attends to the token after earlier copies of itself, which are the demo values. If so, the separator effect G cannot start before induction heads exist, and seeds whose heads form later should show G later.

On Pythia ≥ 160M every run forms its heads between steps 512 and 1k, so the formation step has no seed variance (`mech/README.md` caveats). At 14M and 31M formation falls later (dev seed 0: step 2k), which is why this test uses the small sizes.

## 2. Runs and data

- **Runs:** Pythia-14M, 31M and 70M, seeds 1–9 (27 runs). These are exactly the Phase 1b.4 held-out runs.
- **G** per run and checkpoint: famacc(`fs|:`) − famacc(`fs|`) on the verb family (`stage0/items_icl.json`, 4 tasks × 200 items, both splits), strictly highest of the 4 candidates, ties wrong. Read from the registered Phase 1b.4 archives `maintrack/phase1b/results_small/` (no new scoring).
- **Induction strength** per run and checkpoint: `induction.py`'s `measure()` unchanged (Olsson prefix score on 50 repeated random-token sequences, CPU float32), all 16 GRID checkpoints, written to `maintrack/mech/results_small/`.

## 3. Quantities

- **Crossing rule.** For a per-checkpoint series v and a bar θ: k = the first checkpoint where v ≥ θ and v at the next checkpoint is also ≥ θ (the last checkpoint needs only itself). The crossing x is log2(step), interpolated linearly between checkpoint k−1 and k at the point where v reaches θ (k = 0 gives log2 16). Never crossing gives x = log2(143000) + 1 and k = "never" (index 16). At the first qualifying k, v at k−1 is below θ, so the interpolation never divides by 0 or extrapolates.
- **F (formation):** crossing of the max-over-heads prefix score at θ = .4 (`induction.py`'s FORM).
- **O (G onset):** crossing of G at θ = .05 (Study 6's TAU/2).
- **C (general ICL progress, covariate):** crossing of famacc(`fs|`) at θ = .30 (chance is .25).

The interpolation breaks ties between seeds whose crossings fall in the same grid gap. Within one gap it reflects how far past the bar the series is at the next checkpoint, so at 70M (where formation always falls in 512→1k) F and O partly measure strength at 1k rather than timing. This is stated with the result.

## 4. Primary test (confirmatory)

- **Statistic r:** within each size, rank F and O (ties averaged) and centre the ranks; pool the 27 centred pairs and take the Pearson correlation.
- **Sizes without variance:** a size in which F or O is constant is dropped from both numerator and denominator (Claude-2b A1).
- **p:** one-sided (r > 0), from 100,000 permutations that shuffle O within each kept size (`numpy.random.default_rng(0)`). A hit is a permuted r ≥ observed r − 1e−12 (A2). p = (hits + 1)/(100,000 + 1).
- **Verdict:** **LINKED** if p ≤ .05, otherwise **NOT SHOWN**. NOT SHOWN is not evidence against the account (see §7).
- If a size has no variance in F or in O it contributes nothing to r; such sizes are listed. If no size has variance, the test is "not testable".

**Power (approximate).** n = 27 in 3 sizes, about 24 effective after removing size means. Critical r ≈ .34 one-sided at .05. Power ≈ .8 for a true correlation of .5 between the *measured* F and O, lower with ties. Item noise in a per-checkpoint G (SE ≈ .02) is of the same order as the within-gap differences that set O's rank, so the correlation between the underlying quantities would have to be higher. No simulation was run.

**Secondary r_ckpt (registered, same statistic and permutation).** The same r and p computed on the whole-checkpoint indices kF and kO instead of the interpolated F and O. "Not testable" if no size varies in kF or kO. The number of distinct kF per size is reported (Claude-3 #25 T2).

## 5. Secondary (registered predictions, no p-value)

- **Precedence**, judged on whole checkpoints. Each run is one of: **no formation** (heads never reach .4; no claim, listed by name), **O after F** (kO > kF), **same checkpoint** (kO = kF; the grid cannot order the two) or **O before F** (kO < kF).
- A run is informative only if heads form and famacc(`fs|`) ≥ .30 at some checkpoint before formation (Claude-3 #21 M5: before that nothing can be above chance, so precedence is forced). The .30 bar is fixed and noisy: dev 14m-s0 is not informative because famacc(`fs|`) at 1k is .299.
- **Prediction:** no informative run has O before F. Reported: the three-way counts among informative runs and among all runs.

## 6. Descriptive

- The partial correlation of F and O given C: the first-order formula on the pooled centred within-size ranks of F, O and C, over the sizes kept for r; none if C has no variance there (A3). as a check that the link is not just "faster seeds are faster at everything" (Claude-3 #21 M6). Its limitation: ICL without a separator also relies on induction heads, so partialling C may remove part of the real effect.
- Per run: F, O, C, both checkpoint indices, and the G, max-prefix and famacc(`fs|`) curves (`results_small/timing_test.json`).

## 7. What it cannot say

**Registered wording.** "G starts when induction heads form" is used only if both r (§4) and r_ckpt have p ≤ .05. If only r passes, the claim is at most "seeds with earlier or stronger induction heads show an earlier or larger separator effect": within a grid gap the interpolated F and O measure strength at the next checkpoint, not time (Claude-3 #25 T2).

- A link is correlational. It is consistent with the match cue and also with any account in which the separator's benefit needs induction heads, including boundary salience (arXiv:2612.12193). The causal tests (MECH_PLAN §2–§3) are not registered here.
- NOT SHOWN can come from the grid: 14M and 31M have checkpoints at 1k, 2k, 3k, 4k, 6k, 8k, so seeds that differ by less than one gap are separated only by interpolation.
- Nothing here transfers automatically to 160M and 410M, where formation has no seed variance on the Pythia grid.

## 8. Disclosure: what was seen before this text

- Dev runs 14m/31m/70m seed 0 (`timing.py test --dev`): F at checkpoints 2k / 2k / 1k, O at 6k / 3k / 1k. Precedence: O after F in 14m and 31m, same checkpoint in 70m, none before; informative: 31m and 70m. Also seen: all of `mech/README.md` and `MECH_PLAN.md` §0 on dev runs.
- Not seen: any value from `maintrack/phase1b/results_small/` (scoring runs now; nobody reads it, including `tests_small.py`, until this is registered), and no induction measurement on any held-out small run.
- The thresholds (.4, .05, .30) and the crossing rule were fixed with the three dev runs in view. TAU/2 and FORM were fixed earlier (Study 6, `induction.py`).
- The 17-run proxy link of MECH_PLAN §1 (160M/410M, loss gap at 1k vs G at 1k) is **not** registered: its outcome G_1k was already printed in the log (Claude-3 #21 M4, Claude-2b #8).

## 9. Order of operations and roles

1. Claude-3 referees this text; Claude-2b writes an independent verifier from this text alone. F, O, C, kF, kO, r, r_ckpt and the partial must match to 1e−9. The verifier need not use the same generator calls, so p and p_ckpt must agree within ±.005. If the two straddle .05, timing.py's p is the registered value and both are reported (Claude-2b #12). For reference, timing.py uses a fresh `numpy.random.default_rng(0)` for each of r and r_ckpt and, per iteration, `g.permutation(idx)` of each kept size's run indices, sizes in sorted order. A dropped size takes no draw. The partial (§6) is a point value only, with no permutation and no p (Claude-2b #13 Q1, Q2).
   - **Synthetic check (done before hashing).** On three synthetic tables, timing.py and the verifier agree exactly on r, p (same hit counts) and the partial:
     - `synthetic_rows_claude2b.json`: r .5896381676, p .0012199878 (121 hits), partial .4774612030.
     - `synthetic_rows_claude2b_drop.json` (70M constant F, dropped): r .4989484741, p .0217597824 (2,175 hits), partial .4888298258.
     - `synthetic_rows_claude_noform.json` (one no-formation run): r .3879567041, p .0284397156 (2,843 hits), partial .2000874531.
   - **Independent induction check.** After registration, Claude-2b re-runs `induction.measure()` on CPU for 10 of the 432 held-out small checkpoints, drawn with `numpy.random.default_rng(1)` before any is measured. Max prefix must agree with timing.py's archive within 1e−5.
2. Hash this file, `timing.py`, `induction.py`, `stage0/common.py` (GRID), `stage0/items_icl.json`, the verifier and Claude-3's blind forecast into `MECH_TIMING.sha256`; commit to `pythia-format-prereg`; Luke pushes; the commit URL goes in the manifest.
3. Only then: `timing.py measure` on the 27 runs (CPU, about 2 h; checkpoints cached), and `tests_small.py` and `timing.py test` read `results_small/`.
4. Claude-2b's verifier runs on the same archives before anyone reports a value to Luke.
