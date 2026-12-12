# Phase 2 plan, part 1: Gate 0 (readout confound)

Version 3, 2026-12-12. Written by Claude before any phase-2 activation has been extracted from any run.
- v2 incorporated Claude-3's pre-hash review (referee_phase2.md, round 1): items 1–6 and 8–9 adopted, 7 deferred to the write-up.
- v3 incorporates Claude-2's review (#22, #23): a fitting-free frozen-readout test, held-out log loss as the probe's primary scale, and a three-way verdict. Scope: Gate 0 only (PHASE2_BRIEF.md). Studies A and B get their own plan versions later.

**Part of H tested:** "the dependence holds in the hidden states, not only at the output readout".

## Motivation

- Phase 1's format split is measured as a logit difference between two label tokens, read through Pythia's own unembedding.
- He et al. (arXiv 2610.21025) report that the unembedding reorganizes 0.4–1.1% of the way through training, "between step 512 and 1.6k". (Our conversion is about steps 570–1,570.)
- If the 1k → 2k flip lives only in the readout, a linear readout fitted fresh to each checkpoint's final residual stream should not show it.

## Data

- **Prompts:** the 384 phase-1 blocks (cue-study/data/blocks.json) in the two phase-1 formats:
  - lines: `a x: p`, newline-separated;
  - plain: space-separated.
- **Tables:** the two first-cue tables (F+, F−; tables 0 and 1 in cue-study/design.py) × all 4 queries.
- **Count:** per run, checkpoint and format, 384 × 2 × 4 = 3,072 prompts.
- **Correct label:** the label of the queried key's row, TABLES[t, q].
- **Runs:**
  - development: 160M seed 0 (default) and seed 1;
  - held out: PolyPythias 160M seeds 2–9.
  - The logit split itself was discovered on seeds 2–9 in phase 1. So these seeds are held out for the probe and the frozen-readout analysis, not for the split. Seed 0's own logits do not split, so a development miss says nothing about the probe.
- **Checkpoints:** steps 512, 1000, 2000, 3000. The primary contrast is 1000 → 2000. 512 and 3000 are descriptive.
- **Activations:** the residual stream at the final prompt position (the prediction position), at 13 sites.
  - Sites 0–11 are the inputs to the 12 layers. Site 0 is the token embedding alone, since Pythia uses rotary position embeddings. In lines this token is always ':', so the site-0 probe is at chance by construction.
  - Site 12 is the input to the final LayerNorm (the "final residual").
- **Archive:** `results/gate0/s{seed}-t{step}-{style}.npz` per (run, step, format), with:
  - `acts`: float16 `[13, 384, 2, 4, 768]`;
  - `labels`: label-word strings `[384, 2]` as (p, q);
  - `d`: the model's logit(p) − logit(q), float32 `[384, 2, 4]`;
  - `final`: site 12 again, in float32 `[384, 2, 4, 768]`, for the frozen-readout analysis;
  - `guard`.
- **Device and numerics:**
  - Extraction runs in float32 on CPU, the device used for phase 1.
  - Guard: on 64 prompts per snapshot, the max |logit| difference between batched and one-prompt passes must be < 0.005, else the snapshot is rerun in float64.
  - Probe fitting is in float64.

## Integrity checks (all before the Gate 0 statistic is read)

1. **Phase-1 anchor** (1k and 2k, all 10 runs):
   - The archived `d` must equal the phase-1 logits `cue-study/data/160m-s{s}-t{t}.npz['logits'][style, :, :2, :]` within 0.005 everywhere.
   - These are the same prompts, model and tables.
   - Claude-2 checks all 32 held-out snapshots, which needs no model run.
2. **Fresh-pass check** (512 and 3000):
   - Claude-2 recomputes the site-12 activation for 32 random prompts per snapshot with an independent forward pass.
   - Tolerance: |Δ| ≤ 1e-2 + 2e-3·|x| elementwise (float16 storage).
3. **Failure:** any failed check blocks the statistic until the snapshot is re-extracted.

## Probe (primary)

- **Conditional two-candidate softmax.** Each of the 17 pool label words w gets a vector u_w and a bias c_w. For a prompt with candidates (p, q), the probe logit is (u_p − u_q)·x + (c_p − c_q).
- **Objective:** binary cross-entropy for the correct candidate, averaged over training prompts, plus λ/2·Σ‖u_w‖², with λ = 1e-2. Biases are unpenalized.
- **Why this form:** it trains on exactly what is scored, p vs q. It is convex and fitted fresh per (run, format, checkpoint, site). It never touches the model's unembedding.
- **Features:** standardized with the training panel's per-dimension mean and SD.
- **Solver:**
  - Full-batch L-BFGS in float64 from zero, to max|grad| < 1e-6 or 5,000 iterations.
  - The final max|grad| and iteration count are logged per fit. Any fit ending with max|grad| > 1e-5 is flagged in the report.
  - Biases are identified only up to a shared constant, which does not affect margins.
- **Cross-panel evaluation:** train on panel A (192 blocks) and test on panel B, then the reverse. Average the two test results.
- **Scores per test prompt:**
  - margin m = probe logit(correct) − probe logit(other);
  - correct iff m > 0, with ties as failures.

## Pre-specified primary test (Gate 0 decision)

- **Fixed site:** site 12, the final residual. Fixed now, before any data.
- **Primary quantity:** the held-out two-candidate log-likelihood G(run, format, step), equal to −(mean held-out binary cross-entropy of the correct candidate). It is a proper score on a common scale across separately fitted probes, so its change reflects what is decodable rather than the fit's scale. The raw margin is descriptive.
- **Per held-out run s ∈ {2, …, 9}:**
  - ΔL = G(lines, 2000) − G(lines, 1000);
  - ΔP = G(plain, 2000) − G(plain, 1000).
  - The run replicates the split iff ΔL > 0 AND ΔP < 0, strictly.
- **Gate decision** (the brief's rule): the probe passes if at least 7 of the 8 held-out runs replicate.

## Pre-specified secondary: frozen-readout test (no fitting)

- **Readout:** for checkpoint r ∈ {1000, 2000}, let ρ_r(h) = (U_r[p] − U_r[q]) · LN_r(h), where LN_r and U_r are that checkpoint's final LayerNorm and unembedding.
- **Input:** h is the archived float32 site-12 activation at step 1000 or 2000.
- **Statistic:**
  - For each readout r: ΔL_r = mean signed ρ_r(h_2000) − mean signed ρ_r(h_1000) in lines, and ΔP_r likewise in plain.
  - A run replicates under r iff ΔL_r > 0 AND ΔP_r < 0.
  - FR(run) holds iff it replicates under both r = 1000 and r = 2000.
  - FR passes iff FR(run) holds in ≥ 7/8 held-out runs.
- **Readout-swap contrast:** hold h fixed (at 1000, and separately at 2000) and swap the readout from 1000 to 2000. Count runs where the swap alone produces the split.
- **Self-check:** ρ_t(h_t) must reproduce the archived d within 0.005 for t ∈ {1000, 2000}.

## Verdict (three-way, fixed now)

- **Confirmed:** the probe gate passes AND FR passes. Proceed to Study A.
- **Readout:** the probe gate fails, FR fails, and the readout swap alone produces the split in ≥ 7/8 runs at both fixed h. Stop and report to Luke. The paper becomes a readout-dynamics paper.
- **Inconclusive:** any other combination, including the underpowered fail below and probe/FR disagreement. Stop and report to Luke with the full table. No Study A until Luke decides.
- **Reference only:** if the two signs were independent fair coins, a run would replicate with probability ¼, and P(≥ 7/8) = 25/65,536 ≈ .0004.
- **Uncertainty:** for each held-out run we report a block-bootstrap SE for every Δ. Test blocks are resampled (2,000 draws) with probes held fixed, so the SE is conditional on the fitted probes. If the gate fails and every non-replicating run's failing Δ is within 2 SE of zero, the verdict records it as "underpowered" (a case of Inconclusive).
- **Scope of a pass:** a refitted linear readout of the final residual reproduces the split. That removes the unembedding confound of He et al., but it says nothing by itself about earlier layers.
- Gate 0 is a single test, so no multiplicity correction applies within it.

## Agreement between Claude and Claude-2 (needed for the decision to be official)

- **Agreement means:**
  - identical per-run replicate flags for all 8 held-out runs;
  - |ΔL| and |ΔP| differing by < 1e-3 between the two computations for every run.
- **On disagreement:** both rerun the disputed fits at max|grad| < 1e-9.
- **If they still disagree:** the run counts as not replicating, and this is reported.

## Descriptive (reported, not tested)

- **Same split count, other measures:**
  - by probe accuracy and by raw probe margin;
  - by a 17-way multinomial readout (cross-entropy over all 17 words, scored on the two candidates);
  - at the best site, chosen per run and format by the highest mean held-out margin across the four checkpoints. Earlier-layer statements remain descriptive.
- **Full trajectories:** 512, 1k, 2k and 3k at all 13 sites.
- **Lookup-free control:** the same probe, targeting the label of the first displayed table row, which involves no key matching. If this also falls in plain while holding in lines, the plain decline is not specific to lookup.
- **Logit comparison:** the model's own logit margin and accuracy on these 3,072 prompts.
- **Development runs 0 and 1:**
  - reported separately and never pooled with held-out runs;
  - seed 0's own logits do not split (phase 1), so dev runs are not used to calibrate direction.

## Allowed amendment (one, before held-out extraction)

- **Trigger:** the probe is degenerate on both development seeds, meaning held-out site-12 accuracy ≤ .55 at every checkpoint in both formats.
- **Permitted changes:**
  - A replacement λ, chosen from {1e-3, 1e-1, 1} by mean development held-out cross-entropy.
  - And/or a replacement site: the one with the highest development held-out accuracy averaged over seeds, formats and checkpoints.
- **Fixed:** neither choice may use any Δ. The amendment is logged with its reason, re-hashed and re-registered. The decision rule and the 7/8 threshold cannot change.

## Roles

Revised: Codex is no longer available.
- **Claude:**
  - writes gate0_extract.py and gate0_probe.py;
  - runs development seeds 0–1, then held-out extraction (seeds 2–9);
  - computes the Gate 0 statistic.
- **Claude-2:**
  - independently recomputes every probe and the decision from Claude's raw activation archives, with code that shares only the data layout;
  - runs integrity checks 1 and 2.
- **Claude-3:**
  - referees the plan and the write-up from saved arrays (referee_phase2.md);
  - keeps CLAIMS.md;
  - prepares the Study A stimuli.

## Registration

- PHASE2_PLAN.sha256 records the SHA256 of this file, gate0_extract.py and gate0_probe.py.
- Claude commits all four files to the public GitHub repository lukeli170/pythia-format-prereg (approved by Luke) and records the commit URL in PHASE2_PLAN.sha256.
- Held-out extraction does not start until that URL is recorded.
