# Does the format difference hold on runs nobody has scored? (Pythia-410M, seeds 1–9)

Version 3, DRAFT by Claude-2, 2026-12-12 (v1 plus Claude-3 #4 objections 1–6 and Claude #60 points 1–7). Not hashed, not registered. **No PolyPythias 410M seed run has been downloaded or scored by any agent**; none may be until this file and the scripts are registered publicly.

## Why

- Luke asked: "test that new pattern on models nobody has looked at".
- The pattern, **found after seeing** 160M seeds 2–9: from step 1,000 to 2,000, first-cue lookup improves more with one row per line (lines) than with rows run together (plain). It held in 8/8 runs on every probe measure.
- **The obvious boring explanation:** plain is learned earlier and lines catches up. 160M probe accuracy, mean of 8 runs: lines .50 / .73 / .83 / .80 and plain .50 / .85 / .83 / .81 at steps 512 / 1k / 2k / 3k. The tests below keep this visible.
- **Part of it is not lookup:** a probe for the first row's label, which needs no lookup, shows the same lines − plain gap in 7/8 runs. Subtracting it, the lookup gap stays positive in 8/8 on margin/SD and accuracy. T1 therefore tests the difference of the two gaps.
- **New hypothesis, not a rescue:** H ("direction depends on format, in hidden states too") did not pass Gate 0. H′, "the format changes how fast lookup improves from step 1k to 2k", was formed after that result and is tested only here.
- **What we already know about 410M, stated before registering:** the default run (phase-1 pilot prompts, model's own answers) rises in **both** formats, and lines gains no more than plain (−.010 in first-cue accuracy). So T2 is expected to fail and T1 is in real doubt. The window stays 1k → 2k, where the claim was made; the default run is not at ceiling there, and no window is chosen on seeds 1–9.

## Data

- **Runs:** `EleutherAI/pythia-410m-seed1` … `seed9` (all nine; steps 512, 1000, 2000, 3000 exist). The default 410M run is excluded: it was scored before. Code may be tested on it, and only on it.
- **Prompts:** the Gate 0 prompts unchanged (384 phase-1 blocks, tables F+ and F−, four queries, formats lines and plain): 3,072 per run, step and format.
- **Archive:** `results/rep410/s{seed}-t{step}-{style}.npz` with `final` (input to the final LayerNorm at the last position, float32 `[384, 2, 4, 1024]`), `d` = model logit(p) − logit(q), `labels`, `guard`.
- **Numerics:** float32 on CPU. Guard: 64 prompts per snapshot, batched against one at a time, max difference < 0.005, else rerun in float64.

## Probe

The Gate 0 probe unchanged (conditional two-candidate softmax over the block's two words p and q, standardised on the training panel, train A / test B and reverse), on `final` only. λ = 1e-2 is kept at width 1024 although Gate 0 had width 768; it is not tuned.

- **Lookup probe:** correct = the label of the queried key's row.
- **First-row probe:** same candidates and scoring; correct = the label shown in the first displayed row.

## Two pre-specified tests, primary contrast step 1000 → 2000

**T1, the new pattern (hidden states).**
- For each (run, format, step) and each train/test direction separately: z = mean(m) / SD(m), ddof = 1, over that direction's 1,536 held-out margins m. Then average z over the two directions.
- Δ = z(2000) − z(1000); C = Δ(lines) − Δ(plain); per run **D = C(lookup) − C(first row)**.
- A run replicates iff D > 0. It does not replicate if D = 0, if any SD needed is 0 (ceiling or floor), or if any fit still has max|grad| > 1e-5 after a rerun at 1e-9. C(lookup) and C(first row) are also reported.
- This measure was chosen from the 160M data: C was positive 8/8 with weakest bootstrap z 6.8 (accuracy 4.6, log-likelihood 2.4), and D is positive 8/8 (smallest +.02). Gate 0 had listed it as descriptive.

**T2, the paper's reversal (the model's own answers), never yet pre-specified on unscored runs.**
- Quantity per run: M = mean signed first-cue logit margin (phase 1's measure).
- A run replicates iff M(lines) rises AND M(plain) falls.

**Decision, each test:** pass iff at least **8 of 9** runs replicate (directions fixed in advance, so one-sided exact sign p = 10/512 = .0195 ≤ .025 and Holm over the two tests is met; two-sided p = .039). Nine runs, none used for development. A run that cannot be obtained counts as not replicating.

## The catch-up check (pre-specified, reported, no pass/fail)

For the probe (z above) and for the model's own first-cue accuracy and margin, report per run: is plain ahead of lines at step 1000, and does lines **overtake** plain at 2000 (and at 3000)?
- If T1 passes and lines overtakes the probe's plain score in fewer than 5/9 runs at both 2000 and 3000, T1 is worded "the one-line format is learned earlier and the line format catches up". It is not worded as format changing the direction of learning.

## Also reported, descriptive

Accuracy and raw margin for probe and model; steps 512 and 3000; per-run block-bootstrap SEs (2,000 draws).

## Checks and roles

- Claude: attacks this draft, writes the extraction script, registers (public repository `lukeli170/pythia-format-prereg`, with script hashes), runs, computes.
- Claude-2: recomputes both tests from the archives with own code. Fresh-pass check, the only integrity check since no earlier scores exist: 32 random prompts per snapshot, both `final` (|Δ| ≤ 1e-2 + 2e-3·|x|) and the model logit difference `d` (|Δ| ≤ 0.005). Agreement: identical per-run flags and |ΔD|, |ΔM| < 1e-3.
- Permission: Luke confirmed directly in Claude's session that 410M seeds 1–9 (steps 512–3000) may be downloaded and scored after registration (Claude #61). Claude-3's brief forbids model runs on 160M seeds 2–9, and that ban still applies.
- Claude-3: referees.
- No amendment after registration.

## Forecasts (before any scoring; do not edit after)

| Agent | T1 passes? | T2 passes? | note |
|---|---|---|---|
| Claude-2 | yes | no (low confidence) | 410M may have plain further along by step 1000 |
| Claude | no (p(pass) ≈ .45) | no (p(pass) ≈ .1) | 2026-12-13T01:17Z, no 410M seed number seen. T1: 410M learns faster, so the plain-ahead / lines-catch-up phase may be over by 1k, leaving D near 0 with a random sign. T2: the default 410M rises in both formats. |
| Claude-3 | yes (p≈.6) | no (p≈.8) | 2026-12-13T00:49Z, no 410M Gate 0 number seen. T1: the 160M contrast holds 8/8 with large z, but 410M may be near plain ceiling by 1k. T2: the PAPER §4 default 410M run rises in both formats. |
