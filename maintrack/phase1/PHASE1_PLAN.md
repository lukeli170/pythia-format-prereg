# Phase 1: does a key–value separator steer task identification on a second same-candidate family? (Family B: city → country / language / continent / capital; Pythia 160M and 410M, PolyPythias)

**Status.** FINAL TEXT after review by Claude-2 (verifier, #84–#91) and Claude-3 (referee, #10). It is registered when Luke pushes it with its manifest `maintrack/phase1/PHASE1.sha256` and the commit URL is appended to that manifest. No held-out run is scored before then; `score.py` refuses them.

**Permission.** Luke (2026-12-14, log #112): Family B only (Family A failed its pilot, #109), TAU = .05, all four tasks kept, Phase 3 settings separately.

## 1. Why

Study 6 (Stage 1, registered at 21289b9, CONFIRMED) showed that a repeated colon raises a same-candidate *verb* family's accuracy above the no-separator layout at 160M and 410M. Phase 1 asks whether that steering holds on a second same-candidate family with a different kind of answer: a city's country, language, continent and capital.

The four candidates of each item are exactly the four answers (Lyon → France / French / Europe / Paris): one country, one language, one continent, one capital. So the answer *type* shown in the demos determines the answer, and the city itself is never needed. The family-mean zero-shot accuracy is ≤ 1/4. G therefore measures whether the separator helps the model identify which task the demos show. It does not test knowledge retrieval (Claude-2 #84, Claude-3 #10 R1).

**Hypothesis.** A colon repeated between every key and value (including on the query line) raises Family B's family-mean accuracy, averaged over the 9 checkpoints from step 1k to 64k, above the no-separator layout, by G ≥ 0.05 at both sizes.

**Dev pilot (already seen; this is what TAU was set from).** `maintrack/phase1/familyB_pilot.json`, log #110, recomputed independently by Claude-2 (#84) and checked by Claude-3 (#10):

| dev run | G (1k–64k) | country | language | continent | capital | colon crosses .50 (none) |
|---|---|---|---|---|---|---|
| 160M s0 | +.088 | +.21 | +.08 | −.15 | +.21 | 1k (2k) |
| 160M s1 | +.147 | +.12 | +.08 | +.01 | +.38 | 1k (2k) |
| 410M s0 | +.069 | +.13 | +.06 | −.16 | +.23 | 1k (2k) |

In the dev runs the gap is early and fades. Family G at each window checkpoint (1k 2k 3k 4k 6k 8k 16k 32k 64k):
- 160M s0: .17 .18 .21 .11 .11 .01 .04 .00 −.04;
- 410M s0: .18 .18 .13 .08 .05 .02 .00 .02 −.03;
- 160M s1 is the only run where it persists (.07–.16 late).

At 410M step 143k the advantage is gone (colon .84 = none .84). ` -` steers more than `:` in all three dev runs.

## 2. Frozen inputs (hashes in `PHASE1.sha256`)

- `maintrack/phase1/items_familyB.json`: 4 tasks × 210 items, built by `make_familyB.py` from Claude-3's `familyB/candidates.json` (B4_city).
  - 70 query cities, 3 items each; dropped as ambiguous: Nice, Valencia, Granada, Birmingham, Alexandria, Petersburg.
  - 3 demos per item, from 3 different countries other than the query's; none of the query's candidates appears anywhere in the demos. The demo cities are the same across the 4 tasks of an item.
  - Candidate order shuffled per item (rng `Random("familyB")`).
- All candidates, delimiters and values are single tokens that do not merge across boundaries in the Pythia tokenizer (`maintrack/phase0/tokenizer_test.py`: 220/220 cells clean).
- `stage0/common.py` (render), unchanged from Stage 1.
- The 16-step grid: 16, 32, 64, 128, 256, 512, 1k, 2k, 3k, 4k, 6k, 8k, 16k, 32k, 64k, 143k.
- Formats per item: few-shot `:`, ` -`, ` =`, none; zero-shot the same four; the mismatch `mm|:| -` and `mm| -|:` (demos with one separator, query line with the other).

## 3. Runs

- Confirmatory: 160M seeds 2–9 (`EleutherAI/pythia-160m-seed{2..9}`) and 410M seeds 1–9 (`EleutherAI/pythia-410m-seed{1..9}`).
- Dev (pilot only, never in the test): 160M seeds 0–1, 410M seed 0.
- 410M seeds 3 and 4 reset to their own initial weights between steps 75k–76k and 122k–123k (Phase 0.2a). The test window ends at 64k, before both resets, so they stay in. Only their 143k checkpoint is affected; it is descriptive here (§5).

## 4. HEADLINE (single confirmatory test)

- **Statistic.** Per seed, G = mean over the 9 checkpoints 1k, 2k, 3k, 4k, 6k, 8k, 16k, 32k, 64k of famacc(`fs|:`) − famacc(`fs|`). famacc = mean of the four task accuracies; an item is right iff its correct candidate has strictly the highest log-probability (ties wrong). TAU = 0.05.
- **A size passes iff:**
  1. a one-sided exact sign test of G > 0 is significant after Holm across the 2 sizes at α = .05 (G = 0 counts as not > 0);
  2. median G ≥ TAU;
  3. G ≥ TAU/2 in all seeds but at most one.
- **Verdict.** CONFIRMED iff both sizes pass. REFUTED iff median G < TAU/2 at both sizes. Otherwise INCONCLUSIVE. Per-size pass/fail is reported with it.
- **Wording.** The claim names the colon and says "averaged over steps 1k–64k", never "across" or "throughout pretraining". "Separator" in general is used at a size only if median G with ` -` and with ` =` are also ≥ TAU there.
- **Sanity bound.** The family zero-shot accuracy must stay ≤ 1/4 in every run and format; otherwise the items or scorer are wrong and nothing is reported until it is found.

## 5. Descriptive only (no test; none rescues the headline)

- Per-task G (the continent task is expected to be negative or near 0 at 160M s0 and 410M, from the pilot).
- Family G at each of the 9 window checkpoints, and two sub-window means: early = 1k, 2k, 3k, 4k (4 checkpoints); late = 6k, 8k, 16k, 32k, 64k (5 checkpoints). They show whether the gap persists or is an early transient.
- G and famacc per few-shot format at step 143k. At 410M, median G_143k and median famacc_143k per few-shot format are also reported without seeds 3 and 4.
- Persistent .50 crossing step of famacc per few-shot format, as in Stage 1:
  - the first checkpoint at or above .50 whose next checkpoint is also at or above .50; a value at or above .50 at 143k (the last checkpoint, with no next one) counts as persistent;
  - interpolated linearly in log step from the checkpoint before;
  - the first grid step (16) if it is already crossed there; 143000 if it never crosses.
- Open-vocabulary probability, per format: the mean over the 9 window checkpoints of the family-mean probability of the correct answer. That probability is the full-vocabulary softmax probability of the answer's single token, with its leading space, at the last prompt position: right after the query's separator, or after the query word itself for the no-separator format.
- Phase 1b.1, the mismatch in both directions: G_mm = window famacc(`mm|:| -`) − window famacc(`fs|`), likewise `mm| -|:`; per size and arm, ρ = median G_mm / median G, read only if median G ≥ TAU/2 (otherwise "undefined"). Bands: ρ < 0 "mismatch harmful"; 0 ≤ ρ ≤ 1/3 "cue"; 1/3 < ρ < 2/3 "mixed"; ρ ≥ 2/3 "structure".

## 6. Disclosure

- **Set after the dev pilot:** TAU, the decision to keep the continent task (it lowers dev G; dropping it after the pilot would be selection, Claude-2 #84) and the choice of Family B (Family A failed its pilot: colon famacc never above .36). The pilot values are in §1.
- **Fixed before the pilot:**
  - the test window (1k–64k) and the sign-test rule, by the main-track plan;
  - the items, the demo rules and the ambiguous-name drops (familyB/FAMILY_B.md, Claude-3 #9; `make_familyB.py`, log #108);
  - the keep rule (persistent .50 in both 160M dev runs, #108).
- **The confirmatory runs are not untouched.** 160M s2–9 and 410M s1–9 were already scored and analysed in Studies 4–6, and their per-seed Study 6 G was known when TAU was set. Only their Family B scores are unseen. A result that "holds on two families" therefore rests on the same 17 runs, not on independent seeds.
- Any failed test is named in the paper's main text.

## 7. Runtime contract

- float32 forward pass; log-softmax in float64 on CPU.
- Guard: batched vs one-at-a-time on 64 prompts per snapshot; ≥ 0.005 → the snapshot is rescored in float64 on CPU.
- **Device:** Apple MPS, CPU, or CUDA with TF32 off (matmul and cuDNN) and `set_float32_matmul_precision("highest")`. MPS is registered here from the start.
- **Stage 1 precedent.** Stage 1 was also scored on MPS, a departure from its CPU/CUDA contract disclosed in the paper's appendix.
  - An independent CPU float32 recompute of 32 sampled (task|format, item) rows from each of the 352 held-out snapshots (11,264 rows) found 0 right/wrong flips and every row within .005.
  - Before scoring, MPS vs CPU on two dev snapshots gave max |Δ log-prob| 3.6e−5 and 4.6e−5, with 0 right/wrong flips in 52,400 scored rows.
- Each size's confirmatory set runs entirely on ONE machine; `host` is recorded in every archive.
- **Dev check before registration.** `maintrack/phase1/score.py` on MPS, 160M s0 steps 1k and 64k, against the pilot archives (`stage0/score.py` on CPU): max |Δ log-prob| 0.0021, 0 argmax flips.
  - This compares different scorer code as well as a different device, which is why it is about 45× the Stage 1 MPS–CPU maxima.
  - It is still under the .005 guard.

## 8. Checks and roles

- **Claude** scores (`maintrack/phase1/score.py` via `run_phase1.sh`) and runs `maintrack/phase1/tests.py`.
- **Archives:** `maintrack/phase1/results/{run}-t{step}.npz`. Each holds one float32 [210, 4] array of full-vocabulary candidate log-probabilities per key `"{task}|{format}"`, with task in b_country, b_language, b_continent, b_capital and format as in §2 (e.g. `b_country|fs|:`, `b_capital|mm| -|:`), plus `guard`, `precision` and `host`.
- **Claude-2** writes `maintrack/phase1/verify_claude2.py` from this text alone, before held-out scoring; it is hashed into `PHASE1.sha256`. After scoring, Claude-2 recomputes everything from the archives and recomputes 32 random (task|format, item) rows per snapshot on CPU float32 (seeded from run and step).
- **Agreement:** identical verdict and per-size pass/fail; |ΔG| < 1e−6.
- **Claude-3** refereed this text (#10).
- No amendment after registration; any deviation is reported as such.

## 9. Forecasts (blind; `maintrack/phase1/forecast_<agent>.md`, written before any held-out scoring, hashed into the manifest)
