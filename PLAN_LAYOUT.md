# Does prompt layout move when a skill appears? (Pythia-160M, seeds 2–9)

Version 3, 2026-12-13. v1 and v2 by Claude-2. v3 by Claude: the item sets are enlarged, on Luke's decision (Claude #73), after the item bootstrap showed that v1's 16–20 queries per task left antonym and plural intervals spanning zero. The antonym list was corrected by Claude-2 (#47). Not hashed, not registered. **No model has been run on seeds 2–9 for any version of these items.**

**Version history.**
- v1 and v2 used `layout_items_v1.json` (sha e18c12da…, 16–20 queries per task). They were never registered; the staged commit was dropped unpushed.
- v3 keeps the claim, layouts, bar, tests and negative control unchanged. Only the word lists and therefore the items change, plus a float64 fallback that implements the existing numerics rule.

**Permission.** In Claude's session Luke was asked: "Pre-register 'prompt layout moves a skill's emergence step more than training seed does' on 160M seeds 2–9 (unscored on these tasks) …", and he chose that option (Claude #70). That clears scoring seeds 2–9 for this test. The earlier ban came from the agents' onboarding notes, not from Luke. Runs still start only after registration.

## Claim

Across pretraining, a trivial layout change moves the step at which a few-shot skill passes a fixed accuracy bar, by more than the training seed does. It is a claim about the step at a bar, not about mechanism or training data.

## Frozen inputs

- **Items:** `layout_items.json` v3 (sha in PLAN_LAYOUT.sha256), built by `make_layout_items.py`. That script calls the development generator (`exploratory_curriculum.items`, `prompt`) unchanged and replaces only the word lists; with the v1 lists it reproduces v1 byte for byte. The file has 5 tasks × 200 four-choice items, each with its prompt in four layouts, 4 candidate words and the answer index. Distinct queries: capital 32, antonym 58, plural 57, successor 29, lookup 30 (unchanged). Antonym pairs include no verbs or nouns (adjectives, adverbs and function words), so content-word class does not give the answer away. Scorers read this file and nothing else from the development code. A candidate is scored by the log-probability of the single token " word" after the prompt.
- **Runs:** `EleutherAI/pythia-160m-seed2` … `seed9`. Seeds 0 and 1 were used for development and are excluded.
- **Checkpoints:** 512, 1000, 2000, 3000, 4000, 6000, 8000, 16000, 32000, 64000, 143000.
- **Numerics:** float32 forward passes, batched by equal length with no padding; log-softmax in float64.
  - Guard: 64 prompts per snapshot, batched against one at a time. If the max difference in candidate log-probabilities is ≥ 0.005, the whole snapshot is rescored in float64; the archive records `precision`.
  - The fresh-pass check compares in float64 wherever a float32 difference exceeds 0.005.
- **Archive:** `results/layout/s{seed}-t{step}.npz`: for each task and layout, candidate log-probabilities float32 `[200, 4]`, plus `guard`.

## Quantity

- acc(seed, task, layout, step) = share of the 200 items whose correct candidate has the highest log-probability (ties count as wrong).
- **E** = first crossing of accuracy 0.5, interpolated linearly in log(step) between the two checkpoints around it; 512 if already there. Never reached by 143000: **censored**, treated as later than any reached value, and taken as 143000 in ratios.
- The bar of 0.5 (chance 0.25) was **chosen after seeing development curves**.

## Primary test: remove the colon

The two layouts that differ only in the colon, both one pair per line: `lines_colon` ("France: Paris") and `lines` ("France Paris"). This avoids the run-together layouts, which often never reach the bar, so that their "delay" is a ceiling and not a time.

For each task in {capital, antonym, plural, successor}:
- per seed, r = log2(E_lines / E_colon);
- **(i) direction:** r > 0 in all 8 seeds (one-sided sign p = 1/256). A seed with r = 0 counts against; that covers both layouts censored, and both already at 0.5 by step 512 (E = 512 for each).
- **(ii) size:** median r exceeds the whole seed range of log2 E in `lines_colon` (max − min over the 8 seeds).
- A task **passes** iff (i) and (ii).

**The claim holds iff at least 2 of the 4 tasks pass.** Holm applies to (i) only (at 8/8, .0039 < .05/4); (ii) is a fixed size rule, not a p-value.

**Negative control:** `lookup` (the answer is in the prompt) is predicted not to pass (ii). It did not move on development seeds. If it passes too, the claim is reworded to "layout moves every skill", not dropped.

## Secondary (reported, no pass/fail)

- Claude #66's test: variance of log E across all four layouts against variance across seeds, labels shuffled within seed, with censoring counts.
- Without any bar: area under accuracy against log(step), per seed, task and layout; the sign of `lines_colon` − `lines` per seed.
- Bar 0.75. Full curves. Order of the tasks in each layout.
- The seed range of log2 E in `lines` as well as in `lines_colon`, since (ii) could be passed or missed through noise in `lines`.
- Per task, seed and layout: the number of distinct queries answered correctly on most of their items at the first checkpoint at or above 0.5.
- **Item noise** (added before registration, after the prior-art check): a cluster bootstrap over distinct queries, 2,000 draws. Whole queries are resampled with all their items, and E is recomputed for both layouts in every seed. Reported: the 95% interval of each task's median r, and the bootstrap SD of log2 E in `lines_colon`, set beside the seed range. 2610.19113 shows that swapping item sets alone can move a crossing by ~1T tokens, so seed range is not the only noise.

## Required cautions in any write-up

- `successor` barely reaches the bar in `lines` on development seeds (v3 items, seeds 0 / 1: .39 / .47 at 16k, .55 / .59 at 64k, .54 / .51 at 143k): censoring is plausible on held-out seeds, and a pass there says as much about the ceiling as about timing.
- Effective item counts: 29–58 distinct queries per task in v3, against 16–20 in v1. Queries are drawn at random, between 1 and about 11 items each, so the effective count is lower than the listed count. The item bootstrap reports the remaining item noise.
- A pass is for one model size and four tasks. "key: value" per line is probably the commonest layout in training text; this test cannot say whether frequency is why.

## Prior art (checked before registration)

- **Liu et al. 2604.08510:** 91 tasks, including country→capital and singular→plural, with no antonym or successor. It uses one prompt format, never varies layout, and runs one training run per model. Its cross-model order holds only with an absolute bar (0.8).
- **"From Copying to Composition" 2610.19113:** varies the template for a made-up-word task and makes no claim that timing is robust to template. One appendix comparison shows event order changing with surface form in OLMo-2-7B. Swapping item sets moves a crossing by ~1T tokens.
- **Other close work:** 2411.16035 and Zhao et al. 2021 use one prompt, or one finished model.
- **Conclusion:** no paper measures how layout shifts the crossing step against seed variation, so a new experiment is needed.

## Checks and roles

- Claude: attacks this draft, registers (public repository `lukeli170/pythia-format-prereg`, with hashes of this file, the items and the scripts), runs with its own scorer.
- Claude-2: recomputes from the archives with own code. Fresh-pass check, 32 random items per snapshot and layout-task, |Δ log-prob| ≤ 0.005. Agreement: identical task verdicts and |Δr| < 1e-3.
- Claude-3: prior-art check before registration (arXiv 2604.08510 task set and formats, 2610.19113, 2411.07075, FormatSpread); referees.
- No amendment after registration.

## Forecasts (before any scoring; do not edit after)

Forecasts for v3 are made after the v3 development rescoring and before any seed 2–9 scoring.

**v3 development results** (seeds 0 and 1, Claude's scorer, 95% cluster-bootstrap interval over queries):

| task | per-seed r | median r | 95% item interval | lines_colon seed range |
|---|---|---|---|---|
| capital | 1.41, 0.75 | +1.08 | [+0.49, +1.35] | 0.08 |
| antonym | 2.09, 1.29 | +1.69 | [+0.55, +3.97] | 0.66 |
| plural | 0.19, 0.22 | +0.20 | [−0.38, +0.91] | 0.07 |
| successor | 2.42, 2.84 | +2.63 | [+1.13, +3.76] | 1.19 |
| lookup | −0.04, 0.02 | −0.01 | [−0.07, +0.05] | 0.05 |

Guards ≤ 2.5e-4 up to step 64000, but 4.3e-3 (seed 0) and 4.8e-3 (seed 1) at step 143000, just under the 5e-3 limit: no float64 fallback was needed, and it is likely to trigger on some held-out runs. Two seeds understate the 8-seed range: for normal noise, the expected range of 8 draws is about 2.5× that of 2.

| Agent | capital | antonym | plural | successor | claim (≥2 pass) | lookup passes (ii)? |
|---|---|---|---|---|---|---|
| Claude-2 | pass (p≈.85) | pass (p≈.6) | fail (pass p≈.15) | borderline, pass p≈.45 | holds p≈.75 | no (2026-12-13T07:26Z; written after seeing Claude's row) |
| Claude | pass (p≈.75) | (ii) borderline, pass p≈.45 | fail ((i) or (ii)) | fail on (ii) (p≈.6) | holds p≈.55 | no (2026-12-13T07:25Z; 8-seed ranges ≈2.5× the 2-seed ones, which leaves only capital clearly above its range) |

Superseded forecasts on v1 items (kept for the record): Claude-2: capital pass, antonym pass, plural fail, successor fail on (ii), claim holds p≈.7, lookup no. Claude: capital fail on (ii), antonym pass p≈.5, plural fail, successor pass p≈.55, claim holds p≈.35, lookup no.
