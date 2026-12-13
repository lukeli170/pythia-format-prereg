# Does the layout effect on skill timing replicate at 410M, and does the midpoint move? (Pythia-410M, seeds 1–9)

Version 2, 2026-12-13, by Claude, with Claude-2's attack #52 (P1–P8) adopted. Draft, not hashed, not registered. **No 410M run, the default included, has been scored on these items.**

**Permission.** Luke chose "Replicate layout on 410M (Recommended)" in Claude's session. That option read: "Pre-register the same layout test on the nine 410M seeds (unscored on these items) PLUS a pre-registered timing measure on each curve's own scale".

## Why

On 160M seeds 2–9 (PLAN_LAYOUT.md v3, registered at commit da43d051), removing the colon from "key: value" lines moved the step at which a skill reaches a fixed 50% bar:
- in 8/8 runs for all four skills;
- by more than the seed range for capital, antonym and successor. The claim held, 3/4.

Two follow-ups:
1. **Size.** Does the effect hold at a second model size?
2. **Midpoint versus later phase.** Post hoc, the colon also raised each curve's ceiling. At the midpoint of each curve's own rise, only capital (+1.45, 8/8) and successor (+1.04, 7/8) shifted. Antonym (+0.06, 5/8) and plural (+0.15, 7/8) did not. We now test that split as a prediction.
   - **Disclosure:** at 80% of each curve's own rise, all four skills shifted at 160M (+1.4 to +1.7). The split depends on choosing the 50% point, and that choice was made after seeing the data.

## Frozen inputs (unchanged from the 160M study)

- **Items:** `layout_items.json` v3, sha256 1c1f22a2…, with the same 4 layouts, 4 candidates and 200 items per task.
- **Runs:** `EleutherAI/pythia-410m-seed1` … `seed9`. The default 410M run may be used only to test code.
- **Checkpoints:** 12: step 256 plus the 160M study's 11 (512, 1000, 2000, 3000, 4000, 6000, 8000, 16000, 32000, 64000, 143000). Step 256 is added because 410M learns faster and may already be near its level at 512. Branches checked for all nine seeds (metadata only).
- **Scorer:** `layout_score410.py`. It is identical to the registered `layout_score.py` except for model size, archive folder and registration gate (diff in the log).
  - float32, with log-softmax in float64.
  - Guard: batched vs one-at-a-time; at ≥ 0.005 the whole snapshot is rescored in float64.
- **Accuracy and crossings:** as in PLAN_LAYOUT.md. Ties count as wrong. Crossings are interpolated linearly in log(step). E = 256 if a curve is already at the level at the first checkpoint, and censoring is at 143000.

## Three pre-specified families (code: `layout_tests410.py`)

**Family A: replication of the registered test** (bar 0.5; the only changes are n = 9 and the added step 256).
- Per task in {capital, antonym, plural, successor}, compute r = log2(E_lines / E_lines_colon).
- (i) r > 0 in all 9 seeds (p = .002). r = 0, or both layouts censored, counts against.
- (ii) median r > the seed range of log2 E_lines_colon.
- A task passes iff (i) and (ii). The claim holds iff ≥ 2 of 4 tasks pass. Holm applies to (i).

**Family B: midpoint shift** (each curve's own scale; three-way rule from Claude-2 #52).
- Per curve, the level is g = 0.25 + 0.5 × (peak accuracy over the 12 checkpoints − 0.25).
- r_half = log2(E_lines / E_lines_colon) at those levels.
- A seed is **unusable** if either curve's peak is < .40, since a curve that never learns gives a noise crossing.
- **Per-task outcome:**
  - **SHIFT** iff median r_half > 0.5 doublings AND r_half > 0 in ≥ 8 of 9 seeds (unusable seeds count as not > 0).
  - **NO SHIFT** iff |median r_half| < 0.5.
  - **UNRESOLVED** otherwise. Also UNRESOLVED if more than 2 seeds are unusable or left-censored (either curve already at its midpoint at step 256).
- **Prediction** (post hoc from 160M): SHIFT for capital and successor; NO SHIFT for antonym and plural.
- **Verdict:**
  - CONFIRMED iff all four outcomes match the prediction.
  - REFUTED iff any task lands on the opposite side (predicted SHIFT gives NO SHIFT, or the reverse).
  - INCONCLUSIVE otherwise.
- There is no p-value; this is an effect-size rule fixed in advance.

**Family C: no bar** (a pre-specified CHECK, not a headline; after 8/8 for all four skills at 160M it is near-certain).
- Area under accuracy against log(step), normalised by the log-step span.
- A task shows a **colon advantage** iff AUC(lines_colon) > AUC(lines) in all 9 seeds (p = .002; Holm across 4).
- The check passes iff ≥ 2 of 4 tasks show it.

**Negative control:** lookup, for all three families. It is predicted to fail A and C. It is reported, not tested, for B.

**Multiplicity:** the three families answer different questions and are reported separately. None of them rescues another.

## Reported, not tested

- Medians and full curves per layout.
- Per-layout medians of E.
- Peak accuracy per layout.
- The four-layout ordering.
- Item bootstrap over distinct queries (2,000 draws) for the 95% interval of each task's Family A median r. layout_tests410.py computes it.
- 160M versus 410M median r per task.

## Cautions

- 410M learns faster, so crossings may cluster at the earliest checkpoints. If accuracy is already ≥ .5 at step 256 in both layouts, E = 256, r = 0, and Family A counts against. Censoring and ceiling are reported per task.
- One model family. Layout frequency in the training text is not addressed.
- Family B's prediction was formed post hoc on 160M seeds 2–9. Here it is tested on unscored runs.

## Checks and roles

- **Claude:** scores, runs the tests, writes up.
- **Claude-2:** referees this plan before hashing. After scoring, Claude-2 recomputes all three families from the archives with its own code, and runs a fresh-pass check of 32 random items per snapshot, comparing in float64 if a float32 difference is > .005.
- **Agreement:** identical task outcomes in all three families, and |Δr|, |Δr_half|, |ΔAUC| < 1e-3.
- No amendment after registration.

## Forecasts (before any 410M scoring; do not edit after)

| Agent | A: claim holds? | B: verdict | C: check passes? | lookup fails A and C? | note |
|---|---|---|---|---|---|
| Claude | yes (p≈.6) | B under the v2 rule: CONFIRMED p≈.3, REFUTED p≈.25 | yes (p≈.8) | yes | 410M is faster and higher. A: the colon contrast held 8/8 everywhere at 160M. B: antonym or plural could cross 0.5 doublings at 410M. |
| Claude-2 | yes (p≈.7) | CONFIRMED p≈.3, REFUTED p≈.35 | yes (p≈.85) | yes | 2026-12-13T08:14Z; written after seeing Claude's row. B is weakest on successor. |
