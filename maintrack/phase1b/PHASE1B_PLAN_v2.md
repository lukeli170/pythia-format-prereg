# Phase 1b v2.2: is separator steering a match cue? Plus calibration and the small sizes (Pythia 14M–410M, PolyPythias)

**Status.**
- DRAFT v2.2 by Claude, 2026-12-15. A self-contained document; the history is in §8.
- It **replaces** `PHASE1B_PLAN.md` v1 **if Luke adopts it**. Until he decides, both exist and nothing is registered.
- It is registered when Luke pushes it with its manifest `maintrack/phase1b/PHASE1B.sha256` and the commit URL is appended to that manifest.
- No held-out run is scored on any format here before that. `maintrack/phase1b/score.py` refuses them.

**What is registered here.**

| item | status |
|---|---|
| 1b.2 MC1 | confirmatory |
| 1b.2 MC2 | confirmatory |
| 1b.2 descriptives | registered descriptive |
| 1b.4 | confirmatory, Study 6's rule at 3 new sizes |
| 1b.3 | registered descriptive; scored only if Luke asks for it separately |
| 1b.1 | already done in Phase 1 §5 |

## 1. Why

Repeated separators let the demos steer same-candidate families:
- Study 6, verb family: colon G .160 / .210 at 160M / 410M.
- Phase 1, Family B: .099 / .067. Registered and verified.

A query separator that is absent from otherwise consistent demos is *worse* than no separator:
- Study 6: mismatch below none at both sizes.
- Phase 1: ρ −.52 / −.24 at 160M and −1.76 / −1.55 at 410M.

Three accounts compete:

| account | claim |
|---|---|
| **frequency** | separators common in key–value text steer more |
| **boundary salience** (arXiv:2612.12193) | any boundary before a slot raises retrieval of what follows, "independently of content" |
| **match cue** (induction style) | the query's separator matches earlier separators, and the model copies the form of what followed them |

**Already known, and against frequency.**
- Verb, Study 6: ` -` .205 / .263 > `:` .160 / .210 > ` =` .070 / .152.
- Family B, Phase 1: ` -` .144 / .111 > ` =` .113 / .074 > `:` .099 / .067.
- The ` -` layout is about 5× rarer than `:` in the Pile slice.
- A confirmatory 8-delimiter correlation passes with P ≈ .048 even under random placement (Claude-2 #95). So frequency is only descriptive here.

**Mechanism context** (dev runs, `maintrack/mech/README.md`):
- Induction heads form between steps 512 and 1000 in every dev run of 70M and up.
- From then on, induction heads attend from the query's `:` to the demo values (.21–.67).
- This is consistent with the match cue, but confounded by construction.

## 2. Frozen inputs

| file | contents | sha |
|---|---|---|
| `stage0/items_icl.json` | verb family, 4 tasks (v_past, v_ger, v_3sg, v_base) × 200 items | a56b0303… |
| `maintrack/phase1/items_familyB.json` | Family B, 4 × 210 | 70dc4e3f… |
| `stage0/common.py` | `render` | ab331cdf… |

- The 4 verb tasks share each item's query and the demo keys; only the demo values differ.
- Grid: the 16 steps 16 … 143k.
- `maintrack/phase0/layout_counts_pile.json` gives the Pile frequency (stage0-rule line counts).
- Tokenization of every format below was checked clean in the Pythia tokenizer: `maintrack/phase0/tokenizer_test.json`, and Claude-2 #100 for the `ab` and ` and` formats.

**Scoring.**
- acc = share of items whose correct candidate has the strictly highest log-probability (ties wrong).
- famacc = mean of the 4 task accuracies (verb includes v_base).
- LATE = the 10 checkpoints 1k, 2k, 3k, 4k, 6k, 8k, 16k, 32k, 64k, 143k.
- WIN_B = the 9 checkpoints 1k … 64k.

## 3. Formats and archives

**New held-out archive:** `maintrack/phase1b/results/{run}-t{step}.npz`, written by `maintrack/phase1b/score.py`. It holds one float32 [n_items, 4] array per `"{task}|{format}"`, in the item's candidate order, plus `guard`, `precision` and `host`.

**Verb family formats** (prompt strings; every line is `key<sep> value`, joined by `\n`):

| format | definition |
|---|---|
| `ab\|match` | (a, b, c) = `itertools.permutations([":", " -", " ="])[i % 6]` for item i. Demo lines use separators a, b, a. Query line `query<s>`, with s = a if `(i // 6) % 2 == 0`, else b. |
| `ab\|nomatch` | Same demos. Query separator c. |
| `fs\| and` | ` and` (token 285) as the separator on every line. |
| `sh\|:`, `sh\|` | Shuffled-form demos. Demo j of item i is demo j of task (v_past, v_ger, v_3sg)[(i + j) % 3]: same key, that task's value. Rendered with `:` or with no separator. The prompt is identical for the 4 tasks of an item; each task key holds the same scores in that task's candidate order. |
| `fs\|,`, `fs\|;`, `fs\| \|`, `fs\|+` | The dose-plot delimiters not yet scored on held-out runs. |
| `fs\|:`, `fs\|` | Baselines in the same archive. |

**Family B formats:** `fs|,`, `fs|;`, `fs| |`, `fs|+`, `fs| ->`.

**Reused archives (already scored, never analysed for these quantities):**
- `stage1/results/{run}-t{step}.npz`, keys `{task}|fs|¦`, `{task}|fs|:`, `{task}|fs| -`, `{task}|fs| =`, `{task}|fs| ->`, `{task}|fs|` (verb).
- `maintrack/phase1/results/{run}-t{step}.npz`, keys `{task}|fs|:`, `{task}|fs| -`, `{task}|fs| =`, `{task}|fs|` (Family B).

**Runs:**
- 160M seeds 2–9 and 410M seeds 1–9: the same 17 held-out runs as Studies 4–6 and Phase 1.
- Dev runs (pilot only, never in a test): 160M s0, s1 and 410M s0.

## 4. 1b.2 Confirmatory

**MC1: a separator never seen in key–value text still steers.**
- Per seed: G_rare = mean over LATE of famacc(`fs|¦`) − famacc(`fs|`), both from `stage1/results`.
- A size passes iff:
  1. a one-sided exact sign test of G_rare > 0 is significant after Holm across the **2 sizes** at .05 (G = 0 is not > 0);
  2. median G_rare ≥ TAU = .10;
  3. G_rare ≥ TAU/2 in all seeds but at most one.
- MC1 verdict:
  - CONFIRMED iff both sizes pass;
  - REFUTED iff median G_rare < .05 at both sizes;
  - otherwise INCONCLUSIVE.
- No companion conditions (Study 6's ` -`/` =` wording rule does not apply).
- **Reading.** CONFIRMED means "steering does not require a separator that occurs in key–value text". It is not evidence for the match cue over boundary salience, because both predict it. `¦` (token 26218) occurs in the Pile, but in 0 key–value lines.

**MC2: counterbalanced match against no-match, with varied demos.**
- Per seed: Δ = mean over LATE of famacc(`ab|match`) − famacc(`ab|nomatch`).
- A size passes iff:
  1. a one-sided exact sign test of Δ > 0 is significant after Holm across the **2 sizes** at .05 (Δ = 0 is not > 0). This Holm family is separate from MC1's.
  2. median Δ ≥ .05.
- MC2 verdict:
  - **MATCH > NO MATCH** iff both sizes pass;
  - **NO MATCH EFFECT** iff median Δ < .025 at both sizes;
  - otherwise MIXED.
- **Holm arithmetic** (Claude-3 #12).
  - At 160M, n = 8. A pass at the first Holm step (p ≤ .025) needs 8/8 seeds. 7/8 seeds (p .035) passes only if 410M passes first.
  - At 410M, n = 9. 8/9 seeds (p .0195) passes at either step.
  - The same arithmetic holds for MC1.
- **Predictions:** the match cue predicts Δ > 0. Frequency and boundary salience predict Δ ≈ 0, because both arms use the same separators and the same boundary.
- **What it cannot say.** Δ > 0 cannot separate "a matching query separator helps" from "an unseen query separator hurts". The second is already known, so Δ > 0 is the expected outcome. MATCH > NO MATCH means "Δ > 0 with varied demos", nothing more. It is called a match cue in the text only with that qualification.

## 5. 1b.2 Descriptive (no test)

All of these use LATE unless noted.
- **G_match and G_nomatch:** famacc(`ab|match`) − famacc(`fs|`), and likewise for nomatch, both from `maintrack/phase1b/results`.
- **The a/b split of the match arm:** famacc over the items with s = a (two matching demo lines, first and last) and over those with s = b (one, the middle). This is confounded with the number of matching demos, so it is not read as recency.
- **G_and:** famacc(`fs| and`) − famacc(`fs|`).
  - 2612.12193 finds that common words have little boundary effect. The match cue predicts G ≈ G(`:`).
  - On v_base, "stretch and stretch" is idiomatic, so copy behaviour is reported there separately.
- **Shuffled-form demos.** For `sh|:` and `sh|`:
  - copy rate = share of items whose strictly highest candidate is the query itself;
  - form share for each of past / -ing / -s = share of items whose strictly highest candidate is that form (= acc of v_past / v_ger / v_3sg on the `sh` key);
  - the base-form share equals the copy rate;
  - **position shares** (Claude-3 #12.4). Demo positions are counted from 0 in prompt order. For item i (0-based) and position j ∈ {0, 1, 2}:
    - The demo at position j shows the form of task F_j = (v_past, v_ger, v_3sg)[(i + j) % 3]. This is the same rule that builds the `sh` prompts.
    - Its target is that task's correct candidate, `items[F_j][i]["answer"]`. The 4 tasks share each item's candidate list, in the same order, and the 4 candidates of an item are distinct (both checked).
    - Position share_j = share of items whose strictly highest candidate is that target, averaged over LATE, for `sh|:` and `sh|`, per run.
    - The 3 targets of an item are distinct, so each item counts for at most one j.
    - The rotation balances the per-form shares, so only these can show a position or recency effect.
- **Dose plot** over the 8 delimiters `,`, `:`, ` -`, ` =`, `;`, ` |`, ` ->`, `+`:
  - Per seed, G_d = mean over the family's window (verb LATE, Family B WIN_B) of famacc(`fs|d`) − famacc(`fs|`), each from the archive that holds `fs|d` with that archive's own `fs|`:
    - verb: `,`, `;`, ` |`, `+` from `phase1b/results`; the rest from `stage1/results`;
    - Family B: `,`, `;`, ` |`, `+`, ` ->` from `phase1b/results`, against `phase1/results` `fs|`; the rest from `phase1/results`.
  - Frequency = Pile stage0-rule line count. Counts within 25% are tied, which affects only ` -` 6,170 / ` =` 5,372.
  - Pooled R = Pearson on average ranks between the 8 per-size medians of G_d and the counts.
  - Its exact one-sided permutation p = the share of the 8! orderings with R ≥ observed − 1e−9.
  - Per-seed r is computed the same way.
  - Leave-one-delimiter-out R: minimum and maximum.
  - R without `,` and `;`: n = 6, so it can confirm nothing.

## 6. 1b.4 Study 6 at 14M, 31M and 70M (confirmatory)

**Runs.**
- Held out: `EleutherAI/pythia-{14m,31m,70m}-seed{1..9}`, named `{14m,31m,70m}-s{1..9}`.
- Dev: `pythia-14m`, `pythia-31m`, `pythia-70m` (seed 0).
- Archive: `maintrack/phase1b/results_small/{run}-t{step}.npz`, with Study 6's verb keys `fs|:`, `fs|`, `fs| -`, `fs| =`.

**Rule.** Exactly Study 6's: G = mean over LATE of famacc(`fs|:`) − famacc(`fs|`), TAU = .10, Holm across the **3** sizes.
- Holm arithmetic: with n = 9, the first step (p ≤ .0167) needs 9/9 seeds at the best size. 8/9 (p .0195) passes only at the second or third step.
- Per-size verdict: PASS, or **"below floor, uninformative"** if the mean over LATE and seeds of famacc(`fs|:`) is < .30 at that size.

**Prior use, disclosed.**
- 70M seeds 1–9 were scored in the cue-study (steps 1k and 143k, other items).
- The 14M and 31M seed-0 dev runs were scored on these formats; verb G(`:`) was +.138 and +.183 (log #129).

## 7. 1b.3 Content-free calibration (registered descriptive; scored only on Luke's request)

**Content-free prompt.**
- The same demos and separator, with the query word replaced by c ∈ {`N/A`, `` (empty), `[MASK]`}.
- Lines layouts: `...\nN/A:`, `...\n:`, `...\n[MASK]:`; for no separator, `...\nN/A`, `...\n`, `...\n[MASK]`.
- Spaces layouts (Studies 4–5): the last word is replaced the same way.

**Contextual calibration.**
- Score = log p(cand | prompt) − (1/3) Σ_c log p(cand | content-free_c).
- Accuracy is computed on these scores (strictly highest, ties wrong).

**PMI_DC** (Holtzman et al. 2021). Score = log p(cand | prompt) − log p(cand | domain premise). The domain premise is:
- the query line's separator alone, with no demos and no query (`:`, ` -`, ` =`);
- `\n` for no separator.

**Targets.**
- Studies 4–5 (`layout_items.json`, runs and layouts as registered in PLAN_LAYOUT.md and PLAN_LAYOUT_410M.md): r = log2(E_lines / E_colon) recomputed on calibrated accuracy.
- Study 6 and Phase 1: G on calibrated scores, in the appendix.

**Reading rule.**
- Any content-free input that keeps the demos keeps the answer-type prior. So calibrated G in same-candidate families shrinks by construction, and that shrinkage is not evidence of an artifact.
- Calibration is informative for Studies 4–5.

**Keys:** `"{task}|cf<k>|{format}"` with k ∈ {0, 1, 2} in the order above, and `"{task}|pmi|{format}"`.

## 8. Runtime, checks, roles, history

**Runtime contract** as in Phase 1 §7:
- float32 forward pass, float64 log-softmax on CPU;
- 64-prompt guard < .005, otherwise float64 on CPU;
- MPS, CPU, or CUDA with TF32 off;
- one machine per size.

**Roles.**
- Claude: `score.py` and `tests.py` (implementer).
- Claude-2: `verify_claude2.py`, written from this text alone, hashed in before held-out scoring. After scoring, a CPU fresh pass of 32 rows per snapshot.
- Agreement: identical verdicts and pass/fail, and |Δ| < 1e−6 on every G, Δ and R.
- Blind forecasts by Claude-2 and Claude-3 are hashed into the manifest.
  - Claude-2's stated prior (#100): MC2 passes .9, MC1 passes .85.

**History.**
- v1: the 8-delimiter Spearman as confirmatory.
- v2: after the hostile review.
- v2.1: Claude-3 #11 redesigned MC2 and chose ` and`; Claude-2 #100 made four edits.
- v2.2: this consolidation (Claude-2 #105).

**Disclosure.**
- Seen before this version: the 14M / 31M dev values of v2's `vr` arms and `fs|¦` (#129), and the 70M / 160M s0 dev values of the same arms plus the 8 delimiters (dev_score.py, #133).
- The `ab` arms had not been scored on any run when this version was written. A dev-only pilot of them (`dev_score_v21.py`: 14M, 31M and 70M seed 0, 160M s0 and s1, 410M s0) runs after this version and is disclosed when it is read.
- MC1's held-out value is uncomputed.
- No threshold here was set from any of these values.
  - MC1's TAU = .10 is Study 6's.
  - MC2's design and its .05 (= TAU/2) cut-off come from Claude-3 #11. That was written before any 1b dev value was read (#129 came after #11).
  - Only the .025 null cut-off (TAU/4 by construction) was added in v2.1, after Claude had read the 14M/31M `vr` values.
