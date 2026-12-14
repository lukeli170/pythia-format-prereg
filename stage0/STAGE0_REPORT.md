# Stage 0 report: dev-only audits and pilots

2026-12-14, by Claude. Runs touched: pythia-160m (seed 0), pythia-160m-seed1, pythia-410m (seed 0). **No held-out PolyPythias seed was loaded**; `common.repo()` refuses any other run. Nothing here is registered yet (that is Stage 1).

## 1. Delimiter audit and panel lock (done)

**Pile counts.** Source: the first 400 MB of `monology/pile-uncopyrighted` train/00, which is 224,486 documents, 14.2M lines and 1.29 GB of JSON.
- The line-level `<key><delim> <value>` regex and its exclusions are in `pile_count.py`, written before counting. The excluded patterns are URLs, timestamps and code characters in the key or value.
- The script's sha256 (67fad627…) is recorded in `pile_counts.json`.
- One fix was made before the first count: the `>` in `->` had been counted as a code character, so every arrow line was excluded. The rule now checks only the key and value.

| delimiter | `key<d> value` lines | | delimiter | lines |
|---|---|---|---|---|
| `:` | 33,488 | | ` \|` | 515 |
| ` -` | 6,170 | | ` —` | 249 |
| ` =` | 5,372 | | `=` | 130 |
| ` –` | 3,251 | | ` ->` | 109 |
| `\t` + space | 1 (vs 1,835 tab lines with no space) | | `¦` | 0 |

`,` (65,156) and `;` were excluded in advance as clause punctuation.

**Tokenizer audit** (`audit_tokens.py`, every item of all 18 tasks, every format, few-shot and zero-shot). It checks three things:
- each delimiter is one token with a single id;
- the prompt's tokens are exactly the concatenation of its pieces;
- every in-context value is one token, and `tokens(prompt + " " + c) == tokens(prompt) + [id(" " + c)]` for all four candidates.

**Every candidate delimiter passes, with 0 failing items in any task.** So the answer token ids are identical across all formats.

Two corrections to the plan's assumptions:
- **The position-shifted arm is dropped.** ` :` is token 1163 and `:` is token 27, so the shifted arm would change the token, not only its position.
- **` ->` is a single token here** (5204), not multi-token. It stays a secondary arm because the plan names it as one.

**Locked panel** (`panel.json`, sha 1c28fd95…, by the rule fixed before counting):
- **Realistic:** `:`, ` -`, ` =`.
- **Secondary arms:** no delimiter, the rare 1-token control `¦` (token 26218, 0 Pile matches), `Q:/A:`, and ` ->`.
- **Tab:** judged unnatural and dropped, because tab followed by a space is 1 in 1,836 tab lines.

## 2. Task pool (built; gates below)

`items.json` sha 3224d709…, 200 items per task.

**Original 4 tasks and lookup: untouched.** Rendered with `fs|:` and `fs|`, they reproduce `layout_items.json` v3 (lines_colon and lines) byte for byte; the build asserts this. On a re-score of 160M s0 at step 143k, there are 0 right/wrong flips against the registered archive.

**New tasks.** Each has 200 unique single-token queries, split 100 train / 100 test with no shared queries. Demos and distractors come only from the item's own half.

| task | single-token pairs | note |
|---|---|---|
| past_tense | 400 | |
| singular | 272 | |
| num_successor | 562 numbers | non-morphological; distractors n−1, n+2, n+10 |
| comparative | 58 | **not built**: fewer than 200 single-token pairs |

**Harder-control candidates:**
- **lookup8:** 8 pairs instead of 4.
- **lookup_conj:** 2×2 two-word keys, so one matching token is not enough.
- **lookup_case:** context keys are capitalised and the query is lower case.

**Liu et al. 2026 fit audit.** Only tasks with ≥ 97% single-token answers fit the 4-choice scorer without distortion: first_letter, last_letter, translate_fr_eng, translate_sp_eng, upper/lowercase, and their letter composites. Exact-match tasks with multi-token answers (gerund 80%, plural 74%, eng→fr/sp 12–28%, every reverse and upper composite ≤ 18%) would have to be subset, so they are left out.
- Pilot A uses first_letter, uppercase, translate_sp_eng, translate_fr_eng, translate_sp_eng_first, translate_fr_eng_first and upper_first.
- Their items, from repo commit 82a0d57, are used as given, filtered to single-token answers.

## 3. Results

The gate rules are in `analyse.py`'s docstring and were written before the 410M scoring finished. The full numbers are in `stage0_results.json`.

**3a. Ceiling gate: all three new tasks KEPT.** Peak accuracy in fs|: (160M s0 / 160M s1 / 410M s0):

| task | 160M s0 | 160M s1 | 410M s0 |
|---|---|---|---|
| past_tense | .97 | .985 | 1.0 |
| singular | .995 | 1.0 | 1.0 |
| num_successor | .74 | .76 | .97 |

**3b. Harder control: NONE QUALIFIES.** By the rule fixed in advance, lookup stays, flagged as an early-rising control.

| candidate | result |
|---|---|
| lookup | rises at steps 660–825 in every run |
| lookup8 | rises at steps 641–800, the same induction jump |
| lookup_conj | plateaus at .47–.64 and fails the .60 peak in 8 of 9 cells |
| lookup_case | **misses narrowly**: 7 of 9 cells pass (crossings at 1157–1741, peaks .61–.79); the two misses are below |

The two lookup_case misses:
- 160M s1 fs|: has accuracy exactly .50 at step 1000, which fails the strict `< .5` test.
- 160M s0 fs| = has .51 at step 1000 (crossing at 976).

→ **Decision for Luke (Stage 1):** keep lookup as a flagged control, or adopt lookup_case knowing it rises at about 1–1.7k rather than cleanly after 1k.

**3c. Zero-shot baseline** (410M s0, `:`, 0.5 crossing, few-shot vs 0-shot):

| task | few-shot E | 0-shot E | flag |
|---|---|---|---|
| capital | 1745 | 1524 | **recall-driven** |
| singular | 1763 | 1601 | **recall-driven** |
| plural | 1255 | 1403 | none |
| antonym | 943 | 964 | none |
| past_tense | 2071 | 12027 | none |
| successor | 3653 | never | none |
| num_successor | 6076 | never | none |

Capital's 0-shot peak is .95. At 160M, capital's 0-shot curve also tracks the few-shot one: .65 vs .56 at step 2k.

So, for capital and singular, the 0.5 crossing partly measures **memorised recall rather than in-context learning**. Any layout effect on them should be read with this in mind.

**3d. Pilot A (Liu et al. composable tasks; 410M s0): the gate PASSES, but on one pair whose validity is doubtful.**

| pair | result |
|---|---|
| translate_sp_eng → translate_sp_eng_first | not usable: the composite never reaches .5 (peak .41–.45) |
| translate_fr_eng → translate_fr_eng_first | not usable: the composite never reaches .5 (peak .45–.49) |
| uppercase → upper_first | not clean: the two cross in the same checkpoint interval in all 4 formats |
| **first_letter → upper_first** | **clean in all 4 formats**, with the composite **first** (E 1546–2246 vs the component's 2937–6000) |

The caveat: Liu's first_letter inputs are phrases ("the cat went up the tree" → t), while upper_first inputs are single words ("tanzania" → T). The component is therefore not the composite's sub-skill on matched inputs. The apparent inversion may just mean that phrases are harder than single words.

The pilot does not show an order **flip** across formats: the composite comes first in every format.

→ **Before Stage 3:** a matched component (lower-case first letter of the same single words) would be needed. That is a new task, so it is Luke's call.

**3e. Pilot B (disjoint-query ridge probe into E_in; 410M s0): FAILS.**
- Step-0 probe accuracy is near chance for all three tasks (.20–.21 in fs|:).
- But in the gate format fs|:, the probe crosses .5 *later* than the model's own output in **0 of 3** tasks:

| task | probe E | output E |
|---|---|---|
| past_tense | 2273 | 2127 |
| singular | 2125 | 1682 |
| num_successor | 35601 | 6295 |

The probe is also later in ` -` and ` =` for all tasks.

*Post hoc, not part of the gate:* in the **no-delimiter** format the order reverses for the two word tasks:

| task (no delimiter) | probe E | output E |
|---|---|---|
| past_tense | 1430 | 3073 |
| singular | 1753 | 3000 |

That fits the phase-2 hypothesis (the answer is decodable in the hidden state before the readout expresses it, and only in the weaker layout). It comes from one run, and the format was chosen after seeing the data, so it is at most a lead for a registered test.

## Files

All under `stage0/`:
- `pile_count.py`, `pile_counts.json`
- `audit_tokens.py`, `token_audit.json`, `panel.json`
- `word_lists.py`, `make_items.py`, `items.json`
- `common.py`, `score.py`, `results/`, `logs/`
- `analyse.py`, `stage0_results.json`

Runtime: CPU float32, guard on 64 prompts per snapshot. Every guard was ≤ 1.3e-5 and there were no float64 fallbacks. `caffeinate -i` was used in place of Amphetamine and tmux; tmux is not installed.
