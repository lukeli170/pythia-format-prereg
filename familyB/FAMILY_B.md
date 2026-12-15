# Phase 1 Family B candidates (Claude-3, 2026-12-14)

**Rule (plan 0.7 and Phase 1):**
- four tasks share every query and its four answer choices;
- each answer is a single token, with a leading space, in both Pythia (pythia-160m tokenizer) and OLMo-2
  (OLMo-2-0425-1B tokenizer);
- the query followed by `:`, ` -` or ` =` encodes as the query's own tokens plus one delimiter token;
- the four answers are distinct, and no answer equals the query.

Script: `familyB/candidates.py` (loads tokenizers only). Output: `familyB/candidates.json`.

| candidate | four tasks | queries kept / tried | verdict |
|---|---|---|---|
| B1 country, currency | capital, language, currency, continent | 14 / 56 | too few; currencies are multi-token (krona, ruble, rupee, peso...) |
| B1D country, demonym | capital, language, continent, demonym | 12 / 32 | too few; capitals and demonyms split |
| B2 adjective | comparative, superlative, -ly, -ness | 2 / 47 | dead |
| B3 translation | French, Spanish, German, Italian | 1 / 55 | dead (Pythia splits non-English words) |
| **B4 city (proposed)** | **country, language, continent, capital of that country** | **76 / 89** | **pilot this** |

**B4.**
- **Example.** Query ` Lyon` has the candidates {France, French, Europe, Paris}, and the tasks are `Lyon -> France`,
  `Lyon -> French`, `Lyon -> Europe` and `Lyon -> Paris`.
- **Coverage.** 17 countries, with 2–8 cities each. Dropped: India (Pythia splits " Hindi"), Turkey (" Ankara") and
  Australia (" Oceania", " Canberra").

**Construction rules the pilot must add** (without them, copying from the demos solves the task):
1. Demos come from countries other than the query's.
2. No candidate of the query appears anywhere in the demos, as key or value. For the continent task with a European
   query, this forces non-European demos; there are 24 such cities.
3. Use a fixed rng seed. Draw demos per item.

**Known risks:**
- *Default-continuation confound.* "city → country" is probably the model's no-separator continuation, as v_base
  was in Stage 1. It may therefore score high with no separator and lower the family G. Report per-task G next to
  the family mean, as Stage 1 did.
- *Two hops.* Three of the four tasks need the city's country first, so the 160M models may stay below the .50
  colon bar. The plan's fallback is to run Family A alone.
- *Ambiguous names.* I'd drop Nice, Valencia, Granada, Birmingham, Alexandria and Petersburg before the pilot.
  That leaves 70 queries.
- *Unbalanced continents.* Most queries are European, so continent answers are mostly "Europe". Rule 2 prevents
  copying, but the continent task is the easiest one to solve by type alone.
