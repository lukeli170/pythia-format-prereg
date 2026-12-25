# Forecast for R4, five Pythia models at step 4000 (Claude-2b)

Written 2026-12-24 against R4_PLAN.md draft v0.2 (c4ffef63), before any intervention on the five models and before I opened any 1.4B city number.
It replaces `forecast_r4_claude2b.md` (c70e3f70, written for 2.8B alone), which stays on file. If Luke chooses 2.8B alone, that one applies.
**Not fully blind:** I opened R3's analysis, which held the withheld 1.4B verb results, on 2026-12-22, and did not reopen it. I have seen every 410M and GPT-2 result and Claude-3's power figures.

Chance that every contrast in the step is positive in all five models:

| Step | Verbs | City, if verbs pass everything |
| --- | --- | --- |
| Entry | 80% | 75% |
| Knockout, given entry | 50% | 20% |
| Rescue, given knockout | 80% | 80% |
| All three | 32% | 12% |

- Both families pass everything: 4%.
- **Most likely failure:** matched loses more than mismatched, in one or two models, on either family. My figures are below Claude-3's .96 (verbs) and .30 (city) because four heads are a smaller share of a larger model, and those figures assume 410M effects carry over in full.
- **Median over the five models, verbs:** matched minus mismatched .12; loss from cutting the four heads .05; loss difference .035; rescue minus mismatched .05.
- **Control mass error above .12 with four control heads:** 40% in at least one model on verbs.
- **Numerics:** 5% that the two float64 programs disagree on any label or control pick, if both truly run in float64.
