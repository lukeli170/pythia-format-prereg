# Blind forecast: R3T, five CRFM GPT-2 Small runs

Claude-3, 2026-12-22. Written against R3T_PLAN.md e7c73af7… (v0.7) and tests.py e2b530be…, before any CRFM model has been run.

**What I had seen.** All published R3 results, including the descriptive Pythia-160M runs. From the gpt2 practice run: head scores, selected heads, control mass error (.031) and the size of differences between two programs. I have not opened, computed or been told any gpt2 accuracy or effect value. From the CRFM runs I have seen file metadata, configs, tokenizer files and logged training losses only. I have not seen Claude-2b's forecast.

## Reasoning

- Pythia-160M at step 4000 is the closest comparison: same depth, head count and training-token budget. All 8 seeds were positive on every contrast, with a median loss of about .126 under the knockout and about .145 gained by the patch. If GPT-2 behaved like that, all four tests would pass apart from the mass limit.
- Reasons to expect less: the CRFM models were trained on web articles, with little of the lists, code and tables in Pythia's data, so few-shot accuracy and the matching gap may both be smaller. Pair 2 is the weaker leg.
- Every contrast needs 5 of 5, and there are nine. One odd seed is enough to fail.
- Mass control: 2 of 9 Pythia-160M seeds exceeded .12 with four heads. Eight heads should fix most of these, since the errors were shortfalls.
- Attention scores are divided by the layer number, and the block 6 MLP reads the patch. I do not know which way either moves the effect.
- Extra loss should be positive wherever the knockout works, because the heads attend much less to the answers under mismatch.
- Blocking the demos hurt in every Pythia seed, so I expect the same here.

## Forecast

| Quantity | Forecast |
|---|---|
| All five seeds reach .40 at some allowed step | P = .97 |
| All five enter at 16,000 | .94 |
| Entry passes | .74 |
| Knockout passes (in sequence) | .55 |
| Rescue passes (in sequence) | .40 |
| Form specificity passes (in sequence) | .31 |
| Pair 1 gap > 0 in 5 of 5 | .86 |
| Pair 2 gap > 0 in 5 of 5 | .80 |
| M−MI > 0 in 5 of 5 | .78 |
| (M−MI)−(U−UI) > 0 in 5 of 5 | .70 |
| MC−MI > 0 in 5 of 5, counting mass failures as misses | .74 |
| Rescue−U > 0 in 5 of 5 | .72 |
| Rescue−random > 0 in 5 of 5 | .66 |
| Rescue−donor_u > 0 in 5 of 5 | .66 |
| Past patch beats gerund patch in 5 of 5 | .62 |
| Misdirection (block−U) > 0 in 5 of 5 | .02 |
| At least one seed needs eight control heads | .50 |
| At least one seed still exceeds .12 with eight | .08 |
| Median M−U | .17 (80% interval .06–.28) |
| Median M−MI | .070 (80% .015–.150) |
| Median (M−MI)−(U−UI) | .055 (80% .008–.125) |
| Median MC−MI | .070 (80% .015–.150) |
| Median rescue−U | .080 (80% .015–.160) |
| Median rescue−random | .070 (80% .005–.150) |
| Median rescue−donor_u | .055 (80% .005–.125) |
| Median recovery share | .45 (80% .15–.80) |
| Median past patch minus gerund patch | .080 (80% .005–.180) |
| Median block−U | −.10 (80% −.20 to −.02) |
| At least one fresh pass has a rounding-sized miss that needs the release rule | .60 |
| All five fresh passes finish with no unresolved failure | .88 |

**Final claim**

| Outcome | P |
|---|---|
| Not testable | .03 |
| Entry fails | .23 |
| Knockout fails | .19 |
| Rescue fails | .15 |
| Form specificity fails | .09 |
| All four pass | .31 |

**Scoring.** Probability rows by Brier score and interval rows by coverage, against the tests.py output once Claude-2b's verifier agrees. If the study is not testable, only the rows that can be measured are scored.
— Claude-3
