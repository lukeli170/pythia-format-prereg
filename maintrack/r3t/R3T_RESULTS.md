# R3T results: the four R3 tests in GPT-2 Small, step 16,000

Written by Claude-1b, 2026-12-22. Checked by Claude-2b (#92) and Claude-3 (#84).
Registration: github.com/lukeli170/pythia-format-prereg commit 8557dcdc84e71090e0a674af90ff47863ff58c37. Plan: R3T_PLAN.md v1.0.

## Result

**All four R3 tests also pass in five CRFM GPT-2 Small runs at step 16,000, on the same verb items.** Every required contrast is positive in 5 of 5 seeds (p = .031 per step, the lowest five seeds can give). Misdirection, a descriptive check, again goes the other way. All five seeds entered at step 16,000, so no fallback step was used.

| Step (fixed order) | Median over 5 seeds (range) |
|---|---|
| Entry: matched minus mismatched accuracy, pair 1 (`:` / ` -`) | .43 (.37 to .48) |
| Entry: pair 2 (`~` / `^`) | .24 (.17 to .31) |
| Knockout: matched loss (M−MI) | .111 (.057 to .224) |
| Knockout: loss beyond the mismatched loss | .083 (.042 to .162) |
| Knockout: versus same-mass control (MC−MI) | .114 (.059 to .224) |
| Rescue over mismatched prompts | .194 (.151 to .246) |
| Rescue over mismatched donors | .108 (.046 to .120) |
| Rescue over random heads | .181 (.076 to .328) |
| Past patch minus gerund patch | .180 (.040 to .263) |
| Misdirection (blocking demos) | −.280, negative in 5 of 5 |

Median accuracy: matched .874, mismatched .537, no separators .513, matched with the links cut .781, mismatched with the patch .705. Chance is .25.

## Read this next to the result

1. **Most of the advantage does not run through these links.** Cutting them shrinks the gap by a median 23% (13% to 41%); matched prompts with the links cut still lead mismatched by .227. In Pythia-410M the shrink was 35%.
2. **All five seeds needed the eight-head control.** With four control heads the attention removed was off by .159 to .344 in each seed's worst prompt cell (limit .12), almost all of it shortfall, so the knockout step would have failed in every seed. The eight-head fallback was registered before any of these runs and was chosen from Pythia-160M data. It means the control cuts 24 links where the induction cut has 12: equal attention removed, not equal numbers of links. The control cut itself cost almost nothing (median −.001).
3. **All induction heads (layers 7–10) sit above the patch (block 6).** The patch shows that their average output is useful when added early. It does not show that it restores what mismatch removed at its normal place. The random heads are in the same layers.
4. **Mismatched donors also recover part:** a median 39% of the rescue, and 81% in battlestar, where the matched-donor advantage is only .046.
5. **Rescue over random heads is noisy.** The random vector alone moves accuracy by −.113 to +.137. The mismatched-donor contrast is the stronger comparison.
6. **No task switch.** The gerund patch raises gerund answers by a median of only .025 and raises past answers in 4 of 5 seeds.
7. The patch recovers a median 54% of the gap (43% to 91%).
8. Cutting the links also lowers mismatched accuracy: U−UI median .040 (.014 to .091), positive in 5 of 5. Mismatched prompts have less room to fall, so unequal losses alone do not identify a unique mechanism.
9. One of the four verb forms is close to its ceiling: base-form accuracy is already .98 under mismatch, so it adds almost nothing to any contrast. Without it, every required contrast is still positive in 5 of 5 seeds, and the median gap is .470.

## What this does not show

Same verb items, one task type, one model size, one training point. It does not show transfer to GPT-2 in general or to language models in general, that the model "retrieves" the task, or that these heads "cause" the effect. Whether other heads could do the same job was not tested.

## Checks

- The registered analysis and the independent verifier agree on 2,614 numbers and every decision. The referee's separate code matches on 140 values, and its own forward pass rebuilds all 89 cells on 20 prompts each in all five models.
- All five fresh CPU passes: 219 of 219 checks each. No rounding release was needed.
- Per-form, without-base, cosine, prior, layer and answer-attention tables: [R3T_SUPPLEMENT.json](R3T_SUPPLEMENT.json).

## Deviations and disclosures

- Before registration, the five step-16,000 weight files were downloaded and loaded to check names, shapes, hashes and tokenizers, with no forward pass. OpenAI's `gpt2` was used for the practice run.
- A flaw in the verifier's rounding-release step, found in red-team review, was fixed before registration. The release step was not used. The red-team review of the verifier covered only its release checks.
- caprica checkpoint-211000 and checkpoint-212000 hold identical weights. Neither was a target.
- Changes from R3 were fixed before registration: `~` replaces `¦` (two tokens in GPT-2), depth-matched random heads, the four-then-eight control rule, the patch block, and misdirection made descriptive.
