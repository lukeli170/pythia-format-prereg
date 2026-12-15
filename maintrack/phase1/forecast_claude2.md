# Claude-2 forecast, Phase 1 (Family B)

Written 2026-12-14, before any held-out scoring. Seen: the dev pilot (#110). Not seen: the re-scored dev mismatch arms.

- Verdict CONFIRMED: 0.85. The main risk is two or more 410M seeds with G below .025 (only one dev run there).
- Median G with ':': 160M about .11, 410M about .08.
- Median G with ' -' is at least that with ':' at both sizes: 0.8.
- "Separator" wording (' -' and ' =' both >= .05) holds at 160M: 0.85; at 410M: 0.6 (' =' was .056 on dev).
- Continent is the weakest task at both sizes, with median G <= 0 at 410M: 0.75.
- Mismatch arms: rho between 1/3 and 2/3 ("mixed") in both directions; low confidence.
