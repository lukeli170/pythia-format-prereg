"""PLAN_LAYOUT_410M.md tests, from results/layout410 archives (Pythia-410M seeds 1-9; the frozen v3 items).

acc = share of the 200 items whose correct candidate has the strictly highest log-probability (ties count as wrong).
Crossing at level g: the first checkpoint at or above g, linear in log(step) from the previous one; 256 (the first checkpoint) if already there;
censored (inf; 143000 in ratios) if never reached.
Family A (replication of the registered 160M test, unchanged except n = 9): per task in {capital, antonym, plural,
  successor}, r = log2(E_lines / E_lines_colon) at the fixed bar 0.5.
  (i) r > 0 in all 9 seeds (r = 0 or both censored counts against).
  (ii) median r > max - min over seeds of log2 E_lines_colon.
  A task passes iff (i) and (ii); the claim holds iff >= 2 of 4 tasks pass. Holm applies to (i) only.
Family B (MIDPOINT shift, on each curve's own scale; rule from Claude-2 #52): per curve, g = 0.25 + 0.5 * (peak - 0.25),
  peak = max accuracy over the 12 checkpoints. r_half = log2(E_lines / E_lines_colon) at those per-curve levels.
  A seed is unusable for B if either curve's peak < .40. Per task: SHIFT iff median r_half > 0.5 AND r_half > 0 in >= 8 of 9
  seeds (unusable seeds count as not > 0); NO SHIFT iff |median r_half| < 0.5; otherwise UNRESOLVED. Also UNRESOLVED if > 2 seeds
  are unusable or left-censored (either curve already at its midpoint at the first checkpoint, step 256).
  Prediction (post hoc from 160M): SHIFT for capital and successor, NO SHIFT for antonym and plural.
  CONFIRMED iff all four match; REFUTED iff any task lands on the opposite side; otherwise INCONCLUSIVE.
Family C (no bar, no ceiling assumption): area under accuracy against log(step), normalised by the log-step span. A task
  shows a COLON ADVANTAGE iff AUC(lines_colon) > AUC(lines) in all 9 seeds (p = .002; Holm across the 4 tasks).
  The claim holds iff >= 2 of 4 tasks show it. Reported as a pre-specified CHECK, not a headline (near-certain after 160M).
Descriptive: a cluster bootstrap over distinct queries (2,000 draws) gives the 95% interval of each task's Family A median r.
lookup is the negative control for all three families.

usage: .venv/bin/python -B layout_tests410.py SEED [SEED ...]
"""
import json, sys
import numpy as np

seeds = [int(s) for s in sys.argv[1:]]
STEPS = (256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 16000, 32000, 64000, 143000)
TASKS, CONTROL = ("capital", "antonym", "plural", "successor"), "lookup"
LAYOUTS = ("spaces", "spaces_colon", "lines", "lines_colon")
PRED = {"capital": "SHIFT", "successor": "SHIFT", "antonym": "NO SHIFT", "plural": "NO SHIFT"}
items = json.load(open("layout_items.json"))
answer = {t: np.array([it["answer"] for it in v]) for t, v in items.items()}
query = {t: np.array([it["prompts"]["lines"].split("\n")[-1] for it in v]) for t, v in items.items()}
ls = np.log(np.array(STEPS, float))


def item_correct(seed, task, layout):
    out = []
    for t in STEPS:
        lp = np.load(f"results/layout410/s{seed}-t{t}.npz")[f"{task}|{layout}"]
        corr = lp[np.arange(len(lp)), answer[task]]
        others = np.where(np.eye(4, dtype=bool)[answer[task]], -np.inf, lp)
        out.append(corr > others.max(1))
    return np.array(out)                                   # [steps, items]


def crossing(acc, bar):
    if acc[0] >= bar:
        return float(STEPS[0])
    for i in range(1, len(STEPS)):
        if acc[i] >= bar:
            f = (bar - acc[i - 1]) / (acc[i] - acc[i - 1])
            return float(np.exp(ls[i - 1] + f * (ls[i] - ls[i - 1])))
    return float("inf")


cap = lambda e: min(e, STEPS[-1])
ratio = lambda el, ec: float("nan") if (np.isinf(el) and np.isinf(ec)) else float(np.log2(cap(el) / cap(ec)))
IC = {(s, t, l): item_correct(s, t, l) for s in seeds for t in TASKS + (CONTROL,) for l in LAYOUTS}
A = {k: v.mean(1) for k, v in IC.items()}
brng = np.random.default_rng(1)
res, nA, nC = {}, 0, 0
for task in TASKS + (CONTROL,):
    E = {(s, l): crossing(A[(s, task, l)], .5) for s in seeds for l in LAYOUTS}
    r = np.array([ratio(E[(s, "lines")], E[(s, "lines_colon")]) for s in seeds])
    direction = bool(np.all(np.nan_to_num(r, nan=0) > 0))
    rng_c = float(np.ptp(np.log2([cap(E[(s, "lines_colon")]) for s in seeds])))
    med = float(np.nanmedian(r)) if np.isfinite(r).any() else float("nan")
    passA = direction and bool(np.isfinite(med) and med > rng_c)
    lvl = {(s, l): .25 + .5 * (A[(s, task, l)].max() - .25) for s in seeds for l in ("lines", "lines_colon")}
    usable = [all(A[(s, task, l)].max() >= .40 for l in ("lines", "lines_colon")) for s in seeds]
    leftc = [any(A[(s, task, l)][0] >= lvl[(s, l)] for l in ("lines", "lines_colon")) for s in seeds]
    rh = np.array([ratio(crossing(A[(s, task, "lines")], lvl[(s, "lines")]), crossing(A[(s, task, "lines_colon")], lvl[(s, "lines_colon")]))
                   if u else np.nan for s, u in zip(seeds, usable)])
    k = int((np.nan_to_num(rh, nan=0) > 0).sum())
    medh = float(np.nanmedian(rh)) if np.isfinite(rh).any() else float("nan")
    bad = sum((not u) or l for u, l in zip(usable, leftc))  # each seed counts once
    if bad > 2 or not np.isfinite(medh):
        outcomeB = "UNRESOLVED"
    elif medh > .5 and k >= len(seeds) - 1:
        outcomeB = "SHIFT"
    elif abs(medh) < .5:
        outcomeB = "NO SHIFT"
    else:
        outcomeB = "UNRESOLVED"
    # item noise for Family A: cluster bootstrap over distinct queries
    qs = np.unique(query[task]); members = [np.where(query[task] == q)[0] for q in qs]
    bmed = []
    for _ in range(2000):
        idx = np.concatenate([members[i] for i in brng.integers(0, len(qs), len(qs))])
        rb = [ratio(crossing(IC[(s, task, "lines")][:, idx].mean(1), .5), crossing(IC[(s, task, "lines_colon")][:, idx].mean(1), .5)) for s in seeds]
        bmed.append(np.nanmedian(rb) if np.isfinite(rb).any() else np.nan)
    ciA = [float(np.nanpercentile(bmed, 2.5)), float(np.nanpercentile(bmed, 97.5))]
    auc = lambda a: float(((a[1:] + a[:-1]) / 2 * np.diff(ls)).sum() / (ls[-1] - ls[0]))
    dauc = [auc(A[(s, task, "lines_colon")]) - auc(A[(s, task, "lines")]) for s in seeds]
    advC = all(x > 0 for x in dauc)
    if task in TASKS:
        nA += passA; nC += advC
    res[task] = dict(r=r.tolist(), median_r=med, seed_range_colon=rng_c, direction=direction, passA=passA,
                     median_r_item_ci95=ciA, dauc=dauc, colon_advantage=advC, r_half=rh.tolist(), median_r_half=medh, k_half=k,
                     unusable=int(sum(not u for u in usable)), left_censored=int(sum(leftc)), outcomeB=outcomeB,
                     peak={l: [float(A[(s, task, l)].max()) for s in seeds] for l in LAYOUTS},
                     E={f"s{s}-{l}": E[(s, l)] for s in seeds for l in LAYOUTS},
                     acc={f"s{s}-{l}": A[(s, task, l)].tolist() for s in seeds for l in LAYOUTS})
    tag = " (control)" if task == CONTROL else ""
    print(f"{task:10s}{tag}: A r median {med:+.2f} vs colon range {rng_c:.2f}, r>0 {int((np.nan_to_num(r) > 0).sum())}/{len(seeds)} -> "
          f"{'PASS' if passA else 'fail'} (item CI [{ciA[0]:+.2f}, {ciA[1]:+.2f}]) | B r_half median {medh:+.2f}, r_half>0 {k}/{len(seeds)}, "
          f"unusable {sum(not u for u in usable)}, left-cens {sum(leftc)} -> {outcomeB} | C AUC colon>lines {sum(x > 0 for x in dauc)}/{len(seeds)}", flush=True)
if len(seeds) == 9:
    outB = {t: res[t]["outcomeB"] for t in TASKS}
    opposite = {"SHIFT": "NO SHIFT", "NO SHIFT": "SHIFT"}
    verdictB = ("CONFIRMED" if all(outB[t] == PRED[t] for t in TASKS) else
                "REFUTED" if any(outB[t] == opposite[PRED[t]] for t in TASKS) else "INCONCLUSIVE")
    print(f"\nFamily A: {nA}/4 tasks pass -> claim {'HOLDS' if nA >= 2 else 'does NOT hold'} (control {'passes' if res[CONTROL]['passA'] else 'does not pass'})")
    print("Family B: " + ", ".join(f"{t} {outB[t]} (pred {PRED[t]})" for t in TASKS) + f" -> {verdictB}")
    print(f"Family C: {nC}/4 tasks show the colon advantage in 9/9 -> claim {'HOLDS' if nC >= 2 else 'does NOT hold'}"
          f" (control {'shows it' if res[CONTROL]['colon_advantage'] else 'does not'})")
    res["_summary"] = dict(familyA_pass=nA, familyB=outB, familyB_verdict=verdictB, familyC_pass=nC)
json.dump(res, open(f"results/layout410_tests_{'-'.join(map(str, seeds))}.json", "w"), indent=1)
