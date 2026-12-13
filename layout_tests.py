"""PLAN_LAYOUT.md tests from results/layout archives.

acc = share of the 200 items whose correct candidate has the strictly highest log-probability (ties count as wrong).
E = first crossing of 0.5, linear in log(step) between the checkpoints around it; 512 if acc(512) >= .5; censored
(stored as inf, and taken as 143000 in ratios) if never reached.
Primary, per task in {capital, antonym, plural, successor}: per seed r = log2(E_lines / E_lines_colon).
 (i)  r > 0 in all seeds (a seed where both are censored, or with r = 0, counts against);
 (ii) median r > (max - min) over seeds of log2 E_lines_colon.
A task passes iff (i) and (ii). The claim holds iff >= 2 of the 4 tasks pass. Holm applies to (i) only; (ii) is a fixed
size rule. lookup is the negative control.
Secondary: four-layout variance of log E vs seed variance (layout labels permuted within seed); bar-free AUC sign;
bar 0.75; the seed range in `lines`; distinct queries correct at E;
item noise via a cluster bootstrap over distinct queries (95% interval of median r, item SD of log2 E in lines_colon).

usage: .venv/bin/python -B layout_tests.py SEED [SEED ...]
"""
import json, sys
from itertools import permutations
import numpy as np

seeds = [int(s) for s in sys.argv[1:]]
STEPS = (512, 1000, 2000, 3000, 4000, 6000, 8000, 16000, 32000, 64000, 143000)
TASKS, CONTROL = ("capital", "antonym", "plural", "successor"), "lookup"
LAYOUTS = ("spaces", "spaces_colon", "lines", "lines_colon")
items = json.load(open("layout_items.json"))
answer = {t: np.array([it["answer"] for it in v]) for t, v in items.items()}
query = {t: np.array([it["prompts"]["lines"].split("\n")[-1] for it in v]) for t, v in items.items()}
ls = np.log(np.array(STEPS, float))


def item_correct(seed, task, layout):
    """[steps, items] boolean: correct candidate strictly highest."""
    out = []
    for t in STEPS:
        lp = np.load(f"results/layout/s{seed}-t{t}.npz")[f"{task}|{layout}"]
        corr = lp[np.arange(len(lp)), answer[task]]
        others = np.where(np.eye(4, dtype=bool)[answer[task]], -np.inf, lp)
        out.append(corr > others.max(1))
    return np.array(out)


def acc_curve(seed, task, layout):
    return IC[(seed, task, layout)].mean(1)


def crossing(acc, bar):
    if acc[0] >= bar:
        return float(STEPS[0])
    for i in range(1, len(STEPS)):
        if acc[i] >= bar:
            f = (bar - acc[i - 1]) / (acc[i] - acc[i - 1])
            return float(np.exp(ls[i - 1] + f * (ls[i] - ls[i - 1])))
    return float("inf")


cap = lambda e: min(e, STEPS[-1])
IC = {(s, t, l): item_correct(s, t, l) for s in seeds for t in TASKS + (CONTROL,) for l in LAYOUTS}
A = {(s, t, l): acc_curve(s, t, l) for s in seeds for t in TASKS + (CONTROL,) for l in LAYOUTS}
brng = np.random.default_rng(1)
res, passes = {}, 0
for task in TASKS + (CONTROL,):
    E = {(s, l): crossing(A[(s, task, l)], .5) for s in seeds for l in LAYOUTS}
    r = []
    for s in seeds:
        el, ec = E[(s, "lines")], E[(s, "lines_colon")]
        r.append(float("nan") if (np.isinf(el) and np.isinf(ec)) else float(np.log2(cap(el) / cap(ec))))
    r = np.array(r)
    direction = bool(np.all(np.nan_to_num(r, nan=0) > 0))
    rng_c = float(np.ptp(np.log2([cap(E[(s, "lines_colon")]) for s in seeds])))
    rng_l = float(np.ptp(np.log2([cap(E[(s, "lines")]) for s in seeds])))
    med = float(np.nanmedian(r)) if np.isfinite(r).any() else float("nan")
    size = bool(np.isfinite(med) and med > rng_c)
    ok = direction and size
    if task in TASKS:
        passes += ok
    # secondary: four-layout variance vs seed variance on log E (censored as 143000), permutation within seed
    logE = np.array([[np.log(cap(E[(s, l)])) for l in LAYOUTS] for s in seeds])        # [seed, layout]
    stat = lambda M: M.var(1, ddof=1).mean() - M.var(0, ddof=1).mean()             # layout var - seed var
    obs = stat(logE)
    perms = list(permutations(range(4)))
    rng = np.random.default_rng(0)
    null = [stat(np.stack([row[list(perms[rng.integers(24)])] for row in logE])) for _ in range(5000)]
    p_var = float((np.array(null) >= obs).mean())
    auc = {l: [float(np.trapezoid(A[(s, task, l)], ls) / (ls[-1] - ls[0])) for s in seeds] for l in LAYOUTS}
    E75 = {(s, l): crossing(A[(s, task, l)], .75) for s in seeds for l in LAYOUTS}
    cens = {l: int(sum(np.isinf(E[(s, l)]) for s in seeds)) for l in LAYOUTS}
    # item noise: cluster bootstrap over distinct queries (whole queries resampled with all their items)
    qs = np.unique(query[task]); members = [np.where(query[task] == q)[0] for q in qs]
    bmed, bsd = [], []
    for _ in range(2000):
        idx = np.concatenate([members[i] for i in brng.integers(0, len(qs), len(qs))])
        Eb = {(s, l): crossing(IC[(s, task, l)][:, idx].mean(1), .5) for s in seeds for l in ("lines", "lines_colon")}
        rb = [np.nan if (np.isinf(Eb[(s, "lines")]) and np.isinf(Eb[(s, "lines_colon")])) else np.log2(cap(Eb[(s, "lines")]) / cap(Eb[(s, "lines_colon")])) for s in seeds]
        bmed.append(np.nanmedian(rb) if np.isfinite(rb).any() else np.nan)
        bsd.append([np.log2(cap(Eb[(s, "lines_colon")])) for s in seeds])
    ci = [float(np.nanpercentile(bmed, 2.5)), float(np.nanpercentile(bmed, 97.5))]
    item_sd_colon = float(np.mean(np.std(np.array(bsd), axis=0, ddof=1)))
    res[task] = dict(r=r.tolist(), direction=direction, median_r=med, seed_range_colon=rng_c, seed_range_lines=rng_l,
                     size=size, passes=ok, E={f"s{s}-{l}": E[(s, l)] for s in seeds for l in LAYOUTS},
                     E75={f"s{s}-{l}": E75[(s, l)] for s in seeds for l in LAYOUTS}, censored=cens,
                     var_stat=float(obs), var_p=p_var,
                     auc_colon_minus_lines=[a - b for a, b in zip(auc["lines_colon"], auc["lines"])],
                     acc={f"s{s}-{l}": A[(s, task, l)].tolist() for s in seeds for l in LAYOUTS},
                     n_queries=int(len(set(query[task]))), median_r_item_ci95=ci, item_sd_log2E_colon=item_sd_colon)
    tag = " (negative control)" if task == CONTROL else ""
    print(f"{task:10s}{tag}: r = {np.round(r, 2).tolist()}  median {med:+.2f} vs colon seed range {rng_c:.2f} (lines range {rng_l:.2f})"
          f" -> (i) {'yes' if direction else 'no'}, (ii) {'yes' if size else 'no'} => {'PASS' if ok else 'fail'}"
          f" | median r 95% item-CI [{ci[0]:+.2f}, {ci[1]:+.2f}], item SD of log2 E(colon) {item_sd_colon:.2f}"
          f" | censored {cens} | 4-layout var p {p_var:.4f}", flush=True)
if len(seeds) == 8:
    print(f"\ntasks passing: {passes}/4 -> claim {'HOLDS' if passes >= 2 else 'does NOT hold'}"
          f"; negative control {'PASSES (reword: layout moves every skill)' if res[CONTROL]['passes'] else 'does not pass'}")
json.dump(res, open(f"results/layout_tests_{'-'.join(map(str, seeds))}.json", "w"), indent=1)
