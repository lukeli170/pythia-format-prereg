"""PHASE1_PLAN.md tests (implementer's). Reads {root}/{run}-t{step}.npz written by maintrack/phase1/score.py: one float32 [210, 4]
array of full-vocabulary candidate log-probabilities per key "{task}|{format}". acc = share of items whose correct candidate is
strictly highest (ties wrong). FAMILY = b_country, b_language, b_continent, b_capital; famacc = mean of the four task accuracies
(zero-shot family mean <= 1/4 by construction). WIN = checkpoints 1000..64000 (9 of the 16).
HEADLINE (Study 6's rule, Phase 1 window and TAU): per seed G = mean over WIN of famacc(fs|:) - famacc(fs|). A size passes iff
  (a) one-sided exact sign test of G > 0 is significant after Holm across the 2 sizes at .05, (b) median G >= TAU,
  (c) G >= TAU/2 in all seeds but at most one. CONFIRMED iff both sizes pass; REFUTED iff median G < TAU/2 at both sizes;
  else INCONCLUSIVE. Per-size verdicts are reported too. Wording names the colon; "separator" in general only if median G with
  ' -' and ' =' are also >= TAU at that size.
DESCRIPTIVE (no test): per-task G; G at each window checkpoint, early (1k-4k) and late (6k-64k) means; G and famacc at 143k
  (410M also without s3, s4); persistent .50 crossing step of famacc per few-shot format (linear in log step, as Stage 1;
  >= .50 at 143k counts; 143000 if never); open-vocabulary probability = mean over WIN of the family-mean exp(log p(correct)) per format; mismatch
  G_mm = mean over WIN of famacc(mm|:| -) - famacc(fs|), likewise mm| -|:, and rho = median G_mm / median G (Phase 1b.1).
Runs are grouped by size prefix; the confirmatory sets are 160m-s2..s9 and 410m-s1..s9.

usage: .venv/bin/python -B maintrack/phase1/tests.py [--root DIR] [--dev] RUN [RUN ...]      (writes {root}/phase1_tests.json)
"""
import json, sys
from math import comb
import numpy as np
sys.path.insert(0, "stage0")
from common import GRID

TAU = .05    # Luke, 2026-12-14 (#112), set after the dev pilot (#110: dev G +.088/+.147/+.069), disclosed
args = sys.argv[1:]
root = args[args.index("--root") + 1] if "--root" in args else "maintrack/phase1/results"
runs = [a for a in args if a not in ("--root", root, "--dev")]
items = json.load(open("maintrack/phase1/items_familyB.json"))
FAMILY = tuple(items)
ans = {t: np.array([it["answer"] for it in v]) for t, v in items.items()}
ls = np.log(np.array(GRID, float))
WIN = [GRID.index(s) for s in GRID if 1000 <= s <= 64000]
FS, ZS, MM = ["fs|:", "fs| -", "fs| =", "fs|"], ["zs|:", "zs| -", "zs| =", "zs|"], ["mm|:| -", "mm| -|:"]
cache = {}


def lp(run, key, step):
    if (run, key, step) not in cache:
        cache[run, key, step] = np.load(f"{root}/{run}-t{step}.npz")[key]
    return cache[run, key, step]


def acc(run, task, fmt):
    if task == "FAMILY":
        return np.mean([acc(run, t, fmt) for t in FAMILY], 0)
    a = ans[task]
    return np.array([(lambda x: (x[np.arange(len(a)), a] > np.where(np.eye(4, dtype=bool)[a], -np.inf, x).max(1)).mean())(lp(run, f"{task}|{fmt}", s))
                     for s in GRID])


def p_open(run, fmt):
    return np.mean([[np.exp(lp(run, f"{t}|{fmt}", s)[np.arange(len(ans[t])), ans[t]]).mean() for s in GRID] for t in FAMILY], 0)


def crossing(a, bar=.5):
    """persistent crossing: (E or None, left_censored)"""
    for i in range(len(GRID)):
        if a[i] >= bar and (i == len(GRID) - 1 or a[i + 1] >= bar):
            if i == 0:
                return float(GRID[0]), True
            f = (bar - a[i - 1]) / (a[i] - a[i - 1])
            return float(np.exp(ls[i - 1] + f * (ls[i] - ls[i - 1]))), False
    return None, False


def sign_p(x):
    n, k = len(x), int(sum(v > 0 for v in x))
    return sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n


def holm(ps):
    order = np.argsort(ps)
    adj, m = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        m = max(m, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = m
    return adj


win = lambda a: float(np.mean(a[WIN]))
assert abs(sign_p([1] * 9) - 1 / 512) < 1e-12 and abs(sign_p([1] * 7 + [-1]) - 9 / 256) < 1e-12
assert np.allclose(holm([.01, .04, .03]), [.03, .06, .06])
assert crossing(np.array([.2] * 6 + [.6, .4] + [.6] * 8))[0] > 1000 and crossing(np.array([.2] * 15 + [.6]))[0] is not None
assert len(WIN) == 9 and GRID[WIN[0]] == 1000 and GRID[WIN[-1]] == 64000
conf = {}
for r in runs:
    conf.setdefault(r.split("-")[0], []).append(r)
if "--dev" not in args:
    assert conf == {"160m": [f"160m-s{s}" for s in range(2, 10)], "410m": [f"410m-s{s}" for s in range(1, 10)]}, \
        "the registered test runs exactly 160m-s2..s9 and 410m-s1..s9 (use --dev otherwise)"
gap = lambda r, f: win(acc(r, "FAMILY", f)) - win(acc(r, "FAMILY", "fs|"))
H = {}
for sz, rs in conf.items():
    g = [gap(r, "fs|:") for r in rs]
    H[sz] = dict(runs=rs, G=g, median=float(np.median(g)), p=sign_p(g), n=len(g), n_half=int(sum(x >= TAU / 2 for x in g)),
                 G_dash=[gap(r, "fs| -") for r in rs], G_eq=[gap(r, "fs| =") for r in rs],
                 G_per_task={t: [win(acc(r, t, "fs|:")) - win(acc(r, t, "fs|")) for r in rs] for t in FAMILY},
                 G_ckpt=[(acc(r, "FAMILY", "fs|:") - acc(r, "FAMILY", "fs|"))[WIN].tolist() for r in rs],
                 G_early=[float(np.mean((acc(r, "FAMILY", "fs|:") - acc(r, "FAMILY", "fs|"))[WIN[:4]])) for r in rs],
                 G_late=[float(np.mean((acc(r, "FAMILY", "fs|:") - acc(r, "FAMILY", "fs|"))[WIN[4:]])) for r in rs],
                 G_143k=[float(acc(r, "FAMILY", "fs|:")[-1] - acc(r, "FAMILY", "fs|")[-1]) for r in rs],
                 famacc_143k={f: [float(acc(r, "FAMILY", f)[-1]) for r in rs] for f in FS},
                 crossing_50={f: [crossing(acc(r, "FAMILY", f))[0] or 143000.0 for r in rs] for f in FS},
                 p_open_win={f: [win(p_open(r, f)) for r in rs] for f in FS},
                 G_mm={m: [gap(r, m) for r in rs] for m in MM},
                 zero_shot_family_max=max(float(acc(r, "FAMILY", z).max()) for r in rs for z in ZS))
    assert H[sz]["zero_shot_family_max"] <= .25 + 1e-9, "family zero-shot bound violated: items or scorer are wrong"
    if sz == "410m":   # s3/s4 reset after 64k (Phase 0.2a): 143k descriptives also without them
        keep = [i for i, r in enumerate(rs) if r not in ("410m-s3", "410m-s4")]
        H[sz]["no_s3s4_143k"] = dict(median_G_143k=float(np.median([H[sz]["G_143k"][i] for i in keep])),
                                     median_famacc_143k={f: float(np.median([v[i] for i in keep])) for f, v in H[sz]["famacc_143k"].items()})
    H[sz]["rho_mm"] ={m: (float(np.median(H[sz]["G_mm"][m]) / H[sz]["median"]) if H[sz]["median"] >= TAU / 2 else None) for m in MM}
for (sz, v), pa in zip(H.items(), holm([v["p"] for v in H.values()])):
    v["p_holm"] = float(pa); v["pass"] = bool(pa < .05 and v["median"] >= TAU and v["n_half"] >= v["n"] - 1)
    v["refuted"] = bool(v["median"] < TAU / 2)
    v["separator_wording"] = bool(np.median(v["G_dash"]) >= TAU and np.median(v["G_eq"]) >= TAU)
    print(f"{sz}: G {' '.join(f'{x:+.3f}' for x in v['G'])} | median {v['median']:+.3f} | sign p {v['p']:.4f} (Holm {v['p_holm']:.4f}) | "
          f">= TAU/2 in {v['n_half']}/{v['n']} | PASS {v['pass']} | separator wording {v['separator_wording']} | "
          f"G_mm {' '.join(f'{m} {np.median(x):+.3f}' for m, x in v['G_mm'].items())}")
verdict = ("CONFIRMED" if len(H) == 2 and all(v["pass"] for v in H.values()) else
           "REFUTED" if len(H) == 2 and all(v["refuted"] for v in H.values()) else "INCONCLUSIVE")
print("HEADLINE:", verdict, "(dev runs: NOT a registered result)" if "--dev" in args else "")
json.dump(dict(TAU=TAU, dev="--dev" in args, sizes=H, verdict=verdict), open(f"{root}/phase1_tests.json", "w"), indent=1)
