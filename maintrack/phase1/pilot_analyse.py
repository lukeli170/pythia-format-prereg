"""Phase 1 pilot (dev runs 160m s0, s1; 410m s0) for Families A and B, from stage0/results/{family}-{size}-s{seed}-t{step}.npz.
Per run and format: family-mean accuracy (famacc) over the 16-step grid (ties count as wrong, as in stage1/tests.py).
Reported:
  - G = mean over steps 1k..64k of famacc(fs|:) - famacc(fs|)   (the plan's Phase 1 statistic and window);
  - per-task G;
  - zero-shot family max (<= 1/4 by construction);
  - the keep rule: the family is KEPT iff famacc(fs|:) reaches >= .50 at 160M, persistently (this checkpoint and the next, the
    Stage 1 crossing rule), in both 160M dev runs. "Clears 0.50 at 160M" is read as both dev runs; the plan does not say.
usage: .venv/bin/python -B maintrack/phase1/pilot_analyse.py familyA|familyB   -> maintrack/phase1/{family}_pilot.json"""
import json, sys
import numpy as np
sys.path.insert(0, "stage0")
from common import GRID

fam = sys.argv[1]
items = json.load(open(f"maintrack/phase1/items_{fam}.json"))
TASKS = list(items)
ans = {t: np.array([it["answer"] for it in v]) for t, v in items.items()}
RUNS = [("160m", 0), ("160m", 1), ("410m", 0)]
WIN = [s for s in GRID if 1000 <= s <= 64000]


def acc(size, seed, task, fmt):
    out = []
    for s in GRID:
        lp = np.load(f"stage0/results/{fam}-{size}-s{seed}-t{s}.npz")[f"{task}|{fmt}"]
        a = ans[task]
        out.append((lp[np.arange(len(a)), a] > np.where(np.eye(4, dtype=bool)[a], -np.inf, lp).max(1)).mean())
    return np.array(out)


famacc = lambda size, seed, fmt: np.mean([acc(size, seed, t, fmt) for t in TASKS], 0)
win = lambda a: float(np.mean([a[GRID.index(s)] for s in WIN]))
persist = lambda a, bar=.5: next((GRID[i] for i in range(len(GRID)) if a[i] >= bar and (i == len(GRID) - 1 or a[i + 1] >= bar)), None)
res = {}
for size, seed in RUNS:
    fmts = [k.split("|", 1)[1] for k in np.load(f"stage0/results/{fam}-{size}-s{seed}-t143000.npz").files if k.startswith(TASKS[0] + "|")]
    curves = {f: famacc(size, seed, f) for f in fmts}
    r = dict(G=win(curves["fs|:"]) - win(curves["fs|"]),
             G_task={t: win(acc(size, seed, t, "fs|:")) - win(acc(size, seed, t, "fs|")) for t in TASKS},
             G_other={f: win(curves[f]) - win(curves["fs|"]) for f in fmts if f.startswith("fs|") and f not in ("fs|", "fs|:")},
             colon_cross_50=persist(curves["fs|:"]), none_cross_50=persist(curves["fs|"]),
             max_colon=float(curves["fs|:"].max()), at143k={f: float(c[-1]) for f, c in curves.items()},
             zs_family_max=max(float(c.max()) for f, c in curves.items() if f.startswith("zs|")),
             task_max_colon={t: float(acc(size, seed, t, "fs|:").max()) for t in TASKS},
             curves={f: c.round(4).tolist() for f, c in curves.items()})
    res[f"{size}-s{seed}"] = r
    print(f"{fam} {size}-s{seed}: G {r['G']:+.3f} | per task " + " ".join(f"{t} {g:+.3f}" for t, g in r["G_task"].items())
          + f" | colon max {r['max_colon']:.2f}, crosses .50 at {r['colon_cross_50']} (none: {r['none_cross_50']}) | zs max {r['zs_family_max']:.2f}"
          + " | other delims " + " ".join(f"{f} {g:+.3f}" for f, g in r["G_other"].items()))
res["keep"] = all(res[f"160m-s{s}"]["colon_cross_50"] is not None for s in (0, 1))
print(f"{fam}: KEEP (colon >= .50 persistently in both 160M dev runs) = {res['keep']}")
json.dump(res, open(f"maintrack/phase1/{fam}_pilot.json", "w"), indent=1)
