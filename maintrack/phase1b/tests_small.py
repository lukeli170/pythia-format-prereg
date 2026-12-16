"""Phase 1b.4 tests (PHASE1B_PLAN_v2.md §6; implementer's; NOT REGISTERED yet). Study 6's rule at 14M, 31M, 70M.
Per seed G = mean over LATE (1k..143k, 10 checkpoints) of famacc(fs|:) - famacc(fs|), verb family (4 tasks incl. v_base),
acc = strictly highest correct candidate. A size passes iff Holm-adjusted (3 sizes) one-sided sign p < .05 (G = 0 not > 0),
median G >= .10 and G >= .05 in all seeds but one; reported "below floor" if mean famacc(fs|:) over LATE and seeds < .30.
usage: .venv/bin/python -B maintrack/phase1b/tests_small.py [--dev] RUN [RUN ...]  (writes {root}/phase1b_small_tests.json)
"""
import json, sys
from math import comb
import numpy as np
sys.path.insert(0, "stage0")
from common import GRID

TAU = .10
args = sys.argv[1:]
root = "maintrack/phase1b/dev_results" if "--dev" in args else "maintrack/phase1b/results_small"
runs = [a for a in args if a != "--dev"]
verb = json.load(open("stage0/items_icl.json"))
ans = {t: np.array([it["answer"] for it in v]) for t, v in verb.items()}
LATE = [i for i, s in enumerate(GRID) if s >= 1000]


def famacc(run, fmt):
    out = []
    for s in GRID:
        z = np.load(f"{root}/{run}-t{s}.npz")
        out.append(np.mean([(lambda x, a: (x[np.arange(len(a)), a] > np.where(np.eye(4, dtype=bool)[a], -np.inf, x).max(1)).mean())
                            (z[f"{t}|{fmt}"], ans[t]) for t in verb]))
    return np.array(out)


def sign_p(x):
    n, k = len(x), int(sum(v > 0 for v in x))
    return sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n


def holm(ps):
    order, adj, m = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        m = max(m, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = m
    return adj


assert abs(sign_p([1] * 9) - 1 / 512) < 1e-12 and np.allclose(holm([.01, .04, .03]), [.03, .06, .06])
conf = {}
for r in runs:
    conf.setdefault(r.split("-")[0], []).append(r)
if "--dev" not in args:
    assert conf == {z: [f"{z}-s{k}" for k in range(1, 10)] for z in ("14m", "31m", "70m")}, "registered set is {14m,31m,70m}-s1..9"
H = {}
for sz, rs in conf.items():
    c = {r: famacc(r, "fs|:") for r in rs}
    g = [float(np.mean((c[r] - famacc(r, "fs|"))[LATE])) for r in rs]
    H[sz] = dict(runs=rs, G=g, median=float(np.median(g)), p=sign_p(g), n_half=int(sum(x >= TAU / 2 for x in g)),
                 floor=float(np.mean([c[r][LATE].mean() for r in rs])))
for (sz, v), pa in zip(H.items(), holm([v["p"] for v in H.values()])):
    v["p_holm"] = float(pa)
    v["below_floor"] = v["floor"] < .30
    v["verdict"] = ("below floor, uninformative" if v["below_floor"] else
                    "PASS" if pa < .05 and v["median"] >= TAU and v["n_half"] >= len(v["G"]) - 1 else "FAIL")
    print(f"{sz}: G {' '.join(f'{x:+.3f}' for x in v['G'])} | median {v['median']:+.3f} | Holm p {pa:.4f} | "
          f"floor {v['floor']:.3f} | {v['verdict']}")
json.dump(dict(TAU=TAU, dev="--dev" in args, sizes=H), open(f"{root}/phase1b_small_tests.json", "w"), indent=1)
