"""Pooled-family probe (dev check). A per-task probe can supply the task itself (e.g. learn "past tense of the query" from the
query's identity alone), so it does not show that the hidden state knows the task. Here ONE ridge map is fit on the train items
of all tasks of a family together (the same 100 queries, each with three different sets of demos and answers) and tested on the
test items of all tasks. A map that ignores the demos gives the same prediction for a query in every task, so it can be right
in at most one: family-mean accuracy <= 1/3. Family-mean > 1/3 needs task information from the demos in the hidden state.
Output accuracy on the same items is reported for comparison. Same ridge/CV/cosine scoring as analyse.py.

usage: .venv/bin/python -B stage0/probe_pooled.py
"""
import io, json, sys, contextlib
import numpy as np
sys.path.insert(0, "stage0")
from common import GRID
with contextlib.redirect_stdout(io.StringIO()):
    import analyse as A

items = json.load(open("stage0/items_icl.json"))
FAM = {"verbs": ("v_past", "v_ger", "v_3sg"), "numbers": ("n_pred", "n_succ", "n_plus10")}
RUNS = [("160m", 0), ("160m", 1), ("410m", 0)]
STEPS = (0,) + GRID
res = {}
for r in RUNS:
    for fam, tasks in FAM.items():
        for f in ("fs|:", "fs| -", "fs| =", "fs|"):
            pm, om = [], []
            for s in STEPS:
                H = np.load(f"stage0/results/h-icl-{r[0]}-s{r[1]}-t{s}.npz")
                L = np.load(f"stage0/results/icl-{r[0]}-s{r[1]}-t{s}.npz")
                X = np.concatenate([H[f"{t}|{f}"] for t in tasks]).astype(np.float64)
                E = np.concatenate([H[f"E_in|{t}"] for t in tasks]).astype(np.float64)
                a = np.concatenate([[it["answer"] for it in items[t]] for t in tasks])
                sp = np.concatenate([[it["split"] for it in items[t]] for t in tasks])
                tr, te = np.where(sp == "train")[0], np.where(sp == "test")[0]
                pm.append(A.probe(X, E, a, tr, te)[0])
                lp = np.concatenate([L[f"{t}|{f}"] for t in tasks])
                c = lp[np.arange(len(a)), a] > np.where(np.eye(4, dtype=bool)[a], -np.inf, lp).max(1)
                om.append(float(c[te].mean()))
            Ep, Eo = A.crossing(np.array(pm[1:]))[0], A.crossing(np.array(om[1:]))[0]
            res[f"{r[0]}-s{r[1]} {fam} {f}"] = dict(probe=pm, output=om, E_probe=Ep, E_output=Eo)
            print(f"{r[0]}-s{r[1]} {fam:7s} {f:5s} probe {' '.join(f'{x:.2f}' for x in pm)}\n{'':27s}output {' '.join(f'{x:.2f}' for x in om)}"
                  f"   E(.5) probe {Ep and round(Ep)} output {Eo and round(Eo)}", flush=True)
json.dump(dict(steps=STEPS, results=res), open("stage0/probe_pooled.json", "w"), indent=1)
