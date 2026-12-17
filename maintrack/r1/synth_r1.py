"""Synthetic 9-seed archives for comparing tests.py with Claude-2b's verifier (as for MECH_TIMING §9). No model.
Writes maintrack/r1/synth_{scenario}/410m-s{1..9}-t{step}.json in score.py's archive format, for every item and template.
Scenarios:
  reorder  T1drop/T1bare/T2 use a task order unrelated to T0's; seed noise of 1 grid step. Expect REORDERS.
  same     every template uses T0's per-seed emergence index. Expect NOT SHOWN.
Correctness per item is Bernoulli(.92) after the task's emergence index, Bernoulli(.08) before; PF follows EM;
ZS is correct with prob .1; lp_sp ~ N(-8, 2). All draws from default_rng(7 + seed).
usage: .venv/bin/python -B maintrack/r1/synth_r1.py reorder|same
"""
import json, os, sys
import numpy as np
sys.path.insert(0, "maintrack/r1")
from score import G, TPL, FEWSHOT, load_items

scen = sys.argv[1]
assert scen in ("reorder", "same")
items = load_items()
tasks = list(dict.fromkeys(it["task"] for it in items))
base = np.random.default_rng(1).integers(2, len(G) - 2, len(tasks))         # shared T0 order
alt = np.random.default_rng(2).integers(2, len(G) - 2, len(tasks))          # unrelated T1 order
alt[:6] = len(G) + 5                                                        # 6 tasks never cross under T1
out = f"maintrack/r1/synth_{scen}"
os.makedirs(out, exist_ok=True)
for s in range(1, 10):
    rng = np.random.default_rng(7 + s)
    e = {T: (base if (T in ("T0", "TLiu", "ZS") or scen == "same") else alt) + rng.integers(-1, 2, len(tasks))
         for T in TPL}
    for gi, step in enumerate(G):
        rows = []
        for it in items:
            ti = tasks.index(it["task"])
            for T in TPL:
                ok = rng.random() < (.1 if T == "ZS" else (.92 if gi >= e[T][ti] else .08))
                r = dict(template=T, item=it["id"], pred=(": " if rng.random() < .2 else "") + it["target"] if ok else "zz",
                         lp_sp=float(rng.normal(-8, 2)))
                if T in FEWSHOT:
                    r.update(ranks_sp=[0] if ok else [3], ranks_colon=[5], lp_colon=-20.0)
                rows.append(r)
        json.dump(dict(run=f"410m-s{s}", step=step, synthetic=scen, rows=rows), open(f"{out}/410m-s{s}-t{step}.json", "w"))
    print(f"seed {s} done", flush=True)
