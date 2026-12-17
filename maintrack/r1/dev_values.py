"""R1_PLAN §11 dev-fixed values from the 410M s0 archives (dev only). Writes maintrack/r1/dev_values.json.
usage: .venv/bin/python -B maintrack/r1/dev_values.py
"""
import json, sys
import numpy as np
sys.path.insert(0, "maintrack/r1")
from tests import Arc, G, E_NEVER, BAR, emergence, em, pf
from score import load_items
from transformers import AutoTokenizer

items = load_items()
arc = Arc("maintrack/r1/results", items)
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m")
arc.L = {it["id"]: len(tok.encode(" " + it["target"])) for it in items}
acc, zlp = arc.acc_all("410m-s0")
FS = ("T0", "T1drop", "T1bare", "T2", "TLiu")
out = {}

E = {T: {t: emergence(acc["EM"][T][t], BAR) for t in arc.tasks} for T in FS}
out["n_cross_EM"] = {T: sum(e < E_NEVER for e in E[T].values()) for T in FS}
out["n_cross_PF"] = {T: sum(emergence(acc["PF"][T][t], BAR) < E_NEVER for t in arc.tasks) for T in FS}
out["E_EM"] = E

# grid: T0 tasks that do not cross on G but are >= .5 at 143k
r143 = json.load(open("maintrack/r1/results/410m-s0-t143000.json"))["rows"]
a143 = {}
for r in r143:
    if r["template"] == "T0":
        a143.setdefault(arc.task_of[r["item"]], []).append(em(r["pred"], arc.y[r["item"]]))
out["T0_cross_after_64k"] = sorted(t for t in arc.tasks if E["T0"][t] == E_NEVER and np.mean(a143[t]) >= BAR)

# T1drop leading ':' rate and EM/PF disagreement, pooled over G
colon = n1 = 0
dis = {T: [0, 0] for T in FS}
for s in G:
    for r in arc.rows("410m-s0", s):
        T = r["template"]
        if T == "ZS":
            continue
        if T == "T1drop":
            n1 += 1; colon += r["pred"].lstrip().startswith(":")
        dis[T][0] += em(r["pred"], arc.y[r["item"]]) != pf(r); dis[T][1] += 1
out["T1drop_leading_colon_rate"] = colon / n1
out["EM_PF_disagreement"] = {T: d / n for T, (d, n) in dis.items()}

# ZS EM at E_T0 (64k when T0 never crosses): would §8's fallback fire on dev?
gi = {s: i for i, s in enumerate(G)}
zs = {t: float(acc["EM"]["ZS"][t][gi[min(E["T0"][t], G[-1])]]) for t in arc.tasks}
crossers = [t for t in arc.tasks if E["T0"][t] < E_NEVER or E["T1drop"][t] < E_NEVER]
out["ZS_EM_at_E_T0"] = zs
out["dev_S_C1"] = crossers
out["dev_S_C1_DD_exactly_half"] = sum(zs[t] == 0 for t in crossers)
out["fallback_would_fire_C1"] = out["dev_S_C1_DD_exactly_half"] > len(crossers) / 2

json.dump(out, open("maintrack/r1/dev_values.json", "w"), indent=1)
print({k: v for k, v in out.items() if k not in ("E_EM", "ZS_EM_at_E_T0")})
print(f"{'task':42s}" + "".join(f"{T:>8s}" for T in FS) + "   ZS@E0")
for t in arc.tasks:
    print(f"{t:42s}" + "".join(f"{(E[T][t] if E[T][t] < E_NEVER else '-'):>8}" for T in FS) + f"   {zs[t]:.2f}")
