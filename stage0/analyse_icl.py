"""Dev check (Stage 1 prep) of the same-candidate families, matched Pilot A, and the probe without Claude-2's #64 shortcut.

Runs: 160m s0, s1, 410m s0, scored with stage0/score.py --core --hidden --items stage0/items_icl.json --tag icl.
Rules (written before looking at these results):
 G1 ceiling: a family task is usable iff its peak few-shot ':' accuracy is >= .60 in every dev run.
 G2 bound: family-mean zero-shot accuracy <= 1/3 at every step (true by construction; checked).
 Descriptive: E(.5) per format; spread across the 3 realistic delimiters (log2 max/min); no-delimiter vs ':' (log2 ratio).
 Pilot A matched: word_first (component, same words) vs upper_first (composite) vs uppercase (component); E(.5) per format.
 Probe: ridge as in analyse.py on the family tasks. Every candidate is a form of the query (or a number next to it), so the
   #64 shortcut (nearest candidate to the query) carries no information about WHICH form; no separate baseline is needed.

usage: .venv/bin/python -B stage0/analyse_icl.py
"""
import json, sys
import numpy as np
sys.path.insert(0, "stage0")
from common import GRID
import analyse as A   # reuses crossing, ridge probe; analyse.py runs its Stage 0 report on import (fast, read-only)

items = json.load(open("stage0/items_icl.json"))
FAM = {"verbs": ("v_past", "v_ger", "v_3sg"), "numbers": ("n_pred", "n_succ", "n_plus10")}
RUNS = [("160m", 0), ("160m", 1), ("410m", 0)]
FMT = ["fs|:", "fs| -", "fs| =", "fs|"]
ans = {t: np.array([it["answer"] for it in v]) for t, v in items.items()}


def corr(lp, t):
    a = ans[t]
    return lp[np.arange(len(a)), a] > np.where(np.eye(4, dtype=bool)[a], -np.inf, lp).max(1)


def acc(run, key, steps=GRID, idx=slice(None)):
    t = key.split("|")[0]
    return np.array([corr(np.load(f"stage0/results/icl-{run[0]}-s{run[1]}-t{s}.npz")[key], t)[idx].mean() for s in steps])


out = {}
print("G1 ceiling (peak fs|: per dev run) and E(.5) per format [160m s0 / 160m s1 / 410m s0]")
for fam, tasks in FAM.items():
    for t in tasks:
        peaks = [float(acc(r, f"{t}|fs|:").max()) for r in RUNS]
        E = {f: [A.crossing(acc(r, f"{t}|{f}"))[0] for r in RUNS] for f in FMT}
        ok = min(peaks) >= .6
        spread = [float(np.log2(max(E[f][i] or 143000 for f in FMT[:3]) / min(E[f][i] or 143000 for f in FMT[:3]))) for i in range(3)]
        none_vs_colon = [float(np.log2((E["fs|"][i] or 143000) / (E["fs|:"][i] or 143000))) for i in range(3)]
        out[t] = dict(peaks=peaks, usable=ok, E=E, delim_spread_doublings=spread, none_vs_colon_doublings=none_vs_colon)
        print(f"  {t:9s} peaks {[round(p, 2) for p in peaks]} usable {ok}")
        for f in FMT:
            print(f"      {f:6s} E " + " / ".join("never" if e is None else f"{e:.0f}" for e in E[f]))
        print(f"      realistic spread (doublings) {[round(x, 2) for x in spread]}; none vs ':' {[round(x, 2) for x in none_vs_colon]}")
print("G2 family-mean zero-shot <= 1/3 at every step:")
for fam, tasks in FAM.items():
    for r in RUNS:
        for d in ("zs|:", "zs|"):
            m = np.mean([acc(r, f"{t}|{d}") for t in tasks], 0)
            fs = np.mean([acc(r, f"{t}|fs|{d[3:]}") for t in tasks], 0)
            print(f"  {fam:7s} {r[0]}-s{r[1]} {d:4s} max zero-shot family mean {m.max():.3f} | few-shot family mean at 143k {fs[-1]:.2f}")
            assert m.max() <= 1 / 3 + 1e-9
print("Pilot A matched (E(.5): uppercase / word_first [component] / upper_first [composite])")
pa = {}
for r in RUNS:
    for f in FMT:
        up = A.crossing(np.array([A.correct(np.load(f"stage0/results/{r[0]}-s{r[1]}-t{s}.npz")[f"liu:uppercase|{f}"], "liu:uppercase").mean() for s in GRID]))
        uf = A.crossing(np.array([A.correct(np.load(f"stage0/results/{r[0]}-s{r[1]}-t{s}.npz")[f"liu:upper_first|{f}"], "liu:upper_first").mean() for s in GRID]))
        wf = A.crossing(acc(r, f"match:word_first|{f}"))
        pa[f"{r[0]}-s{r[1]} {f}"] = dict(uppercase=up[0], word_first=wf[0], upper_first=uf[0],
                                         clean_vs_word_first=None not in (wf[0], uf[0]) and not wf[2] and not uf[2] and wf[1] != uf[1])
        print(f"  {r[0]}-s{r[1]} {f:6s} {up[0] and round(up[0])} / {wf[0] and round(wf[0])} / {uf[0] and round(uf[0])}  clean(word_first vs composite) {pa[f'{r[0]}-s{r[1]} {f}']['clean_vs_word_first']}")
out["pilot_A_matched"] = pa
print("Probe on family tasks (fs|: and fs|), E(.5): probe / output")
STEPS = (0,) + GRID
pr = {}
for r in RUNS:
    for fam, tasks in FAM.items():
        for t in tasks:
            split = np.array([it["split"] for it in items[t]]); tr, te = np.where(split == "train")[0], np.where(split == "test")[0]
            for f in ("fs|:", "fs|"):
                p, o, b = [], [], []
                for s in STEPS:
                    H = np.load(f"stage0/results/h-icl-{r[0]}-s{r[1]}-t{s}.npz")
                    X, E = H[f"{t}|{f}"].astype(np.float64), H[f"E_in|{t}"].astype(np.float64)
                    p.append(A.probe(X, E, ans[t], tr, te)[0])
                    o.append(float(corr(np.load(f"stage0/results/icl-{r[0]}-s{r[1]}-t{s}.npz")[f"{t}|{f}"], t)[te].mean()))
                Ep, Eo = A.crossing(np.array(p[1:]))[0], A.crossing(np.array(o[1:]))[0]
                pr[f"{r[0]}-s{r[1]} {t} {f}"] = dict(probe=p, output=o, E_probe=Ep, E_output=Eo)
                print(f"  {r[0]}-s{r[1]} {t:9s} {f:5s} step0 probe {p[0]:.2f} | E probe {Ep and round(Ep)} / output {Eo and round(Eo)}")
out["probe"] = pr
json.dump(out, open("stage0/icl_dev_results.json", "w"), indent=1)
