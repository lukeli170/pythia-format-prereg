"""Stage 0 gates and descriptives from stage0/results (dev runs only). Rules written before the dev scoring finished.

acc = share of items whose correct candidate has the strictly highest log-probability (ties wrong). E(bar) = first grid checkpoint
at or above the bar, linear in log(step) from the previous one; LEFT-censored if already there at step 16; RIGHT-censored (None)
if never by 143k. Realistic formats R = panel.json "realistic" (few-shot).

1. Ceiling gate (new tasks): drop a task if its peak accuracy in fs|: over the grid is < .60 in ANY dev run.
2. Harder control: candidates in order lookup8, lookup_conj, lookup_case. A candidate qualifies iff, in every dev run and every
   format in R, accuracy at step 1000 < .5, it crosses .5 after 1000 (by 143k), and its peak is >= .60. The first qualifying
   candidate replaces lookup; if none qualifies, that is reported and lookup is kept as a flagged control.
3. Zero-shot baseline (descriptive): per task, peak and E(.5) for zs|d against fs|d; a task is flagged "recall-driven" if its
   zero-shot accuracy reaches .5 in fs|:'s run at or before the few-shot crossing.
4. Pilot A (410m s0): pairs (component -> composite). A pair is CLEAN in a format iff both cross .5, neither is left-censored, and
   their first-at-or-above checkpoints differ (not the same adjacent interval). The pilot passes iff some pair is clean in >= 2
   formats of R.
5. Pilot B (410m s0; new tasks that pass the ceiling gate): per checkpoint and format, ridge W h + b from the final residual stream
   (train split, 100 queries) to the same checkpoint's input embedding E_in[answer]; lambda from 5-fold CV inside the train split
   over 1e-3..1e3 x mean diag(XX^T) (ties -> larger); test split (100 disjoint queries): pick the candidate with the highest cosine
   to W h + b. Output accuracy = the model's own 4-choice accuracy on the same 100 test items. Gate (fs|:): step-0 probe accuracy
   in [.15, .35] for every task, AND E_probe(.5) < E_output(.5) in >= 2 of the tasks (right-censored output counts as later).

usage: .venv/bin/python -B stage0/analyse.py
"""
import json, sys
import numpy as np
sys.path.insert(0, "stage0")
from common import GRID

items = json.load(open("stage0/items.json"))
panel = json.load(open("stage0/panel.json"))
R = [f"fs|{d}" for d in panel["realistic"]]
RUNS = [("160m", 0), ("160m", 1), ("410m", 0)]
NEW = ("past_tense", "singular", "num_successor")
ORIG = ("capital", "antonym", "plural", "successor")
CONTROLS = ("lookup8", "lookup_conj", "lookup_case")
ans = {t: np.array([it["answer"] for it in v]) for t, v in items.items()}
ls = np.log(np.array(GRID, float))


def correct(lp, t):
    a = ans[t]
    return lp[np.arange(len(a)), a] > np.where(np.eye(4, dtype=bool)[a], -np.inf, lp).max(1)


def curve(run, key, idx=slice(None)):
    t = key.split("|")[0]
    return np.array([correct(np.load(f"stage0/results/{run[0]}-s{run[1]}-t{s}.npz")[key], t)[idx].mean() for s in GRID])


def crossing(acc, bar=.5):
    """(E, first index at or above, left-censored)"""
    if acc[0] >= bar:
        return float(GRID[0]), 0, True
    for i in range(1, len(GRID)):
        if acc[i] >= bar:
            f = (bar - acc[i - 1]) / (acc[i] - acc[i - 1])
            return float(np.exp(ls[i - 1] + f * (ls[i] - ls[i - 1]))), i, False
    return None, None, False


assert crossing(np.array([.2] * 6 + [.6] * 10))[1] == 6 and crossing(np.array([.6] * 16))[2] and crossing(np.array([.2] * 16))[0] is None
out = {}
cache = {}
cur = lambda r, k: cache.setdefault((r, k), curve(r, k))

# 1. ceiling gate
gate1 = {}
for t in NEW + ORIG:
    peaks = {f"{r[0]}-s{r[1]}": float(cur(r, f"{t}|fs|:").max()) for r in RUNS}
    gate1[t] = dict(peaks=peaks, keep=min(peaks.values()) >= .60 if t in NEW else "original (kept)")
out["ceiling_gate"] = gate1

# 2. harder control
ctrl = {}
for t in ("lookup",) + CONTROLS:
    rows = {}
    for r in RUNS:
        for f in R:
            a = cur(r, f"{t}|{f}")
            E, i, left = crossing(a)
            rows[f"{r[0]}-s{r[1]} {f}"] = dict(acc1000=float(a[GRID.index(1000)]), E=E, peak=float(a.max()),
                                               ok=bool(a[GRID.index(1000)] < .5 and E is not None and E > 1000 and a.max() >= .6))
    ctrl[t] = dict(rows=rows, qualifies=all(v["ok"] for v in rows.values()))
pick = next((t for t in CONTROLS if ctrl[t]["qualifies"]), None)
out["control"] = dict(candidates=ctrl, chosen=pick)

# 3. zero-shot baseline
zs = {}
for t in NEW + ORIG + tuple(k for k in items if k.startswith("liu:")):
    row = {}
    for r in RUNS:
        for d in panel["realistic"] + [""]:
            fa, za = cur(r, f"{t}|fs|{d}"), cur(r, f"{t}|zs|{d}")
            row[f"{r[0]}-s{r[1]} '{d}'"] = dict(fs_peak=float(fa.max()), zs_peak=float(za.max()), fs_E=crossing(fa)[0], zs_E=crossing(za)[0])
    v = row["410m-s0 ':'"]
    zs[t] = dict(rows=row, recall_driven=bool(v["zs_E"] is not None and (v["fs_E"] is None or v["zs_E"] <= v["fs_E"])))
out["zero_shot"] = zs

# 4. Pilot A
PAIRS = [("translate_sp_eng", "translate_sp_eng_first"), ("translate_fr_eng", "translate_fr_eng_first"),
         ("first_letter", "translate_sp_eng_first"), ("first_letter", "translate_fr_eng_first"),
         ("uppercase", "upper_first"), ("first_letter", "upper_first")]
pa = {}
for comp, compo in PAIRS:
    res = {}
    for f in R + [f"fs|{panel['arrow']}"]:
        (Ea, ia, la), (Eb, ib, lb) = crossing(cur(("410m", 0), f"liu:{comp}|{f}")), crossing(cur(("410m", 0), f"liu:{compo}|{f}"))
        clean = Ea is not None and Eb is not None and not la and not lb and ia != ib
        res[f] = dict(E_component=Ea, E_composite=Eb, clean=clean, composite_first=clean and Eb < Ea,
                      peak_component=float(cur(("410m", 0), f"liu:{comp}|{f}").max()), peak_composite=float(cur(("410m", 0), f"liu:{compo}|{f}").max()))
    pa[f"{comp} -> {compo}"] = dict(formats=res, passes=sum(res[f]["clean"] for f in R) >= 2)
out["pilot_A"] = dict(pairs=pa, passes=any(v["passes"] for v in pa.values()))


# 5. Pilot B
def ridge_fit(X, Y, lam):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    A = Xc.T @ np.linalg.solve(Xc @ Xc.T + lam * np.eye(len(X)), Yc)   # dual form, n < d
    return lambda Z: (Z - mx) @ A + my


def cos_acc(pred, E, a):
    s = np.einsum("nd,nkd->nk", pred, E) / (np.linalg.norm(pred, axis=1)[:, None] * np.linalg.norm(E, axis=2) + 1e-12)
    return float((s[np.arange(len(a)), a] > np.where(np.eye(4, dtype=bool)[a], -np.inf, s).max(1)).mean())


def probe(X, E, a, tr, te):
    Xt, Yt = X[tr], E[tr, a[tr]]
    scale = np.mean(np.sum((Xt - Xt.mean(0)) ** 2, 1))
    folds = np.arange(len(tr)) % 5
    best = None
    for lam in scale * np.logspace(-3, 3, 13):
        cv = np.mean([cos_acc(ridge_fit(Xt[folds != k], Yt[folds != k], lam)(Xt[folds == k]), E[tr][folds == k], a[tr][folds == k]) for k in range(5)])
        if best is None or cv >= best[0]:
            best = (cv, lam)
    return cos_acc(ridge_fit(Xt, Yt, best[1])(X[te]), E[te], a[te]), float(best[1] / scale)


STEPS_B = (0,) + GRID
pb = {}
for t in NEW:
    if gate1[t]["keep"] is not True:
        continue
    split = np.array([it["split"] for it in items[t]])
    tr, te = np.where(split == "train")[0], np.where(split == "test")[0]
    a = ans[t]
    rows = {}
    for f in R + ["fs|"]:
        pacc, oacc, lams = [], [], []
        for s in STEPS_B:
            H = np.load(f"stage0/results/h-410m-s0-t{s}.npz")
            acc, lam = probe(H[f"{t}|{f}"].astype(np.float64), H[f"E_in|{t}"].astype(np.float64), a, tr, te)
            pacc.append(acc); lams.append(lam)
            oacc.append(float(correct(np.load(f"stage0/results/410m-s0-t{s}.npz")[f"{t}|{f}"], t)[te].mean()))
        Ep, Eo = crossing(np.array(pacc[1:]))[0], crossing(np.array(oacc[1:]))[0]
        rows[f] = dict(probe=pacc, output=oacc, lam_rel=lams, E_probe=Ep, E_output=Eo,
                       probe_earlier=Ep is not None and (Eo is None or Ep < Eo))
    pb[t] = rows
colon = {t: v["fs|:"] for t, v in pb.items()}
out["pilot_B"] = dict(steps=STEPS_B, tasks=pb,
                      step0_near_chance=all(.15 <= v["probe"][0] <= .35 for v in colon.values()),
                      n_probe_earlier=sum(v["probe_earlier"] for v in colon.values()), n_tasks=len(colon))
out["pilot_B"]["passes"] = out["pilot_B"]["step0_near_chance"] and out["pilot_B"]["n_probe_earlier"] >= 2

json.dump(out, open("stage0/stage0_results.json", "w"), indent=1)
print("1. ceiling gate:", {t: (v["peaks"], v["keep"]) for t, v in gate1.items() if t in NEW})
print("   originals fs|: peaks:", {t: v["peaks"] for t, v in gate1.items() if t in ORIG})
for t, v in ctrl.items():
    print(f"2. control {t:12s} qualifies {v['qualifies']}: " + "; ".join(f"{k} acc1k {x['acc1000']:.2f} E {x['E'] and round(x['E'])} pk {x['peak']:.2f}" for k, x in v["rows"].items()))
print("   chosen:", pick)
for t, v in zs.items():
    r = v["rows"]["410m-s0 ':'"]
    print(f"3. zero-shot {t:28s} 410m ':' fs peak {r['fs_peak']:.2f} E {r['fs_E'] and round(r['fs_E'])} | zs peak {r['zs_peak']:.2f} E {r['zs_E'] and round(r['zs_E'])} | recall-driven {v['recall_driven']}")
for k, v in pa.items():
    print(f"4. pilot A {k:48s} passes {v['passes']}: " + "; ".join(f"{f} {x['E_component'] and round(x['E_component'])}/{x['E_composite'] and round(x['E_composite'])} pk {x['peak_component']:.2f}/{x['peak_composite']:.2f} clean {x['clean']}" for f, x in v["formats"].items()))
print("   pilot A passes:", out["pilot_A"]["passes"])
for t, rows in pb.items():
    for f, x in rows.items():
        print(f"5. pilot B {t:14s} {f:6s} probe {[round(p, 2) for p in x['probe']]}\n{'':27s}output {[round(p, 2) for p in x['output']]}  E_probe {x['E_probe'] and round(x['E_probe'])} E_out {x['E_output'] and round(x['E_output'])}")
print("   pilot B: step0 near chance", out["pilot_B"]["step0_near_chance"], "| probe earlier in", out["pilot_B"]["n_probe_earlier"], "of", out["pilot_B"]["n_tasks"], "-> passes", out["pilot_B"]["passes"])
