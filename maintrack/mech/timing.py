"""Registered mechanism timing test (MECH_TIMING_PLAN.md). Does the separator effect G start when induction heads form?
Runs: 14M/31M/70M seeds 1-9 (the Phase 1b.4 held-out runs). --dev uses 14m/31m/70m seed 0 (mech/results, phase1b/dev_results_v21).
  measure RUN [STEP ...]  induction.py's measure() on a held-out run -> maintrack/mech/results_small/{run}-t{step}.npz (default: GRID)
  test [--dev]            F (formation), O (G onset), the within-size rank link and its permutation p -> {root}/timing_test.json
usage: .venv/bin/python -B maintrack/mech/timing.py measure 14m-s1 | test [--dev] | --selftest
"""
import json, os, platform, sys, time
import numpy as np
sys.path.insert(0, "stage0")
sys.path.insert(0, "maintrack/mech")
from common import GRID

SIZES = ("14m", "31m", "70m")
HELD = {f"{z}-s{k}": f"EleutherAI/pythia-{z}-seed{k}" for z in SIZES for k in range(1, 10)}
OUT = "maintrack/mech/results_small"
FORM, ONSET, CHANCE_BAR = 0.4, 0.05, 0.30   # FORM as induction.py; ONSET = Study 6 TAU/2; CHANCE_BAR: famacc(fs|) above chance .25
CENSOR = np.log2(GRID[-1]) + 1
NPERM = 100_000


def gate():
    f = "maintrack/mech/MECH_TIMING.sha256"
    assert os.path.exists(f) and "github.com/lukeli170/pythia-format-prereg/commit/" in open(f).read(), \
        "held-out runs need the registration commit URL in maintrack/mech/MECH_TIMING.sha256"


def crossing(steps, v, thr):
    """(k, x): k = first checkpoint index where v reaches thr and stays >= thr at the next checkpoint (the last checkpoint
    needs only itself); x = that crossing in log2 step, interpolated linearly from checkpoint k-1. Never -> (len(v), CENSOR)"""
    x = np.log2(steps)
    for k in range(len(v)):
        if v[k] >= thr and (k == len(v) - 1 or v[k + 1] >= thr):
            if k == 0:
                return 0, float(x[0])
            frac = np.clip((thr - v[k - 1]) / (v[k] - v[k - 1]), 0, 1) if v[k] != v[k - 1] else 1.0
            return k, float(x[k - 1] + frac * (x[k] - x[k - 1]))
    return len(v), float(CENSOR)


def order(kF, kO, n=len(GRID)):
    """whole-checkpoint precedence: None if heads never form (no claim possible), else after / same / before"""
    return None if kF >= n else "after" if kO > kF else "same" if kO == kF else "before"


def rk(a):
    a = np.asarray(a, float); r = np.empty(len(a)); r[a.argsort(kind="stable")] = np.arange(len(a))
    for u in np.unique(a):
        r[a == u] = r[a == u].mean()
    return r


def centred(x, size, keep):
    """within-size tie-averaged ranks, centred per size, pooled over the sizes in keep (sorted)"""
    x, size = np.asarray(x, float), np.asarray(size)
    return np.concatenate([rk(x[size == z]) - rk(x[size == z]).mean() for z in keep])


def kept(size, *series):
    """sizes (sorted) where every series varies; a size constant in any of them is dropped from numerator and denominator"""
    size = np.asarray(size)
    return [z for z in np.unique(size) if all(len(set(np.asarray(v)[size == z])) > 1 for v in series)]


def link(F, O, size):
    """Pearson r of within-size centred (tie-averaged) ranks, pooled over sizes where F and O both vary; one-sided permutation p
    (O shuffled within size). (None, None) if no size varies"""
    keep = kept(size, F, O)
    if not keep:
        return None, None
    f, o = centred(F, size, keep), centred(O, size, keep)
    den = np.sqrt((f ** 2).sum() * (o ** 2).sum())
    r = float((f * o).sum() / den)
    g = np.random.default_rng(0)
    n = [int((np.asarray(size) == z).sum()) for z in keep]
    idx = [np.arange(sum(n[:i]), sum(n[:i + 1])) for i in range(len(n))]
    hits = 0
    for _ in range(NPERM):
        op = o.copy()
        for ix in idx:
            op[ix] = o[g.permutation(ix)]
        hits += (f * op).sum() / den >= r - 1e-12
    return r, (hits + 1) / (NPERM + 1)


def partial(F, O, C, size):
    """first-order partial r of F, O given C on pooled centred ranks, over the sizes kept for r; None if C has no variance there"""
    keep = kept(size, F, O)
    if not keep:
        return None
    f, o, c = (centred(v, size, keep) for v in (F, O, C))
    if not c.any():
        return None
    pr = lambda a, b: float((a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum()))
    rfo, rfc, roc = pr(f, o), pr(f, c), pr(o, c)
    return None if max(abs(rfc), abs(roc)) >= 1 else float((rfo - rfc * roc) / np.sqrt((1 - rfc ** 2) * (1 - roc ** 2)))


def famacc(path, fmt):
    d, items = np.load(path), json.load(open("stage0/items_icl.json"))
    acc = []
    for t, its in items.items():
        lp, ans = d[f"{t}|{fmt}"], np.array([it["answer"] for it in its])
        top = lp.max(1, keepdims=True)
        acc.append(((lp[np.arange(len(ans)), ans] == top[:, 0]) & ((lp == top).sum(1) == 1)).mean())   # strictly highest
    return float(np.mean(acc))


def per_run(run, dev):
    groot, mroot = ("maintrack/phase1b/dev_results_v21", "maintrack/mech/results") if dev else \
                   ("maintrack/phase1b/results_small", OUT)
    acc = {f: np.array([famacc(f"{groot}/{run}-t{s}.npz", f) for s in GRID]) for f in ("fs|:", "fs|")}
    G = acc["fs|:"] - acc["fs|"]
    mp = np.array([float(np.load(f"{mroot}/{run}-t{s}.npz")["prefix"].max()) for s in GRID])
    (kF, F), (kO, O) = crossing(GRID, mp, FORM), crossing(GRID, G, ONSET)
    C = crossing(GRID, acc["fs|"], CHANCE_BAR)[1]          # general ICL progress (descriptive covariate)
    # precedence is judged on whole checkpoints: interpolation cannot order two crossings inside one grid gap
    informative = kF < len(GRID) and bool((acc["fs|"][:kF] >= CHANCE_BAR).any())
    return dict(F=F, O=O, C=C, kF=kF, kO=kO, order=order(kF, kO), informative=informative, G=G.tolist(), maxprefix=mp.tolist(),
                famacc_none=acc["fs|"].tolist())


def test(dev):
    runs = [f"{z}-s0" for z in SIZES] if dev else list(HELD)
    if not dev:
        gate()
    R = {r: per_run(r, dev) for r in runs}
    size = [r.split("-")[0] for r in runs]
    F, O, C = ([R[r][k] for r in runs] for k in "FOC")
    r, p = link(F, O, size) if not dev else (None, None)   # dev: 1 run per size, no within-size variance
    # secondary: the same statistic on whole-checkpoint indices (a timing claim, not a strength claim)
    r_ckpt, p_ckpt = link([R[x]["kF"] for x in runs], [R[x]["kO"] for x in runs], size) if not dev else (None, None)
    inf = [x for x in runs if R[x]["informative"]]
    out = dict(dev=dev, FORM=FORM, ONSET=ONSET, CHANCE_BAR=CHANCE_BAR, r=r, p=p, r_ckpt=r_ckpt, p_ckpt=p_ckpt,
               verdict=None if dev else "not testable" if r is None else "LINKED" if p <= .05 else "NOT SHOWN",
               timing_wording=None if dev else bool(r is not None and p <= .05 and p_ckpt is not None and p_ckpt <= .05),
               distinct_kF={z: len({R[x]["kF"] for x in runs if x.startswith(z + "-")}) for z in SIZES},
               zero_variance_sizes=[z for z in SIZES if len({R[x]["F"] for x in runs if x.startswith(z)}) == 1
                                    or len({R[x]["O"] for x in runs if x.startswith(z)}) == 1],
               precedence=dict(n=len(runs), no_formation=[x for x in runs if R[x]["order"] is None],
                               informative={k: sum(R[x]["order"] == k for x in inf) for k in ("after", "same", "before")},
                               all={k: sum(R[x]["order"] == k for x in runs) for k in ("after", "same", "before")},
                               holds=not any(R[x]["order"] == "before" for x in inf)),
               partial_r_given_C=None if dev else partial(F, O, C, size), runs=R)
    root = "maintrack/mech/plan_dev" if dev else OUT
    json.dump(out, open(f"{root}/timing_test{'_dev' if dev else ''}.json", "w"), indent=1)
    for x in runs:
        v = R[x]
        print(f"{x:7} F {2 ** v['F']:8.0f} (ckpt {GRID[v['kF']] if v['kF'] < 16 else 'never'})  O {2 ** v['O']:8.0f} (ckpt {GRID[v['kO']] if v['kO'] < 16 else 'never'})  C {2 ** v['C']:8.0f}  order {v['order']}  informative {v['informative']}")
    print({k: out[k] for k in ("r", "p", "r_ckpt", "p_ckpt", "verdict", "timing_wording", "distinct_kF", "zero_variance_sizes",
                               "precedence", "partial_r_given_C")})


def measure(run, steps):
    gate()
    import torch, induction
    from transformers import AutoTokenizer
    assert run in HELD, f"{run} is not a registered held-out run"
    induction.RUNS.update({run: HELD[run]})   # induction.load refuses names outside RUNS; extended here, after the gate
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(HELD[run])
    for step in steps:
        if os.path.exists(f"{OUT}/{run}-t{step}.npz"):
            continue
        t0 = time.time()
        r = induction.measure(induction.load(HELD[run], step), tok)
        np.savez(f"{OUT}/{run}-t{step}.npz", host=f"{platform.node()} cpu torch{torch.__version__}", T=induction.T,
                 n_seq=induction.N_SEQ, **{k: np.float32(v) for k, v in r.items()})
        print(f"{run}-t{step}: max prefix {r['prefix'].max():.3f}, loss gap {r['loss_gap']:.3f} ({time.time() - t0:.0f}s)", flush=True)


def selftest():
    s = np.array(GRID)
    assert crossing(s, np.zeros(16), .4) == (16, CENSOR)
    assert crossing(s, np.ones(16), .4) == (0, np.log2(16))
    v = np.zeros(16); v[7:] = 1                               # jumps at 2000: crossing interpolated between 1000 and 2000
    k, x = crossing(s, v, .4)
    assert k == 7 and abs(x - (np.log2(1000) + .4)) < 1e-12
    v = np.zeros(16); v[3] = 1; v[9:] = .5                    # a one-checkpoint spike at 128 is skipped (not stable)
    k, x = crossing(s, v, .05)
    assert k == 9 and np.log2(3000) < x <= np.log2(4000)
    r, p = link([1, 2, 3, 4, 1, 2, 3, 4], [1, 2, 3, 4, 4, 3, 2, 1], list("aaaabbbb"))
    assert abs(r) < 1e-12 and .3 < p < .8
    r, p = link(list(range(9)) * 3, list(range(9)) * 3, [z for z in "abc" for _ in range(9)])
    assert abs(r - 1) < 1e-12 and p < 1e-4
    assert link([1, 1, 1, 1], [1, 2, 3, 4], list("aaaa")) == (None, None)
    # a size constant in F is dropped entirely (not kept with zero ranks in the denominator)
    r1, _ = link([1, 2, 3, 1, 1, 1], [1, 2, 3, 3, 1, 2], list("aaabbb"))
    assert abs(r1 - 1) < 1e-12
    assert order(16, 16) is None and order(7, 9) == "after" and order(7, 7) == "same" and order(7, 6) == "before"
    print("selftest OK")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "--selftest":
        selftest()
    elif a[0] == "measure":
        measure(a[1], [int(x) for x in a[2:]] or list(GRID))
    elif a[0] == "test":
        test("--dev" in a)
