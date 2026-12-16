"""Independent verifier for MECH_TIMING_PLAN.md v3 (Claude-2b, 2026-12-16), written from the plan text alone.
timing.py was NOT read. induction.py was read only for its output format: results npz key 'prefix' = [layer, head] prefix
scores, so max-over-heads = prefix.max(). G and famacc reuse the pinned maintrack/phase1b/verify_claude2.py (Claude-2's
own reader of the 1b archives: strictly highest of 4 candidates, ties wrong), imported unchanged.

  .venv/bin/python -B maintrack/mech/verify_timing_claude2.py --dev     # seed 0 of 14M/31M/70M, must reproduce plan §8
  .venv/bin/python -B maintrack/mech/verify_timing_claude2.py --rows maintrack/mech/synthetic_rows_claude2b.json
  .venv/bin/python -B maintrack/mech/verify_timing_claude2.py           # held-out 14M/31M/70M s1-9; refuses until registered

Readings of the plan text (where a choice had to be made):
 - Crossing (§3): k = first index with v[k] >= θ and (k is last or v[k+1] >= θ). Then v[k-1] < θ is implied (else k-1 would
   qualify), so x = log2 s[k-1] + (θ - v[k-1]) / (v[k] - v[k-1]) * (log2 s[k] - log2 s[k-1]); k = 0 gives log2 16; never gives
   log2(143000) + 1 and index "never" (= 16 for precedence).
 - r (§4): within each size, average ranks of F and of O, minus the size mean; sizes where F or O is constant are dropped
   entirely; pooled Pearson = sum(f*o) / sqrt(sum f^2 * sum o^2) (pooled means are 0).
 - p (§4; v3 §9 asks only ±.005, this follows v2's generator calls and matched timing.py exactly on 3 synthetic tables): a fresh default_rng(0) per test; for each of 100,000 iterations, for each USED size in order 14M, 31M,
   70M, g.permutation(arange(n_size)) reorders that size's centred O ranks; hit = permuted r >= observed r - 1e-12;
   p = (hits + 1) / 100,001. Reading: a dropped size consumes no draws.
 - Precedence (§5, Claude-3 #25 T1/T3): runs where F never crosses are "no formation" and get
   no verdict and are never informative; otherwise O is "after" / "same" / "before" F on whole checkpoint indices (O never = 16).
   Informative iff famacc(fs|) >= .30 at some index < index(F). Prediction: no informative run is "before".
 - r_ckpt (§4 secondary): the same link() on whole-checkpoint indices kF, kO (never = 16), its own default_rng(0).
 - Partial r (§6): the usual first-order partial of F, O given C on the same pooled centred within-size ranks (sizes as in r);
   None if C has no variance there.
"""
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "maintrack/phase1b"))
import verify_claude2 as V  # noqa: E402  pinned, imported read-only

GRID = V.GRID
SIZES = ("14M", "31M", "70M")
NEVER_X = math.log2(143000) + 1
FORM, TAU_O, TAU_C = .4, .05, .30
NPERM = 100_000
MANIFEST = HERE / "MECH_TIMING.sha256"


def crossing(v, theta, steps=GRID):
    """(x, k) per plan §3; k = None for never."""
    n = len(v)
    for k in range(n):
        if v[k] >= theta and (k == n - 1 or v[k + 1] >= theta):
            if k == 0:
                return math.log2(steps[0]), 0
            a, b = math.log2(steps[k - 1]), math.log2(steps[k])
            return a + (theta - v[k - 1]) / (v[k] - v[k - 1]) * (b - a), k
    return NEVER_X, None


def avg_rank(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def centred(x):
    r = avg_rank(x)
    return r - r.mean()


def link(rows):
    """rows: {size: [(F, O, C), ...]} -> r, p, partial, used sizes, dropped sizes."""
    used = [s for s in SIZES if s in rows and len(set(f for f, _, _ in rows[s])) > 1 and len(set(o for _, o, _ in rows[s])) > 1]
    dropped = [s for s in SIZES if s in rows and s not in used]
    if not used:
        return dict(r=None, p=None, partial=None, used=used, dropped=dropped, verdict="not testable")
    f = [centred([a for a, _, _ in rows[s]]) for s in used]
    o = [centred([b for _, b, _ in rows[s]]) for s in used]
    c = [centred([d for _, _, d in rows[s]]) for s in used]
    F, O, C = np.concatenate(f), np.concatenate(o), np.concatenate(c)
    den = math.sqrt((F ** 2).sum() * (O ** 2).sum())
    r = float((F * O).sum() / den)
    g = np.random.default_rng(0)                          # plan v2 §9: fresh generator per link() call
    idx = [np.arange(len(x)) for x in o]
    num = np.empty(NPERM)
    for i in range(NPERM):                                # per iteration, sizes in sorted order (used sizes only)
        num[i] = sum(fs @ os_[g.permutation(ix)] for fs, os_, ix in zip(f, o, idx))
    p = float(((num / den >= r - 1e-12).sum() + 1) / (NPERM + 1))
    pr = lambda a, b: float((a * b).sum() / math.sqrt((a ** 2).sum() * (b ** 2).sum()))
    partial = None
    if (C ** 2).sum() > 0:
        rfc, roc = pr(F, C), pr(O, C)
        partial = (r - rfc * roc) / math.sqrt((1 - rfc ** 2) * (1 - roc ** 2)) if abs(rfc) < 1 and abs(roc) < 1 else None
    return dict(r=r, p=p, partial=partial, used=used, dropped=dropped, verdict="LINKED" if p <= .05 else "NOT SHOWN")


def per_run(A, which, run, ind_folder):
    maxpre = [float(np.load(ind_folder / f"{run}-t{s}.npz")["prefix"].max()) for s in GRID]
    G = [A.famacc(which, run, s, "fs|:", V.VERB) - A.famacc(which, run, s, "fs|", V.VERB) for s in GRID]
    acc0 = [A.famacc(which, run, s, "fs|", V.VERB) for s in GRID]
    (F, kF), (O, kO), (C, kC) = crossing(maxpre, FORM), crossing(G, TAU_O), crossing(acc0, TAU_C)
    iO = 16 if kO is None else kO
    # Claude-3 #25 T1/T3: no formation -> no precedence verdict; else O after / same / before F on whole checkpoints
    order = "no formation" if kF is None else "after" if iO > kF else "same" if iO == kF else "before"
    return dict(F=F, O=O, C=C, kF=kF, kO=kO, kC=kC, order=order, precedence=None if kF is None else iO >= kF,
                informative=kF is not None and any(a >= TAU_C for a in acc0[:kF]), maxprefix=maxpre, G=G, famacc_none=acc0)


def report(A, which, runs_by_size, ind_folder):
    out = {s: {r: per_run(A, which, r, ind_folder) for r in runs} for s, runs in runs_by_size.items()}
    rows = {s: [(v["F"], v["O"], v["C"]) for v in out[s].values()] for s in out}
    ix = lambda k: 16 if k is None else k
    rows_ckpt = {s: [(ix(v["kF"]), ix(v["kO"]), ix(v["kC"])) for v in out[s].values()] for s in out}   # T2a, whole checkpoints
    allruns = [v for s in out for v in out[s].values()]
    inf = [v for v in allruns if v["informative"]]
    cnt = lambda rs: {k: sum(v["order"] == k for v in rs) for k in ("after", "same", "before", "no formation")}
    res = dict(runs=out, test=link(rows), test_ckpt=link(rows_ckpt),
               distinct_kF={s: len(set(v["kF"] for v in out[s].values())) for s in out},
               precedence=dict(n=len(allruns), n_informative=len(inf), informative=cnt(inf), all=cnt(allruns),
                               prediction_holds=not any(v["order"] == "before" for v in inf)))
    for s in out:
        for run, v in out[s].items():
            ck = lambda k: "never" if k is None else GRID[k]
            print(f"{run}: F {v['F']:.6f} (ckpt {ck(v['kF'])})  O {v['O']:.6f} (ckpt {ck(v['kO'])})  C {v['C']:.6f} (ckpt {ck(v['kC'])})"
                  f"  order {v['order']}  informative {v['informative']}")
    t = res["test"]
    show = lambda t: {k: (round(x, 6) if isinstance(x, float) else x) for k, x in t.items()}
    print("test:", show(t), "| test_ckpt:", show(res["test_ckpt"]), "| distinct kF:", res["distinct_kF"], "| precedence:", res["precedence"])
    return res


def registered():
    txt = MANIFEST.read_text() if MANIFEST.exists() else ""
    assert any(l.startswith("registered:") and "github.com" in l for l in txt.splitlines()), \
        "MECH_TIMING.sha256 has no 'registered:' line with the commit URL: held-out runs refused (plan §9)"


def self_test():
    S = (16, 32, 64, 128)
    assert crossing([.5, .6, .7, .8], .4, S) == (4.0, 0)
    x, k = crossing([.1, .3, .5, .6], .4, S)                      # first k with v>=.4 and next >=.4: k=2, between 32 and 64
    assert k == 2 and abs(x - 5.5) < 1e-12, (x, k)
    assert crossing([.1, .5, .1, .5], .4, S) == (6.75, 3)         # blip at 1 is not stable; last needs only itself: k=3
    x, k = crossing([.1, .2, .3, .35], .4, S)
    assert k is None and x == NEVER_X
    assert list(avg_rank([3, 1, 3, 2])) == [3.5, 1, 3.5, 2]
    perfect = {s: [(i, i, 0) for i in range(9)] for s in SIZES}
    t = link(perfect)
    assert abs(t["r"] - 1) < 1e-12 and t["p"] < 1e-4 and t["verdict"] == "LINKED" and t["partial"] is None, t
    flat = {"14M": [(1, i, 0) for i in range(9)]}
    assert link(flat)["verdict"] == "not testable"
    rng = np.random.default_rng(5)
    null = {s: [(a, b, c) for a, b, c in rng.normal(size=(9, 3))] for s in SIZES}
    assert link(null)["p"] > .01


if __name__ == "__main__":
    self_test()
    args = sys.argv[1:]
    if args[:1] == ["--rows"]:   # shared synthetic check of r, p, partial: {size: [[F, O, C], ...]}
        t = link({k: [tuple(x) for x in v] for k, v in json.load(open(args[1])).items()})
        print(json.dumps(t))
        sys.exit(0)
    if args == ["--dev"]:
        res = report(V.MergedArch({}), "x", {s: [f"{s.lower()}-s0"] for s in SIZES}, HERE / "results")
        dest = HERE / "verify_timing_claude2_dev.json"
    else:
        assert not args, __doc__
        registered()
        res = report(V.Arch(V.FOLDERS), "SM", V.SMALL, HERE / "results_small")
        dest = HERE / "verify_timing_claude2_results.json"
    json.dump(res, open(dest, "w"), indent=1, default=lambda o: None if o is None else str(o))
    print("wrote", dest)
