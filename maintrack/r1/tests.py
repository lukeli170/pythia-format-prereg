"""R1 registered tests (implementer's). Implements R1_PLAN.md §6.2 metrics, §6.4 emergence, §7 Tests 1-3 + 1-rel, §8 predictor.
Reads archives written by score.py (or synth_r1.py). Frozen at registration.
usage: .venv/bin/python -B maintrack/r1/tests.py [--root DIR] [--out FILE]      held-out: 410m-s1..s9
       .venv/bin/python -B maintrack/r1/tests.py --dev [--root DIR]             dev 410m-s0: the [dev] values only
       .venv/bin/python -B maintrack/r1/tests.py --selftest
"""
import itertools, json, string, sys
from collections import Counter
import numpy as np

sys.path.insert(0, "maintrack/r1")
from score import G, load_items

STRIP = set(string.punctuation + string.whitespace)
E_NEVER, BAR, LAST = 80000, .5, 64000
SEEDS = [f"410m-s{s}" for s in range(1, 10)]
COMPS = {"C1": "T1drop", "C2": "T1bare", "C3": "T2", "C4": "TLiu"}
C2_PRIMARY = True   # §11: 9 tasks cross under T1-bare on dev (rule needed 10); Luke reinstated C2 as primary before freezing, disclosed


# ---------- §6.2 per-item correctness ----------
def em(pred, y):
    """case-sensitive; any all-punctuation/whitespace prefix of the prediction may be dropped."""
    y = y.strip()
    for k in range(len(pred) + 1):
        if pred[k:].strip() == y:
            return True
        if k == len(pred) or pred[k] not in STRIP:
            return False


def em_strict(pred, y):
    return pred.lower().strip() == y.lower().strip()


def pf(r):
    return all(x == 0 for x in r["ranks_sp"]) or all(x == 0 for x in r["ranks_colon"])


# ---------- archives -> accuracy ----------
class Arc:
    def __init__(self, root, items):
        self.root, self.items = root, items
        self.task_of = {it["id"]: it["task"] for it in items}
        self.y = {it["id"]: it["target"] for it in items}
        self.tasks = list(dict.fromkeys(it["task"] for it in items))      # tasks.json order
        self.cache = {}

    def rows(self, run, step):
        if (run, step) not in self.cache:
            self.cache = {(run, step): json.load(open(f"{self.root}/{run}-t{step}.json"))["rows"]}
        return self.cache[run, step]

    def acc_all(self, run):
        """-> {metric: {template: {task: np.array over G}}} plus ZS per-token log-prob {task: array over G}."""
        out = {m: {} for m in ("EM", "EMs", "PF")}
        zlp = {}
        for gi, s in enumerate(G):
            num = Counter(); den = Counter(); lp = Counter()
            for r in self.rows(run, s):
                t, y, tpl = self.task_of[r["item"]], self.y[r["item"]], r["template"]
                den[tpl, t] += 1
                num["EM", tpl, t] += em(r["pred"], y)
                num["EMs", tpl, t] += em_strict(r["pred"], y)
                if tpl == "ZS":
                    lp[t] += r["lp_sp"] / self.L[r["item"]]      # §8: per token
                else:
                    num["PF", tpl, t] += pf(r)
            for (tpl, t), n in den.items():
                for m in out:
                    if m == "PF" and tpl == "ZS":
                        continue
                    out[m].setdefault(tpl, {}).setdefault(t, np.zeros(len(G)))[gi] = num[m, tpl, t] / n
                if tpl == "ZS":
                    zlp.setdefault(t, np.zeros(len(G)))[gi] = lp[t] / n
        return out, zlp


# ---------- §6.4 emergence ----------
def emergence(curve, bar):
    for i in range(len(G)):
        if curve[i] >= bar and (i == len(G) - 1 or curve[i + 1] >= bar):
            return G[i]
    return E_NEVER


def emergence_rel(curve):
    m = curve.max()
    return E_NEVER if m < .1 else emergence(curve, .5 * m)


# ---------- statistics ----------
def tau_b(x, y):
    """§7 formula; vectorised over leading axes of x and y (last axis = tasks)."""
    sx = np.sign(x[..., :, None] - x[..., None, :])
    sy = np.sign(y[..., :, None] - y[..., None, :])
    iu = np.triu_indices(x.shape[-1], 1)
    sx, sy = sx[..., iu[0], iu[1]], sy[..., iu[0], iu[1]]
    den = np.sqrt((sx ** 2).sum(-1) * (sy ** 2).sum(-1))
    num = (sx * sy).sum(-1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)


def rankavg(v):
    v = np.asarray(v, float)
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[order] = np.arange(1, len(v) + 1)
    for val in np.unique(v):
        m = v == val
        r[m] = r[m].mean()
    return r


def partial_spearman(d, D, e):
    rd, rD, re = rankavg(d), rankavg(D), rankavg(e)
    c = lambda a, b: np.corrcoef(a, b)[0, 1]
    rdD, rde, rDe = c(rd, rD), c(rd, re), c(rD, re)
    return (rdD - rde * rDe) / np.sqrt((1 - rde ** 2) * (1 - rDe ** 2))


def sign_p(k, n=9):
    from math import comb
    return sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n


def holm(ps):
    keys = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * ps[k]))
        out[k] = run
    return out


# ---------- §7 tests ----------
def task_set(E, T1, tasks):
    """pooled S_C: crosses under T0 or T1 in at least one seed."""
    return [t for t in tasks if any(E[s]["T0"][t] < E_NEVER or E[s][T1][t] < E_NEVER for s in E)]


def orders(E, T, S):
    return np.array([[np.log2(E[s][T][t]) for t in S] for s in sorted(E)])   # seeds x tasks


def test1(E, T1, S):
    O0, O1 = orders(E, "T0", S), orders(E, T1, S)
    n = len(O0)
    w = tau_b(O0, O1)
    T00, T11 = tau_b(O0[:, None], O0[None]), tau_b(O1[:, None], O1[None])
    x = np.array([np.mean([(T00[s, j] + T11[s, j]) / 2 for j in range(n) if j != s]) for s in range(n)])
    D = x - w
    k = int((D > 0).sum())
    return dict(D=D.tolist(), w=w.tolist(), x=x.tolist(), k=k, p=sign_p(k, n), n_tasks=len(S))


def test2(E, T1, S, cluster, B=10000, seed=20261216):
    O0, O1 = orders(E, "T0", S), orders(E, T1, S)
    M0, M1 = np.median(O0, 0), np.median(O1, 0)
    splits = list(itertools.combinations(range(len(O0)), 4))
    halves = {}
    for nm, O in (("T0", O0), ("T1", O1)):
        A = np.array([np.median(O[list(a)], 0) for a in splits])
        Bh = np.array([np.median(O[[j for j in range(len(O)) if j not in a]], 0) for a in splits])
        halves[nm] = (A, Bh)
    R_of = lambda idx: np.mean([tau_b(A[:, idx], Bh[:, idx]).mean() for A, Bh in halves.values()])
    allidx = np.arange(len(S))
    R = R_of(allidx)
    delta = float(tau_b(M0, M1) - R)
    cl = sorted({cluster[t] for t in S})
    members = {c: [i for i, t in enumerate(S) if cluster[t] == c] for c in cl}
    rng = np.random.default_rng(seed)
    K = len(cl)
    ge = 0
    for _ in range(B):
        draw = rng.integers(0, K, K)
        idx = np.array([i for c in draw for i in members[cl[c]]])
        ge += (tau_b(M0[idx], M1[idx]) - R_of(idx)) >= 0
    return dict(delta=delta, R=float(R), tau_medians=float(tau_b(M0, M1)), frac_ge0=ge / B,
                passed=bool(delta < 0 and ge / B < .05), K=K)


def run_tests(arc, runs, c2_primary):
    acc, zlp = {}, {}
    for r in runs:
        acc[r], zlp[r] = arc.acc_all(r)
    tasks = arc.tasks
    cluster = {it["task"]: it["cluster"] for it in arc.items}
    E = {m: {r: {T: {t: emergence(acc[r][m][T][t], BAR) for t in tasks} for T in acc[r][m]} for r in runs}
         for m in ("EM", "PF", "EMs")}
    Erel = {r: {T: {t: emergence_rel(acc[r]["EM"][T][t]) for t in tasks} for T in acc[r]["EM"]} for r in runs}
    primary = ["C1", "C2"] if c2_primary else ["C1"]
    res = {}
    for C, T1 in COMPS.items():
        S = task_set(E["EM"], T1, tasks)
        t1 = test1(E["EM"], T1, S)
        t2 = test2(E["EM"], T1, S, cluster)
        Spf = task_set(E["PF"], T1, tasks)
        t3 = test1(E["PF"], T1, Spf)
        Srel = task_set(Erel, T1, tasks)
        t1r = test1(Erel, T1, Srel)
        res[C] = dict(S=S, test1=t1, test2=t2, test3=dict(**t3, median_D=float(np.median(t3["D"])),
                                                           passed=bool(np.median(t3["D"]) > 0)),
                      test1_rel=dict(**t1r, passed=t1r["k"] >= 8), primary=C in primary)
    p_adj = holm({C: res[C]["test1"]["p"] for C in primary})
    for C in res:
        r = res[C]
        r["test1"]["p_holm"] = p_adj.get(C)
        p_use = p_adj[C] if C in primary else r["test1"]["p"]
        r["verdict"] = "REORDERS" if (p_use < .05 and r["test2"]["passed"] and r["test3"]["passed"]) else "NOT SHOWN"
        r["claim"] = None if r["verdict"] != "REORDERS" else (
            "reorders skill emergence" if r["test1_rel"]["passed"] else "changes which skills cross Liu's threshold first")
    # §8 predictor
    pred = {}
    for C in primary:
        T1, S = COMPS[C], res[C]["S"]
        d, DD, DDlp, e0 = [], [], [], []
        for t in S:
            dd, d1, d2, ee = [], [], [], []
            for r in runs:
                e_0, e_1 = E["EM"][r]["T0"][t], E["EM"][r][T1][t]
                gi = G.index(e_0) if e_0 < E_NEVER else G.index(LAST)
                dd.append(np.log2(e_1) - np.log2(e_0))
                d1.append(.5 - acc[r]["EM"]["ZS"][t][gi])
                d2.append(-zlp[r][t][gi])
                ee.append(np.log2(e_0))
            d.append(np.median(dd)); DD.append(np.median(d1)); DDlp.append(np.median(d2)); e0.append(np.median(ee))
        d, DD, DDlp, e0 = map(np.array, (d, DD, DDlp, e0))
        fallback = bool((DD == .5).sum() > len(S) / 2)
        X = DDlp if fallback else DD
        r_obs = partial_spearman(d, X, e0)
        rng = np.random.default_rng(20261217)
        ge = sum(partial_spearman(d, X[rng.permutation(len(X))], e0) >= r_obs for _ in range(10000))
        pred[C] = dict(r=float(r_obs), p=(1 + ge) / 10001, fallback_used=fallback, n_tasks=len(S),
                       r_EM=float(partial_spearman(d, DD, e0)), r_lp=float(partial_spearman(d, DDlp, e0)))
    for C, v in holm({C: pred[C]["p"] for C in pred}).items():
        pred[C]["p_holm"] = v
        pred[C]["holds"] = bool(pred[C]["r"] > 0 and v < .05)
    return dict(primary=primary, comparisons=res, predictor=pred)


def dev_report(arc):
    acc, _ = arc.acc_all("410m-s0")
    out = {}
    for T in ("T0", "T1drop", "T1bare", "T2", "TLiu"):
        Es = {t: emergence(acc["EM"][T][t], BAR) for t in arc.tasks}
        out[T] = dict(n_cross=sum(e < E_NEVER for e in Es.values()), E=Es)
    out["C2_primary_rule"] = out["T1bare"]["n_cross"] >= 10
    return out


def selftest():
    assert em(": -4", "-4") and em("-4", "-4") and not em("4", "-4") and not em("B", "b") and em(" cats", "cats")
    assert em_strict("B", "b") and not em_strict(": cats", "cats")
    assert pf(dict(ranks_sp=[0, 0], ranks_colon=[3])) and not pf(dict(ranks_sp=[0, 1], ranks_colon=[0, 2]))
    c = np.zeros(len(G)); c[5] = .6
    assert emergence(c, .5) == E_NEVER                         # one lucky checkpoint is not persistent
    c[6] = .6; assert emergence(c, .5) == G[5]
    c = np.zeros(len(G)); c[-1] = .9; assert emergence(c, .5) == LAST
    x, y = np.array([1., 2, 3, 3]), np.array([1., 3, 2, 4])
    # reference: scipy.stats.kendalltau(x, y, variant="b") = 0.5477225575051661
    assert abs(tau_b(x, y) - 0.5477225575051661) < 1e-12
    assert tau_b(np.ones(4), y) == 0
    assert abs(sign_p(8) - .01953125) < 1e-12 and abs(sign_p(7) - .08984375) < 1e-12
    assert np.allclose(rankavg([3, 1, 3, 2]), [3.5, 1, 3.5, 2])
    print("tests selftest ok")


if __name__ == "__main__":
    args = sys.argv[1:]
    selftest()
    if "--selftest" in args:
        raise SystemExit
    root = args[args.index("--root") + 1] if "--root" in args else "maintrack/r1/results"
    items = load_items()
    arc = Arc(root, items)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m")       # §8: run's own tokenizer; all Pythia share it
    arc.L = {it["id"]: len(tok.encode(" " + it["target"])) for it in items}
    if "--dev" in args:
        rep = dev_report(arc)
        print({T: v["n_cross"] for T, v in rep.items() if isinstance(v, dict)}, "C2 primary by rule:", rep["C2_primary_rule"])
        json.dump(rep, open(args[args.index("--out") + 1] if "--out" in args else f"{root}/r1_dev.json", "w"), indent=1)
        raise SystemExit
    assert "--c2" not in args, "the C2 mode is fixed in R1_PLAN §11, not chosen at run time (Claude-3 #33)"
    assert ("So C2 is primary" in open("maintrack/r1/R1_PLAN.md").read()) == C2_PRIMARY, "C2_PRIMARY disagrees with R1_PLAN §11"
    out = run_tests(arc, SEEDS, C2_PRIMARY)
    json.dump(out, open(args[args.index("--out") + 1] if "--out" in args else f"{root}/r1_tests.json", "w"), indent=1)
    for C, r in out["comparisons"].items():
        print(f"{C} ({'primary' if r['primary'] else 'secondary'}): |S| {len(r['S'])}  T1 {r['test1']['k']}/9 p {r['test1']['p']:.4f}"
              f" holm {r['test1']['p_holm']}  T2 delta {r['test2']['delta']:+.3f} frac {r['test2']['frac_ge0']:.4f}"
              f"  T3 med {r['test3']['median_D']:+.3f}  rel {r['test1_rel']['k']}/9 -> {r['verdict']} {r['claim'] or ''}")
    for C, v in out["predictor"].items():
        print(f"predictor {C}: r {v['r']:+.3f} p {v['p']:.4f} holm {v['p_holm']:.4f} fallback {v['fallback_used']} -> {v['holds']}")
