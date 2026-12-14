"""STAGE1_PLAN.md v2 tests (implementer's). Reads {root}/{run}-t{step}.npz written by stage1/score.py: one float32 [200, 4] array of
candidate log-probabilities per key "{task}|{format}". acc = share of items whose correct candidate is strictly highest (ties wrong).
FAMILY = v_base, v_past, v_ger, v_3sg; famacc = mean of the four task accuracies (zero-shot family mean <= 1/4 by construction).
LATE = checkpoints 1000..143000 (10 of the 16).
E (persistent crossing of bar b): the first checkpoint i with acc[i] >= b and (i is the last checkpoint or acc[i+1] >= b),
  linear in log(step) from checkpoint i-1; left-censored if i = 0; censored (None) if no such i; censored E = 143000 in log-ratios.

HEADLINE: per seed G = mean over LATE of famacc(fs|:) - famacc(fs|). A size passes iff (a) one-sided exact sign test of G > 0 is
  significant after Holm across the 2 sizes at .05, (b) median G >= TAU, (c) G >= TAU/2 in all seeds but at most one.
  CONFIRMED iff both sizes pass; REFUTED iff median G < TAU/2 at both sizes; else INCONCLUSIVE.
  Wording names the colon; "separator" in general only if median G with ' -' and ' =' are also >= TAU at that size.
  "Gate" wording allowed at a size iff famacc(fs|) at 143k <= 1/4 + 2 SE (SE = sqrt(.25 * .75 / 800)) in all seeds but at most one.
S1  recall without demos: per seed and recall task (capital, antonym, plural), G_zs = mean over LATE of acc(zs|:) - acc(zs|).
    Holds at a size iff |median G_zs| < TAU/2 for all three tasks.
S2  realistic-separator spread, per size, units = capital, antonym, plural, successor, past_tense, singular, num_successor and the
    verb family (famacc): spread = max - min over d in (:, -, =) of median over seeds of log2 E_d (bar .5, censored = 143000);
    pooled seed range = median over d of (max - min over seeds of log2 E_d). Permutation: rng = numpy default_rng(2026), 20,000
    draws (a NEW generator for every unit), each draw shuffles the 3 labels independently within every seed; p = (1 + #(perm >= obs - 1e-12)) / 20,001.
    Holm across the 8 units of a size. A unit has an effect iff Holm-p < .05 and spread > pooled seed range. Reported: the count.
S4  fresh runs (descriptive): (a) original 4 tasks, r = log2(E_none / E_colon) with the FIRST crossing (PLAN_LAYOUT definition),
    r > 0 in all runs; (b) G per run; (c) log2 E(fs|:) of the 8 units for data-seed vs weight-seed runs.
S5  estimator: units as S2; per seed "marginalised" = mean over the 3 separators of log2 E_d computed on that separator's third of
    the items (perm = numpy default_rng(5).permutation(200); separator j in (:, -, =) gets perm[j::3]); "single" = log2 E(fs|:) on
    all 200 items. Reliability = mean over seeds of Spearman(seed's 8-vector, mean of the other seeds' vectors), ranks averaged
    over ties; a constant vector gives correlation 0. "Estimator" iff marginalised > single at both sizes; otherwise a reporting convention.
S6  mismatched arms (descriptive): per seed G_mm = mean over LATE of famacc(mm|:| =) - famacc(fs|), likewise mm| =|:.
    rho = median G_mm / median G, read only if median G >= TAU/2 at that size (else "undefined"): rho < 0 -> "cue (mismatch
    harmful)"; 0 <= rho <= 1/3 -> "cue"; rho >= 2/3 -> "structure"; otherwise "mixed". Per size and arm. Also reported: the copy rate, i.e. the share
    of items (over LATE, mean of v_past, v_ger, v_3sg) whose top candidate is the query itself, for fs|:, fs|, and both mm arms.
Runs are grouped: confirmatory 160m-s2..s9 and 410m-s1..s9; "fresh" = data-seed / weight-seed runs; other names by size prefix.

usage: .venv/bin/python -B stage1/tests.py [--root DIR] [--dev] RUN [RUN ...]      (writes {root}/stage1_tests.json)
"""
import json, sys
from math import comb, sqrt
import numpy as np
sys.path.insert(0, "stage0")
from common import GRID

TAU = .10    # STAGE1_PLAN v2 (Claude-2 #68 proposal; dev medians .136 / .229, disclosed)
args = sys.argv[1:]
root = args[args.index("--root") + 1] if "--root" in args else "stage1/results"
runs = [a for a in args if a not in ("--root", root, "--dev")]
items = {**json.load(open("stage0/items.json")), **json.load(open("stage0/items_icl.json"))}
ans = {t: np.array([it["answer"] for it in v]) for t, v in items.items()}
ls = np.log(np.array(GRID, float))
LATE = [s for s in GRID if s >= 1000]
REAL = ["fs|:", "fs| -", "fs| ="]
FAMILY = ("v_base", "v_past", "v_ger", "v_3sg")
RECALL = ("capital", "antonym", "plural")
UNITS = ("capital", "antonym", "plural", "successor", "past_tense", "singular", "num_successor", "FAMILY")
cache = {}


def correct(run, key, step):
    if (run, key, step) not in cache:
        lp = np.load(f"{root}/{run}-t{step}.npz")[key]
        a = ans[key.split("|")[0]]
        cache[run, key, step] = lp[np.arange(len(a)), a] > np.where(np.eye(4, dtype=bool)[a], -np.inf, lp).max(1)
    return cache[run, key, step]


def acc(run, task, fmt, idx=slice(None)):
    if task == "FAMILY":
        return np.mean([acc(run, t, fmt, idx) for t in FAMILY], 0)
    return np.array([correct(run, f"{task}|{fmt}", s)[idx].mean() for s in GRID])


def crossing(a, bar=.5, persistent=True):
    """(E or None, left_censored)"""
    for i in range(len(GRID)):
        if a[i] >= bar and (not persistent or i == len(GRID) - 1 or a[i + 1] >= bar):
            if i == 0:
                return float(GRID[0]), True
            f = (bar - a[i - 1]) / (a[i] - a[i - 1])
            return float(np.exp(ls[i - 1] + f * (ls[i] - ls[i - 1]))), False
    return None, False


l2E = lambda a: float(np.log2(crossing(a)[0] or 143000.0))
late = lambda a: float(np.mean([a[GRID.index(s)] for s in LATE]))


def sign_p(x):
    n, k = len(x), int(sum(v > 0 for v in x))
    return sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n


def holm(ps):
    order = np.argsort(ps)
    adj, m = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        m = max(m, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = m
    return adj


def ranks(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[o] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        r[x == v] = r[x == v].mean()
    return r


spearman = lambda x, y: 0.0 if np.ptp(x) == 0 or np.ptp(y) == 0 else float(np.corrcoef(ranks(x), ranks(y))[0, 1])  # constant -> 0
assert abs(sign_p([1] * 9) - 1 / 512) < 1e-12 and np.allclose(holm([.01, .04, .03]), [.03, .06, .06])
assert crossing(np.array([.2] * 6 + [.6, .4] + [.6] * 8))[0] > 1000 and crossing(np.array([.2] * 15 + [.6]))[0] is not None
assert list(ranks([3, 1, 3])) == [1.5, 0.0, 1.5]
assert TAU is not None or "--dev" in args, "TAU must be fixed before running on held-out runs"
tau = TAU if TAU is not None else .10

G = {}
for r in runs:
    k = "fresh" if ("data-seed" in r or "weight-seed" in r) else r.split("-")[0]
    G.setdefault(k, []).append(r)
conf = {k: v for k, v in G.items() if k in ("160m", "410m")}
out = dict(TAU=tau, runs=G)
se = sqrt(.25 * .75 / 800)
gap = lambda r, f: late(acc(r, "FAMILY", f)) - late(acc(r, "FAMILY", "fs|"))

# HEADLINE
H = {}
for sz, rs in conf.items():
    g = [gap(r, "fs|:") for r in rs]
    none143 = [float(acc(r, "FAMILY", "fs|")[-1]) for r in rs]
    H[sz] = dict(G=g, median=float(np.median(g)), p=sign_p(g), n=len(g), n_half=int(sum(x >= tau / 2 for x in g)),
                 G_dash=[gap(r, "fs| -") for r in rs], G_eq=[gap(r, "fs| =") for r in rs],
                 G_per_task={t: [late(acc(r, t, "fs|:")) - late(acc(r, t, "fs|")) for r in rs] for t in FAMILY},
                 r_persistent=[l2E(acc(r, "FAMILY", "fs|")) - l2E(acc(r, "FAMILY", "fs|:")) if crossing(acc(r, "FAMILY", "fs|:"))[0] else None for r in rs],
                 famacc_143k_colon=[float(acc(r, "FAMILY", "fs|:")[-1]) for r in rs], famacc_143k_none=none143,
                 gate_wording=sum(x <= .25 + 2 * se for x in none143) >= len(rs) - 1,
                 zero_shot_per_task_max={t: max(float(acc(r, t, z).max()) for r in rs for z in ("zs|:", "zs| -", "zs| =", "zs|")) for t in FAMILY},
                 zero_shot_family_max=max(float(acc(r, "FAMILY", z).max()) for r in rs for z in ("zs|:", "zs| -", "zs| =", "zs|")))
    assert H[sz]["zero_shot_family_max"] <= .25 + 1e-9, "family zero-shot bound violated: items or scorer are wrong"
if H:
    for (sz, v), pa in zip(H.items(), holm([v["p"] for v in H.values()])):
        v["p_holm"] = float(pa); v["pass"] = bool(pa < .05 and v["median"] >= tau and v["n_half"] >= v["n"] - 1)
        v["separator_wording"] = bool(np.median(v["G_dash"]) >= tau and np.median(v["G_eq"]) >= tau)
    verdict = ("CONFIRMED" if len(H) == 2 and all(v["pass"] for v in H.values()) else
               "REFUTED" if len(H) == 2 and all(v["median"] < tau / 2 for v in H.values()) else "INCONCLUSIVE")
    out["headline"] = dict(sizes=H, verdict=verdict)

# S1
out["S1"] = {sz: {t: dict(G_zs=(g := [late(acc(r, t, "zs|:")) - late(acc(r, t, "zs|")) for r in rs]), median=float(np.median(g)))
                  for t in RECALL} for sz, rs in conf.items()}
for sz in out["S1"]:
    out["S1"][sz]["holds"] = all(abs(out["S1"][sz][t]["median"]) < tau / 2 for t in RECALL)

# S2
S2 = {}
for sz, rs in conf.items():
    res, ps = {}, []
    for u in UNITS:
        L = np.array([[l2E(acc(r, u, d)) for d in REAL] for r in rs])
        spread = lambda M: float(np.ptp(np.median(M, 0)))
        obs = spread(L)
        rng = np.random.default_rng(2026)
        perm = np.array([spread(np.take_along_axis(L, np.argsort(rng.random(L.shape), 1), 1)) for _ in range(20000)])
        p = float((1 + (perm >= obs - 1e-12).sum()) / 20001)
        res[u] = dict(spread=obs, pooled_seed_range=float(np.median(np.ptp(L, 0))), p=p); ps.append(p)
    for (u, v), pa in zip(res.items(), holm(ps)):
        v["p_holm"] = float(pa); v["effect"] = bool(pa < .05 and v["spread"] > v["pooled_seed_range"])
    S2[sz] = dict(units=res, n_effect=sum(v["effect"] for v in res.values()))
out["S2"] = S2

# S4
if "fresh" in G:
    fr = G["fresh"]
    first = lambda a: float(np.log2(crossing(a, persistent=False)[0] or 143000.0))
    out["S4"] = dict(original={t: dict(r=(rr := [first(acc(r, t, "fs|")) - first(acc(r, t, "fs|:")) for r in fr]), all_positive=all(x > 0 for x in rr))
                               for t in ("capital", "antonym", "plural", "successor")},
                     G=[gap(r, "fs|:") for r in fr],
                     log2E={kind: {u: [l2E(acc(r, u, "fs|:")) for r in fr if kind in r] for u in UNITS} for kind in ("data-seed", "weight-seed")})

# S5
perm5 = np.random.default_rng(5).permutation(200)
part = {d: np.sort(perm5[j::3]) for j, d in enumerate(REAL)}
S5 = {}
for sz, rs in conf.items():
    if len(rs) < 2:
        continue
    marg = np.array([[np.mean([l2E(acc(r, u, d, part[d])) for d in REAL]) for u in UNITS] for r in rs])
    single = np.array([[l2E(acc(r, u, "fs|:")) for u in UNITS] for r in rs])
    loso = lambda M: float(np.mean([spearman(M[i], np.delete(M, i, 0).mean(0)) for i in range(len(rs))]))
    S5[sz] = dict(marginalised=loso(marg), single=loso(single))
out["S5"] = dict(sizes=S5, estimator=len(S5) == 2 and all(v["marginalised"] > v["single"] for v in S5.values()))

# S6
S6 = {}
for sz, rs in conf.items():
    g = float(np.median([gap(r, "fs|:") for r in rs]))
    S6[sz] = {}
    for mm in ("mm|:| =", "mm| =|:"):
        gm = [gap(r, mm) for r in rs]
        rho = float(np.median(gm) / g) if g >= tau / 2 else None
        S6[sz][mm] = dict(G_mm=gm, rho=rho, reading="undefined" if rho is None else "cue (mismatch harmful)" if rho < 0 else
                          "cue" if rho <= 1 / 3 else "structure" if rho >= 2 / 3 else "mixed")
    qi = {t: np.array([it["candidates"].index(it["query"]) for it in items[t]]) for t in FAMILY[1:]}
    copy = lambda r, f: float(np.mean([[(np.load(f"{root}/{r}-t{s}.npz")[f"{t}|{f}"].argmax(1) == qi[t]).mean() for s in LATE] for t in FAMILY[1:]]))
    S6[sz]["copy_rate"] = {f: [copy(r, f) for r in rs] for f in ("fs|:", "fs|", "mm|:| =", "mm| =|:")}
out["S6"] = S6

json.dump(out, open(f"{root}/stage1_tests.json", "w"), indent=1)
for sz, v in out.get("headline", {}).get("sizes", {}).items():
    print(f"HEADLINE {sz}: G {np.round(v['G'], 3).tolist()} median {v['median']:.3f} p_holm {v['p_holm']:.4f} "
          f">=TAU/2 {v['n_half']}/{v['n']} -> {'PASS' if v['pass'] else 'fail'} | famacc@143k ':' {np.round(v['famacc_143k_colon'], 2).tolist()} "
          f"none {np.round(v['famacc_143k_none'], 2).tolist()} | gate wording {v['gate_wording']} | zs family max {v['zero_shot_family_max']:.3f}")
    print(f"   G ' -' {np.round(v['G_dash'], 3).tolist()} ' =' {np.round(v['G_eq'], 3).tolist()} | persistent r {[x if x is None else round(x, 2) for x in v['r_persistent']]} | zs per task max {v['zero_shot_per_task_max']}")
if "headline" in out:
    print("HEADLINE verdict:", out["headline"]["verdict"], f"(TAU {tau})")
for sz, v in out["S1"].items():
    print(f"S1 {sz}: " + ", ".join(f"{t} median G_zs {v[t]['median']:+.3f}" for t in RECALL) + f" -> holds {v['holds']}")
for sz, v in S2.items():
    print(f"S2 {sz}: n_effect {v['n_effect']} | " + "; ".join(f"{u} {x['spread']:.2f}/{x['pooled_seed_range']:.2f} p{x['p_holm']:.3f}" for u, x in v["units"].items()))
print("S5:", out["S5"])
for sz, v in S6.items():
    print(f"S6 {sz}: " + "; ".join(f"{mm} median G_mm {np.median(x['G_mm']):+.3f} rho {x['rho'] if x['rho'] is None else round(x['rho'], 2)} -> {x['reading']}" for mm, x in v.items() if mm != "copy_rate")
          + " | copy rate " + ", ".join(f"{f} {np.median(c):.2f}" for f, c in v["copy_rate"].items()))
if "S4" in out:
    print("S4:", json.dumps({k: v for k, v in out["S4"].items() if k != "log2E"})[:500])
