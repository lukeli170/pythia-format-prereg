"""Phase 1b tests (PROPOSAL_v2_match_cue v2.1; implementer's). NOT REGISTERED yet.
Reads maintrack/phase1b/results (score.py), stage1/results (Study 6: fs|¦, fs|:, fs| -, fs| =, fs| ->, fs|) and
maintrack/phase1/results (Family B: fs|:, fs| -, fs| =, fs|). acc = strictly highest correct candidate (ties wrong);
famacc = mean of the 4 task accuracies (verb includes v_base). Windows: verb LATE = 10 checkpoints 1k..143k; B = 9 checkpoints 1k..64k.
CONFIRMATORY
  MC1  G_rare = LATE famacc(fs|¦) - famacc(fs|) [stage1 archive]. Study 6 rule: one-sided sign test (0 not > 0), Holm over
       the 2 sizes, median >= TAU = .10, >= TAU/2 in all seeds but one.
  MC2  Delta = LATE famacc(ab|match) - famacc(ab|nomatch). Pass iff Holm-adjusted one-sided sign p < .05 and median >= .05.
       MATCH > NO MATCH iff both sizes pass; NO MATCH EFFECT iff median < .025 at both; else MIXED.
DESCRIPTIVE  G_match, G_nomatch vs fs| (same archive); a/b split of the match arm; G(fs| and); shuffled-form demos (copy rate =
  share choosing the query itself, share per demonstrated form); 8-delimiter dose plot (median G_d per delimiter, R vs Pile
  count with ' -'/' =' tied, exact permutation p, per-seed r) for verb and Family B.
usage: .venv/bin/python -B maintrack/phase1b/tests.py [--dev] RUN [RUN ...]       (writes maintrack/phase1b/results/phase1b_tests.json)
"""
import itertools, json, sys
from math import comb
import numpy as np
sys.path.insert(0, "stage0")
from common import GRID

TAU = .10
args = sys.argv[1:]
runs = [a for a in args if a != "--dev"]
R1B, RS1, RP1 = "maintrack/phase1b/results", "stage1/results", "maintrack/phase1/results"
RNEW = R1B                                    # the 4 new dose-plot delimiters (and Family B ' ->')
if "--dev" in args:                           # dev archives: dev_score_v21.py (MC2 arms) and dev_score.py (all delimiters, both families)
    R1B, RS1, RP1 = "maintrack/phase1b/dev_results_v21", "maintrack/phase1b/dev_results", "maintrack/phase1b/dev_results"
    RNEW = RS1
OUTDIR = "maintrack/phase1b/dev_results_v21" if "--dev" in args else "maintrack/phase1b/results"
verb = json.load(open("stage0/items_icl.json")); famB = json.load(open("maintrack/phase1/items_familyB.json"))
items = {**verb, **famB}
ans = {t: np.array([it["answer"] for it in v]) for t, v in items.items()}
FAM = {"verb": list(verb), "B": list(famB)}
LATE = [i for i, s in enumerate(GRID) if s >= 1000]
WINB = [i for i, s in enumerate(GRID) if 1000 <= s <= 64000]
EIGHT = [",", ":", " -", " =", ";", " |", " ->", "+"]
FORMS3 = ["v_past", "v_ger", "v_3sg"]
COUNT = {",": 65156, ":": 33488, " -": 6170, " =": 6170, ";": 1228, " |": 515, " ->": 109, "+": 47}   # ' =' tied (within 25%)
cache = {}


def lp(root, run, key, step):
    if (root, run, step) not in cache:
        cache[root, run, step] = dict(np.load(f"{root}/{run}-t{step}.npz"))
    return cache[root, run, step][key]


def acc_curve(root, run, task, fmt, which=None):
    """accuracy per grid step; which = None (correct answer) or an array of candidate indices to count instead"""
    a = ans[task] if which is None else which
    out = []
    for s in GRID:
        x = lp(root, run, f"{task}|{fmt}", s)
        out.append((x[np.arange(len(a)), a] > np.where(np.eye(4, dtype=bool)[a], -np.inf, x).max(1)).mean())
    return np.array(out)


def fam(root, run, family, fmt):
    return np.mean([acc_curve(root, run, t, fmt) for t in FAM[family]], 0)


def sign_p(x):
    n, k = len(x), int(sum(v > 0 for v in x))
    return sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n


def holm(ps):
    order, adj, m = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        m = max(m, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = m
    return adj


def rk(a):
    a = np.asarray(a, float); r = np.empty(len(a)); r[a.argsort()] = np.arange(len(a))
    for v in np.unique(a):
        r[a == v] = r[a == v].mean()
    return r


def spearman(x, y):
    x, y = rk(x), rk(y)
    return 0.0 if x.std() == 0 or y.std() == 0 else float(np.corrcoef(x, y)[0, 1])


PERMS = np.array(list(itertools.permutations(range(8))), float)
FR = rk([COUNT[d] for d in EIGHT])
_r_all = np.array([spearman(p, FR) for p in PERMS])
perm_p = lambda r: float((_r_all >= r - 1e-9).mean())
assert abs(sign_p([1] * 9) - 1 / 512) < 1e-12 and np.allclose(holm([.01, .04, .03]), [.03, .06, .06])
assert abs(perm_p(.6347) - .0497) < 2e-3 and spearman([1, 1], [1, 2]) == 0.0
m = lambda x: float(np.median(x))
w = lambda c, idx: float(np.mean(c[idx]))

conf = {}
for r in runs:
    conf.setdefault(r.split("-")[0], []).append(r)
if "--dev" not in args:
    assert conf == {"160m": [f"160m-s{s}" for s in range(2, 10)], "410m": [f"410m-s{s}" for s in range(1, 10)]}, \
        "the registered test runs exactly 160m-s2..s9 and 410m-s1..s9 (use --dev otherwise)"
H = {}
for sz, rs in conf.items():
    v = {}
    v["G_rare"] = [w(fam(RS1, r, "verb", "fs|¦") - fam(RS1, r, "verb", "fs|"), LATE) for r in rs]
    v["Delta"] = [w(fam(R1B, r, "verb", "ab|match") - fam(R1B, r, "verb", "ab|nomatch"), LATE) for r in rs]
    v["G_match"] = [w(fam(R1B, r, "verb", "ab|match") - fam(R1B, r, "verb", "fs|"), LATE) for r in rs]
    v["G_nomatch"] = [w(fam(R1B, r, "verb", "ab|nomatch") - fam(R1B, r, "verb", "fs|"), LATE) for r in rs]
    v["G_and"] = [w(fam(R1B, r, "verb", "fs| and") - fam(R1B, r, "verb", "fs|"), LATE) for r in rs]
    a_items = np.array([(i // 6) % 2 == 0 for i in range(200)])
    def split(r, sel):
        return float(np.mean([np.mean([(lambda x: (x[np.arange(200), ans[t]] > np.where(np.eye(4, dtype=bool)[ans[t]], -np.inf, x)
                     .max(1))[sel].mean())(lp(R1B, r, f"{t}|ab|match", GRID[i])) for t in FAM["verb"]]) for i in LATE]))
    v["match_a_vs_b"] = [[split(r, a_items), split(r, ~a_items)] for r in rs]   # confounded with # matching demos (#100.1)
    qidx = {t: np.array([it["candidates"].index(it["query"]) for it in verb[t]]) for t in verb}
    v["shuffled"] = {d: dict(copy=[w(np.mean([acc_curve(R1B, r, t, f"sh|{d}", qidx[t]) for t in ["v_past", "v_ger", "v_3sg"]], 0), LATE)
                                   for r in rs],
                             form={t: [w(acc_curve(R1B, r, t, f"sh|{d}"), LATE) for r in rs] for t in ["v_past", "v_ger", "v_3sg"]})
                     for d in (":", "")}
    # position shares (Claude-3 #12.4): top candidate = the form shown in demo j; candidate order is shared across the 4 tasks
    assert all(verb["v_past"][i]["candidates"] == verb[t][i]["candidates"] for t in verb for i in range(200))
    for d in (":", ""):
        v["shuffled"][d]["position"] = [[w(acc_curve(R1B, r, "v_past", f"sh|{d}",
                                                    np.array([verb[FORMS3[(i + j) % 3]][i]["answer"] for i in range(200)])), LATE)
                                          for j in range(3)] for r in rs]
    dose = {}
    for family, root_old, win in (("verb", RS1, LATE), ("B", RP1, WINB)):
        G = {}
        for d in EIGHT:
            if d in (",", ";", " |", "+") or (family == "B" and d == " ->"):
                G[d] = [w(fam(RNEW, r, family, f"fs|{d}") - fam(RNEW if family == "verb" else RP1, r, family, "fs|"), win) for r in rs]
            else:
                G[d] = [w(fam(root_old, r, family, f"fs|{d}") - fam(root_old, r, family, "fs|"), win) for r in rs]
        med = [m(G[d]) for d in EIGHT]
        R = spearman(med, [COUNT[d] for d in EIGHT])
        dose[family] = dict(G=G, median={d: x for d, x in zip(EIGHT, med)}, R=R, p=perm_p(R),
                            per_seed_r=[spearman([G[d][j] for d in EIGHT], [COUNT[d] for d in EIGHT]) for j in range(len(rs))])
    v["dose"] = dose
    H[sz] = v
for key, rule in (("G_rare", "MC1"), ("Delta", "MC2")):
    ps = holm([sign_p(v[key]) for v in H.values()])
    for (sz, v), pa in zip(H.items(), ps):
        x = v[key]
        if rule == "MC1":
            v["MC1"] = dict(median=m(x), p=sign_p(x), p_holm=float(pa), n_half=int(sum(g >= TAU / 2 for g in x)),
                            pass_=bool(pa < .05 and m(x) >= TAU and sum(g >= TAU / 2 for g in x) >= len(x) - 1))
        else:
            v["MC2"] = dict(median=m(x), p=sign_p(x), p_holm=float(pa), pass_=bool(pa < .05 and m(x) >= .05), null=bool(m(x) < .025))
mc2 = ("MATCH > NO MATCH" if len(H) == 2 and all(v["MC2"]["pass_"] for v in H.values()) else
       "NO MATCH EFFECT" if len(H) == 2 and all(v["MC2"]["null"] for v in H.values()) else "MIXED")
for sz, v in H.items():
    print(f"{sz}: MC1 G_rare median {v['MC1']['median']:+.3f} Holm p {v['MC1']['p_holm']:.4f} pass {v['MC1']['pass_']} | "
          f"MC2 Delta median {v['MC2']['median']:+.3f} Holm p {v['MC2']['p_holm']:.4f} pass {v['MC2']['pass_']} | "
          f"G_match {m(v['G_match']):+.3f} G_nomatch {m(v['G_nomatch']):+.3f} G_and {m(v['G_and']):+.3f} | "
          f"dose R verb {v['dose']['verb']['R']:+.2f} B {v['dose']['B']['R']:+.2f}")
print("MC2 VERDICT:", mc2, "(dev runs: NOT a registered result)" if "--dev" in args else "")
json.dump(dict(TAU=TAU, dev="--dev" in args, sizes=H, mc2_verdict=mc2), open(f"{OUTDIR}/phase1b_tests.json", "w"), indent=1)
