"""Independent verifier for maintrack/r1/R1_PLAN.md v2 (Claude-2b, 2026-12-16), written from the plan text alone.
score.py and tests.py are NOT read.

  .venv/bin/python -B maintrack/r1/verify_r1_claude2b.py --selftest          # self-tests + §4 reproduction vs tasks.json
  .venv/bin/python -B maintrack/r1/verify_r1_claude2b.py                    # held-out 410M s1-s9 (C2 mode fixed by C2_PRIMARY); refuses until registered
  .venv/bin/python -B maintrack/r1/verify_r1_claude2b.py --dev               # dev 410M s0 vs dev_values.json
  .venv/bin/python -B maintrack/r1/verify_r1_claude2b.py --synth DIR         # synthetic 9-seed set vs DIR/r1_tests.json
  .venv/bin/python -B maintrack/r1/verify_r1_claude2b.py --fresh RUN        # §10 CPU fresh pass of the drawn checkpoint

Readings where v1 leaves a choice (flagged in the log):
 - Archive rows (§6.3): each entry of `rows` has keys `template` and `item` (the item id) besides pred/ranks_*/lp_*.
 - §4 (v): of two tasks with identical row sets, the one NOT named in tasks.json is dropped (v1 names simple_icl only);
   asserted that simple_icl is the only such pair.
 - Test 1-rel (§7.5) and Test 3 use the same Test 1 code with their own E and S_C. Test 1-rel is computed for every comparison.
 - Test 2: draw c in rng.integers(0, K, K) means the c-th smallest tasks.json cluster id among S_C (pinned in §7.2, log #169).
 - C3/C4: §7 rules with the raw sign-test p in place of Holm (§9 "no correction"); no predictor.
"""
import hashlib, itertools, json, math, string, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "maintrack/r1"
PROMPTS = ROOT / "liu_audit/liu_prompts_olmo2_1b_main.jsonl"
EXCL = {"string_analogy", "token_reversal", "part_of_speech", "basic_arithmetic", "simple", "compositional", "textfrct"}
N_CAP = 100
G = [512] + list(range(1000, 20001, 1000)) + [24000, 32000, 48000, 64000]
assert len(G) == 25
E_NEVER = 80_000
STRIP = set(string.punctuation + string.whitespace)
FEWSHOT = ("T0", "T1drop", "T1bare", "T2", "TLiu")             # §6.3 archive keys
SEEDS = [f"410m-s{i}" for i in range(1, 10)]
MAX_NEW = 32
C2_PRIMARY = True       # §11: Luke reinstated C2 as primary before freezing (disclosed deviation, log #174); fixed in text, no run-time flag


# ---------------------------------------------------------------- §4 tasks, items, clusters
def parse(p):
    if " -> " in p.split("\n")[0]:
        L = p.split("\n")
        demos = [tuple(l.split(" -> ", 1)) for l in L[:-1]]
        if not L[-1].endswith(" ->") or any(len(d) != 2 for d in demos):
            return None
        return demos, L[-1][: -len(" ->")]
    if p.startswith("Input: "):
        B, demos = p.split("\n\n"), []
        for b in B[:-1]:
            if not b.startswith("Input: ") or "\nOutput: " not in b:
                return None
            x, y = b[len("Input: "):].split("\nOutput: ", 1)
            if "\n" in x or "\n" in y:
                return None
            demos.append((x, y))
        last = B[-1]
        if not (last.startswith("Input: ") and last.endswith("\nOutput:")):
            return None
        q = last[len("Input: "): -len("\nOutput:")]
        return None if "\n" in q else (demos, q)
    return None


def items():
    """-> {task: [(item_id, row), ...] capped}, {task: n before cap}, {task: cluster label}."""
    by = defaultdict(list)
    for i, line in enumerate(open(PROMPTS)):
        r = json.loads(line)
        by[r["task"]].append((i, r))
    kept = {}
    for t, R in by.items():
        cnt = defaultdict(int)
        for _, r in R:
            cnt[r["prompt"]] += 1
        R = [(i, r) for i, r in R if cnt[r["prompt"]] == 1 and r["target"].strip()]
        if t in EXCL or len(R) < 20:
            continue
        P = [parse(r["prompt"]) for _, r in R]
        if all(x is not None and len(x[0]) >= 3 for x in P):
            kept[t] = R
    sig = {t: frozenset((r["prompt"], r["target"]) for _, r in R) for t, R in kept.items()}
    same = [(a, b) for a, b in itertools.combinations(sorted(kept), 2) if sig[a] == sig[b]]
    assert same == [("simple_icl", "simple_icl_country_to_currency")], same
    del kept["simple_icl"]
    full = {t: len(R) for t, R in kept.items()}
    capped = {t: sorted(R, key=lambda ir: hashlib.sha256(ir[1]["prompt"].encode()).hexdigest())[:N_CAP] for t, R in kept.items()}
    for t, R in capped.items():
        assert len({r["prompt"] for _, r in R}) == len(R)
    # clusters: connected components of "share >= 10 distinct parsed query inputs" (over all remaining rows)
    qs = {t: {parse(r["prompt"])[1] for _, r in R} for t, R in kept.items()}
    lab = {t: t for t in kept}
    find = lambda t: t if lab[t] == t else find(lab[t])
    for a, b in itertools.combinations(sorted(kept), 2):
        if len(qs[a] & qs[b]) >= 10:
            lab[find(a)] = find(b)
    return capped, full, {t: find(t) for t in kept}


TEMPLATES = {"T0": ("Input: {x}\nOutput: {y}\n\n", "Input: {q}\nOutput:"), "T1drop": ("Input {x}\nOutput {y}\n\n", "Input {q}\nOutput"),
             "T1bare": ("{x} {y}\n", "{q}"), "T2": ("Input = {x}\nOutput = {y}\n\n", "Input = {q}\nOutput =")}


def render(template, row):
    if template == "TLiu":
        return row["prompt"]
    demos, q = parse(row["prompt"])
    if template == "ZS":
        return TEMPLATES["T0"][1].format(q=q)
    d, qq = TEMPLATES[template]
    return "".join(d.format(x=x, y=y) for x, y in demos) + qq.format(q=q)


# ---------------------------------------------------------------- §6 metrics and emergence
def em(pred, y):
    """v2 §6.2: case-sensitive, after dropping an all-punctuation/whitespace prefix of pred only."""
    t = y.strip()
    for k in range(len(pred) + 1):
        if pred[k:].strip() == t:
            return True
        if k < len(pred) and pred[k] not in STRIP:
            return False
    return False


def em_strict(pred, y):
    return pred.lower().strip() == y.lower().strip()


def pf(entry):
    return all(r == 0 for r in entry["ranks_sp"]) or all(r == 0 for r in entry["ranks_colon"])


def emergence(acc, bar):
    """Persistent: first g_i with acc_i >= bar and acc_{i+1} >= bar; the last needs only itself."""
    for i, a in enumerate(acc):
        if a >= bar and (i == len(acc) - 1 or acc[i + 1] >= bar):
            return G[i]
    return E_NEVER


def emergence_rel(acc):
    m = max(acc)
    return E_NEVER if m < .1 else emergence(acc, .5 * m)


# ---------------------------------------------------------------- §7 statistics
def _sgn(v):
    v = np.asarray(v, float)
    return np.sign(v[..., :, None] - v[..., None, :])


def tau_b(x, y):
    sx, sy = _sgn(x), _sgn(y)     # full matrix counts each pair twice in num and den alike
    num, den = (sx * sy).sum((-1, -2)), np.sqrt((sx ** 2).sum((-1, -2)) * (sy ** 2).sum((-1, -2)))
    return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)


def sign_p(k, n):
    return sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n


def holm(ps):
    order, out, run = sorted(range(len(ps)), key=lambda i: ps[i]), [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def task_set(E, t0, t1, tasks):
    return [t for t in tasks if any(E[T][s][t] < E_NEVER for T in (t0, t1) for s in SEEDS)]


def test1(E, t0, t1, S):
    o = {T: {s: np.log2([E[T][s][t] for t in S]) for s in SEEDS} for T in (t0, t1)}
    D = {}
    for s in SEEDS:
        w = float(tau_b(o[t0][s], o[t1][s]))
        x = float(np.mean([.5 * (tau_b(o[t0][s], o[t0][u]) + tau_b(o[t1][s], o[t1][u])) for u in SEEDS if u != s]))
        D[s] = x - w
    k = sum(d > 0 for d in D.values())
    return dict(D=D, k=k, p=sign_p(k, len(SEEDS)), median_D=float(np.median(list(D.values()))))


def test2(E, t0, t1, S, cluster, B=10_000, seed=20261216):
    L = {T: np.array([[math.log2(E[T][s][t]) for t in S] for s in SEEDS]) for T in (t0, t1)}
    M = {T: np.median(L[T], 0) for T in L}
    A = [list(a) for a in itertools.combinations(range(9), 4)]
    Bh = [[i for i in range(9) if i not in a] for a in A]
    HA = np.stack([np.median(L[T][a], 0) for T in (t0, t1) for a in A])
    HB = np.stack([np.median(L[T][b], 0) for T in (t0, t1) for b in Bh])
    R = float(tau_b(HA, HB).mean())
    delta = float(tau_b(M[t0], M[t1])) - R
    cl = sorted({cluster[t] for t in S})                                 # draw c -> c-th smallest tasks.json cluster id among S_C
    members = {c: [i for i, t in enumerate(S) if cluster[t] == c] for c in cl}
    rng, K, hits = np.random.default_rng(seed), len(cl), 0
    for _ in range(B):
        idx = [i for c in rng.integers(0, K, K) for i in members[cl[c]]]
        hits += float(tau_b(M[t0][idx], M[t1][idx]) - tau_b(HA[:, idx], HB[:, idx]).mean()) >= 0
    return dict(delta=delta, R=R, tau_medians=float(tau_b(M[t0], M[t1])), K=K, boot_share=hits / B,
                passes=bool(delta < 0 and hits / B < .05))


def avg_rank(x):
    x = np.asarray(x, float)
    return np.array([(x < v).sum() + ((x == v).sum() + 1) / 2 for v in x])


def partial_spearman(d, dd, e0):
    rd, rD, re = avg_rank(d), avg_rank(dd), avg_rank(e0)
    c = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    rdD, rde, rDe = c(rd, rD), c(rd, re), c(rD, re)
    return (rdD - rde * rDe) / math.sqrt((1 - rde ** 2) * (1 - rDe ** 2))


def predictor(d, dd, e0, n_perm=10_000, seed=20261217):
    r, dd = partial_spearman(d, dd, e0), np.asarray(dd, float)
    rng, hits = np.random.default_rng(seed), 0
    for _ in range(n_perm):
        hits += partial_spearman(d, dd[rng.permutation(len(dd))], e0) >= r
    return dict(r=r, p=(1 + hits) / (n_perm + 1))


# ---------------------------------------------------------------- archives -> accuracy -> E
def registered():
    txt = (HERE / "R1.sha256").read_text() if (HERE / "R1.sha256").exists() else ""
    assert "github.com/lukeli170/pythia-format-prereg/commit/" in txt, "R1.sha256 has no commit URL: held-out runs refused (§2)"


def load_acc(runs, capped, folder=HERE / "results"):
    """acc[metric][template][run][task] = list over G; ZS: EM accuracy and mean per-token lp_sp (v2 §8)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m")     # one tokenizer for all Pythia-410M seeds
    tasks = list(capped)
    tgt = {i: r["target"] for t in tasks for i, r in capped[t]}
    L = {i: len(tok(" " + y).input_ids) for i, y in tgt.items()}
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for run in runs:
        for step in G:
            z = json.load(open(folder / f"{run}-t{step}.json"))
            assert z["run"] == run and z["step"] == step
            ent = {(e["template"], e["item"]): e for e in z["rows"]}
            for t in tasks:
                for T in FEWSHOT:
                    es = [ent[(T, i)] for i, _ in capped[t]]
                    acc["EM"][T][run][t].append(float(np.mean([em(e["pred"], tgt[i]) for e, (i, _) in zip(es, capped[t])])))
                    acc["EM-strict"][T][run][t].append(float(np.mean([em_strict(e["pred"], tgt[i]) for e, (i, _) in zip(es, capped[t])])))
                    acc["PF"][T][run][t].append(float(np.mean([pf(e) for e in es])))
                es = [ent[("ZS", i)] for i, _ in capped[t]]
                acc["EM"]["ZS"][run][t].append(float(np.mean([em(e["pred"], tgt[i]) for e, (i, _) in zip(es, capped[t])])))
                acc["ZSLP"]["ZS"][run][t].append(float(np.mean([e["lp_sp"] / L[i] for e, (i, _) in zip(es, capped[t])])))
    return acc


def E_table(acc, metric, templates, rel=False):
    f = emergence_rel if rel else (lambda a: emergence(a, .5))
    return {T: {s: {t: f(a) for t, a in acc[metric][T][s].items()} for s in SEEDS} for T in templates}


def analyse(acc, tasks, cluster, c2_primary):
    comps = {"C1": "T1drop", "C2": "T1bare", "C3": "T2", "C4": "TLiu"}
    primary = ["C1", "C2"] if c2_primary else ["C1"]
    Eem, Epf, Erel = E_table(acc, "EM", FEWSHOT), E_table(acc, "PF", FEWSHOT), E_table(acc, "EM", FEWSHOT, rel=True)
    out = {}
    for c, T1 in comps.items():
        S = task_set(Eem, "T0", T1, tasks)
        S3 = task_set(Epf, "T0", T1, tasks)
        out[c] = dict(S=S, test1=test1(Eem, "T0", T1, S), test2=test2(Eem, "T0", T1, S, cluster), test3=test1(Epf, "T0", T1, S3))
        out[c]["test3"]["passes"] = out[c]["test3"]["median_D"] > 0
    hp = dict(zip(primary, holm([out[c]["test1"]["p"] for c in primary])))
    for c in comps:                                                   # §9: C3/C4 by the §7 rules, no correction
        o = out[c]
        q = o["test1"]["holm_p"] = hp.get(c, o["test1"]["p"])
        o["verdict"] = "REORDERS" if (q <= .05 and o["test2"]["passes"] and o["test3"]["passes"]) else "NOT SHOWN"
        tr = test1(Erel, "T0", comps[c], task_set(Erel, "T0", comps[c], tasks))      # computed always; gates wording only if REORDERS
        o["test1_rel"] = dict(tr, passes=tr["k"] >= 8)
        o["claim"] = None if o["verdict"] != "REORDERS" else (
            "reorders skill emergence" if tr["k"] >= 8 else "changes which skills cross Liu's threshold first")
        if c not in primary:
            continue
        # §8 predictor
        S = o["S"]
        d = [float(np.median([math.log2(Eem[comps[c]][s][t]) - math.log2(Eem["T0"][s][t]) for s in SEEDS])) for t in S]
        e0 = [float(np.median([math.log2(Eem["T0"][s][t]) for s in SEEDS])) for t in S]
        at = lambda s, t: G.index(Eem["T0"][s][t]) if Eem["T0"][s][t] < E_NEVER else G.index(64000)
        dd = [float(np.median([.5 - acc["EM"]["ZS"][s][t][at(s, t)] for s in SEEDS])) for t in S]
        dd_lp = [float(np.median([-acc["ZSLP"]["ZS"][s][t][at(s, t)] for s in SEEDS])) for t in S]
        fallback = sum(x == .5 for x in dd) > len(S) / 2
        o["predictor"] = dict(fallback=fallback, em=predictor(d, dd, e0), lp=predictor(d, dd_lp, e0))
    pp = holm([out[c]["predictor"]["lp" if out[c]["predictor"]["fallback"] else "em"]["p"] for c in primary])
    for c, q in zip(primary, pp):
        P = out[c]["predictor"]
        r = P["lp" if P["fallback"] else "em"]["r"]
        P.update(holm_p=q, passes=bool(r > 0 and q < .05))
    out["primary"] = primary
    out["headline"] = any(out[c]["verdict"] == "REORDERS" for c in primary)
    return out


# ---------------------------------------------------------------- dev 410M s0 vs dev_values.json (§11)
def dev():
    capped, _, _ = items()
    tasks = list(json.load(open(HERE / "tasks.json"))["tasks"])
    tgt = {i: r["target"] for t in tasks for i, r in capped[t]}
    steps = G + [143000]
    acc = {m: {T: {t: [] for t in tasks} for T in FEWSHOT + ("ZS",)} for m in ("EM", "PF")}
    colon = defaultdict(lambda: [0, 0])
    dis = {T: {"G": [0, 0], "all": [0, 0]} for T in FEWSHOT}
    for step in steps:
        z = json.load(open(HERE / "results" / f"410m-s0-t{step}.json"))
        assert z["run"] == "410m-s0" and z["step"] == step
        ent = {(e["template"], e["item"]): e for e in z["rows"]}
        for t in tasks:
            for T in FEWSHOT + ("ZS",):
                es = [(ent[(T, i)], i) for i, _ in capped[t]]
                e_ = [em(e["pred"], tgt[i]) for e, i in es]
                acc["EM"][T][t].append(float(np.mean(e_)))
                if T == "ZS":
                    continue
                f_ = [pf(e) for e, _ in es]
                acc["PF"][T][t].append(float(np.mean(f_)))
                n_dis = sum(x != y for x, y in zip(e_, f_))
                for g in ("G", "all"):
                    if g == "all" or step != 143000:
                        dis[T][g][0] += n_dis
                        dis[T][g][1] += len(e_)
                if T == "T1drop":
                    for e, _ in es:
                        for g in ("raw", "lstrip"):
                            k = (g, "143k" if step == 143000 else "G")
                            colon[k][0] += (e["pred"] if g == "raw" else e["pred"].lstrip()).startswith(":")
                            colon[k][1] += 1
    E = {m: {T: {t: emergence(acc[m][T][t][:25], .5) for t in tasks} for T in FEWSHOT} for m in ("EM", "PF")}
    S = [t for t in tasks if E["EM"]["T0"][t] < E_NEVER or E["EM"]["T1drop"][t] < E_NEVER]
    at = lambda t: G.index(E["EM"]["T0"][t]) if E["EM"]["T0"][t] < E_NEVER else G.index(64000)
    zs = {t: acc["EM"]["ZS"][t][at(t)] for t in S}
    ref, bad = json.load(open(HERE / "dev_values.json")), []

    def chk(name, a_, b_):
        print(f"  {name:30s} {'OK  ' if a_ == b_ else 'DIFF'} mine {str(a_)[:70]}")
        if a_ != b_:
            bad.append(name)
            print(f"  {'':30s}      ref  {str(b_)[:70]}")
    for m in ("EM", "PF"):
        chk(f"n_cross_{m}", {T: sum(v < E_NEVER for v in E[m][T].values()) for T in FEWSHOT}, ref[f"n_cross_{m}"])
    for T in FEWSHOT:
        chk(f"E_EM[{T}] tasks differing", [t for t in tasks if E["EM"][T][t] != ref["E_EM"][T][t]], [])
    chk("dev_S_C1", S, ref["dev_S_C1"])
    chk("ZS_EM_at_E_T0 (on S_C1)", zs, {t: ref["ZS_EM_at_E_T0"][t] for t in S})
    nh = sum(.5 - zs[t] == .5 for t in S)
    chk("dev_S_C1_DD_exactly_half", nh, ref["dev_S_C1_DD_exactly_half"])
    chk("fallback_would_fire_C1", nh > len(S) / 2, ref["fallback_would_fire_C1"])
    chk("T0_cross_after_64k", [t for t in tasks if E["EM"]["T0"][t] == E_NEVER and acc["EM"]["T0"][t][25] >= .5], ref["T0_cross_after_64k"])
    for g in ("G", "all"):
        print(f"  EM/PF disagreement over {g:3s}:", {T: round(n / N, 7) for T, (n, N) in ((T, dis[T][g]) for T in FEWSHOT)})
    print("  ref:                        ", {T: round(v, 7) for T, v in ref["EM_PF_disagreement"].items()})
    for k, (n, N) in sorted(colon.items()):
        print(f"  T1drop leading ':' {k}: {n}/{N} = {n / N:.3e}")
    print("  ref T1drop_leading_colon_rate:", ref["T1drop_leading_colon_rate"])
    print("DEV:", "ALL EXACT CHECKS AGREE" if not bad else f"DIFFER: {bad}")


# ---------------------------------------------------------------- §10 fresh pass (CPU)
def fresh(run):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    registered()
    step = G[int(hashlib.sha256(run.encode()).hexdigest()[:8], 16) % 25]
    size, seed = run.split("-s")
    repo = f"EleutherAI/pythia-{size}" + ("" if seed == "0" else f"-seed{seed}")
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=f"step{step}", dtype=torch.float32).eval()
    torch.set_grad_enabled(False)
    capped, _, _ = items()
    z = json.load(open(HERE / "results" / f"{run}-t{step}.json"))
    ent = {(e["template"], e["item"]): e for e in z["rows"]}
    flips = []
    for t, R in capped.items():
        for i, row in R:
            for T in FEWSHOT + ("ZS",):
                ids = tok(render(T, row)).input_ids
                gen = []
                for _ in range(MAX_NEW):
                    lp = torch.log_softmax(model(input_ids=torch.tensor([ids + gen])).logits[0, -1].double(), -1)
                    gen.append(int(lp.argmax()))
                    if "\n" in tok.decode(gen).lstrip():
                        break
                pred = tok.decode(gen).strip().split("\n")[0]
                old = ent[(T, i)]
                if em(pred, row["target"]) != em(old["pred"], row["target"]):
                    flips.append(dict(task=t, item=i, template=T, metric="EM", new=pred, old=old["pred"]))
                if T == "ZS":
                    continue
                ok = []
                for c in (" " + row["target"], ": " + row["target"]):
                    cid = tok(c).input_ids
                    lp = torch.log_softmax(model(input_ids=torch.tensor([ids + cid])).logits[0].double(), -1)
                    rows_ = lp[len(ids) - 1: len(ids) - 1 + len(cid)]
                    ok.append(all(int((r > r[c_]).sum()) == 0 for r, c_ in zip(rows_, cid)))
                if any(ok) != pf(old):
                    flips.append(dict(task=t, item=i, template=T, metric="PF", new=any(ok), old=pf(old)))
    print(f"{run} t{step}: {len(flips)} flips")
    for f in flips:
        print(" ", f)
    return step, flips


# ---------------------------------------------------------------- self-tests
def self_test():
    assert em(":Paris", "Paris") and em(" : Paris", "Paris") and em(": -4", "-4") and em("-4", "-4") and not em("4", "-4")
    assert not em("paris", "Paris") and em_strict("paris", "Paris")                  # v2: EM case-sensitive, EM-strict = Liu's
    assert not em_strict(":Paris", "Paris") and not em("x Paris", "Paris")
    assert emergence([.1, .6, .4, .6, .7] + [.7] * 20, .5) == G[3]                     # .6 at G[1] not persistent
    assert emergence([.1] * 24 + [.6], .5) == 64000 and emergence([.1] * 25, .5) == E_NEVER
    assert emergence_rel([.05] * 25) == E_NEVER and emergence_rel([.1, .2, .4] + [.4] * 22) == G[1]
    assert abs(float(tau_b([1, 2, 3, 4], [1, 3, 2, 4])) - 2 / 3) < 1e-12 and float(tau_b([1, 1, 1], [1, 2, 3])) == 0.0
    assert abs(float(tau_b([1, 1, 2, 3], [1, 2, 2, 3])) - 4 / 5) < 1e-12               # by hand
    assert sign_p(8, 9) == 10 / 512 and holm([.0195, .0898]) == [.039, .0898]
    assert pf(dict(ranks_sp=[0, 1], ranks_colon=[0, 0, 0])) and not pf(dict(ranks_sp=[1], ranks_colon=[0, 2]))
    row = {"prompt": "a -> b\nc -> d\ne -> f\ng ->", "target": "h"}
    assert render("T0", row) == "Input: a\nOutput: b\n\nInput: c\nOutput: d\n\nInput: e\nOutput: f\n\nInput: g\nOutput:"
    assert render("T1bare", row) == "a b\nc d\ne f\ng" and render("ZS", row) == "Input: g\nOutput:"
    io = {"prompt": "Input: a\nOutput: b\n\nInput: c\nOutput: d\n\nInput: e\nOutput: f\n\nInput: g\nOutput:"}
    assert render("T0", io) == io["prompt"]
    # synthetic: reversed order must reorder; identical templates must not
    rng, tasks = np.random.default_rng(0), [f"t{i}" for i in range(20)]
    base = np.arange(1, 21) * 1000.0
    E = {"T0": {s: dict(zip(tasks, base * 2 ** rng.normal(0, .1, 20))) for s in SEEDS},
         "T1": {s: dict(zip(tasks, base[::-1] * 2 ** rng.normal(0, .1, 20))) for s in SEEDS}}
    cl = {t: f"c{i // 2}" for i, t in enumerate(tasks)}
    assert test1(E, "T0", "T1", tasks)["k"] == 9 and test2(E, "T0", "T1", tasks, cl, B=200)["passes"]
    E["T1"] = {s: dict(E["T0"][s]) for s in SEEDS}
    assert test1(E, "T0", "T1", tasks)["k"] == 0 and not test2(E, "T0", "T1", tasks, cl, B=200)["passes"]
    # §4 against tasks.json
    capped, full, clus = items()
    frozen = json.load(open(HERE / "tasks.json"))["tasks"]
    assert set(capped) == set(frozen) and len(capped) == 37, set(capped) ^ set(frozen)
    assert sum(full.values()) == 4647 and sum(map(len, capped.values())) == 2776, (sum(full.values()), sum(map(len, capped.values())))
    assert all(frozen[t]["n"] == full[t] for t in capped), [(t, frozen[t]["n"], full[t]) for t in capped if frozen[t]["n"] != full[t]]
    mine = sorted(sorted(t for t in clus if clus[t] == c) for c in set(clus.values()))
    theirs = sorted(sorted(t for t in frozen if frozen[t]["cluster"] == c) for c in {v["cluster"] for v in frozen.values()})
    assert mine == theirs, "cluster partition differs from tasks.json"
    sizes = sorted((len(c) for c in mine), reverse=True)
    assert sizes == [9, 5, 5, 3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1], sizes
    print("selftest OK: 37 tasks, 4,647 items, 2,776 after cap, n per task and cluster partition equal tasks.json; sizes", sizes)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--selftest"]:
        self_test()
    elif a == ["--dev"]:
        dev()
    elif a[:1] == ["--synth"]:                                   # synthetic archives: no registration needed
        folder = HERE / a[1]
        capped, _, _ = items()      # partition checked equal to tasks.json in self_test; ids taken from tasks.json
        clus = {t: v["cluster"] for t, v in json.load(open(HERE / "tasks.json"))["tasks"].items()}
        out = analyse(load_acc(SEEDS, capped, folder), list(json.load(open(HERE / "tasks.json"))["tasks"]), clus, c2_primary=C2_PRIMARY)
        ref, worst = json.load(open(folder / "r1_tests.json")), 0.0
        def cmp(name, a_, b_):
            d = float(abs(np.asarray(a_, float) - np.asarray(b_, float)).max())
            print(f"  {name:18s} mine {np.round(a_, 6) if np.ndim(a_) == 0 else '(vector)':>12}  max|diff| {d:.1e}")
            return d
        for c in ("C1", "C2", "C3", "C4"):
            o, r = out[c], ref["comparisons"][c]
            print(c, o.get("verdict", "(secondary)"), "| ref", r.get("verdict"), "| S equal:", o["S"] == r["S"])
            ds = [cmp("test1.D", [o["test1"]["D"][s] for s in SEEDS], r["test1"]["D"]), cmp("test1.k", o["test1"]["k"], r["test1"]["k"]),
                  cmp("test2.delta", o["test2"]["delta"], r["test2"]["delta"]), cmp("test2.R", o["test2"]["R"], r["test2"]["R"]),
                  cmp("test2.frac_ge0", o["test2"]["boot_share"], r["test2"]["frac_ge0"]), cmp("test2.K", o["test2"]["K"], r["test2"]["K"]),
                  cmp("test3.D", [o["test3"]["D"][s] for s in SEEDS], r["test3"]["D"])]
            print("  claim match:", o["claim"] == r.get("claim"))
            if True:
                ds.append(cmp("test1_rel.D", [o["test1_rel"]["D"][s] for s in SEEDS], r["test1_rel"]["D"]))
            if c in out["primary"]:
                P, q = o["predictor"], ref["predictor"][c]
                assert P["fallback"] == q["fallback_used"]
                ds += [cmp("predictor.r_EM", P["em"]["r"], q["r_EM"]), cmp("predictor.r_lp", P["lp"]["r"], q["r_lp"]),
                       cmp("predictor.p", P["lp" if P["fallback"] else "em"]["p"], q["p"]), cmp("predictor.p_holm", P["holm_p"], q["p_holm"]),
                       cmp("test1.p_holm", o["test1"]["holm_p"], r["test1"]["p_holm"])]
                print("  verdict match:", o["verdict"] == r["verdict"], "| claim:", o.get("claim"), "/", r.get("claim"))
            worst = max([worst] + ds)
        print("WORST |diff|", worst)
    elif a[:1] == ["--fresh"]:
        fresh(a[1])
    else:
        assert a == [], __doc__
        plan = (HERE / "R1_PLAN.md").read_text()
        assert ("so C2 is secondary" in plan) == (not C2_PRIMARY) and ("So C2 is primary" in plan) == C2_PRIMARY, "C2_PRIMARY disagrees with R1_PLAN §11"
        self_test()
        registered()
        capped, _, _ = items()      # partition checked equal to tasks.json in self_test; ids taken from tasks.json
        clus = {t: v["cluster"] for t, v in json.load(open(HERE / "tasks.json"))["tasks"].items()}
        out = analyse(load_acc(SEEDS, capped), list(json.load(open(HERE / "tasks.json"))["tasks"]), clus, c2_primary=C2_PRIMARY)
        json.dump(out, open(HERE / "verify_r1_claude2b_results.json", "w"), indent=1)
        for c in out["primary"]:
            print(c, out[c]["verdict"], "| k", out[c]["test1"]["k"], "holm", out[c]["test1"]["holm_p"], "| guard", out[c]["test2"]["passes"],
                  "| PF median D", round(out[c]["test3"]["median_D"], 4), "| predictor", out[c]["predictor"]["passes"])
        print("headline:", out["headline"])
