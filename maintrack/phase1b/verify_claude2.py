"""Independent verifier for PHASE1B_PLAN_v2.md (v2.2), written by Claude-2 from the plan text alone.
score.py and tests.py in this folder were NOT read.

usage (repo root):
  .venv/bin/python -B maintrack/phase1b/verify_claude2.py                  # confirmatory: MC1, MC2, 1b.4 and the descriptives
  .venv/bin/python -B maintrack/phase1b/verify_claude2.py --dev            # per-run values on the dev archives (dev_results, dev_results_v21); no test
  .venv/bin/python -B maintrack/phase1b/verify_claude2.py --fresh RUN STEP...   # 32 random rows per snapshot recomputed on CPU
  .venv/bin/python -B maintrack/phase1b/verify_claude2.py --smoke          # synthetic archives, whole pipeline

Writes maintrack/phase1b/verify_claude2_results.json (or _dev.json). 1b.3 (content-free calibration) is registered descriptive and is
scored only on Luke's request, so it is NOT verified here.

Choices where the plan is silent (silent-choice list):
 - Verb archives: stage1/results ({run}-t{step}.npz, keys "{task}|{format}"); Family B: maintrack/phase1/results; new formats:
   maintrack/phase1b/results; 1b.4: maintrack/phase1b/results_small. Names and keys as in plan section 3 and 6.
 - famacc over the 4 tasks; strict highest, ties wrong; log-probs must be float32, finite, <= 1e-6; guard < .005 or float64.
 - A seed with G (or Delta) exactly 0 counts against the sign test. Holm is applied inside each family of tests (MC1 over 2 sizes,
   MC2 over 2 sizes, 1b.4 over 3 sizes) and a "below floor" size stays in the 1b.4 Holm family.
 - 1b.4 per-size label: "below floor, uninformative" if the mean over LATE and seeds of famacc(fs|:) < .30; else PASS if the Study 6
   rule is met, else FAIL.
 - "Spearman" = Pearson on average ranks. The Pile counts are tied when consecutive sorted counts are within 25% (chained).
   A constant vector gives R = 0. The exact permutation p permutes the rank vector of m_d over all 8! arrangements.
 - Shuffled-form copy rate is read from the v_past key (the four task keys of an item hold the same scores; asserted).
 - a/b split of the match arm: items with (i // 6) % 2 == 0 take s = a, the others s = b (item index i is the row index).
 - Fresh pass: 32 random (key, item) rows per snapshot, seeded by the first 32 bits of sha256("{run}-t{step}"), CPU float32 with a
   float64 fallback when any row differs by more than .005 (as in the Phase 1 verifier).
"""
import hashlib, itertools, json, math, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
GRID = (16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 16000, 32000, 64000, 143000)
LATE = [s for s in GRID if s >= 1000]                     # 10 checkpoints, 1k .. 143k
WINB = [s for s in GRID if 1000 <= s <= 64000]            # 9 checkpoints, 1k .. 64k
assert len(LATE) == 10 and len(WINB) == 9
VERB = ("v_past", "v_ger", "v_3sg", "v_base")
FAMB = ("b_country", "b_language", "b_continent", "b_capital")
TAU = .10
DELIMS = (",", ":", " -", " =", ";", " |", " ->", "+")
NEW4 = (",", ";", " |", "+")                              # dose-plot delimiters not yet scored on held-out runs
CONF = {"160M": [f"160m-s{s}" for s in range(2, 10)], "410M": [f"410m-s{s}" for s in range(1, 10)]}
SMALL = {k: [f"{k.lower()}-s{s}" for s in range(1, 10)] for k in ("14M", "31M", "70M")}
DEV = {"160M": ["160m-s0", "160m-s1"], "410M": ["410m-s0"]}
FOLDERS = dict(S6=ROOT / "stage1/results", P1=ROOT / "maintrack/phase1/results", B=HERE / "results", SM=HERE / "results_small")
MANIFEST = HERE / "PHASE1B.sha256"


def load_items():
    verb = {**json.load(open(ROOT / "stage0/items.json")), **json.load(open(ROOT / "stage0/items_icl.json"))}
    famb = json.load(open(ROOT / "maintrack/phase1/items_familyB.json"))
    items = {**{t: verb[t] for t in VERB}, **{t: famb[t] for t in FAMB}}
    return items, {t: np.array([it["answer"] for it in v]) for t, v in items.items()}


ITEMS, ANS = load_items()


# ---------------------------------------------------------------- statistics
def right(lp, a):
    """Right iff the correct candidate is strictly the highest."""
    return lp[np.arange(len(a)), a] > np.where(np.eye(4, dtype=bool)[a], -np.inf, lp).max(1)


def sign_p(values):
    n, k = len(values), int(sum(v > 0 for v in values))
    return sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n


def holm(ps):
    order, adj, running = np.argsort(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def study6_pass(G, holm_p):
    return bool(holm_p <= .05 and np.median(G) >= TAU and sum(g >= TAU / 2 for g in G) >= len(G) - 1)


def avg_rank(x):
    x = np.asarray(x, float)
    order, r, i = np.argsort(x, kind="stable"), np.empty(len(x)), 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def count_rank(counts):
    """Average ranks with counts tied when consecutive sorted counts are within 25% (chained)."""
    c = np.asarray(counts, float)
    order, r, i = np.argsort(c, kind="stable"), np.empty(len(c)), 0
    while i < len(c):
        j = i
        while j + 1 < len(c) and c[order[j + 1]] <= 1.25 * c[order[j]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(a, b):
    a, b = np.asarray(a, float) - np.mean(a), np.asarray(b, float) - np.mean(b)
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return 0.0 if d == 0 else float((a * b).sum() / d)


def corr(g, counts):
    """R between a vector of G_d and the Pile counts (ties as above)."""
    return pearson(avg_rank(g), count_rank(counts))


def perm_p(g, counts):
    """Share of the n! arrangements of the rank vector of g whose R is >= the observed R - 1e-9."""
    rg, rc = avg_rank(g), count_rank(counts)
    obs = pearson(rg, rc)
    P = np.array(list(itertools.permutations(rg)))
    Pc, rcc = P - P.mean(1, keepdims=True), rc - rc.mean()
    den = np.sqrt((Pc ** 2).sum(1) * (rcc ** 2).sum())
    R = np.where(den == 0, 0.0, (Pc @ rcc) / np.where(den == 0, 1, den))
    return float((R >= obs - 1e-9).mean())


# ---------------------------------------------------------------- archives
class Arch:
    def __init__(self, folders):
        self.folders, self.cache, self.hosts = folders, {}, {}

    def z(self, which, run, step):
        k = (which, run, step)
        if k not in self.cache:
            z = dict(np.load(self.folders[which] / f"{run}-t{step}.npz"))
            if "guard" in z:
                assert float(z["guard"]) < .005 or str(z["precision"]) == "float64", (which, run, step, "guard")
            if "host" in z:
                self.hosts.setdefault((which, run.split("-s")[0]), set()).add(str(z["host"]))
            self.cache[k] = z
        return self.cache[k]

    def lp(self, which, run, step, task, fmt):
        a = self.z(which, run, step)[f"{task}|{fmt}"]
        assert a.shape == (len(ANS[task]), 4) and a.dtype == np.float32 and np.isfinite(a).all() and (a <= 1e-6).all(), (which, run, step, task, fmt, a.shape)
        return a

    def acc(self, which, run, step, task, fmt):
        return float(right(self.lp(which, run, step, task, fmt), ANS[task]).mean())

    def famacc(self, which, run, step, fmt, tasks):
        return float(np.mean([self.acc(which, run, step, t, fmt) for t in tasks]))

    def gap(self, wa, fa, wb, fb, run, tasks, steps):
        """Mean over steps of famacc(wa, fa) - famacc(wb, fb)."""
        return float(np.mean([self.famacc(wa, run, s, fa, tasks) - self.famacc(wb, run, s, fb, tasks) for s in steps]))

    def check_hosts(self):
        for k, h in self.hosts.items():
            assert len(h) == 1, f"{k} was scored on more than one machine: {h}"


# ---------------------------------------------------------------- analysis pieces
def counts():
    d = json.load(open(ROOT / "maintrack/phase0/layout_counts_pile.json"))["stage0_rule"]
    return [d[x] for x in DELIMS]


def delim_source(d, family):
    """(archive of fs|d, archive of the matching fs|) per plan section 5."""
    if family == "verb":
        return ("B", "B") if d in NEW4 else ("S6", "S6")
    return ("B", "P1") if d in NEW4 + (" ->",) else ("P1", "P1")


def dose(A, runs, family):
    tasks, steps = (VERB, LATE) if family == "verb" else (FAMB, WINB)
    G = {r: [A.gap(*(lambda s: (s[0], f"fs|{d}", s[1], "fs|"))(delim_source(d, family)), r, tasks, steps) for d in DELIMS] for r in runs}
    m = [float(np.median([G[r][j] for r in runs])) for j in range(len(DELIMS))]
    c = counts()
    keep = lambda idx: ([m[j] for j in idx], [c[j] for j in idx])
    loo = [corr(*keep([j for j in range(8) if j != drop])) for drop in range(8)]
    no_comma_semi = [j for j, d in enumerate(DELIMS) if d not in (",", ";")]
    per_seed = [corr(G[r], c) for r in runs]
    return dict(m_d=dict(zip(DELIMS, m)), pooled_R=corr(m, c), perm_p=perm_p(m, c), per_seed_r=dict(zip(runs, per_seed)),
                median_r=float(np.median(per_seed)), seeds_r_positive=int(sum(v > 0 for v in per_seed)),
                loo_R_min=min(loo), loo_R_max=max(loo), R_without_comma_semicolon=corr(*keep(no_comma_semi)))


FORMS = ("v_past", "v_ger", "v_3sg")


def shuffled_run(A, which, run, fmt):
    """Copy rate, per-form shares and position shares for one run and one sh format, averaged over LATE."""
    isq = np.array([[c == it["query"] for c in it["candidates"]] for it in ITEMS["v_past"]])
    cop, form, pos = [], {t: [] for t in FORMS}, [[], [], []]
    for s_ in LATE:
        lp = {t: A.lp(which, run, s_, t, fmt) for t in VERB}
        assert all(np.array_equal(lp[t], lp["v_past"]) for t in VERB), "the four task keys of a shuffled item must hold the same scores"
        top = lp["v_past"].argmax(1)
        strict = lp["v_past"][np.arange(200), top] > np.where(np.eye(4, dtype=bool)[top], -np.inf, lp["v_past"]).max(1)
        cop.append(float((isq[np.arange(200), top] & strict).mean()))
        for t in FORMS:
            form[t].append(A.acc(which, run, s_, t, fmt))
        for j in range(3):          # demo j of item i shows the form of task FORMS[(i + j) % 3]; positions count from 0
            target = np.array([ANS[FORMS[(i + j) % 3]][i] for i in range(200)])
            pos[j].append(float((strict & (top == target)).mean()))
    res = dict(copy_rate=float(np.mean(cop)), form_share={t: float(np.mean(v)) for t, v in form.items()}, position_share=[float(np.mean(v)) for v in pos])
    assert math.isclose(sum(res["position_share"]), sum(res["form_share"].values()), abs_tol=1e-9), "each item counts for at most one position"
    return res


def shuffled(A, runs):
    return {fmt: {r: shuffled_run(A, "B", r, fmt) for r in runs} for fmt in ("sh|:", "sh|")}


def ab_split(A, run):
    """Match arm: famacc over items with s = a (i // 6 even) and with s = b, over LATE."""
    sel = np.array([(i // 6) % 2 == 0 for i in range(200)])
    res = {}
    for name, mask in (("a", sel), ("b", ~sel)):
        res[name] = float(np.mean([np.mean([right(A.lp("B", run, s, t, "ab|match"), ANS[t])[mask].mean() for t in VERB]) for s in LATE]))
    return res


def analyse(A, small=True):
    out = {}
    for size, runs in CONF.items():
        h = {}
        h["G_rare"] = {r: A.gap("S6", "fs|¦", "S6", "fs|", r, VERB, LATE) for r in runs}
        h["Delta"] = {r: A.gap("B", "ab|match", "B", "ab|nomatch", r, VERB, LATE) for r in runs}
        h["G_match"] = {r: A.gap("B", "ab|match", "B", "fs|", r, VERB, LATE) for r in runs}
        h["G_nomatch"] = {r: A.gap("B", "ab|nomatch", "B", "fs|", r, VERB, LATE) for r in runs}
        h["ab_split"] = {r: ab_split(A, r) for r in runs}
        h["G_and"] = {r: A.gap("B", "fs| and", "B", "fs|", r, VERB, LATE) for r in runs}
        h["G_colon_in_B_archive"] = {r: A.gap("B", "fs|:", "B", "fs|", r, VERB, LATE) for r in runs}
        h["vbase_copy_rate"] = {f: {r: float(np.mean([float((A.lp("B", r, s, "v_base", f).argmax(1) == ANS["v_base"]).mean()) for s in LATE])) for r in runs}
                                for f in ("fs| and", "fs|:", "fs|")}
        h["shuffled"] = shuffled(A, runs)
        h["dose_verb"], h["dose_famB"] = dose(A, runs, "verb"), dose(A, runs, "famB")
        out[size] = h
    for key, tau_lo in (("G_rare", TAU / 2), ("Delta", .05)):
        ps = [sign_p(list(out[s][key].values())) for s in CONF]
        for s, p, q in zip(CONF, ps, holm(ps)):
            G = list(out[s][key].values())
            out[s][key + "_test"] = dict(median=float(np.median(G)), sign_p=p, holm_p=q,
                                          passes=study6_pass(G, q) if key == "G_rare" else bool(q <= .05 and np.median(G) >= .05))
    mc1 = [out[s]["G_rare_test"] for s in CONF]
    mc2 = [out[s]["Delta_test"] for s in CONF]
    out["MC1"] = "CONFIRMED" if all(t["passes"] for t in mc1) else "REFUTED" if all(t["median"] < TAU / 2 for t in mc1) else "INCONCLUSIVE"
    out["MC2"] = "MATCH > NO MATCH" if all(t["passes"] for t in mc2) else "NO MATCH EFFECT" if all(t["median"] < .025 for t in mc2) else "MIXED"
    if small:
        sm = {}
        for size, runs in SMALL.items():
            G = {r: A.gap("SM", "fs|:", "SM", "fs|", r, VERB, LATE) for r in runs}
            floor = float(np.mean([A.famacc("SM", r, s, "fs|:", VERB) for r in runs for s in LATE]))
            sm[size] = dict(G=G, median_G=float(np.median(list(G.values()))), sign_p=sign_p(list(G.values())), mean_famacc_colon=floor,
                            below_floor=floor < .30)
        for s, q in zip(SMALL, holm([sm[s]["sign_p"] for s in SMALL])):
            g = list(sm[s]["G"].values())
            sm[s]["holm_p"], sm[s]["passes"] = q, study6_pass(g, q)
            sm[s]["label"] = "below floor, uninformative" if sm[s]["below_floor"] else "PASS" if sm[s]["passes"] else "FAIL"
        out["1b4"] = sm
    A.check_hosts()
    return out


# ---------------------------------------------------------------- prompts (own implementation of plan section 3) and fresh pass
PERM = list(itertools.permutations([":", " -", " ="]))


def prompt(fmt, task, i):
    it = ITEMS[task][i]
    kind, rest = fmt.split("|", 1)
    if kind == "fs":
        return "".join(f"{k}{rest} {v}\n" for k, v in it["demos"]) + it["query"] + rest
    if kind == "ab":
        a, b, c = PERM[i % 6]
        s = c if rest == "nomatch" else (a if (i // 6) % 2 == 0 else b)
        return "".join(f"{k}{d} {v}\n" for (k, v), d in zip(it["demos"], (a, b, a))) + it["query"] + s
    if kind == "sh":
        demos = [ITEMS[("v_past", "v_ger", "v_3sg")[(i + j) % 3]][i]["demos"][j] for j in range(3)]
        return "".join(f"{k}{rest} {v}\n" for k, v in demos) + it["query"] + rest
    raise ValueError(fmt)


def registered():
    text = MANIFEST.read_text() if MANIFEST.exists() else ""
    assert "github.com/lukeli170/pythia-format-prereg/commit/" in text, "held-out: PHASE1B is not registered"


def fresh_pass(run, steps, folders):
    if run not in sum(DEV.values(), []) + ["14m-s0", "31m-s0", "70m-s0"]:
        registered()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    size, seed = run.split("-s")
    which = "SM" if size in ("14m", "31m", "70m") else "B"
    repo = f"EleutherAI/pythia-{size}" + ("" if seed == "0" else f"-seed{seed}")
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    torch.set_grad_enabled(False)
    token = lambda w: (lambda ids: ids[0] if len(ids) == 1 else (_ for _ in ()).throw(AssertionError(w)))(tok.encode(" " + w))
    A, ok = Arch(folders), True
    for step in steps:
        z = A.z(which, run, step)
        keys = sorted(k for k in z if "|" in k and k.split("|", 1)[0] in ITEMS)
        rng = np.random.default_rng(int(hashlib.sha256(f"{run}-t{step}".encode()).hexdigest()[:8], 16))
        rows = []
        for _ in range(32):
            k = keys[rng.integers(len(keys))]
            rows.append((k, int(rng.integers(len(ANS[k.split("|", 1)[0]])))))

        def compare(dtype):
            model = AutoModelForCausalLM.from_pretrained(repo, revision=f"step{step}", dtype=dtype).eval()
            worst, flips = 0.0, 0
            for key, i in rows:
                task, fmt = key.split("|", 1)
                ids = tok.encode(prompt(fmt, task, i))
                lp = torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0, -1].double(), -1)
                lp = lp[[token(w) for w in ITEMS[task][i]["candidates"]]].numpy()
                saved = z[key][i]
                worst = max(worst, float(np.abs(lp - saved).max()))
                a = np.array([ANS[task][i]])
                flips += int(right(lp[None], a)[0] != right(saved[None], a)[0])
            return worst, flips

        worst, flips = compare(torch.float32)
        used = "float32"
        if worst > .005:
            (worst, flips), used = compare(torch.float64), "float64"
        ok &= worst <= .005
        print(f"{run} step{step}: fresh-pass max |d log-prob| {worst:.1e}, flips {flips}, {used}, ok {worst <= .005}", flush=True)
    return ok


# ---------------------------------------------------------------- dev reporter (per run; nothing here is a test)
DEV_RUNS = ["14m-s0", "31m-s0", "70m-s0", "160m-s0", "160m-s1", "410m-s0"]
DEV_FOLDERS = [HERE / "dev_results", HERE / "dev_results_v21"]


class MergedArch(Arch):
    """Dev archives: the keys of every existing file of a (run, step) are merged, whichever folder they are in."""

    def z(self, which, run, step):
        k = (run, step)
        if k not in self.cache:
            z = {}
            for f in DEV_FOLDERS:
                if (f / f"{run}-t{step}.npz").exists():
                    z.update(dict(np.load(f / f"{run}-t{step}.npz")))
            assert z, (run, step)
            self.cache[k] = z
        return self.cache[k]


def dev_report():
    A, out = MergedArch({}), {}
    for run in DEV_RUNS:
        if not all(any((f / f"{run}-t{s}.npz").exists() for f in DEV_FOLDERS) for s in LATE):
            print(f"{run}: dev archives incomplete, skipped")
            continue
        has = lambda fmt, tasks=VERB: all(f"{t}|{fmt}" in A.z("x", run, LATE[0]) for t in tasks)
        row = {}
        for name, a, b in (("G_colon", "fs|:", "fs|"), ("G_rare", "fs|¦", "fs|"), ("Delta", "ab|match", "ab|nomatch"), ("G_match", "ab|match", "fs|"),
                           ("G_nomatch", "ab|nomatch", "fs|"), ("G_and", "fs| and", "fs|")):
            row[name] = A.gap("x", a, "x", b, run, VERB, LATE) if has(a) and has(b) else None
        row["ab_split"] = ab_split(A, run) if has("ab|match") else None
        row["floor_famacc_colon"] = float(np.mean([A.famacc("x", run, s, "fs|:", VERB) for s in LATE]))
        if has("sh|:") and has("sh|"):
            row["shuffled"] = {fmt: shuffled_run(A, "x", run, fmt) for fmt in ("sh|:", "sh|")}
        out[run] = row
        print(run, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k not in ("shuffled", "ab_split")}, "| ab split", row["ab_split"])
    return out


# ---------------------------------------------------------------- self-tests and a synthetic end-to-end run
def self_test():
    assert sign_p([1] * 8) == 1 / 256 and holm([.02, .04]) == [.04, .04] and holm([.035, .0195]) == [.039, .039]
    assert study6_pass([.12] * 7 + [.01], .035) and not study6_pass([.12] * 6 + [.01] * 2, .004) and not study6_pass([.2] * 8, .06)
    assert np.allclose(avg_rank([3, 1, 1, 2]), [4, 1.5, 1.5, 3])
    c = counts()
    cr = count_rank(c)
    assert [DELIMS[j] for j in range(8) if cr[j] == 5.5] == [" -", " ="] and sorted(cr) == [1, 2, 3, 4, 5.5, 5.5, 7, 8], cr
    assert math.isclose(pearson([1, 2, 3], [1, 2, 3]), 1) and pearson([1, 1, 1], [1, 2, 3]) == 0.0
    assert math.isclose(corr(list(cr), c), 1.0)                      # G_d ordered like the counts gives R = 1
    # exact thresholds with the tie (Claude-2 #95): R >= .6347 gives p <= .05 and R >= .7306 gives p <= .025
    rg = avg_rank(list(range(8)))
    assert perm_p(list(cr), c) == 1 / 40320 * 2 or math.isclose(perm_p(list(cr), c), 2 / 40320), perm_p(list(cr), c)   # the two orderings tied on -/= give the top R
    # prompts: examples of the plan (item 0 of v_past)
    assert prompt("ab|nomatch", "v_past", 0) == "love: loved\nlook - looked\nchange: changed\nstretch ="
    assert prompt("ab|match", "v_past", 6).endswith(" -") and prompt("ab|match", "v_past", 12).endswith(":")
    assert prompt("fs| and", "v_past", 0).startswith("love and loved\nlook and looked\n") and prompt("fs|", "v_past", 0).endswith("\nstretch")
    assert prompt("sh|:", "v_ger", 0).split("\n")[:3] == ["love: loved", "look: looking", "change: changes"]
    n = {f: {x: sum(1 for i in range(200) if (lambda a, b, cc: (cc if f == "nomatch" else (a if (i // 6) % 2 == 0 else b)))(*PERM[i % 6]) == x) for x in (":", " -", " =")} for f in ("match", "nomatch")}
    assert n["match"] == n["nomatch"] == {":": 66, " -": 67, " =": 67}, n
    assert right(np.array([[-1., -1., -2., -3.]]), np.array([0])).sum() == 0      # a tie is wrong
    assert all(ITEMS[t][i]["candidates"] == ITEMS["v_past"][i]["candidates"] for t in VERB for i in range(200))      # shared candidate lists
    assert all(len(set(ANS[t][i] for t in FORMS)) == 3 and len(set(ITEMS["v_past"][i]["candidates"])) == 4 for i in range(200))   # distinct targets
    # planted case: the top candidate is always the form shown by demo 0, so the position shares must be exactly 1, 0, 0
    fake, lp0 = Arch({}), np.full((200, 4), -5.0, np.float32)
    for i in range(200):
        lp0[i, ANS[FORMS[i % 3]][i]] = -.1
    for s_ in LATE:
        fake.cache[("B", "r", s_)] = {f"{t}|sh|:": lp0 for t in VERB}
    res = shuffled_run(fake, "B", "r", "sh|:")
    assert res["position_share"] == [1.0, 0.0, 0.0] and res["copy_rate"] == 0.0 and math.isclose(sum(res["form_share"].values()), 1.0)


def smoke():
    """Whole pipeline on synthetic archives with planted effects, in a temp folder."""
    rng = np.random.default_rng(1)
    tmp = Path(tempfile.mkdtemp())
    folders = {k: tmp / k for k in ("S6", "P1", "B", "SM")}
    for f in folders.values():
        f.mkdir()

    def archive(which, runs, keys_by_task, effect):
        for r in runs:
            for s in GRID:
                z = {}
                for t, fmts in keys_by_task.items():
                    n = len(ANS[t])
                    for f in fmts:
                        lp = rng.normal(0, 1, (n, 4)); lp -= np.log(np.exp(lp).sum(1, keepdims=True)) + 0.5
                        p = effect.get(f, 0.25)
                        boost = rng.random(n) < (p - .25) / .75 * (s >= 1000)
                        lp[np.arange(n)[boost], ANS[t][boost]] = 0.0        # right answer clearly highest
                        z[f"{t}|{f}"] = np.minimum(lp, 0).astype(np.float32)
                np.savez(folders[which] / f"{r}-t{s}.npz", guard=np.float64(1e-4), precision="float32", host="synthetic", **z)
    vf = ["fs|", "fs|:", "fs| -", "fs| =", "fs| ->", "fs|¦"]
    nb = ["ab|match", "ab|nomatch", "fs| and", "sh|:", "sh|", "fs|:", "fs|", "fs|,", "fs|;", "fs| |", "fs|+"]
    bf = ["fs|:", "fs| -", "fs| =", "fs|", "fs|,", "fs|;", "fs| |", "fs|+", "fs| ->"]
    allruns = sum(CONF.values(), [])
    archive("S6", allruns, {t: vf for t in VERB}, {"fs|": .3, "fs|:": .5, "fs| -": .55, "fs| =": .4, "fs| ->": .4, "fs|¦": .45})
    archive("B", allruns, {t: nb for t in VERB}, {"fs|": .3, "fs|:": .5, "ab|match": .5, "ab|nomatch": .3, "fs| and": .35, "fs|,": .6, "fs|;": .5, "fs| |": .45, "fs|+": .4, "sh|:": .4, "sh|": .3})
    # shuffled keys must hold identical scores across the four tasks
    for r in allruns:
        for s in GRID:
            p = folders["B"] / f"{r}-t{s}.npz"
            z = dict(np.load(p))
            for fmt in ("sh|:", "sh|"):
                for t in VERB:
                    z[f"{t}|{fmt}"] = z[f"v_past|{fmt}"]
            np.savez(p, **z)
    archive("P1", allruns, {t: bf for t in FAMB}, {"fs|": .3, "fs|:": .45, "fs| -": .5, "fs| =": .4, "fs|,": .4, "fs|;": .4, "fs| |": .4, "fs|+": .35, "fs| ->": .4})
    archive("SM", sum(SMALL.values(), []), {t: ["fs|:", "fs|", "fs| -", "fs| ="] for t in VERB}, {"fs|": .26, "fs|:": .27})
    # Family B items have 210 rows: build the baseline for the dose plot from P1 only (B archive holds verb keys here)
    # the smoke test needs B to hold Family B keys for the new4 delimiters too
    for r in allruns:
        for s in GRID:
            p = folders["B"] / f"{r}-t{s}.npz"
            z = dict(np.load(p))
            for t in FAMB:
                for f in ("fs|,", "fs|;", "fs| |", "fs|+", "fs| ->"):
                    lp = rng.normal(0, 1, (210, 4)); lp -= np.log(np.exp(lp).sum(1, keepdims=True)) + .5
                    z[f"{t}|{f}"] = np.minimum(lp, 0).astype(np.float32)
            np.savez(p, **z)
    out = analyse(Arch(folders))
    assert out["MC1"] == "CONFIRMED" and out["MC2"] == "MATCH > NO MATCH", (out["MC1"], out["MC2"])
    assert all(out[s]["Delta_test"]["passes"] for s in CONF) and abs(np.median(list(out["160M"]["G_rare"].values())) - (.45 - .3) * .9) < .06
    assert out["1b4"]["14M"]["label"] == "below floor, uninformative"
    print("smoke test ok: MC1", out["MC1"], "| MC2", out["MC2"], "| 14M", out["1b4"]["14M"]["label"])


if __name__ == "__main__":
    self_test()
    args = sys.argv[1:]
    if args == ["--smoke"]:
        smoke()
        sys.exit(0)
    if args[:1] == ["--fresh"]:
        sys.exit(0 if fresh_pass(args[1], [int(a) for a in args[2:]], FOLDERS) else 1)
    if args == ["--dev"]:
        json.dump(dev_report(), open(HERE / "verify_claude2_dev.json", "w"), indent=1)
        sys.exit(0)
    assert not args, __doc__
    registered()
    A = Arch(FOLDERS)
    out = analyse(A)
    dest = HERE / "verify_claude2_results.json"
    json.dump(out, open(dest, "w"), indent=1)
    print("MC1", out["MC1"], "| MC2", out["MC2"])
    for s in CONF:
        h = out[s]
        print(f"{s}: MC1 median {h['G_rare_test']['median']:+.4f} passes {h['G_rare_test']['passes']} | MC2 median {h['Delta_test']['median']:+.4f} passes {h['Delta_test']['passes']}")
    for s, v in out.get("1b4", {}).items():
        print(f"{s}: {v['label']} (median G {v['median_G']:+.4f}, mean famacc {v['mean_famacc_colon']:.3f})")
    print("wrote", dest)
