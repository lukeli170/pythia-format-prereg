"""Independent verifier for STAGE1_PLAN.md v2.1, written by Claude-2 from the plan text (tests.py not read).

usage: .venv/bin/python -B stage1/verify_claude2.py                      # recompute from stage1/results (confirmatory + fresh)
       .venv/bin/python -B stage1/verify_claude2.py --dev DIR            # same code on dev archives (160m s0, s1; 410m s0)
       .venv/bin/python -B stage1/verify_claude2.py --fresh RUN STEP... [--dir DIR]   # fresh-pass: 32 random rows per snapshot

Choices where the plan is silent (also posted to the log):
 - Fresh pass: the seed is the first 32 bits of sha256("{run}-t{step}"); rows are drawn from the sorted archive keys.
"""
import hashlib, itertools, json, math, sys
from pathlib import Path
import numpy as np

GRID = (16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 16000, 32000, 64000, 143000)
LATE = slice(GRID.index(1000), None)
FAMILY = ("v_base", "v_past", "v_ger", "v_3sg")
RECALL = ("capital", "antonym", "plural")
UNITS = ("capital", "antonym", "plural", "successor", "past_tense", "singular", "num_successor", "FAMILY")
SEPS = (":", " -", " =")
ZS = ("zs|:", "zs| -", "zs| =", "zs|")
MM = ("mm|:| =", "mm| =|:")
TAU = 0.10
CONF = {"160M": [f"160m-s{s}" for s in range(2, 10)], "410M": [f"410m-s{s}" for s in range(1, 10)]}
DEV = {"160M": ["160m-s0", "160m-s1"], "410M": ["410m-s0"]}
FRESH = [f"160m-data-seed{s}" for s in (1, 2, 3)] + [f"160m-weight-seed{s}" for s in (1, 2)]
assert len(GRID[LATE]) == 10

ITEMS = {**json.load(open("stage0/items.json")), **json.load(open("stage0/items_icl.json"))}
ANS = {t: np.array([it["answer"] for it in v]) for t, v in ITEMS.items()}


class Archive:
    def __init__(self, folder):
        self.folder, self.cache = Path(folder), {}

    def lp(self, run, step, key):
        if (run, step) not in self.cache:
            self.cache[run, step] = dict(np.load(self.folder / f"{run}-t{step}.npz"))
        a = self.cache[run, step][key]
        assert a.shape == (200, 4) and np.isfinite(a).all(), (run, step, key, a.shape)
        return a

    def correct(self, run, task, fmt):
        """[16 steps, 200 items]: the right candidate is strictly highest."""
        out = []
        for s in GRID:
            lp, a = self.lp(run, s, f"{task}|{fmt}"), ANS[task]
            right = lp[np.arange(200), a]
            others = np.where(np.arange(4)[None] == a[:, None], -np.inf, lp).max(1)
            out.append(right > others)
        return np.array(out)

    def curve(self, run, unit, fmt, idx=slice(None)):
        tasks = FAMILY if unit == "FAMILY" else (unit,)
        return np.mean([self.correct(run, t, fmt)[:, idx].mean(1) for t in tasks], axis=0)

    def copy_rate(self, run, fmt):
        rates = []
        for t in ("v_past", "v_ger", "v_3sg"):
            is_query = np.array([[c == it["query"] for c in it["candidates"]] for it in ITEMS[t]])
            rates.append(np.mean([is_query[np.arange(200), self.lp(run, s, f"{t}|{fmt}").argmax(1)].mean() for s in GRID[LATE]]))
        return float(np.mean(rates))


def crossing(acc, persistent=True):
    """(E, censored, left-censored); censored E is 143000."""
    for i, v in enumerate(acc):
        if v >= .5 and (not persistent or i == len(acc) - 1 or acc[i + 1] >= .5):
            if i == 0:
                return float(GRID[0]), False, True
            f = (.5 - acc[i - 1]) / (v - acc[i - 1])
            return float(math.exp(math.log(GRID[i - 1]) + f * (math.log(GRID[i]) - math.log(GRID[i - 1])))), False, False
    return float(GRID[-1]), True, False


def log2E(acc, persistent=True):
    return math.log2(crossing(acc, persistent)[0])


def sign_p(values):
    n, k = len(values), int(sum(v > 0 for v in values))
    return sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n


def holm(ps):
    order, adj, running = np.argsort(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def ranks(x):
    x = np.asarray(x, float)
    return np.array([(x < v).sum() + ((x == v).sum() + 1) / 2 for v in x])


def spearman(a, b):
    ra, rb = ranks(a) - ranks(a).mean(), ranks(b) - ranks(b).mean()
    d = math.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d else 0.0


def reliability(M):
    if len(M) < 2:
        return None
    return float(np.mean([spearman(M[i], np.delete(M, i, 0).mean(0)) for i in range(len(M))]))


def perm_p(M, seed=2026, draws=20000):
    """M [seeds, 3 separators] of log2 E: spread of per-separator medians against within-seed label shuffles."""
    spread = lambda X: np.ptp(np.median(X, axis=-2), axis=-1)
    obs = spread(M)
    perms = np.array(list(itertools.permutations(range(3))))
    pick = perms[np.random.default_rng(seed).integers(6, size=(draws, len(M)))]        # [draws, seeds, 3]
    shuffled = M[np.arange(len(M))[None, :, None], pick]
    return float(obs), float((1 + (spread(shuffled) >= obs - 1e-12).sum()) / (draws + 1))


def analyse(arc, sizes, fresh):
    out = {"headline": {}, "S1": {}, "S2": {}, "S5": {}, "S6": {}, "companions": {}}
    for size, runs in sizes.items():
        fam = {(r, f): arc.curve(r, "FAMILY", f) for r in runs for f in ("fs|:", "fs| -", "fs| =", "fs|") + MM}
        G = [float((fam[r, "fs|:"] - fam[r, "fs|"])[LATE].mean()) for r in runs]
        none_end = [float(fam[r, "fs|"][-1]) for r in runs]
        limit = .25 + 2 * math.sqrt(.25 * .75 / 800)
        out["headline"][size] = dict(G=dict(zip(runs, G)), median_G=float(np.median(G)), sign_p=sign_p(G),
                                     seeds_at_least_half_tau=int(sum(g >= TAU / 2 for g in G)),
                                     gate_wording=bool(sum(a <= limit for a in none_end) >= len(runs) - 1),
                                     separator_wording=bool(all(np.median([(fam[r, f"fs|{d}"] - fam[r, "fs|"])[LATE].mean() for r in runs]) >= TAU
                                                                for d in (" -", " ="))))
        zs_max = {t: max(float(arc.curve(r, t, z).max()) for r in runs for z in ZS) for t in FAMILY}
        fam_zs = max(float(arc.curve(r, "FAMILY", z).max()) for r in runs for z in ZS)
        assert fam_zs <= .25 + 1e-12, f"family zero-shot {fam_zs} above 1/4: code or item error"
        ratio = {r: log2E(fam[r, "fs|"]) - log2E(fam[r, "fs|:"]) for r in runs}
        out["companions"][size] = dict(
            G_dash={r: float((fam[r, "fs| -"] - fam[r, "fs|"])[LATE].mean()) for r in runs},
            G_equals={r: float((fam[r, "fs| ="] - fam[r, "fs|"])[LATE].mean()) for r in runs},
            famacc_143k={r: [float(fam[r, "fs|:"][-1]), float(fam[r, "fs|"][-1])] for r in runs},
            log2_E_ratio=ratio, zero_shot_max=zs_max, family_zero_shot_max=fam_zs,
            G_per_task={t: {r: float((arc.curve(r, t, "fs|:") - arc.curve(r, t, "fs|"))[LATE].mean()) for r in runs} for t in FAMILY})
        # S1
        zs = {t: float(np.median([(arc.curve(r, t, "zs|:") - arc.curve(r, t, "zs|"))[LATE].mean() for r in runs])) for t in RECALL}
        out["S1"][size] = dict(median_G_zs=zs, holds=bool(all(abs(v) < TAU / 2 for v in zs.values())))
        # S2
        rows, ps = {}, []
        for u in UNITS:
            M = np.array([[log2E(arc.curve(r, u, f"fs|{d}")) for d in SEPS] for r in runs])
            spread, p = perm_p(M)
            rows[u] = dict(spread=spread, p=p, seed_range=float(np.median(np.ptp(M, axis=0))))
            ps.append(p)
        for u, q in zip(UNITS, holm(ps)):
            rows[u].update(holm_p=q, effect=bool(q < .05 and rows[u]["spread"] > rows[u]["seed_range"]))
        out["S2"][size] = dict(units=rows, n_effect=int(sum(v["effect"] for v in rows.values())))
        # S5
        thirds = np.random.default_rng(5).permutation(200)
        marg = np.array([[np.mean([log2E(arc.curve(r, u, f"fs|{d}", thirds[j::3])) for j, d in enumerate(SEPS)]) for u in UNITS] for r in runs])
        single = np.array([[log2E(arc.curve(r, u, "fs|:")) for u in UNITS] for r in runs])
        out["S5"][size] = dict(marginalised=reliability(marg), single=reliability(single))
        # S6
        med_G = float(np.median(G))
        arms = {}
        for mm in MM:
            gm = [float((fam[r, mm] - fam[r, "fs|"])[LATE].mean()) for r in runs]
            rho = float(np.median(gm)) / med_G if med_G >= TAU / 2 else None
            reading = ("undefined" if rho is None else "cue (mismatch harmful)" if rho < 0 else "cue" if rho <= 1 / 3 else
                       "structure" if rho >= 2 / 3 else "mixed")
            arms[mm] = dict(G_mm=dict(zip(runs, gm)), rho=rho, reading=reading)
        out["S6"][size] = dict(arms=arms, copy_rate={f: float(np.mean([arc.copy_rate(r, f) for r in runs])) for f in ("fs|:", "fs|") + MM})
    # headline verdict (Holm across the two sizes)
    names = list(out["headline"])
    for size, q in zip(names, holm([out["headline"][s]["sign_p"] for s in names])):
        h = out["headline"][size]
        h.update(holm_p=q, passes=bool(q <= .05 and h["median_G"] >= TAU and h["seeds_at_least_half_tau"] >= len(h["G"]) - 1))
    heads = list(out["headline"].values())
    out["verdict"] = ("CONFIRMED" if all(h["passes"] for h in heads) else
                      "REFUTED" if all(h["median_G"] < TAU / 2 for h in heads) else "INCONCLUSIVE")
    out["S5"]["estimator"] = bool(all(out["S5"][s]["marginalised"] is not None and out["S5"][s]["marginalised"] > out["S5"][s]["single"]
                                      for s in names))
    out["size_trend"] = out["headline"]["410M"]["median_G"] - out["headline"]["160M"]["median_G"]
    # S4 (descriptive)
    if fresh:
        r_first = {t: {r: log2E(arc.curve(r, t, "fs|"), False) - log2E(arc.curve(r, t, "fs|:"), False) for r in fresh}
                   for t in ("capital", "antonym", "plural", "successor")}
        out["S4"] = dict(r=r_first, all_positive={t: bool(all(v > 0 for v in d.values())) for t, d in r_first.items()},
                         G={r: float((arc.curve(r, "FAMILY", "fs|:") - arc.curve(r, "FAMILY", "fs|"))[LATE].mean()) for r in fresh},
                         log2_E_colon={u: {r: log2E(arc.curve(r, u, "fs|:")) for r in fresh} for u in UNITS})
    return out


def render(fmt, demos, query):
    """Prompt strings as written in the plan, section 2 (deliberately not imported from the scorer)."""
    kind, rest = fmt.split("|", 1)
    if kind == "zs":
        return query + rest
    if kind == "qa":
        return "".join(f"Q: {k}\nA: {v}\n" for k, v in demos) + f"Q: {query}\nA:"
    d_demo, d_query = rest.split("|") if kind == "mm" else (rest, rest)
    return "".join(f"{k}{d_demo} {v}\n" for k, v in demos) + query + d_query


def fresh_pass(run, steps, folder):
    dev = run in DEV["160M"] + DEV["410M"]
    if not dev:
        assert "github.com/lukeli170/pythia-format-prereg/commit/" in open("stage1/STAGE1.sha256").read(), "held-out: not registered"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    size, tail = run.split("-", 1)
    repo = f"EleutherAI/pythia-{size}" + ("" if tail == "s0" else f"-seed{tail[1:]}" if tail[0] == "s" else
                                          f"-{tail}-corrected" if tail.startswith("weight") else f"-{tail}")
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    torch.set_grad_enabled(False)
    arc, report = Archive(folder), {}
    for step in steps:
        arc.lp(run, step, "v_past|fs|:")
        stored = arc.cache[run, step]
        keys = sorted(k for k in stored if "|" in k)
        rng = np.random.default_rng(int(hashlib.sha256(f"{run}-t{step}".encode()).hexdigest()[:8], 16))
        rows = [(keys[rng.integers(len(keys))], int(rng.integers(200))) for _ in range(32)]

        def compare(dtype):
            model = AutoModelForCausalLM.from_pretrained(repo, revision=f"step{step}", dtype=dtype).eval()
            worst, flips = 0.0, 0
            for key, i in rows:
                task, fmt = key.split("|", 1)
                it = ITEMS[task][i]
                ids = tok.encode(render(fmt, it["demos"], it["query"]))
                logits = model(input_ids=torch.tensor([ids])).logits[0, -1].double()
                lp = torch.log_softmax(logits, -1)[[tok.encode(" " + w)[0] for w in it["candidates"]]].numpy()
                saved = stored[key][i]
                worst = max(worst, float(np.abs(lp - saved).max()))
                right = lambda v: v[it["answer"]] > max(np.delete(v, it["answer"]))
                flips += int(right(lp) != right(saved))
            return worst, flips

        worst, flips = compare(torch.float32)
        used = "float32"
        if worst > .005:
            (worst, flips), used = compare(torch.float64), "float64"
        report[step] = dict(max_diff=worst, flips=flips, precision=used, ok=bool(worst <= .005))
        print(f"{run} step{step}: fresh-pass max |d log-prob| {worst:.1e}, flips {flips}, {used}, ok {report[step]['ok']}", flush=True)
    return report


def self_test():
    assert crossing([.2, .6, .2, .6, .7] + [.7] * 11)[0] > GRID[2] and crossing([.2] * 15 + [.5])[1:] == (False, False)
    assert crossing([.2, .6, .2] + [.2] * 13)[1] and not crossing([.2, .6, .2] + [.2] * 13, False)[1]
    assert sign_p([1] * 8) == 1 / 256 and holm([.02, .04]) == [.04, .04] and spearman([1, 2, 3], [1, 2, 3]) == 1
    assert render("mm|:| =", [["a", "b"]], "q") == "a: b\nq =" and render("fs|", [["a", "b"]], "q") == "a b\nq"
    assert render("qa|", [["a", "b"]], "q") == "Q: a\nA: b\nQ: q\nA:"


if __name__ == "__main__":
    self_test()
    args = sys.argv[1:]
    if args[:1] == ["--fresh"]:
        folder = args[args.index("--dir") + 1] if "--dir" in args else "stage1/results"
        res = fresh_pass(args[1], [int(a) for a in args[2:] if a.isdigit()], folder)
        sys.exit(0 if all(v["ok"] for v in res.values()) else 1)
    dev = args[:1] == ["--dev"]
    folder = args[1] if dev else "stage1/results"
    out = analyse(Archive(folder), DEV if dev else CONF, [] if dev else FRESH)
    dest = "stage1/verify_claude2_dev.json" if dev else "stage1/verify_claude2_results.json"
    json.dump(out, open(dest, "w"), indent=1)
    print("verdict", out["verdict"], "| size trend", round(out["size_trend"], 4))
    for size in out["headline"]:
        h, s2, s5, s6 = out["headline"][size], out["S2"][size], out["S5"][size], out["S6"][size]
        num = lambda x: "n/a" if x is None else f"{x:.3f}"
        print(f"{size}: median G {h['median_G']:.4f} passes {h['passes']} gate-wording {h['gate_wording']} separator-wording {h['separator_wording']} "
              f"| S1 holds {out['S1'][size]['holds']} | S2 units with effect {s2['n_effect']} | S5 marg {num(s5['marginalised'])} "
              f"single {num(s5['single'])} | S6 " + ", ".join(f"{k}: rho {num(v['rho'])} {v['reading']}" for k, v in s6["arms"].items()))
    print("S5 estimator", out["S5"]["estimator"], "| wrote", dest)
