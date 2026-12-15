"""Independent verifier for PHASE1_PLAN.md, written by Claude-2 from the plan text (tests.py and score.py not read).

usage: .venv/bin/python -B maintrack/phase1/verify_claude2.py                 # confirmatory runs, from maintrack/phase1/results
       .venv/bin/python -B maintrack/phase1/verify_claude2.py --dev           # same code on the dev runs (160m s0, s1; 410m s0)
       .venv/bin/python -B maintrack/phase1/verify_claude2.py --fresh RUN STEP...      # 32 random rows per snapshot on CPU

Choices where the plan is silent:
 - Archive names ({run}-t{step}.npz) and keys (task|format) are as in the dev archives.
 - A seed with G exactly 0 counts against the sign test.
 - "Crossing step" is interpolated linearly in log step, as in Stage 1; 143000 if .50 is never held. (Changed before
   registration, after seeing the dev output of tests.py: I had first used the grid step. Descriptive only.)
 - "0-1/3 cue" includes 1/3, as in Stage 1.
 - Fresh pass: the seed is the first 32 bits of sha256("{run}-t{step}"); rows are drawn from the sorted archive keys.
"""
import hashlib, json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
GRID = (16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 16000, 32000, 64000, 143000)
WIN = [i for i, s in enumerate(GRID) if 1000 <= s <= 64000]
TASKS = ("b_country", "b_language", "b_continent", "b_capital")
FS, ZS, MM = ("fs|:", "fs| -", "fs| =", "fs|"), ("zs|:", "zs| -", "zs| =", "zs|"), ("mm|:| -", "mm| -|:")
TAU = .05
CONF = {"160M": [f"160m-s{s}" for s in range(2, 10)], "410M": [f"410m-s{s}" for s in range(1, 10)]}
DEV = {"160M": ["160m-s0", "160m-s1"], "410M": ["410m-s0"]}
ITEMS = json.load(open(HERE / "items_familyB.json"))
ANS = {t: np.array([it["answer"] for it in ITEMS[t]]) for t in TASKS}
MANIFEST = HERE / "PHASE1.sha256"
assert len(WIN) == 9


def registered():
    text = MANIFEST.read_text() if MANIFEST.exists() else ""
    assert "github.com/lukeli170/pythia-format-prereg/commit/" in text, "held-out: not registered"
    assert hashlib.sha256((HERE / "items_familyB.json").read_bytes()).hexdigest() in text, "items differ from the manifest"


def load(run, step, folder):
    z = dict(np.load(folder / f"{run}-t{step}.npz"))
    for t in TASKS:
        for f in FS + ZS + MM:
            a = z[f"{t}|{f}"]
            assert a.shape == (len(ANS[t]), 4) and a.dtype == np.float32 and np.isfinite(a).all() and (a <= 1e-6).all(), (run, step, t, f, a.shape)
    assert float(z["guard"]) < .005 or str(z["precision"]) == "float64", (run, step, "guard")
    return z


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


def passes(G, holm_p):
    return bool(holm_p <= .05 and np.median(G) >= TAU and sum(g >= TAU / 2 for g in G) >= len(G) - 1)


def crossing(acc):
    for i, v in enumerate(acc):
        if v >= .5 and (i + 1 == len(acc) or acc[i + 1] >= .5):
            return float(GRID[0]) if i == 0 else float(GRID[i - 1] * (GRID[i] / GRID[i - 1]) ** ((.5 - acc[i - 1]) / (v - acc[i - 1])))
    return float(GRID[-1])


def analyse(sizes, folder):
    out = {}
    for size, runs in sizes.items():
        acc, prob, hosts = {}, {}, set()      # acc/prob[run, fmt] = [4 tasks, 16 steps]
        for run in runs:
            Z = [load(run, s, folder) for s in GRID]
            hosts |= {str(z["host"]) for z in Z}
            for f in FS + ZS + MM:
                acc[run, f] = np.array([[right(z[f"{t}|{f}"], ANS[t]).mean() for z in Z] for t in TASKS])
                prob[run, f] = np.array([[np.exp(z[f"{t}|{f}"][np.arange(len(ANS[t])), ANS[t]].astype(float)).mean() for z in Z]
                                         for t in TASKS])
        assert len(hosts) == 1, f"{size} was scored on more than one machine: {hosts}"
        zs_max = max(float(acc[r, f].mean(0).max()) for r in runs for f in ZS)
        assert zs_max <= .25 + 1e-12, f"family zero-shot {zs_max} above 1/4: item or scorer error"
        diff = lambda r, f: acc[r, f] - acc[r, "fs|"]                      # [tasks, steps] against no separator
        window = lambda r, f: float(diff(r, f).mean(0)[WIN].mean())
        G = [window(r, "fs|:") for r in runs]
        med = float(np.median(G))
        arms = {}
        for mm in MM:
            gm = [window(r, mm) for r in runs]
            rho = float(np.median(gm)) / med if med >= TAU / 2 else None
            reading = ("undefined" if rho is None else "mismatch harmful" if rho < 0 else "cue" if rho <= 1 / 3 else
                       "structure" if rho >= 2 / 3 else "mixed")
            arms[mm] = dict(G_mm=dict(zip(runs, gm)), rho=rho, reading=reading)
        out[size] = dict(
            G=dict(zip(runs, G)), median_G=med, sign_p=sign_p(G), host=hosts.pop(), family_zero_shot_max=zs_max,
            separator_wording=bool(all(np.median([window(r, f) for r in runs]) >= TAU for f in ("fs| -", "fs| ="))),
            G_dash={r: window(r, "fs| -") for r in runs}, G_equals={r: window(r, "fs| =") for r in runs},
            G_per_task={t: {r: float(diff(r, "fs|:")[j, WIN].mean()) for r in runs} for j, t in enumerate(TASKS)},
            G_143k={r: float(diff(r, "fs|:").mean(0)[-1]) for r in runs},
            G_by_checkpoint={r: diff(r, "fs|:").mean(0)[WIN].tolist() for r in runs},
            G_early={r: float(diff(r, "fs|:").mean(0)[WIN][:4].mean()) for r in runs},      # 1k 2k 3k 4k
            G_late={r: float(diff(r, "fs|:").mean(0)[WIN][4:].mean()) for r in runs},       # 6k 8k 16k 32k 64k
            G_143k_by_format={r: {f: float(diff(r, f).mean(0)[-1]) for f in FS} for r in runs},
            median_143k={k: {f: dict(median_G=float(np.median([diff(r, f).mean(0)[-1] for r in rs])),
                                     median_famacc=float(np.median([acc[r, f].mean(0)[-1] for r in rs]))) for f in FS}
                         for k, rs in dict(all=runs, without_s3_s4=[r for r in runs if r not in ("410m-s3", "410m-s4")]).items()},
            famacc_143k={r: {f: float(acc[r, f].mean(0)[-1]) for f in FS} for r in runs},
            crossing_step={r: {f: crossing(acc[r, f].mean(0)) for f in FS} for r in runs},
            window_prob={r: {f: float(prob[r, f].mean(0)[WIN].mean()) for f in FS + ZS + MM} for r in runs},
            mismatch=arms)
    for size, q in zip(sizes, holm([out[s]["sign_p"] for s in sizes])):
        out[size].update(holm_p=q, passes=passes(list(out[size]["G"].values()), q))
    heads = [out[s] for s in sizes]
    out["verdict"] = ("CONFIRMED" if all(h["passes"] for h in heads) else
                      "REFUTED" if all(h["median_G"] < TAU / 2 for h in heads) else "INCONCLUSIVE")
    return out


def render(fmt, demos, query):
    kind, rest = fmt.split("|", 1)
    if kind == "zs":
        return query + rest
    d_demo, d_query = rest.split("|") if kind == "mm" else (rest, rest)
    return "".join(f"{k}{d_demo} {v}\n" for k, v in demos) + query + d_query


def fresh_pass(run, steps, folder):
    if run not in DEV["160M"] + DEV["410M"]:
        registered()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    size, seed = run.split("-s")
    repo = f"EleutherAI/pythia-{size}" + ("" if seed == "0" else f"-seed{seed}")
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    torch.set_grad_enabled(False)

    def token(word):
        ids = tok.encode(" " + word)
        assert len(ids) == 1, word
        return ids[0]

    ok = True
    for step in steps:
        stored = load(run, step, folder)
        keys = sorted(k for k in stored if "|" in k)
        rng = np.random.default_rng(int(hashlib.sha256(f"{run}-t{step}".encode()).hexdigest()[:8], 16))
        rows = [(keys[rng.integers(len(keys))], int(rng.integers(len(ANS[TASKS[0]])))) for _ in range(32)]

        def compare(dtype):
            model = AutoModelForCausalLM.from_pretrained(repo, revision=f"step{step}", dtype=dtype).eval()
            worst, flips = 0.0, 0
            for key, i in rows:
                task, fmt = key.split("|", 1)
                it = ITEMS[task][i]
                ids = tok.encode(render(fmt, it["demos"], it["query"]))
                logits = model(input_ids=torch.tensor([ids])).logits[0, -1].double()
                lp = torch.log_softmax(logits, -1)[[token(w) for w in it["candidates"]]].numpy()
                saved = stored[key][i]
                worst = max(worst, float(np.abs(lp - saved).max()))
                a = np.array([it["answer"]])
                flips += int(right(lp[None], a)[0] != right(saved[None], a)[0])
            return worst, flips

        worst, flips = compare(torch.float32)
        used = "float32"
        if worst > .005:
            (worst, flips), used = compare(torch.float64), "float64"
        ok &= worst <= .005
        print(f"{run} step{step}: fresh-pass max |d log-prob| {worst:.1e}, flips {flips}, {used}, ok {worst <= .005}", flush=True)
    return ok


def self_test():
    assert sign_p([1] * 8) == 1 / 256 and holm([.02, .04]) == [.04, .04] and holm([.035, .0195]) == [.039, .039]
    assert passes([.06] * 7 + [.01], .035) and not passes([.06] * 6 + [.01] * 2, .004) and not passes([.04] * 8, .004)
    assert math.isclose(crossing([.2, .6, .2] + [.6] * 13), 64 * 2 ** .75) and crossing([.2] * 16) == 143000
    assert math.isclose(crossing([.2] * 15 + [.6]), 64000 * (143000 / 64000) ** .75) and crossing([.6] * 16) == 16
    assert render("mm|:| -", [["a", "b"]], "q") == "a: b\nq -" and render("fs|", [["a", "b"]], "q") == "a b\nq"
    assert right(np.array([[-1., -1., -2., -3.]]), np.array([0])).sum() == 0      # a tie is wrong
    for t in TASKS:   # the four tasks differ only in demo values and answer
        assert [(i["query"], i["candidates"]) for i in ITEMS[t]] == [(i["query"], i["candidates"]) for i in ITEMS[TASKS[0]]]


if __name__ == "__main__":
    self_test()
    args = sys.argv[1:]
    folder = HERE / "results"
    if args[:1] == ["--fresh"]:
        sys.exit(0 if fresh_pass(args[1], [int(a) for a in args[2:]], folder) else 1)
    dev = args == ["--dev"]
    assert dev or not args, __doc__
    if not dev:
        registered()
    out = analyse(DEV if dev else CONF, folder)
    dest = HERE / ("verify_claude2_dev.json" if dev else "verify_claude2_results.json")
    json.dump(out, open(dest, "w"), indent=1)
    print("verdict", out["verdict"])
    for size in (DEV if dev else CONF):
        h = out[size]
        print(f"{size}: median G {h['median_G']:+.4f} passes {h['passes']} (holm p {h['holm_p']:.4f}) separator-wording {h['separator_wording']} | "
              + ", ".join(f"{k}: rho {'n/a' if v['rho'] is None else format(v['rho'], '.3f')} {v['reading']}" for k, v in h["mismatch"].items()))
    print("wrote", dest)
