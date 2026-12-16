"""Phase 1b.4 scorer (PHASE1B_PLAN_v2.md §6: Study 6 at 14M, 31M, 70M). score.py with runs, items and formats changed:
verb family only, formats fs|:, fs|, fs| -, fs| = ; archive maintrack/phase1b/results_small/. Below: score.py's docstring.
Phase 1b scorer (PROPOSAL_v2_match_cue v2.1; NOT REGISTERED until maintrack/phase1b/PHASE1B.sha256 holds the commit URL).
maintrack/phase1/score.py with items, formats and runs changed and nothing else (dev arms: dev_score.py, dev_score_v21.py).
Verb family (stage0/items_icl.json, 4 x 200):
  ab|match, ab|nomatch   MC2 (demos a,b,a; (a,b,c) = permutations((':',' -',' ='))[i % 6]; query a if (i//6) even else b / c)
  fs| and                word separator
  sh|:, sh|              shuffled-form demos (demo j of item i shows the form of task (v_past, v_ger, v_3sg)[(i+j) % 3])
  fs|, fs|; fs| | fs|+   the four delimiters of the 8-delimiter dose plot not yet scored on held-out runs
  fs|:, fs|              baselines in the same archive
Family B (maintrack/phase1/items_familyB.json, 4 x 210): fs|, fs|; fs| | fs|+ fs| ->  (dose plot; ':', ' -', ' =', none are in
  maintrack/phase1/results).
MC1 (fs|¦) needs no scoring: stage1/results.
Archive: maintrack/phase1b/results/{run}-t{step}.npz, float32 [n, 4] per "{task}|{format}", plus guard, precision, host.
usage: .venv/bin/python -B maintrack/phase1b/score.py RUN [--device mps|cpu|cuda] STEP [STEP ...]
"""
import hashlib, itertools, json, os, platform, sys
from collections import defaultdict
import numpy as np
import torch
sys.path.insert(0, "stage0")
from common import GRID, render
from transformers import AutoModelForCausalLM, AutoTokenizer

DEV = {f"{z}-s0": f"EleutherAI/pythia-{z}" for z in ("14m", "31m", "70m")}
HELD = {f"{z}-s{k}": f"EleutherAI/pythia-{z}-seed{k}" for z in ("14m", "31m", "70m") for k in range(1, 10)}
RUNS = {**DEV, **HELD}
FROZEN = {"stage0/items_icl.json": "a56b030351eb92afacd55679c9d7e7bad825a0f1d4fffe68b6a009a9cde624ba",
          "maintrack/phase1/items_familyB.json": "70dc4e3f5fca3cb07bd0c7666c95a064a7837b935fb759451c53558830125f01",
          "stage0/common.py": "ab331cdf74d9c29583eb0d34df9fe36bd60530f0ed3c53c953792233ae293a6f"}
OUT = "maintrack/phase1b/results_small"

args = sys.argv[1:]
run = args[0]
device = args[args.index("--device") + 1] if "--device" in args else "cpu"
steps = [int(a) for a in args[1:] if a.isdigit()]
assert run in RUNS, f"unknown run {run}"
assert set(steps) <= set(GRID), steps
if run in HELD:
    assert os.path.exists("maintrack/phase1b/PHASE1B.sha256") and \
        "github.com/lukeli170/pythia-format-prereg/commit/" in open("maintrack/phase1b/PHASE1B.sha256").read(), \
        "held-out runs need the registration commit URL in maintrack/phase1b/PHASE1B.sha256"
for f, h in FROZEN.items():
    assert hashlib.sha256(open(f, "rb").read()).hexdigest() == h, f"{f} changed since registration"
if device == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
torch.set_grad_enabled(False)

verb = json.load(open("stage0/items_icl.json"))
famB = json.load(open("maintrack/phase1/items_familyB.json"))
items = {**verb, **famB}
PERM = list(itertools.permutations([":", " -", " ="]))
FORMS = ["v_past", "v_ger", "v_3sg"]
NEW4 = [",", ";", " |", "+"]
FMT = {t: ["fs|:", "fs|", "fs| -", "fs| ="] for t in verb}
items = verb


def prompt(fmt, task, i):
    it = items[task][i]
    if fmt.startswith("ab|"):
        a, b, c = PERM[i % 6]
        q = (a if (i // 6) % 2 == 0 else b) if fmt == "ab|match" else c
        return "\n".join([f"{k}{d} {v}" for (k, v), d in zip(it["demos"], [a, b, a])] + [f"{it['query']}{q}"])
    if fmt.startswith("sh|"):
        return render(f"fs|{fmt[3:]}", [verb[FORMS[(i + j) % 3]][i]["demos"][j] for j in range(3)], it["query"])
    return render(fmt, it["demos"], it["query"])


assert prompt("ab|nomatch", "v_past", 0) == "love: loved\nlook - looked\nchange: changed\nstretch ="
assert prompt("ab|match", "v_past", 6).endswith(" -") and prompt("ab|match", "v_past", 12).endswith(":")
assert prompt("sh|:", "v_ger", 0).split("\n")[:3] == ["love: loved", "look: looking", "change: changes"]
assert all([d[0] for d in verb["v_past"][i]["demos"]] == [d[0] for d in verb[t][i]["demos"]] for t in verb for i in range(200))
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
os.makedirs(OUT, exist_ok=True)
rows = []
for task, its in items.items():
    for i, it in enumerate(its):
        cand = [tok.encode(" " + w)[0] for w in it["candidates"]]
        for f in FMT[task]:
            rows.append((f"{task}|{f}", i, tok.encode(prompt(f, task, i)), cand))
by_len = defaultdict(list)
for r in rows:
    by_len[len(r[2])].append(r)


def run_batch(model, batch):
    x = torch.tensor([r[2] for r in batch], device=model.device)
    lp = torch.log_softmax(model(input_ids=x).logits[:, -1].cpu().double(), -1)   # MPS: float64 only on CPU
    return lp.gather(1, torch.tensor([r[3] for r in batch])).numpy()


def score(dtype, step):
    dev = "cpu" if dtype == torch.float64 else device                             # MPS: float64 rescore on CPU
    model = AutoModelForCausalLM.from_pretrained(RUNS[run], revision=f"step{step}", dtype=dtype).to(dev).eval()
    out = {k: np.full((len(items[k.split("|")[0]]), 4), np.nan) for k in {r[0] for r in rows}}
    bs = 512 if device == "cuda" else 128
    for L, group in by_len.items():
        for s in range(0, len(group), bs):
            b = group[s:s + bs]
            for r, v in zip(b, run_batch(model, b)):
                out[r[0]][r[1]] = v
    assert not any(np.isnan(v).any() for v in out.values())
    pick = [rows[i] for i in np.linspace(0, len(rows) - 1, 64).astype(int)]
    ref = np.stack([out[r[0]][r[1]] for r in pick])
    single = np.concatenate([run_batch(model, [r]) for r in pick])
    return out, float(np.abs(ref - single).max())


host = f"{platform.node()}|{platform.machine()}|{device}|torch {torch.__version__}"
for step in steps:
    out, guard = score(torch.float32, step)
    precision = "float32"
    if guard >= 5e-3:
        out, guard = score(torch.float64, step)
        precision = "float64"
        assert guard < 5e-3, f"guard {guard} even in float64"
    np.savez(f"{OUT}/{run}-t{step}.npz", guard=guard, precision=precision, host=host,
             **{k: v.astype(np.float32) for k, v in out.items()})
    print(f"{run} step{step}: {len(out)} task-formats, guard {guard:.1e} ({precision}) on {host}", flush=True)
