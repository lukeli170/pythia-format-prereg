"""Phase 1 scorer (Family B). stage1/score_mps.py (Stage 1's registered scorer plus deviation D1) with only these changes:
items = maintrack/phase1/items_familyB.json (4 tasks x 210 items); formats below; held-out gate = maintrack/phase1/PHASE1.sha256;
archives in maintrack/phase1/results/.
Per snapshot: for every task and format, the log-probability of each candidate's single token " word" after the prompt
(common.render), from a log-softmax over the FULL vocabulary (so exp() is the open-vocabulary probability). Batches of equal token
length (no padding); float32 forward pass, log-softmax in float64 on CPU.
Guard: max |batched - one-at-a-time| over 64 evenly spaced prompts; >= 0.005 -> the whole snapshot is rescored in float64 on CPU.
Runtime contract: float32 on MPS, CPU, or CUDA with TF32 off and matmul precision "highest". All seeds of one size on ONE machine;
the machine and device are written into every archive.
Formats: few-shot ':', ' -', ' =', none; zero-shot the same four; the ':' <-> ' -' mismatch both ways (Phase 1b.1, descriptive).
Archive: maintrack/phase1/results/{run}-t{step}.npz, one float32 [210, 4] array per "{task}|{format}", plus guard, precision, host.

usage: .venv/bin/python -B maintrack/phase1/score.py RUN [--device mps|cpu|cuda] STEP [STEP ...]
       RUN is a key of RUNS, e.g. 160m-s3, 410m-s7
"""
import hashlib, json, os, platform, sys
from collections import defaultdict
import numpy as np
import torch
sys.path.insert(0, "stage0")
from common import GRID, render
from transformers import AutoModelForCausalLM, AutoTokenizer

DEV = {"160m-s0": "EleutherAI/pythia-160m", "160m-s1": "EleutherAI/pythia-160m-seed1", "410m-s0": "EleutherAI/pythia-410m"}
HELD = {**{f"160m-s{s}": f"EleutherAI/pythia-160m-seed{s}" for s in range(2, 10)},
        **{f"410m-s{s}": f"EleutherAI/pythia-410m-seed{s}" for s in range(1, 10)}}
RUNS = {**DEV, **HELD}
ITEMS = "maintrack/phase1/items_familyB.json"
FROZEN = {ITEMS: "70dc4e3f5fca3cb07bd0c7666c95a064a7837b935fb759451c53558830125f01",
          "stage0/common.py": "ab331cdf74d9c29583eb0d34df9fe36bd60530f0ed3c53c953792233ae293a6f"}
OUT = "maintrack/phase1/results"

args = sys.argv[1:]
run = args[0]
device = args[args.index("--device") + 1] if "--device" in args else "cpu"
steps = [int(a) for a in args[1:] if a.isdigit()]
assert run in RUNS, f"unknown run {run}"
assert set(steps) <= set(GRID) | {0}, steps
if run in HELD:
    assert "github.com/lukeli170/pythia-format-prereg/commit/" in open("maintrack/phase1/PHASE1.sha256").read(), \
        "held-out runs need the registration commit URL in maintrack/phase1/PHASE1.sha256"
for f, h in FROZEN.items():
    assert hashlib.sha256(open(f, "rb").read()).hexdigest() == h, f"{f} changed since registration"
if device == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
torch.set_grad_enabled(False)

items = json.load(open(ITEMS))
assert list(items) == ["b_country", "b_language", "b_continent", "b_capital"]
FS = ["fs|:", "fs| -", "fs| =", "fs|"]
ZS = ["zs|:", "zs| -", "zs| =", "zs|"]
MM = ["mm|:| -", "mm| -|:"]
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
os.makedirs(OUT, exist_ok=True)

rows = []
for task, its in items.items():
    for i, it in enumerate(its):
        cand = [tok.encode(" " + w)[0] for w in it["candidates"]]
        for f in FS + ZS + MM:
            rows.append((f"{task}|{f}", i, tok.encode(render(f, it["demos"], it["query"])), cand))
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
