"""Stage 1 scorer (implementer's; the verifier writes its own from STAGE1_PLAN.md). Frozen at registration.

Per snapshot: for every task in the frozen item files and every format, the log-probability of each candidate's single token
" word" after the prompt (common.render). Batches of equal token length (no padding); log-softmax in float64.
Guard: max |batched - one-at-a-time| over 64 evenly spaced prompts; >= 0.005 -> the whole snapshot is rescored in float64.
Runtime contract: float32. CPU, or CUDA with TF32 off and matmul precision "highest". All seeds of one study on ONE machine;
the machine and device are written into every archive.
Held-out runs are refused until stage1/STAGE1.sha256 records the public registration commit URL.
Archive: stage1/results/{run}-t{step}.npz with one float32 [200, 4] array per "{task}|{format}", plus guard, precision, host.

usage: .venv/bin/python -B stage1/score.py RUN [--device cpu|cuda] STEP [STEP ...]
       RUN is a key of RUNS, e.g. 160m-s3, 410m-s7, 160m-data-seed2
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
        **{f"410m-s{s}": f"EleutherAI/pythia-410m-seed{s}" for s in range(1, 10)},
        **{f"160m-data-seed{s}": f"EleutherAI/pythia-160m-data-seed{s}" for s in (1, 2, 3)},
        # weight-seed3 is excluded: the uncorrected weight-seed releases never varied initialisation (model card)
        **{f"160m-weight-seed{s}": f"EleutherAI/pythia-160m-weight-seed{s}-corrected" for s in (1, 2)}}
RUNS = {**DEV, **HELD}
FROZEN = {"stage0/items.json": "3224d709ee7335cea1ccaec7f9a5758b5637648bd689693a8114904d3ecc76af",
          "stage0/items_icl.json": "a56b030351eb92afacd55679c9d7e7bad825a0f1d4fffe68b6a009a9cde624ba",
          "stage0/panel.json": "1c28fd958906e0b2ce5d19bf6b05329f1da37452a6f29de9d90cc4bdc0baed81",
          "stage0/common.py": "ab331cdf74d9c29583eb0d34df9fe36bd60530f0ed3c53c953792233ae293a6f"}

args = sys.argv[1:]
run = args[0]
device = args[args.index("--device") + 1] if "--device" in args else "cpu"
steps = [int(a) for a in args[1:] if a.isdigit()]
assert run in RUNS, f"unknown run {run}"
assert set(steps) <= set(GRID) | {0}, steps
if run in HELD:
    assert "github.com/lukeli170/pythia-format-prereg/commit/" in open("stage1/STAGE1.sha256").read(), \
        "held-out runs need the registration commit URL in stage1/STAGE1.sha256"
for f, h in FROZEN.items():
    assert hashlib.sha256(open(f, "rb").read()).hexdigest() == h, f"{f} changed since registration"
if device == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
torch.set_grad_enabled(False)

panel = json.load(open("stage0/panel.json"))
TASKS = ("capital", "antonym", "plural", "successor", "lookup", "lookup_case", "past_tense", "singular", "num_successor",
         "v_past", "v_ger", "v_3sg", "v_base")       # Liu pilot tasks, lookup8 and lookup_conj (dead in Stage 0) are not scored
items = {t: v for t, v in {**json.load(open("stage0/items.json")), **json.load(open("stage0/items_icl.json"))}.items() if t in TASKS}
assert set(items) == set(TASKS)
FS = [f"fs|{d}" for d in panel["realistic"]] + ["fs|", f"fs|{panel['rare']}", "qa|", f"fs|{panel['arrow']}"]
MM = ["mm|:| =", "mm| =|:"]                            # mismatched arms, verb family only (S6)
ZS = [f"zs|{d}" for d in panel["realistic"]] + ["zs|"]
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
os.makedirs("stage1/results", exist_ok=True)

rows = []
for task, its in items.items():
    for i, it in enumerate(its):
        cand = [tok.encode(" " + w)[0] for w in it["candidates"]]
        for f in FS + ([] if task.startswith("lookup") else ZS) + (MM if task.startswith("v_") else []):
            rows.append((f"{task}|{f}", i, tok.encode(render(f, it["demos"], it["query"])), cand))
by_len = defaultdict(list)
for r in rows:
    by_len[len(r[2])].append(r)


def run_batch(model, batch):
    x = torch.tensor([r[2] for r in batch], device=device)
    lp = torch.log_softmax(model(input_ids=x).logits[:, -1].double(), -1)
    return lp.gather(1, torch.tensor([r[3] for r in batch], device=device)).cpu().numpy()


def score(dtype, step):
    model = AutoModelForCausalLM.from_pretrained(RUNS[run], revision=f"step{step}", dtype=dtype).to(device).eval()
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
    np.savez(f"stage1/results/{run}-t{step}.npz", guard=guard, precision=precision, host=host,
             **{k: v.astype(np.float32) for k, v in out.items()})
    print(f"{run} step{step}: {len(out)} task-formats, guard {guard:.1e} ({precision}) on {host}", flush=True)
