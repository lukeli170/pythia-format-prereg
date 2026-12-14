"""Stage 0 scorer, DEV RUNS ONLY (160m s0, s1; 410m s0; common.repo() refuses anything else).

Per snapshot: for every task in stage0/items.json and every format below, the log-probability of each candidate's single token
" word" after the prompt. Same numerics as layout_score.py: CPU float32, batches of equal token length (no padding), log-softmax in
float64; guard = max |batched - one-at-a-time| over 64 prompts; >= 0.005 -> the snapshot is rescored in float64.
Formats: few-shot with each realistic delimiter, the no-delimiter arm, the rare 1-token control, Q/A, arrow; zero-shot with the
realistic delimiters and no delimiter (lookup-type tasks have no zero-shot arm: the answer is only in context).
With --hidden (Pilot B): also the final residual stream (input of final_layer_norm, last position) for the new tasks in the
few-shot realistic + no-delimiter formats, and the snapshot's input-embedding rows of the 4 candidates. Guard >= 0.005 aborts.
Archive: stage0/results/{size}-s{seed}-t{step}.npz (and h-....npz). Hardware contract: CPU float32, never split across machines.

usage: .venv/bin/python -B stage0/score.py SIZE SEED [--hidden] [--core] [--items FILE --tag NAME] STEP [STEP ...]
       --mm: also the mismatched arms (demos ':' query ' =', and the reverse)
       --core: realistic delimiters + no delimiter only (few-shot and zero-shot)
       --items/--tag score another item file (same format) into stage0/results/{NAME}-{size}-s{seed}-t{step}.npz
"""
import json, os, sys
from collections import defaultdict
import numpy as np
import torch
sys.path.insert(0, "stage0")
from common import repo, render
from transformers import AutoModelForCausalLM, AutoTokenizer

size, seed = sys.argv[1], int(sys.argv[2])
args = sys.argv[3:]
hidden = "--hidden" in args
opt = {args[i]: args[i + 1] for i, a in enumerate(args) if a in ("--items", "--tag")}
assert ("--items" in opt) == ("--tag" in opt), "--items needs --tag (so the main archive is never overwritten)"
steps = [int(a) for a in args if a.isdigit() and a not in opt.values()]
name = repo(size, seed)
panel = json.load(open("stage0/panel.json"))
items = json.load(open(opt.get("--items", "stage0/items.json")))
NEW = ("past_tense", "singular", "num_successor", "v_past", "v_ger", "v_3sg", "n_pred", "n_succ", "n_plus10")
FS = [f"fs|{d}" for d in panel["realistic"]] + ["fs|"] + ([] if "--core" in args else [f"fs|{panel['rare']}", "qa|", f"fs|{panel['arrow']}"]) \
    + (["mm|:| =", "mm| =|:"] if "--mm" in args else [])
ZS = [f"zs|{d}" for d in panel["realistic"]] + ["zs|"]
HFMT = [f"fs|{d}" for d in panel["realistic"]] + ["fs|"]
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
torch.set_grad_enabled(False)
os.makedirs("stage0/results", exist_ok=True)

rows = []                                   # (key, item index, prompt ids, candidate ids)
for task, its in items.items():
    fmts = FS + ([] if task.startswith("lookup") else ZS)
    for i, it in enumerate(its):
        cand = [tok.encode(" " + w)[0] for w in it["candidates"]]
        for f in fmts:
            rows.append((f"{task}|{f}", i, tok.encode(render(f, it["demos"], it["query"])), cand))
by_len = defaultdict(list)
for r in rows:
    by_len[len(r[2])].append(r)
NEW = tuple(t for t in NEW if t in items)
want_h = {f"{t}|{f}" for t in NEW for f in HFMT} if hidden else set()


def run(model, batch, store=None):
    cap = []
    hook = model.gpt_neox.final_layer_norm.register_forward_pre_hook(lambda m, a: cap.append(a[0][:, -1].double()))
    try:
        logits = model(input_ids=torch.tensor([r[2] for r in batch])).logits[:, -1]
    finally:
        hook.remove()
    lp = torch.log_softmax(logits.double(), -1).gather(1, torch.tensor([r[3] for r in batch])).numpy()
    return lp, cap[0].numpy()


def score(dtype, step):
    model = AutoModelForCausalLM.from_pretrained(name, revision=f"step{step}", dtype=dtype).eval()
    keys = {r[0] for r in rows}
    out = {k: np.full((len(items[k.split("|")[0]]), 4), np.nan) for k in keys}
    hs = {k: np.full((len(items[k.split("|")[0]]), model.config.hidden_size), np.nan) for k in want_h}
    for L, group in by_len.items():
        for s in range(0, len(group), 128):
            b = group[s:s + 128]
            lp, h = run(model, b)
            for r, v, hv in zip(b, lp, h):
                out[r[0]][r[1]] = v
                if r[0] in hs:
                    hs[r[0]][r[1]] = hv
    assert not any(np.isnan(v).any() for v in list(out.values()) + list(hs.values()))
    pick = [rows[i] for i in np.linspace(0, len(rows) - 1, 64).astype(int)]
    ref = np.stack([out[r[0]][r[1]] for r in pick])
    single = np.concatenate([run(model, [r])[0] for r in pick])
    E = model.gpt_neox.embed_in.weight.detach().double().numpy()
    emb = {f"E_in|{t}": E[np.array([[tok.encode(" " + w)[0] for w in it["candidates"]] for it in items[t]])] for t in NEW} if hidden else {}
    return out, hs, emb, float(np.abs(ref - single).max())


for step in steps:
    out, hs, emb, guard = score(torch.float32, step)
    precision = "float32"
    if guard >= 5e-3:
        assert not hidden, f"guard {guard} at step {step}: hidden-state extraction aborts (runtime contract)"
        out, hs, emb, guard = score(torch.float64, step)
        precision = "float64"
        assert guard < 5e-3, f"guard {guard} even in float64"
    tag = (opt["--tag"] + "-" if opt else "") + f"{size}-s{seed}-t{step}"
    np.savez(f"stage0/results/{tag}.npz", guard=guard, precision=precision, **{k: v.astype(np.float32) for k, v in out.items()})
    if hidden:
        np.savez(f"stage0/results/h-{tag}.npz", **{k: v.astype(np.float32) for k, v in {**hs, **emb}.items()})
    print(f"{tag}: {len(out)} task-formats, guard {guard:.1e} ({precision})", flush=True)
