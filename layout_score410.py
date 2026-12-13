"""Score layout_items.json on one run's checkpoints (PLAN_LAYOUT_410M.md; identical to layout_score.py except model size, archive folder and registration gate). Reads only the frozen items file.

For each task, layout and item: the log-probability of each candidate's single token " word" after the prompt.
float32 on CPU, batched by equal token length (no padding); log-softmax in float64. Guard on 64 prompts per snapshot:
batched vs one at a time, max |difference| in candidate log-probabilities < 0.005, else the whole snapshot is rescored in float64.
Archive: results/layout410/s{seed}-t{step}.npz with one float32 [200, 4] array per "{task}|{layout}", plus guard.
Seeds 1-9 are refused until PLAN_LAYOUT_410M.sha256 records the registration commit URL.

usage: .venv/bin/python -B layout_score.py SEED STEP [STEP ...]
"""
import json, os, sys
from collections import defaultdict
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

seed, steps = int(sys.argv[1]), [int(s) for s in sys.argv[2:]]
if seed >= 1:
    assert "github.com/lukeli170/pythia-format-prereg/commit/" in open("PLAN_LAYOUT_410M.sha256").read(), \
        "seeds 1-9 need the registration commit URL in PLAN_LAYOUT_410M.sha256"
items = json.load(open("layout_items.json"))
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
torch.set_grad_enabled(False)
os.makedirs("results/layout410", exist_ok=True)

# flatten: (key, item index, prompt ids, candidate token ids)
rows = []
for task, its in items.items():
    for i, it in enumerate(its):
        cand = []
        for w in it["candidates"]:
            ids = tok.encode(" " + w)
            assert len(ids) == 1, (task, w)
            cand.append(ids[0])
        for layout, text in it["prompts"].items():
            rows.append((f"{task}|{layout}", i, tok.encode(text), cand))
by_len = defaultdict(list)
for r in rows:
    by_len[len(r[2])].append(r)


def logprobs(model, batch):
    x = torch.tensor([r[2] for r in batch])
    lp = torch.log_softmax(model(input_ids=x).logits[:, -1].double(), -1)
    return lp.gather(1, torch.tensor([r[3] for r in batch])).numpy()


def score(dtype):
    model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-410m" + (f"-seed{seed}" if seed else ""),
                                                 revision=f"step{step}", dtype=dtype).eval()
    out = {k: np.full((len(items[k.split("|")[0]]), 4), np.nan) for k in {r[0] for r in rows}}
    for L, group in by_len.items():
        for s in range(0, len(group), 256):
            b = group[s:s + 256]
            for r, v in zip(b, logprobs(model, b)):
                out[r[0]][r[1]] = v
    assert not any(np.isnan(v).any() for v in out.values())
    pick = [rows[i] for i in np.linspace(0, len(rows) - 1, 64).astype(int)]
    ref = np.stack([out[r[0]][r[1]] for r in pick])
    single = np.concatenate([logprobs(model, [r]) for r in pick])
    return out, float(np.abs(ref - single).max())


for step in steps:
    out, guard = score(torch.float32)
    precision = "float32"
    if guard >= 5e-3:  # PLAN_LAYOUT.md: rescore the whole snapshot in float64
        out, guard = score(torch.float64)
        precision = "float64"
        assert guard < 5e-3, f"guard {guard} even in float64"
    np.savez(f"results/layout410/s{seed}-t{step}.npz", guard=guard, precision=precision,
             **{k: v.astype(np.float32) for k, v in out.items()})
    print(f"layout s{seed} step{step}: {len(out)} task-layouts, guard {guard:.1e} ({precision})", flush=True)
