"""410M replication extraction (PHASE2_PLAN_410M.md). Seeds 1-9 are refused until PHASE2_PLAN_410M.sha256 records the
public registration commit URL. The default run (seed 0) may be used for code testing only.

For one run, checkpoint and format: the input to the final LayerNorm at the last prompt position (float32), and the model's
logit(p) - logit(q), on the Gate 0 prompts (384 blocks x first-cue tables F+, F- x 4 queries).
Archive: results/rep410/s{seed}-t{step}-{style}.npz with final [384, 2, 4, 1024] float32, d [384, 2, 4] float32,
labels [384, 2] str, guard (max |logit| batched vs one-prompt, 64 prompts).

usage: .venv/bin/python -B rep410_extract.py SEED STEP [STEP ...]
"""
import json, os, sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "cue-study")
from design import make_inputs

seed, steps = int(sys.argv[1]), [int(s) for s in sys.argv[2:]]
if seed >= 1:
    assert "github.com/lukeli170/pythia-format-prereg/commit/" in open("PHASE2_PLAN_410M.sha256").read(), \
        "410M seeds need the registration commit URL in PHASE2_PLAN_410M.sha256"
os.makedirs("results/rep410", exist_ok=True)
blocks = json.load(open("cue-study/data/blocks.json"))
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")  # same tokenizer across Pythia sizes
inputs = {st: make_inputs(tok, blocks, st) for st in ("lines", "plain")}
torch.set_grad_enabled(False)
repo = "EleutherAI/pythia-410m" + (f"-seed{seed}" if seed else "")


def run(model, x):
    cap = {}
    h = model.gpt_neox.final_layer_norm.register_forward_pre_hook(lambda m, a: cap.__setitem__(0, a[0][:, -1].clone()))
    lg = model(input_ids=x).logits[:, -1]
    h.remove()
    return lg, cap[0]


for step in steps:
    model = AutoModelForCausalLM.from_pretrained(repo, revision=f"step{step}", dtype=torch.float32).eval()  # CPU
    for st, (ids, labels) in inputs.items():
        flat = torch.tensor(ids[:, :2].reshape(-1, ids.shape[-1]))
        lab = torch.tensor(np.repeat(labels, 8, 0))
        D, F = [], []
        for s in range(0, len(flat), 128):
            lg, fin = run(model, flat[s:s + 128])
            li = lab[s:s + 128]
            D.append((lg.gather(1, li[:, :1]) - lg.gather(1, li[:, 1:])).squeeze(1).numpy()); F.append(fin.numpy())
        idx = np.linspace(0, len(flat) - 1, 64).astype(int)
        lb, _ = run(model, flat[idx])
        ls = torch.cat([run(model, flat[i:i + 1])[0] for i in idx])
        guard = float((lb - ls).abs().max())
        assert guard < 5e-3, f"guard {guard}: rerun this snapshot in float64 per the plan"
        np.savez(f"results/rep410/s{seed}-t{step}-{st}.npz", final=np.concatenate(F).reshape(384, 2, 4, -1),
                 d=np.concatenate(D).reshape(384, 2, 4).astype(np.float32),
                 labels=np.array([b["words"][4:6] for b in blocks]), guard=guard)
        print(f"410m s{seed} step{step} {st}: guard {guard:.1e}", flush=True)
    del model
