"""Gate 0 activation extraction (PHASE2_PLAN.md v2). Held-out seeds (2-9) are refused until PHASE2_PLAN.sha256
records the public registration commit URL.

For one run, checkpoint and format: residual stream at the final prompt position at 13 sites (input to each of
the 12 layers, input to the final LayerNorm), for the 384 blocks x first-cue tables F+, F- x 4 queries.
Archive (layout agreed in PHASE2_PLAN.md): results/gate0/s{seed}-t{step}-{style}.npz with
  acts   float16 [13, 384, 2, 4, 768]
  labels str     [384, 2]        (p word, q word) per block
  d      float32 [384, 2, 4]     model logit(p) - logit(q), for the descriptive logit comparison
  final  float32 [384, 2, 4, 768] site 12 again, full precision
  guard  float   max |logit| difference, batched vs one-prompt passes, on 64 prompts

usage: .venv/bin/python -B gate0_extract.py SEED STEP [STEP ...]
"""
import json, os, sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "cue-study")
from design import make_inputs

seed, steps = int(sys.argv[1]), [int(s) for s in sys.argv[2:]]
if seed >= 2:
    assert "github.com/lukeli170/pythia-format-prereg/commit/" in open("PHASE2_PLAN.sha256").read(), \
        "held-out extraction needs the registration commit URL in PHASE2_PLAN.sha256"
os.makedirs("results/gate0", exist_ok=True)
blocks = json.load(open("cue-study/data/blocks.json"))
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
inputs = {st: make_inputs(tok, blocks, st) for st in ("lines", "plain")}
dev = "cpu"  # PHASE2_PLAN.md: same device as phase 1
torch.set_grad_enabled(False)
repo = "EleutherAI/pythia-160m" + (f"-seed{seed}" if seed else "")


def run(model, flat, dtype):
    cap = {}
    hs = [layer.register_forward_pre_hook(lambda m, a, k, i=i: cap.__setitem__(i, (k.get("hidden_states", a[0] if a else None))[:, -1].clone()), with_kwargs=True)
          for i, layer in enumerate(model.gpt_neox.layers)]
    hs.append(model.gpt_neox.final_layer_norm.register_forward_pre_hook(lambda m, a: cap.__setitem__(12, a[0][:, -1].clone())))
    lg = model(input_ids=flat.to(dev)).logits[:, -1].to(dtype)
    for h in hs:
        h.remove()
    return lg, torch.stack([cap[i] for i in range(13)], 1)  # [n, 13, H]


for step in steps:
    model = AutoModelForCausalLM.from_pretrained(repo, revision=f"step{step}", dtype=torch.float32).to(dev).eval()
    for st, (ids, labels) in inputs.items():
        ids = ids[:, :2]  # first-cue tables F+, F-
        flat = torch.tensor(ids.reshape(-1, ids.shape[-1]))
        lab = torch.tensor(np.repeat(labels, 8, 0))
        A, D, F = [], [], []
        for s in range(0, len(flat), 256):
            lg, act = run(model, flat[s:s + 256], torch.float32)
            li = lab[s:s + 256].to(dev)
            D.append((lg.gather(1, li[:, :1]) - lg.gather(1, li[:, 1:])).squeeze(1).cpu().numpy())
            A.append(act.cpu().numpy().astype(np.float16))
            F.append(act[:, 12].cpu().numpy())
        # numerics guard: batched vs one-prompt passes on 64 prompts
        idx = np.linspace(0, len(flat) - 1, 64).astype(int)
        lb, _ = run(model, flat[idx], torch.float32)
        ls = torch.cat([run(model, flat[i:i + 1], torch.float32)[0] for i in idx])
        guard = float((lb - ls).abs().max())
        assert guard < 5e-3, f"guard {guard}: rerun this snapshot in float64 per PHASE2_PLAN.md"
        acts = np.concatenate(A).reshape(384, 2, 4, 13, -1).transpose(3, 0, 1, 2, 4)
        words = np.array([b["words"][4:6] for b in blocks])
        final = np.concatenate(F).reshape(384, 2, 4, -1)  # site 12 in float32 (frozen-readout analysis)
        np.savez(f"results/gate0/s{seed}-t{step}-{st}.npz", acts=acts, labels=words, final=final,
                 d=np.concatenate(D).reshape(384, 2, 4).astype(np.float32), guard=guard)
        print(f"s{seed} step{step} {st}: acts {acts.shape}, guard {guard:.1e}", flush=True)
    del model
