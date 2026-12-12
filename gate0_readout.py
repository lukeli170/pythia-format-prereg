"""Gate 0 pre-specified secondary: frozen-readout test (PHASE2_PLAN.md v3). No fitting.

rho_r(h) = (U_r[p] - U_r[q]) . LN_r(h). LN_r and U_r are the final LayerNorm and unembedding of checkpoint r in {1000, 2000};
h is the archived float32 site-12 activation at step 1000 or 2000. Signed by the correct label, averaged over prompts.
Self-check: rho_t(h_t) reproduces the archived d within 0.005.
FR(run): under BOTH readouts, lines rises (h_2000 vs h_1000) AND plain falls. FR passes iff FR holds in >= 7/8 held-out runs.
Readout swap: h held fixed, the readout swapped 1000 -> 2000. Counts runs where the swap alone gives the split.

usage: .venv/bin/python -B gate0_readout.py [--dir results/gate0] SEED [SEED ...]
"""
import json, sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "cue-study")
from design import TABLES

args, root = sys.argv[1:], "results/gate0"
if args and args[0] == "--dir":
    root, args = args[1], args[2:]
seeds = [int(s) for s in args]
T = TABLES[:2]
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
torch.set_grad_enabled(False)


def readout(seed, step):
    m = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-160m" + (f"-seed{seed}" if seed else ""),
                                             revision=f"step{step}", dtype=torch.float32)
    return m.gpt_neox.final_layer_norm.eval(), m.get_output_embeddings().weight.detach()


def rho(ro, h, labels):
    ln, U = ro
    ids = np.array([[tok.encode(" " + w)[0] for w in pair] for pair in labels])        # [384, 2]
    diff = U[torch.tensor(ids[:, 0])] - U[torch.tensor(ids[:, 1])]                      # [384, H]
    x = ln(torch.tensor(h, dtype=torch.float32))                                        # [384, 2, 4, H]
    return torch.einsum("bh,btqh->btq", diff, x).numpy()                                # [384, 2, 4]


rows, fr, swap = {}, [], []
for s in seeds:
    ros = {r: readout(s, r) for r in (1000, 2000)}
    z = {(st, t): np.load(f"{root}/s{s}-t{t}-{st}.npz") for st in ("lines", "plain") for t in (1000, 2000)}
    M = {}
    for (st, t), a in z.items():
        for r in (1000, 2000):
            d = rho(ros[r], a["final"], a["labels"])
            if r == t:
                err = float(np.abs(d - a["d"]).max())
                assert err < 5e-3, f"self-check failed s{s} {st} t{t}: {err}"
            M[(st, t, r)] = float((d * T[None]).mean())
    rep = {r: (M[("lines", 2000, r)] > M[("lines", 1000, r)]) and (M[("plain", 2000, r)] < M[("plain", 1000, r)]) for r in (1000, 2000)}
    sw = {t: (M[("lines", t, 2000)] > M[("lines", t, 1000)]) and (M[("plain", t, 2000)] < M[("plain", t, 1000)]) for t in (1000, 2000)}
    rows[s] = dict(M={f"{st}-h{t}-r{r}": v for (st, t, r), v in M.items()}, rep_r1000=rep[1000], rep_r2000=rep[2000],
                   FR=rep[1000] and rep[2000], swap_h1000=sw[1000], swap_h2000=sw[2000])
    print(f"s{s}: FR under readout 1k {rep[1000]}, 2k {rep[2000]} -> {'FR holds' if rep[1000] and rep[2000] else 'FR fails'};"
          f"  readout swap gives split at h1k {sw[1000]}, h2k {sw[2000]}", flush=True)
    for st in ("lines", "plain"):
        print("   " + st + ": " + "  ".join(f"h{t}/r{r} {M[(st, t, r)]:+.3f}" for t in (1000, 2000) for r in (1000, 2000)))
held = [s for s in seeds if s >= 2]
if held:
    nfr = sum(rows[s]["FR"] for s in held); nsw = sum(rows[s]["swap_h1000"] and rows[s]["swap_h2000"] for s in held)
    print(f"\nFR holds in {nfr}/{len(held)} held-out runs -> {'PASS' if len(held) == 8 and nfr >= 7 else 'FAIL' if len(held) == 8 else 'INCOMPLETE'}"
          f"; readout swap alone gives the split (both fixed h) in {nsw}/{len(held)}")
json.dump(rows, open("results/gate0_readout.json", "w"), indent=1)
