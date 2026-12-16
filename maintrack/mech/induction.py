"""Induction-head strength per (dev run, checkpoint). Mechanism link for review T3 / §6.3 (not registered, dev runs only).

Per layer x head (eager attention, CPU float32):
  prefix[L,H]   Olsson et al. 2022 prefix-matching score. N_SEQ sequences [BOS, x_0..x_{T-1}, x_0..x_{T-1}], x drawn uniformly
                (seed SEED) from token ids [LO, HI). For query position q = 1+T+j (x_j in the second repeat), the attention weight on
                q-T+1 = 2+j, the token right after x_j's first occurrence; averaged over j = 0..T-1 and sequences.
  loss_gap      model level: mean next-token CE on the first repeat minus on the second repeat, both over the targets x_1..x_{T-1}
                (so the two halves predict the same tokens). Also saved: loss_first, loss_second.
  sepmatch_colon[L,H]  verb family (stage0/items_icl.json, split 'train', 4 tasks x 100 items), prompt render("fs|:", demos, query):
                attention from the final position (the query's ':') to the first token of each demo value (the token right after each
                demo ':'), summed over the 3 demos, averaged over items.
  sepmatch_none[L,H]   the same on render("fs|", ...): final position = last query token, targets = the first value token (the token
                right after each demo key).
Formation step (summary): first GRID checkpoint whose max-head prefix score >= FORM (0.4).

Archive: maintrack/mech/results/{run}-t{step}.npz (float32 arrays above + host, T, n_seq).
usage: .venv/bin/python -B maintrack/mech/induction.py RUN STEP [STEP ...]   (RUN in RUNS; STEP in stage0 GRID; 'all' = whole GRID)
       .venv/bin/python -B maintrack/mech/induction.py --selftest            (needs pythia-70m step16 + step143000)
       .venv/bin/python -B maintrack/mech/induction.py --summary [RUN ...]   (curves + formation steps from the archive)
"""
import json, os, platform, sys, time
from collections import defaultdict
import numpy as np
import torch
sys.path.insert(0, "stage0")
from common import GRID, render
from transformers import AutoModelForCausalLM, AutoTokenizer

RUNS = {"14m-s0": "EleutherAI/pythia-14m", "31m-s0": "EleutherAI/pythia-31m", "70m-s0": "EleutherAI/pythia-70m",
        "160m-s0": "EleutherAI/pythia-160m", "160m-s1": "EleutherAI/pythia-160m-seed1", "410m-s0": "EleutherAI/pythia-410m"}
OUT = "maintrack/mech/results"
T, N_SEQ, SEED, LO, HI, BOS = 64, 50, 0, 1000, 20000, 0   # ids 1000..19999: ordinary BPE tokens, no specials; BOS = <|endoftext|>
BATCH = 10
FORM = 0.4
torch.set_grad_enabled(False)
torch.set_float32_matmul_precision("highest")


def repeated_tokens():
    g = np.random.default_rng(SEED)
    x = g.integers(LO, HI, size=(N_SEQ, T))
    return torch.tensor(np.concatenate([np.full((N_SEQ, 1), BOS), x, x], 1))


def prefix_score(att):
    """att [B,H,S,S] on repeated_tokens() layout -> [H], mean over batch and j of att[q=1+T+j, k=2+j]"""
    j = torch.arange(T)
    return att[:, :, 1 + T + j, 2 + j].mean((0, 2))


def load(name, step):
    assert name in RUNS.values(), f"{name} is not a dev run: refused"
    return AutoModelForCausalLM.from_pretrained(name, revision=f"step{step}", dtype=torch.float32, attn_implementation="eager").eval()


def sep_prompts(tok, delim):
    """(ids, final pos, [first-value-token pos x3]) for the verb family, train split"""
    out = []
    for task in ("v_past", "v_ger", "v_3sg", "v_base"):
        for it in json.load(open("stage0/items_icl.json"))[task]:
            if it["split"] != "train":
                continue
            text = render(f"fs|{delim}", it["demos"], it["query"])
            enc = tok(text, return_offsets_mapping=True)
            starts = [s for s, _ in enc["offset_mapping"]]
            # each demo line is f"{k}{delim} {v}": the value token starts at the space
            line0, vals = 0, []
            for k, v in it["demos"]:
                vals.append(starts.index(line0 + len(k) + len(delim)))   # ValueError if the value does not start a token
                line0 += len(f"{k}{delim} {v}") + 1
            assert text[line0:] == it["query"] + delim
            out.append((enc["input_ids"], len(enc["input_ids"]) - 1, vals))
    return out


def measure(model, tok):
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    x = repeated_tokens()
    prefix = torch.zeros(L, H)
    nll = []
    for s in range(0, N_SEQ, BATCH):
        o = model(input_ids=x[s:s + BATCH], output_attentions=True)
        for l, a in enumerate(o.attentions):
            prefix[l] += prefix_score(a) * len(a) / N_SEQ
        nll.append(torch.nn.functional.cross_entropy(o.logits[:, :-1].double().transpose(1, 2), x[s:s + BATCH, 1:], reduction="none"))
    nll = torch.cat(nll)                       # nll[:, p] = loss of predicting token p+1
    loss_first = nll[:, 1:T].mean().item()     # targets x_1..x_{T-1} at positions 2..T
    loss_second = nll[:, T + 1:2 * T].mean().item()   # targets x_1..x_{T-1} at positions T+2..2T
    sep = {}
    for name, delim in (("colon", ":"), ("none", "")):
        rows = sep_prompts(tok, delim)
        by_len = defaultdict(list)
        for r in rows:
            by_len[len(r[0])].append(r)
        acc = torch.zeros(L, H)
        for group in by_len.values():
            for s in range(0, len(group), 64):
                b = group[s:s + 64]
                o = model(input_ids=torch.tensor([r[0] for r in b]), output_attentions=True)
                fin = torch.tensor([r[1] for r in b])
                tgt = torch.tensor([r[2] for r in b])          # [B,3]
                for l, a in enumerate(o.attentions):
                    q = a[torch.arange(len(b)), :, fin]           # [B,H,S]
                    acc[l] += q.gather(2, tgt[:, None, :].expand(-1, H, -1)).sum((0, 2)) / len(rows)
        sep[name] = acc
    return dict(prefix=prefix.numpy(), loss_first=loss_first, loss_second=loss_second, loss_gap=loss_first - loss_second,
                sepmatch_colon=sep["colon"].numpy(), sepmatch_none=sep["none"].numpy())


def formation(steps, maxprefix):
    return next((s for s, m in zip(steps, maxprefix) if m >= FORM), None)


def summary(runs):
    tok = AutoTokenizer.from_pretrained(RUNS["14m-s0"])
    # a causal head with uniform attention puts 3/len on the 3 value tokens
    base = {d: np.mean([3 / (f + 1) for _, f, _ in sep_prompts(tok, d)]) for d in (":", "")}
    print(f"uniform-attention sepmatch baseline: colon {base[':']:.3f}, none {base['']:.3f}")
    for run in runs:
        rows = [(s, np.load(f"{OUT}/{run}-t{s}.npz")) for s in GRID if os.path.exists(f"{OUT}/{run}-t{s}.npz")]
        if not rows:
            continue
        print(f"\n{run}  formation step (max prefix >= {FORM}): {formation([s for s, _ in rows], [d['prefix'].max() for _, d in rows])}")
        print(f"{'step':>7} {'maxpref':>7} {'L.H':>5} {'lossgap':>7} {'colon':>6} {'none':>6} {'c-n':>6} {'nInd':>4} {'ind:c':>6} {'ind:n':>6}"
              f"  (colon/none: sepmatch max over L,H; ind: mean sepmatch over the nInd heads with prefix >= {FORM})")
        for s, d in rows:
            l, h = np.unravel_index(d["prefix"].argmax(), d["prefix"].shape)
            c, n = d["sepmatch_colon"].max(), d["sepmatch_none"].max()
            ind = d["prefix"] >= FORM
            ic, inn = (d["sepmatch_colon"][ind].mean(), d["sepmatch_none"][ind].mean()) if ind.any() else (np.nan, np.nan)
            print(f"{s:>7} {d['prefix'].max():7.3f} {l:>2}.{h:<2} {float(d['loss_gap']):7.3f} {c:6.3f} {n:6.3f} {c - n:+6.3f} "
                  f"{ind.sum():4d} {ic:6.3f} {inn:6.3f}")
        s, d = rows[-1]
        for k in ("colon", "none"):
            print(f"  step {s} per-layer max-head sepmatch {k:5}: {' '.join(f'{v:.3f}' for v in d['sepmatch_' + k].max(1))}")


def selftest():
    # 1. indexing: a hand-built pattern that puts all mass on q-T+1 scores 1; the previous-token pattern scores 0
    S = 2 * T + 1
    ind, prev = torch.zeros(2, 3, S, S), torch.zeros(2, 3, S, S)
    for q in range(S):
        prev[:, :, q, max(q - 1, 0)] = 1
        ind[:, :, q, q - T + 1 if q >= 1 + T else 0] = 1
    assert torch.allclose(prefix_score(ind), torch.ones(3)) and prefix_score(prev).abs().max() == 0
    x = repeated_tokens()
    j = torch.arange(T)
    assert (x[:, 1 + T + j] == x[:, 1 + j]).all() and (x[:, 2 + j[:-1]] == x[:, 1 + T + j[:-1] + 1]).all() and (x[:, 0] == BOS).all()
    # 2. a real model: induction forms between step 16 and the final checkpoint of pythia-70m
    tok = AutoTokenizer.from_pretrained(RUNS["70m-s0"])
    early, late = (measure(load(RUNS["70m-s0"], s), tok) for s in (16, 143000))
    print("70m max prefix: step16 %.3f, step143000 %.3f; loss gap %.3f, %.3f" %
          (early["prefix"].max(), late["prefix"].max(), early["loss_gap"], late["loss_gap"]))
    assert late["prefix"].max() > early["prefix"].max() + 0.3 and late["prefix"].max() >= FORM
    assert late["loss_gap"] > 1.0 > abs(early["loss_gap"])
    try:
        load("EleutherAI/pythia-160m-seed2", 16)
        raise RuntimeError("held-out run was not refused")
    except AssertionError:
        pass
    print("selftest OK")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "--selftest":
        selftest()
    elif args[0] == "--summary":
        summary(args[1:] or list(RUNS))
    else:
        run = args[0]
        assert run in RUNS, f"{run} is not a dev run; held-out runs are refused"
        steps = list(GRID) if args[1:] == ["all"] else [int(a) for a in args[1:]]
        assert steps and set(steps) <= set(GRID), steps
        os.makedirs(OUT, exist_ok=True)
        tok = AutoTokenizer.from_pretrained(RUNS[run])
        for step in steps:
            t0 = time.time()
            r = measure(load(RUNS[run], step), tok)
            np.savez(f"{OUT}/{run}-t{step}.npz", host=f"{platform.node()} cpu torch{torch.__version__}", T=T, n_seq=N_SEQ,
                     **{k: np.float32(v) for k, v in r.items()})
            print(f"{run}-t{step}: max prefix {r['prefix'].max():.3f}, loss gap {r['loss_gap']:.3f}, "
                  f"sepmatch colon {r['sepmatch_colon'].max():.3f} none {r['sepmatch_none'].max():.3f}  ({time.time() - t0:.0f}s)", flush=True)
