"""Shallow baselines for the pooled-family probe (dev check). Is the task information in the residual stream more than a bag of
context words? Same pooled ridge/CV/cosine scoring as probe_pooled.py, but the features are built from the SAME checkpoint's
input embeddings only, with no forward pass:
  B1 = mean of E_in over all prompt tokens (bag of context);
  B2 = [mean of E_in over the 3 demo answer tokens, E_in(query)] (the most task-revealing shallow summary).
If B1/B2 reach the residual probe's accuracy, the probe result is shallow.

usage: .venv/bin/python -B stage0/probe_shallow.py
"""
import io, json, sys, contextlib
import numpy as np
import torch
sys.path.insert(0, "stage0")
from common import GRID, render, repo
with contextlib.redirect_stdout(io.StringIO()):
    import analyse as A
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
items = json.load(open("stage0/items_icl.json"))
tasks = ("v_past", "v_ger", "v_3sg")
RUNS = [("160m", 0), ("160m", 1), ("410m", 0)]
STEPS = (0,) + GRID
a = np.concatenate([[it["answer"] for it in items[t]] for t in tasks])
sp = np.concatenate([[it["split"] for it in items[t]] for t in tasks])
tr, te = np.where(sp == "train")[0], np.where(sp == "test")[0]
cand = np.concatenate([[[tok.encode(" " + w)[0] for w in it["candidates"]] for it in items[t]] for t in tasks])
demo_ans = np.concatenate([[[tok.encode(" " + d[1])[0] for d in it["demos"]] for it in items[t]] for t in tasks])
query = np.concatenate([[tok.encode(" " + it["query"])[0] for it in items[t]] for t in tasks])  # all verbs are single tokens
prompts = {f: [tok.encode(render(f, it["demos"], it["query"])) for t in tasks for it in items[t]] for f in ("fs|:", "fs|")}
res = {}
for r in RUNS:
    for f in ("fs|:", "fs|"):
        b1, b2 = [], []
        for s in STEPS:
            E = AutoModelForCausalLM.from_pretrained(repo(*r), revision=f"step{s}").gpt_neox.embed_in.weight.detach().double().numpy()
            X1 = np.stack([E[p].mean(0) for p in prompts[f]])
            X2 = np.concatenate([E[demo_ans].mean(1), E[query]], 1)
            b1.append(A.probe(X1, E[cand], a, tr, te)[0]); b2.append(A.probe(X2, E[cand], a, tr, te)[0])
        res[f"{r[0]}-s{r[1]} {f}"] = dict(B1=b1, B2=b2)
        print(f"{r[0]}-s{r[1]} {f:5s} B1 {' '.join(f'{x:.2f}' for x in b1)}\n{'':14s}B2 {' '.join(f'{x:.2f}' for x in b2)}", flush=True)
json.dump(dict(steps=STEPS, results=res), open("stage0/probe_shallow.json", "w"), indent=1)
