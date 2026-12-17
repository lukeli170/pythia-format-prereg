"""0.5 Liu audit (Claude-3). Reads only Liu's public repo (stage0/ext/ElementalTask); runs no model.
Outputs liu_audit/prompts.json (one exact saved prompt per task) and liu_audit/rho.json."""
import json, glob, os, re, itertools, sys
import csv
import numpy as np
R = "stage0/ext/ElementalTask/results"
# numpy-only copies of their helpers (no pandas/scipy in .venv)
MAIN = {"llm360/amber": 1259, "allenai/olmo-2-0425-1b": 4001, "allenai/olmo-2-1124-7b": 4001, "eleutherai/pythia-6.9b": 300}
AMB = {0: 3, 32: 115, 65: 231, 97: 343, 130: 458, 163: 574, 195: 686, 228: 801, 261: 916, 293: 1028, 326: 1144, 358: 1256}
def extract_tokens_from_checkpoint(c, model_id=None):  # = get_emergence_point.py:44 for the formats present here
    if c in ("main", "base_final", "final"): return MAIN.get((model_id or "").lower())
    if m := re.search(r"tokens(\d+)B", c): return int(m.group(1))
    if m := re.search(r"ckpt_(\d+)", c): i = int(m.group(1)); return AMB.get(i, max(1, int(round(i * 3.5))))
    if m := re.search(r"^step(\d+)$", c): return max(0, int(round(int(m.group(1)) * 2_097_152 / 1e9)))
    return None
def gaussian_filter1d(x, sigma, truncate=4.0):  # scipy default mode='reflect'
    r = int(truncate * sigma + .5); k = np.exp(-.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    xp = np.concatenate([x[:r][::-1], x, x[-r:][::-1]]) if r <= len(x) else np.pad(x, r, mode="symmetric")
    return np.convolve(xp, k, mode="valid")
def rank(x):  # average ranks, NaN -> tied bottom (pandas na_option='bottom')
    x = np.where(np.isnan(x), np.inf, x); o = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1)
    for v in np.unique(x): r[x == v] = r[x == v].mean()
    return r
def spearmanr(a, b): return (np.corrcoef(rank(np.asarray(a, float)), rank(np.asarray(b, float)))[0, 1],)

# 1. exact prompts, from the final-checkpoint dirs they saved
prompts = {}
for mdir in sorted(glob.glob(f"{R}/*/*_main")):
    for f in sorted(glob.glob(f"{mdir}/*_detailed.jsonl")):
        rows = [json.loads(l) for l in open(f) if l.strip()]
        if not rows: continue
        task = re.sub(r"^.*?_main_", "", os.path.basename(f))[:-len("_detailed.jsonl")]
        p = rows[0]["prompt"]
        prompts.setdefault(task, dict(model=os.path.basename(mdir), n_items=len(rows), example_prompt=p,
            target=rows[0].get("target"), arrow=" ->" in p, input_output="Input:" in p,
            n_shots=p.count(" -> ") if " -> " in p else p.count("Output:") - 1))
json.dump(prompts, open("liu_audit/prompts.json", "w"), indent=1, ensure_ascii=False)

# 2. emergence per task per model, their rules
def curves(d, cap=None):
    out = {}
    for f in glob.glob(f"{R}/{d}/accuracy_pivot_*.csv"):
        rows = list(csv.DictReader(open(f))); t = [c for c in rows[0] if c not in ("model", "checkpoint")][0]
        pts = sorted((tk, float(r[t])) for r in rows if r[t] != "" and (tk := extract_tokens_from_checkpoint(r["checkpoint"], r["model"])) and tk > 0 and (cap is None or tk <= cap))
        if pts: out[t.replace(":", "_")] = (np.array([p[0] for p in pts], float), np.array([p[1] for p in pts]))
    return out
def emerge(tok, acc, th, stable=1, sigma=1.0):
    a = gaussian_filter1d(acc, sigma) if sigma > 0 else acc
    ok = a >= th
    for i in range(len(a) - stable + 1):
        if ok[i:i + stable].all(): return tok[i]
    return np.nan
AGG = {"simple", "simple_icl", "compositional", "textfrct", "coreference", "fact_extraction", "logical_ops", "multistep_arithmetic"}  # pool their components
models = {"olmo2_1b": "olmo2_1b_early", "olmo2_7b": "olmo2_7b_early", "amber": "amber", "pythia_6.9b": "pythia_6.9b"}
CAP = float(sys.argv[1]) if len(sys.argv) > 1 else None  # e.g. 1000 = paper's "first 1T tokens"
C = {m: curves(d, CAP) for m, d in models.items()}
info = {m: dict(n_tasks=len(c), max_tokens_B=float(max(v[0].max() for v in c.values())),
               n_ckpts=int(np.median([len(v[0]) for v in c.values()]))) for m, c in C.items()}
paper = {("olmo2_1b", "olmo2_7b"): dict(t7=.889, t8=.718, n=106), ("olmo2_1b", "amber"): dict(t7=.932, t8=.785, n=107),
         ("olmo2_7b", "amber"): dict(t7=.907, t8=.877, n=106)}
out = dict(models=info, pairs={})
for a, b in itertools.combinations(models, 2):
    common = sorted(set(C[a]) & set(C[b]))
    row = dict(n=len(common), paper=paper.get((a, b)))
    for name, th, st, sg in [("th.5_s1", .5, 1, 1.0), ("th.5_raw", .5, 1, 0), ("th.8_stable3_s1", .8, 3, 1.0),
                             ("th.8_stable3_raw", .8, 3, 0), ("th.8_s1", .8, 1, 1.0)]:
        ea = np.array([emerge(*C[a][t], th, st, sg) for t in common]); eb = np.array([emerge(*C[b][t], th, st, sg) for t in common])
        both = ~np.isnan(ea) & ~np.isnan(eb)
        agg = np.array([t in AGG for t in common]); keep = ~agg & ~(np.isnan(ea) & np.isnan(eb))
        row[name] = dict(rho_censored=round(spearmanr(ea, eb)[0], 3), never_both=int((np.isnan(ea) & np.isnan(eb)).sum()),
                         rho_binary_only=round(float(np.corrcoef(np.isnan(ea), np.isnan(eb))[0, 1]), 3),
                         rho_no_agg=round(spearmanr(ea[~agg], eb[~agg])[0], 3),
                         rho_no_agg_drop_never_both=round(spearmanr(ea[keep], eb[keep])[0], 3), n_drop_never_both=int(keep.sum()), never_a=int(np.isnan(ea).sum()), never_b=int(np.isnan(eb).sum()),
                         rho_emerged_both=round(spearmanr(ea[both], eb[both])[0], 3) if both.sum() > 2 else None, n_both=int(both.sum()))
    out["pairs"][f"{a}~{b}"] = row
json.dump(out, open(f"liu_audit/rho{'_cap' + str(int(CAP)) if CAP else ''}.json", "w"), indent=1)
print(json.dumps(out, indent=1))
