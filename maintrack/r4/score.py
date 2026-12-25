"""R4 scorer (R4_PLAN.md): R3 and R3B's tests on five larger Pythia models, all in float64. CPU only.

    score.py --selftest              tiny random NeoX, no download
    score.py 410m-s0 verbs|city      development run (never a test model)
    score.py 1b heads                head scores on random tokens; all five before any item (registration)
    score.py 1b verbs|city           one held-out run (registration required)

The pinned R3, R3T and R3B files are imported unchanged. What differs: the stock library computes
attention softmax and rotary angles in float32 (replaced here), and patch vectors are not rounded.
"""
import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("r3b_score", HERE.parent / "r3b" / "score.py")
r3b = importlib.util.module_from_spec(_spec)
sys.modules["r3b_score"] = r3b
_spec.loader.exec_module(r3b)
r3, r3t = r3b.r3, r3b.r3t
VERB_ROWS, VERB_ITEMS = r3.verb_rows, r3.read_items      # before r3b.setup() swaps in the city ones

MODELS = dict((n, "EleutherAI/pythia-" + n) for n in
              ("1b", "1b-deduped", "1.4b-deduped", "2.8b", "2.8b-deduped"))
DEV = {"410m-s0": "EleutherAI/pythia-410m"}
STEP = 4000
GATE = .40                     # R3's induction-score floor
WEIGHTS = HERE / "weights.json"


def exact_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """The library's eager attention with the softmax in float64."""
    weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        weights = weights + attention_mask
    if weights.dtype != torch.float64:
        raise RuntimeError("Attention lost double precision")
    weights = weights.softmax(-1)
    if not float((weights.sum(-1)-1).abs().max()) <= 1e-12:
        raise RuntimeError("Attention rows do not sum to one")
    return torch.matmul(weights, value).transpose(1, 2).contiguous(), weights


def exact_rotary(self, x, position_ids):
    """Rotary angles and frequencies in float64; the stock buffer is float32."""
    half = self.inv_freq.shape[0]
    theta = self.config.rope_parameters["rope_theta"]
    inverse = 1. / theta ** (torch.arange(0, 2*half, 2, dtype=torch.float64) / (2*half))
    freqs = position_ids[..., None].double() * inverse
    angles = torch.cat((freqs, freqs), dim=-1)
    return angles.cos().to(x.dtype), angles.sin().to(x.dtype)


def double_precision():
    from transformers.models.gpt_neox import modeling_gpt_neox as neox
    torch.set_default_dtype(torch.float64)
    neox.eager_attention_forward = exact_attention
    neox.GPTNeoXRotaryEmbedding.forward = exact_rotary


def rescue(model, tok, data, d, q, ind, random, donors, at):
    """R3B's rescue without its float32 rounding of the mean head outputs. Same cells, same vectors."""
    matched, mismatched = {}, {}
    for t in r3b.TASKS:
        matched[t] = r3b.donor_outputs(model, [r3.prompt(tok, x, d, d) for x in data[t]])
        mismatched[t] = r3b.donor_outputs(model, [r3.prompt(tok, x, d, q) for x in data[t]])

    def vector(source, rows, heads):
        return r3.project(model, {l: z[rows].mean(0) for l, z in source.items()}, heads)
    vectors = {}
    for t in r3b.TASKS:
        vectors[t] = {}
        for country, rows in donors.items():
            own = vector(matched[t], rows, ind)
            vectors[t][country] = (own, r3.match_norm(vector(matched[t], rows, random), own),
                                   r3.match_norm(vector(mismatched[t], rows, ind), own))
    recipients = [r3.prompt(tok, x, d, q) for t in r3b.TASKS for x in data[t]]
    keys = [(k, r3b.answer(data, "b_country", i)) for k in range(4) for i in range(r3b.N)]
    stacks = {name: torch.stack([vectors[r3b.TASKS[k]][c][j] for k, c in keys])
              for j, name in enumerate(("rescue", "random", "donor_u"))}
    for shift in (1, 2, 3):
        stacks[f"cross{shift}"] = torch.stack([r3.match_norm(vectors[r3b.TASKS[(k+shift) % 4]][c][0],
                                                             vectors[r3b.TASKS[k]][c][0]) for k, c in keys])
    cells = {name: {"lp": r3b.patched(model, recipients, at, v)} for name, v in stacks.items()}
    return cells, {t: {c: [v.tolist() for v in three] for c, three in by.items()} for t, by in vectors.items()}


@torch.inference_mode()
def verb_experiment(model, tok, verbs, ind, random, pool):
    """R3's cells for the two main separator pairs: only those the R4 tests use, plus no-demo controls."""
    at = len(model.gpt_neox.layers) // 2
    cells, vectors = {"none": r3.measure(model, r3.verb_rows(tok, verbs, "", ""))}, {}
    for p, pair in enumerate(r3.PAIRS[:2]):
        for j, d in enumerate(pair):
            tag, q = f"{p}{j}/", pair[1-j]
            matched, mismatch = r3.verb_rows(tok, verbs, d, d), r3.verb_rows(tok, verbs, d, q)
            cells[tag+"M"] = r3.measure(model, matched)
            cells[tag+"U"] = r3.measure(model, mismatch)
            cells[tag+"Z"] = r3.measure(model, r3.verb_rows(tok, verbs, "", d, zero=True))
            for arm, rows in (("M", matched), ("U", mismatch)):
                cells[tag+arm+"I"] = r3.measure(model, rows, heads=ind, mode="values")
                cells[tag+arm+"C"] = r3.measure(model, rows, heads=ind, mode="control", pool=pool)
            got = {name: [] for name in ("rescue", "random", "donor_u")}
            vectors[tag] = {}
            for k, task in enumerate(r3.VERBS):
                mean = lambda demo, query: {l: z.mean(0) for l, z in r3b.donor_outputs(
                    model, [r3.prompt(tok, x, demo, query) for x in verbs[task][:100]]).items()}
                same, other = mean(d, d), mean(d, q)
                own = r3.project(model, same, ind)
                three = dict(rescue=own, random=r3.match_norm(r3.project(model, same, random), own),
                             donor_u=r3.match_norm(r3.project(model, other, ind), own))
                vectors[tag][task] = [v.tolist() for v in three.values()]
                for name, v in three.items():
                    got[name].extend(r3.measure(model, mismatch[100*k:100*k+100], add={at: v})["lp"])
            cells.update({tag+name: {"lp": lp} for name, lp in got.items()})
            print(f"done {tag}", flush=True)
    return dict(block=at, vectors=vectors, cells=cells)


def authorize():
    """R3B's registration checks, with R4's file list."""
    manifest, plan = HERE / "R4.sha256", HERE / "R4_PLAN.md"
    pattern = r"^registered: https://github\.com/lukeli170/pythia-format-prereg/commit/[a-f0-9]{40}(?:[ \t].*)?$"
    if not manifest.is_file():
        raise PermissionError("Held-out R4 requires Luke's pushed registration URL")
    if re.search(r"draft|unregistered|not frozen|not posted", "\n".join(plan.read_text().splitlines()[:4]), re.I):
        raise PermissionError("Plan still under review")
    pins, urls = {}, 0
    for line in manifest.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if re.fullmatch(pattern, line):
            urls += 1
            continue
        match = re.fullmatch(r"([a-f0-9]{64})  (\S+)", line)
        if not match:
            raise ValueError("Malformed registration line")
        digest, name = match.groups()
        if name in pins or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Duplicate or invalid registration path")
        pins[name] = digest
    if urls != 1:
        raise PermissionError("Need one registration commit URL")
    need = {"maintrack/r4/" + n for n in ("R4_PLAN.md", "score.py", "tests.py", "verify_r4_claude2b.py",
                                           WEIGHTS.name)}
    need |= {"maintrack/r3/score.py", "maintrack/r3t/score.py", "maintrack/r3b/score.py",
             "maintrack/r3b/tests.py", "maintrack/r3/weight_inventory.py", "maintrack/r4/fetch.py", *r3.FILES}
    if not need <= pins.keys():
        raise PermissionError("Incomplete registration")
    for who in ("claude2b", "claude3"):
        if not any(re.fullmatch(rf"maintrack/r4/forecast_r4\w*_{who}\w*\.md", name) for name in pins):
            raise PermissionError(f"Missing forecast for {who}")
    for name, digest in pins.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bad pin for {name}")


def locate(name):
    """Snapshot folder and weight hashes. Refuses any weight file that is not the pinned step-4000 one."""
    from huggingface_hub import try_to_load_from_cache
    repo = MODELS.get(name) or DEV[name]
    revision = r3.local_revision(repo, STEP)
    folder = Path(try_to_load_from_cache(repo, "config.json", revision=f"step{STEP}")).parent
    found = sorted(p.name for p in folder.iterdir() if p.suffix in (".safetensors", ".bin"))
    oids = {f: hashlib.file_digest((folder / f).open("rb"), "sha256").hexdigest() for f in found}
    if name in MODELS:
        pinned = json.loads(WEIGHTS.read_text())[repo]
        if oids != pinned:       # an extra stale file would be preferred by the library
            raise ValueError(f"Weight files differ from the pinned set: {name}")
    return repo, revision, oids


def load(repo, revision, oids, dtype):
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    from huggingface_hub import try_to_load_from_cache
    own = isinstance(try_to_load_from_cache(repo, "tokenizer.json", revision=revision), str)
    # the dev model's step folder holds no tokenizer; the library would silently return an empty one
    tok = AutoTokenizer.from_pretrained(repo, revision=revision if own else None, local_files_only=True)
    if len(tok) != 50277 or len(tok.encode(":", add_special_tokens=False)) != 1:
        raise ValueError(f"Empty or unexpected tokenizer for {repo}")
    model, info = GPTNeoXForCausalLM.from_pretrained(repo, revision=revision, local_files_only=True,
        use_safetensors=any(f.endswith(".safetensors") for f in oids), dtype=dtype,
        attn_implementation="eager", output_loading_info=True)
    check_loading(info)
    return model.cpu().eval(), tok


def check_loading(info):
    """from_pretrained fills missing tensors with random numbers and only warns: stop instead."""
    buffers = (".attention.bias", ".attention.masked_bias", ".rotary_emb.inv_freq")
    bad = list(info.get("missing_keys", ())) + list(info.get("mismatched_keys", ()))
    bad += [k for k in info.get("unexpected_keys", ()) if not k.endswith(buffers)]
    bad += list(info.get("error_msgs", ()))
    if bad:
        raise ValueError(f"Checkpoint does not match the model: {bad[:5]}")


def single_check(model, tok, data):
    """R3's batch check at the float64 limit: check rows alone against the batched values."""
    out = {}
    for name in sorted(r3t.CORE):
        rows = r3t.cell_rows(tok, data, name)
        single = np.asarray([r3.measure(model, [rows[i]])["lp"][0] for i in r3t.OFFSETS])
        batched = np.asarray(r3.measure(model, rows)["lp"])[r3t.OFFSETS]
        if not np.abs(single-batched).max() <= 1e-6 or not np.array_equal(single.argmax(1), batched.argmax(1)):
            raise ValueError(f"Batch check failed at {name}")
        out[name] = single.tolist()
    return out


def heads_path(name):
    return HERE / "results" / f"{name}-heads.json"


def heads(name):
    """The .40 gate: random tokens only, no test item."""
    path = heads_path(name)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True)
    r3b.setup("410m-s0")
    repo, revision, oids = locate(name)
    double_precision()
    model, _ = load(repo, revision, oids, torch.float64)
    scores = r3.induction(model)
    ind, random, _ = r3.select(model, scores)
    r3t.write_new(path, dict(run=name, repo=repo, revision=revision, weight_files=oids, dtype="float64",
                             torch=torch.__version__, scores=scores.tolist(), induction=ind, random=random,
                             top_score=float(scores[0].max())))


def stock_cells(model, tok, verbs):
    """Stock float32 log probabilities of the check rows of every main matched and mismatched cell."""
    out = {}
    with torch.inference_mode():
        for name in sorted(n for n in r3t.CORE if not n.endswith("/Z")):
            rows = r3t.cell_rows(tok, verbs, name)
            out[name] = r3.measure(model, [rows[i] for i in r3t.OFFSETS])["lp"]
    return out


def run(name, family):
    start = time.monotonic()
    path = HERE / ("dev" if name in DEV else "results") / f"{name}-{family}.json"
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True)
    gate = None
    if name in MODELS:                    # all five head files must exist before any item is scored
        gate = {m: json.loads(heads_path(m).read_text()) for m in MODELS}[name]
        if gate["top_score"] < GATE:
            return r3t.write_new(path, dict(run=name, family=family, status="below_gate",
                                            top_score=gate["top_score"]))
    r3b.setup("410m-s0")                  # R3's Pythia forward with R3T's head and control rules
    if r3.PAIRS[1] != ("¦", "^") or r3t.PAIRS != r3.PAIRS:
        raise RuntimeError("Not R3's separator pairs")
    if family == "verbs":
        r3.verb_rows, r3.read_items = VERB_ROWS, VERB_ITEMS
        r3t.OFFSETS = [100*t+i for t in range(4) for i in (0, 24, 49, 74, 99)]
    data = r3.read_items()[0]
    repo, revision, oids = locate(name)

    model, tok = load(repo, revision, oids, torch.float32)   # sanity reference, before anything is replaced
    stock = stock_cells(model, tok, data)
    del model
    gc.collect()

    double_precision()
    model, tok = load(repo, revision, oids, torch.float64)
    scores = r3.induction(model)
    record = dict(run=name, family=family, repo=repo, revision=revision, weight_files=oids, dtype="float64", step=STEP,
                  torch=torch.__version__, scores=scores.tolist(), top_score=float(scores[0].max()))
    if gate and not (revision == gate["revision"] and oids == gate["weight_files"]
                     and np.abs(scores.numpy()-np.asarray(gate["scores"])).max() <= 1e-6):
        raise ValueError("Model or head scores differ from the head file")
    worst, flips = 0., {}
    for cell, values in stock_cells(model, tok, data).items():
        a, b = np.asarray(values), np.asarray(stock[cell])
        worst = max(worst, float(np.abs(a-b).max()))
        flips[cell] = int((a.argmax(1) != b.argmax(1)).sum())
    if not worst <= .005:
        raise ValueError(f"float64 and stock float32 differ by {worst}")
    single = single_check(model, tok, data)
    n, audits = r3t.choose_control(model, tok, data)
    if family == "city":
        r3b.rescue = rescue
        got = r3b.experiment(model, tok, data)
    else:
        ind, random, _ = r3.select(model, scores)
        got = verb_experiment(model, tok, data, ind, random, r3.control_pool(scores, ind, []))
        got.update(induction=ind, random=random)
    for key, value in audits[n].items():
        if any(got["cells"][key][k] != value[k] for k in ("mass_mae", "control")):
            raise ValueError(f"Clean control audit did not repeat at {key}")
    for key, value in single.items():
        got["cells"][key]["single_lp"] = value
    record.update(got, status="scored", n_control=n, audits={str(k): v for k, v in audits.items()},
                  stock_max_diff=worst, stock_label_differences=flips, seconds=time.monotonic()-start)
    r3t.write_new(path, record)


def selftest():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(0)
    config = GPTNeoXConfig(vocab_size=100, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                           intermediate_size=64, attn_implementation="eager")
    ids = torch.randint(0, 100, (3, 9))
    model = GPTNeoXForCausalLM(config).eval()
    stock = r3.forward(model, ids, capture=True)[1]["att"]
    double_precision()
    model = model.double()
    mine = r3.forward(model, ids, capture=True)[1]["att"]
    other = r3b.attention64_neox(model, ids)            # R3B's separate float64 path
    for l, a in mine.items():
        assert a.dtype == torch.float64
        assert float((a.sum(-1)-1).abs().max()) <= 1e-12, "rows do not sum to one"
        assert float((a-other[l]).abs().max()) <= 1e-12, "the two float64 paths differ"
        torch.testing.assert_close(a.float(), stock[l].float(), atol=1e-5, rtol=0)
    try:
        authorize()
    except PermissionError:
        pass
    else:
        raise AssertionError("held-out scoring is open without a registration")
    print("R4 selftest passed: float64 softmax and rotary, matches R3B's path, registration closed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", choices=[*DEV, *MODELS])
    parser.add_argument("family", nargs="?", choices=["heads", "verbs", "city"])
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not args.run or not args.family:
        parser.error("Need a run and a family, or --selftest")
    if args.run not in DEV:
        authorize()          # before any cache access
    if args.family == "heads":
        if args.run in DEV:
            parser.error("heads is for the five test models")
        return heads(args.run)
    run(args.run, args.family)


if __name__ == "__main__":
    main()
