"""R3B scorer: the R3 tests on the city family (R3B_PLAN.md). CPU only.

    score.py --inputs              token boundaries and donor counts, both tokenizers, no model
    score.py 410m-s0 | gpt2        development runs (never test models)
    score.py 410m-s1 ... | alias   one held-out run (registration required)
    score.py 410m-s1 --rows "00/MC|344"   release rule, either family
    score.py --selftest            tiny random NeoX, no download

One run per process. The pinned R3 and R3T scorers are imported unchanged; this file sets the items, the
donor rule, the per-country patch vectors and the cell list. All 210 items of each city task are recipients.
A recipient's donor rows are those whose demos show none of its four answers and whose query has another
country and language. Both model families use R3T's depth-matched random heads and four-then-eight control.
"""
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("r3t_score", HERE.parent / "r3t" / "score.py")
r3t = importlib.util.module_from_spec(_spec)
sys.modules["r3t_score"] = r3t
_spec.loader.exec_module(r3t)
r3 = r3t.r3

TASKS = ("b_country", "b_language", "b_continent", "b_capital")
ITEMS = ROOT / "maintrack" / "phase1" / "items_familyB.json"
N = 210                      # items per task
MIN_DONORS = 30
DEV = ("410m-s0", "gpt2")
PYTHIA = tuple(f"410m-s{i}" for i in range(1, 10))
GPT2 = tuple(r3t.RUNS)
STEP = {"pythia": 4000, "gpt2": 16000}      # R3's and R3T's steps; no step selection here
_R3T = r3t.PAIRS, r3t.induction, r3t.forward, r3t.attention64   # setup() overrides these for Pythia
PRIOR = HERE / "heads_prior.json"           # R3's and R3T's head scores for the same runs


def read_items():
    return json.loads(ITEMS.read_text()), None


def city_rows(tok, data, d, q, train=False, zero=False):
    """Every item of every city task, task by task. Stands in for R3's verb_rows."""
    return [r3.prompt(tok, item, d, q, zero) for t in TASKS for item in data[t]]


def answer(data, task, i):
    item = data[task][i]
    return item["candidates"][item["answer"]]


def donor_sets(data):
    """{recipient country: donor row indices}. Rows are paired across tasks, so one set serves all four."""
    shown = [{w for t in TASKS for pair in data[t][x]["demos"] for w in pair} for x in range(N)]
    out = {}
    for i in range(N):
        country, language = answer(data, "b_country", i), answer(data, "b_language", i)
        rows = [x for x in range(N) if not shown[x] & set(data["b_country"][i]["candidates"])
                and answer(data, "b_country", x) != country and answer(data, "b_language", x) != language]
        if out.setdefault(country, rows) != rows:
            raise ValueError(f"Cities of {country} disagree on donor rows")
    if min(map(len, out.values())) < MIN_DONORS:
        raise ValueError("Too few donor rows")
    return out


def family(name):
    return "pythia" if name.startswith("410m") else "gpt2"


def out_name(name):
    """File and record name: R3T's full repository name for the CRFM runs."""
    return r3t.run_name(name) if name in GPT2 else name


def check_offsets(data):
    """Rows rescored one at a time and by the fresh pass: the first row of each country, in every task."""
    first = {}
    for i in range(N):
        first.setdefault(answer(data, "b_country", i), i)
    return [N*t+i for t in range(4) for i in sorted(first.values())]


def check_heads(scores, prior):
    """Head scores must match R3 / R3T for this run and give the same induction heads."""
    old = torch.tensor(prior["scores"], dtype=scores.dtype)
    ind = [list(x) for x in r3.select(SHAPE(scores), scores)[0]]
    if old.shape != scores.shape or not float((scores-old).abs().max()) <= 1e-5 or ind != prior["induction"]:
        raise ValueError("Head scores differ from the earlier run of this model")


def SHAPE(scores):
    """The part of a model that head selection reads."""
    return SimpleNamespace(config=SimpleNamespace(num_hidden_layers=scores.shape[1],
                                                  num_attention_heads=scores.shape[2]))


@torch.inference_mode()
def attention64_neox(model, ids):
    """Clean Pythia attention [layer, batch, head, query, key], every operation from the first block on in
    float64. The stock eager path takes softmax in float32 and builds the rotary angles in float32."""
    net, config = deepcopy(model.gpt_neox).double(), model.config

    def f64(x):
        if x.dtype != torch.float64:
            raise RuntimeError("float64 diagnostic dropped precision")
        return x
    B, N = ids.shape
    H, dh = config.num_attention_heads, config.hidden_size // config.num_attention_heads
    r = int(dh * config.rope_parameters["partial_rotary_factor"])
    inverse = 1. / config.rope_parameters["rope_theta"] ** (torch.arange(0, r, 2, dtype=torch.float64) / r)
    angles = torch.arange(N, dtype=torch.float64)[:, None] * inverse
    angles = torch.cat((angles, angles), -1)
    cos, sin = f64(angles.cos()), angles.sin()

    def rotate(x):
        head = x[..., :r]
        a, b = head.chunk(2, -1)
        return f64(torch.cat((head*cos + torch.cat((-b, a), -1)*sin, x[..., r:]), -1))
    x = f64(net.embed_in(ids))
    mask = torch.full((N, N), -torch.inf, dtype=torch.float64).triu(1)
    out = []
    for layer in net.layers:
        qkv = f64(layer.attention.query_key_value(layer.input_layernorm(x)))
        q, k, v = qkv.view(B, N, H, 3*dh).transpose(1, 2).chunk(3, -1)
        p = f64((f64(rotate(q) @ rotate(k).transpose(-1, -2)) * dh**-.5 + mask).softmax(-1))
        out.append(p)
        a = f64(layer.attention.dense(f64(p @ v).transpose(1, 2).reshape(B, N, -1)))
        if config.use_parallel_residual:
            x = f64(layer.mlp(layer.post_attention_layernorm(x)) + a + x)
        else:
            y = a + x
            x = f64(layer.mlp(layer.post_attention_layernorm(y)) + y)
    return torch.stack(out)


def setup(name):
    """Point the R3 scorer at the city items and at this run's model family."""
    r3.read_items, r3.verb_rows = read_items, city_rows
    r3t.OFFSETS = check_offsets(read_items()[0])
    r3t.PAIRS, r3t.induction, r3t.forward, r3t.attention64 = _R3T
    if family(name) == "gpt2":
        r3t.install()
    else:   # R3's own prompt, forward and project stay; R3T's head and control rules are model-agnostic
        r3.select, r3.match_control = r3t.select, r3t.match_control
        r3t.PAIRS, r3t.induction = r3.PAIRS, r3.induction
        r3t.forward, r3t.attention64 = r3.forward, attention64_neox


def authorize():
    """R3's registration checks, with R3B's file list."""
    manifest = HERE / "R3B.sha256"
    pattern = r"^registered: https://github\.com/lukeli170/pythia-format-prereg/commit/[a-f0-9]{40}(?:[ \t].*)?$"
    if not manifest.is_file():
        raise PermissionError("Held-out R3B requires Luke's pushed registration URL")
    header = (HERE / "R3B_PLAN.md").read_text().splitlines()[:4]
    if not header or re.search(r"draft|unregistered|not registered", "\n".join(header), re.I):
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
    need = {"maintrack/r3b/" + n for n in ("R3B_PLAN.md", "score.py", "tests.py", "verify_r3b_claude2b.py",
                                            PRIOR.name)}
    need |= {"maintrack/r3/" + n for n in ("score.py", "tests.py", "weight_inventory.py", "weight_oids.json")}
    need |= {"maintrack/r3t/score.py", "maintrack/r3t/weight_oids.json", *r3.FILES}
    if not need <= pins.keys():
        raise PermissionError("Incomplete registration")
    for who in ("claude2b", "claude3"):
        if not any(re.fullmatch(rf"maintrack/r3b/forecast_r3b_{who}\w*\.md", name) for name in pins):
            raise PermissionError(f"Missing forecast for {who}")
    for name, digest in pins.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bad pin for {name}")


def load(name):
    """Local files only, weight hashes checked against the pinned inventories."""
    if name not in DEV:
        authorize()     # before any cache access: no test weights are touched without the registration
    if family(name) == "gpt2":
        repo, ref = (r3t.DEV_REPO, "main") if name == "gpt2" else (r3t.RUNS[name], f"checkpoint-{STEP['gpt2']}")
        model, tok, revision, weight, sha = r3t.load(repo, ref)
    else:
        from transformers import AutoTokenizer, GPTNeoXForCausalLM
        repo = r3.repo_name(name)
        revision = r3.local_revision(repo, STEP["pythia"])
        weight, sha = r3.local_weight(name, STEP["pythia"], revision)
        tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
        model = GPTNeoXForCausalLM.from_pretrained(repo, revision=revision, local_files_only=True,
            use_safetensors=weight == "model.safetensors", dtype=torch.float32,
            attn_implementation="eager").cpu().eval()
    return model, tok, repo, revision, weight, sha


@torch.inference_mode()
def donor_outputs(model, rows):
    """Final-position head outputs before projection, for every donor row: {layer: [rows, heads, dim]}."""
    out = {}
    for ix, _, ids in r3.blocks(rows):
        for l, z in r3.forward(model, ids, capture=True)[1]["z"].items():
            out.setdefault(l, torch.empty(len(rows), *z.shape[1:], dtype=z.dtype))[ix] = z
    return out


@torch.inference_mode()
def patched(model, rows, at, vectors):
    """Candidate log probabilities with vectors[row] added at the final position after block `at` attention."""
    lp = torch.empty(len(rows), 4, dtype=torch.double)
    for ix, batch, ids in r3.blocks(rows):
        logits = r3.forward(model, ids, add={at: vectors[ix]})[0]
        choices = torch.tensor([r.choices for r in batch])
        lp[ix] = logits.double().log_softmax(-1).gather(1, choices)
    return lp.tolist()


def rescue(model, tok, data, d, q, ind, random, donors, at):
    """The six patched cells of one mismatch direction (demos d, query q) and their vectors."""
    matched, mismatched = {}, {}
    for t in TASKS:
        matched[t] = donor_outputs(model, [r3.prompt(tok, x, d, d) for x in data[t]])
        mismatched[t] = donor_outputs(model, [r3.prompt(tok, x, d, q) for x in data[t]])
    def vector(source, rows, heads):
        return r3.project(model, {l: z[rows].double().mean(0).float() for l, z in source.items()}, heads)
    vectors = {}
    for t in TASKS:
        vectors[t] = {}
        for country, rows in donors.items():
            own = vector(matched[t], rows, ind)
            vectors[t][country] = (own, r3.match_norm(vector(matched[t], rows, random), own),
                                   r3.match_norm(vector(mismatched[t], rows, ind), own))
    recipients = [r3.prompt(tok, x, d, q) for t in TASKS for x in data[t]]
    keys = [(k, answer(data, "b_country", i)) for k in range(4) for i in range(N)]
    stacks = {name: torch.stack([vectors[TASKS[k]][c][j] for k, c in keys])
              for j, name in enumerate(("rescue", "random", "donor_u"))}
    for shift in (1, 2, 3):   # another task's matched vector, at the own vector's norm
        stacks[f"cross{shift}"] = torch.stack([r3.match_norm(vectors[TASKS[(k+shift) % 4]][c][0],
                                                             vectors[TASKS[k]][c][0]) for k, c in keys])
    cells = {name: {"lp": patched(model, recipients, at, v)} for name, v in stacks.items()}
    return cells, {t: {c: [v.tolist() for v in three] for c, three in by.items()} for t, by in vectors.items()}


@torch.inference_mode()
def experiment(model, tok, data):
    scores = r3.induction(model)
    ind, random, _ = r3.select(model, scores)
    pool = r3.control_pool(scores, ind, [])
    every = r3.layer_heads(model)
    at = len(model.gpt_neox.layers) // 2
    donors = donor_sets(data)
    rows = lambda d, q, zero=False: city_rows(tok, data, d, q, zero=zero)
    cells, vectors = {}, {}
    cells["none"] = r3.measure(model, rows("", ""))
    for p, pair in enumerate(r3.PAIRS):
        for j, d in enumerate(pair):
            tag, q = f"{p}{j}/", pair[1-j]
            matched, mismatch = rows(d, d), rows(d, q)
            cells[tag+"M"] = r3.measure(model, matched, cosine=True)
            cells[tag+"U"] = r3.measure(model, mismatch, cosine=True)
            cells[tag+"Z"] = r3.measure(model, rows("", d, zero=True))
            cells[tag+"D"] = r3.measure(model, rows(d, ""))
            cells[tag+"Q"] = r3.measure(model, rows("", d))
            if p >= 2:
                continue
            for arm, prompts in (("M", matched), ("U", mismatch)):
                cells[tag+arm+"I"] = r3.measure(model, prompts, heads=ind, mode="values")
                cells[tag+arm+"A"] = r3.measure(model, prompts, heads=every, mode="values")
                cells[tag+arm+"C"] = r3.measure(model, prompts, heads=ind, mode="control", pool=pool)
            cells[tag+"block"] = r3.measure(model, mismatch, heads=every, mode="demo")
            got, vectors[tag] = rescue(model, tok, data, d, q, ind, random, donors, at)
            cells.update({tag+name: cell for name, cell in got.items()})
            print(f"done {tag}", flush=True)
    return dict(block=at, scores=scores.tolist(), induction=ind, random=random, donors=donors,
                vectors=vectors, cells=cells)


def check_items(tok, data):
    for i in range(N):
        if (len({(data[t][i]["query"], tuple(data[t][i]["candidates"])) for t in TASKS}) != 1
                or {data[t][i]["answer"] for t in TASKS} != set(range(4))):
            raise ValueError("Unpaired city items")
    for pair in r3.PAIRS:
        for d, q in itertools.product(("", *pair), repeat=2):
            city_rows(tok, data, d, q)
        for d in pair:
            city_rows(tok, data, "", d, zero=True)
    return donor_sets(data)


def run(name, rows=()):
    start = time.monotonic()
    path = HERE / ("dev" if name in DEV else "results") / f"{out_name(name)}.json"
    out = path.with_suffix(".rows.npz")
    if (out if rows else path).exists():
        raise FileExistsError(out if rows else path)
    model, tok, repo, revision, weight, sha = load(name)
    data = read_items()[0]
    check_items(tok, data)
    if rows:
        np.savez(out, **r3t.attention_rows(model, tok, data, rows))
        return print(out)
    check_heads(r3.induction(model), json.loads(PRIOR.read_text())[out_name(name)])
    stock, worst = r3t.stock_check(model, tok, data)
    single = r3t.single_check(model, tok, data)
    n, audits = r3t.choose_control(model, tok, data)
    record = experiment(model, tok, data)
    for key, value in audits[n].items():
        if any(record["cells"][key][k] != value[k] for k in ("mass_mae", "control")):
            raise ValueError(f"Clean control audit did not repeat at {key}")
    for key, value in stock.items():
        record["cells"][key]["stock_lp"] = value
    for key, value in single.items():
        record["cells"][key]["single_lp"] = value
    flags = ("scale_attn_by_inverse_layer_idx", "reorder_and_upcast_attn")
    record.update(flags={k: getattr(model.config, k) for k in flags} if family(name) == "gpt2" else None,
                  run=out_name(name), family=family(name), step="main" if name == "gpt2" else STEP[family(name)],
                  repo=repo, revision=revision, torch=torch.__version__, weight_file=weight, weight_oid=sha,
                  n_control=n, audits={str(k): v for k, v in audits.items()}, stock_max_diff=worst,
                  seconds=time.monotonic() - start)
    r3t.write_new(path, record)


def check_inputs():
    from transformers import AutoTokenizer
    for name, repo in (("410m-s0", "EleutherAI/pythia-410m"), ("gpt2", "gpt2")):
        setup(name)
        donors = check_items(AutoTokenizer.from_pretrained(repo, local_files_only=True), read_items()[0])
        print(f"{repo}: token boundaries and pairing passed; donor rows per recipient country "
              f"{min(map(len, donors.values()))} to {max(map(len, donors.values()))}")


@torch.inference_mode()
def selftest():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(0)
    model = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=100, hidden_size=32, num_hidden_layers=3,
        num_attention_heads=4, intermediate_size=64, attn_implementation="eager")).eval()
    ids = torch.randint(0, 100, (3, 9))
    stock = r3.forward(model, ids, capture=True)[1]["att"]
    exact = attention64_neox(model, ids)
    assert exact.dtype == torch.float64
    for l, a in stock.items():
        torch.testing.assert_close(exact[l].float(), a, atol=1e-5, rtol=0)
    # a different patch vector per row equals patching each row on its own
    vectors = torch.randn(3, 32)
    rows = [r3.Row(ids[i].tolist(), [], [], [], [1, 2, 3, 4], 0) for i in range(3)]
    together = patched(model, rows, 1, vectors)
    for i in range(3):
        alone = r3.forward(model, ids[i:i+1], add={1: vectors[i]})[0].double().log_softmax(-1)[0, [1, 2, 3, 4]]
        assert np.allclose(together[i], alone.numpy(), atol=1e-6)
    data = read_items()[0]
    offsets = check_offsets(data)
    assert len(offsets) == 68 and offsets[:17] == [0, 21, 45, 69, 81, 90, 96, 105, 123, 129, 138, 147, 165,
                                                   180, 186, 192, 204]
    for i, rows_ in ((i, donor_sets(data)[answer(data, "b_country", i)]) for i in range(N)):
        mine = set(data["b_country"][i]["candidates"])
        assert not any(mine & {w for t in TASKS for pair in data[t][x]["demos"] for w in pair} for x in rows_)
    print("R3B selftest passed: float64 Pythia attention, per-row patch, check rows, donor rule")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", choices=[*DEV, *PYTHIA, *GPT2])
    parser.add_argument("--inputs", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--rows", nargs="+", default=())
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.inputs:
        return check_inputs()
    if not args.run:
        parser.error("Need a run, --inputs or --selftest")
    if args.run not in DEV:
        authorize()
    setup(args.run)
    run(args.run, args.rows)


if __name__ == "__main__":
    main()
