"""R3T scorer: R3 v1.6 on GPT-2 (R3T_PLAN.md). CPU only.

    score.py --selftest            tiny random GPT-2, no download
    score.py gpt2                  development run (OpenAI gpt2, never a test model)
    score.py --steps               step selection for the five CRFM runs (registration required)
    score.py alias|battlestar|...  one held-out run (registration required)

The R3 scorer is imported unchanged; install() replaces only its model-specific functions.
"""
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# Both scorers are named score.py, so load the pinned R3 one by path under its own name.
sys.path.append(str(HERE.parent / "r3"))     # for its weight_inventory import
_spec = importlib.util.spec_from_file_location("r3_score", HERE.parent / "r3" / "score.py")
r3 = importlib.util.module_from_spec(_spec)
sys.modules["r3_score"] = r3
_spec.loader.exec_module(r3)

DEV = "gpt2"
DEV_REPO = "openai-community/gpt2"    # the short id "gpt2" no longer serves the weights
RUNS = {"alias": "stanford-crfm/alias-gpt2-small-x21",
        "battlestar": "stanford-crfm/battlestar-gpt2-small-x49",
        "caprica": "stanford-crfm/caprica-gpt2-small-x81",
        "darkmatter": "stanford-crfm/darkmatter-gpt2-small-x343",
        "expanse": "stanford-crfm/expanse-gpt2-small-x777"}
STEPS = (16000, 20000, 30000, 40000)
PAIRS = ((":", " -"), ("~", "^"), (" =", " ->"), ("+", " |"))
BOS = 50256
INDUCTION_MIN = .40
K, MASS_LIMIT = r3.K, r3.MASS_LIMIT
CONTROL_HEADS = (4, 8)
OIDS = HERE / "weight_oids.json"      # {repo: {tag: {"revision": ..., "sha256": ...}}}
control_heads = 4                      # set per run by choose_control()


# ---- GPT-2 replacements for the NeoX parts ----

def prompt(tok, item, d, q, zero=False):
    encode = lambda s: tok.encode(s, add_special_tokens=False)

    def single(s):
        (idx,) = encode(s)
        return idx
    seq, values, seps, lines = [], [], [], []
    for key, value in ([] if zero else item["demos"]):
        lines.append(key + d + " " + value)
        seq.extend(encode(key))
        if d:
            seps.append(len(seq) + 1)
            seq.append(single(d))
        values.append(len(seq) + 1)
        seq += [single(" " + value), single("\n")]
    demo = list(range(1, len(seq) + 1))
    seq.extend(encode(item["query"]))
    if q:
        seq.append(single(q))
    text = "\n".join(lines + [item["query"] + q])
    if seq != encode(text) or tok.bos_token_id != BOS:
        raise ValueError(f"Token boundary changed in {text!r}")
    choices = [single(" " + a) for a in item["candidates"]]
    if len(set(choices)) != 4:
        raise ValueError("Invalid candidate set")
    return r3.Row([BOS] + seq, values, seps, demo, choices, item["answer"])


@torch.inference_mode()
def forward(model, ids, cuts=None, add=None, replace=None, capture=False, middle=None):
    """Same contract as r3.forward. Only hooks the stock model, so its attention flags apply."""
    if model.training or model.config._attn_implementation != "eager" or ids.device.type != "cpu":
        raise ValueError("Need CPU eval and eager attention")
    layers, H = model.transformer.h, model.config.num_attention_heads
    B, N = ids.shape
    masks, patches, cache = {}, {}, {}
    for src, dest in ((cuts, masks), (replace, patches)):
        for (l, h), data in (src or {}).items():
            if not 0 <= l < len(layers) or not 0 <= h < H:
                raise IndexError((l, h))
            dest.setdefault(l, {})[h] = data
    if any(l not in range(len(layers)) for l in (add or {})):
        raise IndexError("Patch layer")

    def mask(mod, args, kw):
        m = kw.get("attention_mask")
        if m is None:
            m = torch.full((N, N), -torch.inf).triu(1)[None, None]
        m = m.expand(B, H, N, N).clone()
        for h, positions in masks[mod.layer_idx].items():
            if len(positions) != B:
                raise ValueError("Mask batch")
            for i, keys in enumerate(positions):
                if any(k < 0 or k >= N for k in keys) or len(set(keys)) >= N:
                    raise ValueError("Invalid edge cut")
                m[i, h, -1, keys] = -torch.inf
        return args, dict(kw, attention_mask=m)

    def before(l):
        def hook(mod, args):
            x = args[0]
            z = x[:, -1].reshape(B, H, -1)
            if capture:
                cache.setdefault("z", {})[l] = z.clone()
            if l in patches:
                z = z.clone()
                for h, v in patches[l].items():
                    z[:, h] = v
                x = x.clone()
                x[:, -1] = z.flatten(1)
                return (x,)
        return hook

    def after(l):
        def hook(mod, args, out):
            y = out.clone()
            y[:, -1] += add[l]
            return y
        return hook

    def attention(mod, args, out):
        cache.setdefault("att", {})[mod.layer_idx] = out[1].clone()

    def hidden(mod, args, out):
        cache["hidden"] = out.clone()

    with r3.ExitStack() as stack:
        for l, block in enumerate(layers):
            a = block.attn
            if l in masks:
                stack.callback(a.register_forward_pre_hook(mask, with_kwargs=True).remove)
            if capture or l in patches:
                stack.callback(a.c_proj.register_forward_pre_hook(before(l)).remove)
            if capture:
                stack.callback(a.register_forward_hook(attention).remove)
            if l in (add or {}):
                stack.callback(a.c_proj.register_forward_hook(after(l)).remove)
            if l == middle:
                stack.callback(block.register_forward_hook(hidden).remove)
        h = model.transformer(input_ids=ids, use_cache=False).last_hidden_state
        logits = model.get_output_embeddings()(h[:, -1])
    return logits, cache


def project(model, means, heads):
    parts = []
    for l, h in heads:
        z = means[l][h]
        w = model.transformer.h[l].attn.c_proj.weight   # Conv1D: rows are inputs
        parts.append(z @ w[h*z.numel():(h+1)*z.numel()])
    return torch.stack(parts).sum(0)


def induction(model):
    x = np.random.default_rng(0).integers(1000, 20000, (50, 64))
    ids = torch.tensor(np.c_[np.full(50, BOS), x, x])
    scores = torch.zeros(2, model.config.num_hidden_layers, model.config.num_attention_heads)
    j = torch.arange(64)
    for batch in ids.split(10):
        _, c = forward(model, batch, capture=True)
        for l, a in c["att"].items():
            scores[0, l] += a[:, :, 65+j, 2+j].mean((0, 2)) / 5
            scores[1, l] += a[:, :, 1+j, j].mean((0, 2)) / 5
    return scores


def select(model, scores, fv=None):
    """Induction heads by prefix score; one random head per induction head, matched by depth."""
    heads = r3.layer_heads(model)
    ind = sorted(heads, key=lambda x: (-float(scores[0][x]), x))[:K]
    pool = [x for x in heads if x not in ind and scores[0][x] < .1 and scores[1][x] < .2]
    if len(pool) < K:
        raise ValueError("Insufficient control heads")
    rng, random = np.random.default_rng(302), []
    for layer, _ in ind:
        free = [x for x in pool if x not in random]
        near = min((x[0] for x in free), key=lambda l: (abs(l-layer), l))
        same = sorted(x for x in free if x[0] == near)
        random.append(same[rng.integers(len(same))])
    return ind, random, []


def match_control(row, attention, ind, pool, rng):
    """R3's P11 with control_heads heads (4 or 8) instead of len(ind)."""
    n = control_heads
    triples = np.asarray(list(itertools.combinations(sorted(set(row.demo)-set(row.values)), 3)))
    if not len(triples) or len(pool) < n:
        raise ValueError("Insufficient control positions or heads")
    target = sum(float(attention[lh][row.values].sum()) for lh in ind)
    order = rng.permutation(len(pool))
    layers, heads = np.asarray(pool, dtype=int)[order].T
    masses = attention[layers, heads][:, triples].sum(axis=2)
    if not np.isfinite(masses).all() or not math.isfinite(target):
        raise ValueError("Invalid clean attention")
    chosen, total = [], 0.
    for remaining in range(n, 0, -1):
        goal = (target - total) / remaining
        a, b = np.unravel_index(np.abs(masses-goal).argmin(), masses.shape)
        chosen.append([int(layers[a]), int(heads[a]), *triples[b].tolist()])
        total += float(masses[a, b])
        masses[a] = np.inf
    return chosen, target, total


@torch.inference_mode()
def attention64(model, ids):
    """Clean attention [layer, batch, head, query, key] in float64 throughout.
    .double() is not enough: the stock reorder_and_upcast path casts Q and K to float32."""
    t = deepcopy(model.transformer).double()

    def f64(x):
        if x.dtype != torch.float64:
            raise RuntimeError("float64 diagnostic dropped precision")
        return x
    B, N = ids.shape
    x = f64(t.wte(ids) + t.wpe(torch.arange(N))[None])
    mask = torch.full((N, N), -torch.inf, dtype=torch.float64).triu(1)
    out = []
    for block in t.h:
        a = block.attn
        q, k, v = (f64(s).reshape(B, N, a.num_heads, a.head_dim).transpose(1, 2)
                   for s in a.c_attn(block.ln_1(x)).split(a.split_size, dim=2))
        p = f64((f64(q @ k.transpose(-1, -2)) * a.scaling + mask).softmax(-1))
        out.append(p)
        x = f64(x + a.c_proj(f64(p @ v).transpose(1, 2).reshape(B, N, -1)))
        x = f64(x + block.mlp(block.ln_2(x)))
    return torch.stack(out)


def install():
    """Point the R3 scorer at GPT-2. Its measure() and experiment() are used as they are."""
    r3.prompt, r3.forward, r3.project = prompt, forward, project
    r3.induction, r3.select, r3.match_control = induction, select, match_control
    r3.PAIRS, r3.CITIES = PAIRS, ()


def adapt(model):
    model.gpt_neox = SimpleNamespace(layers=model.transformer.h)  # R3 only takes its length
    return model


# ---- mass control, stock check, step selection, loading ----

def mass_audit(model, tok, verbs, ind, pool, heads):
    """Clean attention only: the eight MC/UC cells with `heads` control heads."""
    global control_heads
    control_heads = heads
    cells = {}
    for p, pair in enumerate(PAIRS[:2]):
        for j, d in enumerate(pair):
            for arm, q in (("MC", d), ("UC", pair[1-j])):
                got = r3.measure(model, r3.verb_rows(tok, verbs, d, q), heads=ind, mode="audit", pool=pool)
                cells[f"{p}{j}/{arm}"] = {"mass_mae": got["mass_mae"], "control": got["control"]}
    return cells


def choose_control(model, tok, verbs):
    ind, _, _ = select(model, induction(model))
    pool = r3.control_pool(induction(model), ind, [])
    audits = {}
    for heads in CONTROL_HEADS:
        audits[heads] = mass_audit(model, tok, verbs, ind, pool, heads)
        worst = max(c["mass_mae"] for c in audits[heads].values())
        print(json.dumps({"control_heads": heads, "max_mass_error": worst}), flush=True)
        if worst <= MASS_LIMIT:
            break
    return heads, audits   # control_heads is left at the last count tried


OFFSETS = [100*t+i for t in range(4) for i in (0, 24, 49, 74, 99)]
CORE = {f"{p}{j}/{arm}" for p in range(2) for j in range(2) for arm in "MUZ"}


def cell_rows(tok, verbs, name):
    """Rows of one cell, from its name: {pair}{demo letter}/{arm}."""
    pair, j, arm = PAIRS[int(name[0])], int(name[1]), name[3:]
    d, other = pair[j], pair[1-j]
    if arm == "Z":
        return r3.verb_rows(tok, verbs, "", d, zero=True)
    return r3.verb_rows(tok, verbs, d, d if arm in ("M", "MC") else other)


@torch.inference_mode()
def stock_check(model, tok, verbs):
    """Stock vs adapter log probabilities on every M and U cell, before any blocked or patched pass."""
    out, worst = {}, 0.
    for p in range(4):
        for name in (f"{p}{j}/{arm}" for j in range(2) for arm in "MU"):
            rows = cell_rows(tok, verbs, name)
            stock = torch.empty(len(rows), 4, dtype=torch.double)
            for ix, batch, ids in r3.blocks(rows):
                choices = torch.tensor([r.choices for r in batch])
                stock[ix] = model(ids, use_cache=False).logits[:, -1].double().log_softmax(-1).gather(1, choices)
            mine = np.asarray(r3.measure(model, rows)["lp"])
            worst = max(worst, float(np.abs(mine-stock.numpy())[OFFSETS].max()))
            out[name] = stock[OFFSETS].tolist()
    if not worst <= 1e-4:
        raise ValueError(f"Adapter differs from the stock model by {worst}")
    return out, worst


def single_check(model, tok, verbs):
    """R3's batch check, before any blocked or patched pass: 20 prompts per core cell alone,
    within .005 of the batched values and with the same winner."""
    def winner(a):
        return np.where((a == a.max(1, keepdims=True)).sum(1) == 1, a.argmax(1), -1)
    out = {}
    for name in sorted(CORE):
        rows = cell_rows(tok, verbs, name)
        single = np.asarray([r3.measure(model, [rows[i]])["lp"][0] for i in OFFSETS])
        batched = np.asarray(r3.measure(model, rows)["lp"])[OFFSETS]
        if not np.abs(single-batched).max() <= .005 or not np.array_equal(winner(single), winner(batched)):
            raise ValueError(f"Batch check failed at {name}")
        out[name] = single.tolist()
    return out


@torch.inference_mode()
def attention_rows(model, tok, verbs, wanted):
    """For the release rule: final-row attention [12, 12, T] of named rows, e.g. 00/MC|344."""
    out = {}
    for item in wanted:
        name, row = item.split("|")
        for ix, _, ids in r3.blocks(cell_rows(tok, verbs, name)):   # the scoring batch
            if int(row) in ix:
                i = ix.index(int(row))
                att = forward(model, ids, capture=True)[1]["att"]
                out[item+"|f32"] = torch.stack([att[l][i, :, -1] for l in range(len(att))]).numpy()
                out[item+"|f64"] = attention64(model, ids)[:, i, :, -1].numpy()
                break
        else:
            raise IndexError(item)
    return out


def select_step(scores_at):
    """scores_at(step) -> (revision, weight_sha, scores). Keeps every tag tried, in order."""
    tried = []
    for step in STEPS:
        revision, sha, scores = scores_at(step)
        tried.append(dict(step=step, revision=revision, weight_oid=sha, scores=scores.tolist()))
        if float(scores[0].max()) >= INDUCTION_MIN:
            return dict(step=step, tried=tried)
    return dict(step=None, tried=tried)


def authorize():
    """R3's registration checks, with R3T's file list."""
    manifest = HERE / "R3T.sha256"
    pattern = r"^registered: https://github\.com/lukeli170/pythia-format-prereg/commit/[a-f0-9]{40}(?:[ \t].*)?$"
    if not manifest.is_file():
        raise PermissionError("Held-out R3T requires Luke's pushed registration URL")
    header = (HERE / "R3T_PLAN.md").read_text().splitlines()[:4]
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
    need = {"maintrack/r3t/" + n for n in ("R3T_PLAN.md", "score.py", "tests.py",
                                            "verify_r3t_claude2b.py", OIDS.name)}
    need |= {"maintrack/r3/score.py", "maintrack/r3/weight_inventory.py", *r3.FILES}
    if not need <= pins.keys():
        raise PermissionError("Incomplete registration")
    for who in ("claude2b", "claude3"):
        if not any(re.fullmatch(rf"maintrack/r3t/forecast_r3t_{who}\w*\.md", name) for name in pins):
            raise PermissionError(f"Missing forecast for {who}")
    for name, digest in pins.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bad pin for {name}")


def check_weights(tags, ref, revision, sha):
    """R-C: the pinned commit and pytorch_model.bin hash, found under no other tag."""
    entry = tags[ref]
    if entry["revision"] != revision or entry["weights"].get("pytorch_model.bin") != sha:
        raise ValueError(f"Weights differ from the inventory at {ref}")
    shared = [t for t, other in tags.items() if t != ref and sha in other["weights"].values()]
    if shared:
        raise ValueError(f"{ref} weights also under {shared}")


def check_loading(info):
    """from_pretrained fills missing tensors with random numbers and only warns: stop instead."""
    bad = [k for k in info.get("missing_keys", ()) if k != "lm_head.weight"]     # tied to wte
    bad += [k for k in info.get("unexpected_keys", ()) if not k.endswith((".attn.bias", ".attn.masked_bias"))]
    bad += list(info.get("mismatched_keys", ())) + list(info.get("error_msgs", ()))
    if bad:
        raise ValueError(f"Checkpoint does not match the model: {bad[:5]}")


def load(repo, ref):
    """Local files only. Returns model, tokenizer, commit, weight name, weight sha256."""
    if repo != DEV_REPO:
        authorize()     # no CRFM weights are ever loaded without the registration
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoTokenizer, GPT2LMHeadModel
    config = try_to_load_from_cache(repo, "config.json", revision=ref)
    if not isinstance(config, str) or Path(config).parent.parent.name != "snapshots":
        raise FileNotFoundError(f"No local config for {repo} at {ref}")
    revision = Path(config).parent.name
    name = "model.safetensors" if repo == DEV_REPO else "pytorch_model.bin"
    path = try_to_load_from_cache(repo, name, revision=revision)
    if not isinstance(path, str):
        raise FileNotFoundError(f"No local {name} for {repo} at {ref}")
    with open(path, "rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if repo != DEV_REPO:
        check_weights(json.loads(OIDS.read_text())[repo], ref, revision, sha)
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    model, info = GPT2LMHeadModel.from_pretrained(repo, revision=revision, local_files_only=True,
        use_safetensors=name == "model.safetensors", dtype=torch.float32,
        attn_implementation="eager", output_loading_info=True)
    check_loading(info)
    model = model.cpu().eval()
    flags = (model.config.scale_attn_by_inverse_layer_idx, model.config.reorder_and_upcast_attn)
    if flags != ((False, False) if repo == DEV_REPO else (True, True)):
        raise ValueError(f"Unexpected attention flags {flags}")
    if repo != DEV_REPO:  # the repository's tokenizer must give the same ids
        own = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=True)
        if own.get_vocab() != tok.get_vocab():
            raise ValueError("Repository tokenizer differs from gpt2")
        same_tokenizer(tok, own, r3.read_items()[0])
    return adapt(model), tok, revision, name, sha


def same_tokenizer(tok, own, verbs):
    """Identical ids and positions on every full prompt."""
    for pair in PAIRS:
        for d, q in itertools.product(("", *pair), repeat=2):
            for train, zero in ((False, False), (True, False), (False, True)):
                if (r3.verb_rows(tok, verbs, d, q, train, zero) !=
                        r3.verb_rows(own, verbs, d, q, train, zero)):
                    raise ValueError(f"Repository tokenizer differs at {d!r} {q!r}")


def write_new(path, data):
    path.parent.mkdir(exist_ok=True)
    payload = json.dumps(data, allow_nan=False)
    with path.open("x") as stream:
        stream.write(payload)
    print(f"{path.name} sha256 {hashlib.sha256(payload.encode()).hexdigest()}")


def folder(name):
    return HERE / ("dev" if name == DEV else "results")


def head_attempts(name):
    """The tags tried for one run, from heads.json; the step is the last one if it reaches .40."""
    tried = json.loads((folder(name) / "heads.json").read_text())[run_name(name)]
    passed = max(max(row) for row in tried[-1]["scores"][0]) >= INDUCTION_MIN
    return tried, tried[-1]["step"] if passed else None


def run_name(name):
    return DEV if name == DEV else RUNS[name].split("/")[1]


def run(name, rows=()):
    start = time.monotonic()
    if name == DEV:
        repo, ref, step = DEV_REPO, "main", "main"
    else:
        tried, step = head_attempts(name)
        if step is None:
            raise ValueError("This run reached .40 at no tag: not testable (other runs descriptive)")
        repo, ref = RUNS[name], f"checkpoint-{step}"
    path = folder(name) / f"{run_name(name)}-t{step}.json"
    if not rows and path.exists():
        raise FileExistsError(path)
    model, tok, revision, weight, sha = load(repo, ref)
    verbs, cities = r3.read_items()
    r3.check_inputs(tok, verbs, cities)
    if rows:
        out = path.with_suffix(".rows.npz")
        if out.exists():
            raise FileExistsError(out)
        np.savez(out, **attention_rows(model, tok, verbs, rows))
        return print(out)
    if name == DEV:     # no step rule for dev, but the same record, written before any verb item
        write_new(folder(name) / "heads.json", {DEV: [dict(step=step, revision=revision,
                  weight_oid=sha, scores=induction(model).tolist())]})
        tried = head_attempts(name)[0]
    stock, worst = stock_check(model, tok, verbs)
    single = single_check(model, tok, verbs)
    n, audits = choose_control(model, tok, verbs)
    data = r3.experiment(model, tok, verbs, cities)
    for key, value in audits[n].items():
        if any(data["cells"][key][k] != value[k] for k in ("mass_mae", "control")):
            raise ValueError(f"Clean control audit did not repeat at {key}")
    for key, value in stock.items():
        data["cells"][key]["stock_lp"] = value
    for key, value in single.items():
        data["cells"][key]["single_lp"] = value
    config = model.config
    data.update(run=run_name(name), step=step, repo=repo, revision=revision, torch=torch.__version__,
                weight_file=weight, weight_oid=sha, function=None, n_control=n,
                audits={str(k): v for k, v in audits.items()}, attempts=tried,
                heads_sha256=hashlib.sha256((folder(name) / "heads.json").read_bytes()).hexdigest(),
                flags={k: getattr(config, k) for k in
                       ("scale_attn_by_inverse_layer_idx", "reorder_and_upcast_attn")},
                stock_max_diff=worst, seconds=time.monotonic()-start)
    write_new(path, data)


def steps():
    path = folder("alias") / "heads.json"
    if path.exists():
        raise FileExistsError(path)
    records = {}
    for name, repo in RUNS.items():
        def scores_at(step):
            model, _, revision, _, sha = load(repo, f"checkpoint-{step}")
            return revision, sha, induction(model)
        got = select_step(scores_at)
        records[run_name(name)] = got["tried"]
        print(json.dumps({"run": name, "step": got["step"]}), flush=True)
    write_new(path, records)


@torch.inference_mode()
def selftest():
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(13)
    torch.set_num_threads(1)
    ids = torch.tensor([[0, 5, 6, 8, 2], [0, 6, 7, 9, 3]])
    attentions = {}
    for flags in (True, False):
        torch.manual_seed(13)
        model = adapt(GPT2LMHeadModel(GPT2Config(vocab_size=97, n_embd=32, n_layer=3, n_head=4,
            n_positions=64, bos_token_id=1, eos_token_id=1, resid_pdrop=0., attn_pdrop=0., embd_pdrop=0.,
            scale_attn_by_inverse_layer_idx=flags, reorder_and_upcast_attn=flags,
            attn_implementation="eager")).cpu().eval())
        with torch.no_grad():
            for p in model.parameters():       # default init leaves attention nearly uniform
                if p.dim() > 1:
                    p.mul_(10)
        base, clean = forward(model, ids, capture=True, middle=1)
        stock = model(ids, use_cache=False).logits[:, -1]
        torch.testing.assert_close(base, stock, atol=1e-6, rtol=1e-5)
        attentions[flags] = clean["att"][2]
        # Position 3 feeds only itself and the final query, so hiding it from every head
        # at the final query must equal the stock model with that token masked out.
        cuts = {lh: [[3], [3]] for lh in r3.layer_heads(model)}
        blocked = forward(model, ids, cuts=cuts)[0]
        mask = torch.ones_like(ids)
        mask[:, 3] = 0
        ref = model(ids, attention_mask=mask, use_cache=False).logits[:, -1]
        torch.testing.assert_close(blocked, ref, atol=1e-5, rtol=1e-5)
        assert (blocked-base).abs().max() > 1e-4
        assert torch.equal(forward(model, ids, add={1: torch.zeros(32)})[0], base)
        _, c = forward(model, ids, cuts={(1, 2): [[2], [1]]}, capture=True)
        assert c["att"][1][0, 2, -1, 2] == c["att"][1][1, 2, -1, 1] == 0
        for l, h in r3.layer_heads(model):
            if (l, h) != (1, 2) and l <= 1:
                assert torch.equal(clean["att"][l][:, h], c["att"][l][:, h])
        for l, h in r3.layer_heads(model):
            z = clean["z"][l]
            overwrite = torch.randn_like(z[:, h])
            delta = torch.stack([project(model, {l: r}, [(l, h)]) for r in overwrite[:, None].expand(-1, 4, -1)])
            delta = delta - torch.stack([project(model, {l: r}, [(l, h)]) for r in z])
            patched = forward(model, ids, replace={(l, h): overwrite})[0]
            torch.testing.assert_close(patched, forward(model, ids, add={l: delta})[0], atol=1e-5, rtol=1e-5)
        assert torch.equal(forward(model, ids)[0], base)
        exact = attention64(model, ids)
        assert exact.dtype == torch.float64
        for l, a in clean["att"].items():
            torch.testing.assert_close(exact[l].float(), a, atol=1e-5, rtol=0)
    assert (attentions[True]-attentions[False]).abs().max() > 1e-4   # the flags change attention

    # depth-matched random heads: same layer if possible, else nearest, ties to the lower
    scores = torch.zeros(2, 3, 4)
    scores[0, 1] = torch.tensor([.9, .8, .7, .6])        # all four induction heads in layer 1
    ind, random, _ = select(SimpleNamespace(config=SimpleNamespace(num_hidden_layers=3, num_attention_heads=4)), scores)
    assert ind == [(1, 0), (1, 1), (1, 2), (1, 3)] and [l for l, _ in random] == [0, 0, 0, 0]
    assert len(set(random)) == 4
    # eight-head control: eight different heads, mass accounted exactly
    global control_heads
    control_heads = 8
    attention = np.random.default_rng(1).random((3, 4, 12)) / 12
    row = r3.Row(list(range(12)), [2, 4, 6], [], list(range(1, 11)), [], 0)
    chosen, target, total = match_control(row, attention, ind, [x for x in np.ndindex(3, 4) if x not in ind],
                                          np.random.default_rng(307))
    assert len({(c[0], c[1]) for c in chosen}) == 8
    assert math.isclose(total, sum(attention[c[0], c[1], c[2:]].sum() for c in chosen))
    control_heads = 4
    # step selection keeps rejected tags and uses unrounded maxima, equality passes
    peaks = {16000: .399999, 20000: .40}
    got = select_step(lambda s: ("r", "w", torch.full((2, 1, 1), peaks[s], dtype=torch.float64)))
    assert got["step"] == 20000 and [t["step"] for t in got["tried"]] == [16000, 20000]
    none = select_step(lambda s: ("r", "w", torch.zeros(2, 1, 1)))
    assert none["step"] is None and len(none["tried"]) == 4
    good = {"checkpoint-1": {"revision": "r", "weights": {"pytorch_model.bin": "a"}},
            "checkpoint-2": {"revision": "s", "weights": {"pytorch_model.bin": "b"}}}
    check_weights(good, "checkpoint-1", "r", "a")
    check_loading({"missing_keys": {"lm_head.weight"}, "unexpected_keys": {"transformer.h.0.attn.masked_bias"}})
    twin = dict(good, **{"checkpoint-3": {"revision": "t", "weights": {"pytorch_model.bin": "a"}}})
    for bad in (lambda: check_weights(good, "checkpoint-1", "r", "b"),
                lambda: check_weights(twin, "checkpoint-1", "r", "a"),
                lambda: check_loading({"missing_keys": {"transformer.h.0.attn.c_attn.weight"}}),
                lambda: check_loading({"unexpected_keys": {"transformer.h.0.extra"}})):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("Accepted a bad checkpoint")
    print("R3T selftest passed: hooks and masks with flags on and off, float64 path, heads, control, steps")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", choices=[DEV, *RUNS])
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--steps", action="store_true")
    parser.add_argument("--rows", nargs="+", default=(), help="release rule only, e.g. '00/MC|344'")
    args = parser.parse_args()
    install()
    if args.selftest:
        return selftest()
    if args.steps or args.run in RUNS:
        authorize()
    if args.steps:
        return steps()
    if not args.run:
        parser.error("Need a run, --steps or --selftest")
    run(args.run, args.rows)


if __name__ == "__main__":
    main()
