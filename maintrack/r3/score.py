"""R3 v1.6. Held-out runs require registration. CPU only. No pretrained model is needed for --selftest."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import re
import time
import math

import numpy as np
import torch
from torch.nn import functional as F

from weight_inventory import check_target as check_weight_oid, read_inventory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEV = "410m-s0"
SMALL_DEV = "160m-s1"
DEV_SHAPES = {DEV: (24, 16), SMALL_DEV: (12, 12)}
HELD = [f"{size}-s{s}" for size, lo in [("160m", 2), ("410m", 1)] for s in range(lo, 10)] + ["1.4b"]
STEPS = (4000, 64000)
DEV_EPSILON = .040  # From the revised 410M screen only.
SCREEN_DIGESTS = {
    DEV: "be25d798138ac28dc25683ad9602bd60b54c8964c4b85872fa5cf0f21382d24f",
    SMALL_DEV: "d62d45fbba6eb225446803f99ac28358d3cddd63f981dd135c82d9483abc3b5e",
}
FROZEN_SCOPE = "410M only"  # S6: 160m-s1 stopped at the clean mass audit.
PAIRS = ((":", " -"), ("¦", "^"), (" =", " ->"), ("+", " |"))
VERBS = ("v_past", "v_ger", "v_3sg", "v_base")
CITIES = ("b_country", "b_language", "b_continent", "b_capital")
FILES = ("stage0/items_icl.json", "maintrack/phase1/items_familyB.json")
K = 4
MASS_LIMIT = .12  # summed over four heads
FROZEN_EPSILON = .040  # Revised 410m-s0 screen at step 4000.
SCREEN_KEYS = {f"{p}{j}/{arm}" for p in range(2) for j in range(2) for arm in ("M", "U", "Z")}
BATCH = 16
OID_FILE = HERE / "weight_oids.json"
WEIGHT_NAMES = ("model.safetensors", "pytorch_model.bin")


def authorize(run):
    if run in DEV_SHAPES:
        return
    if run not in HELD:
        raise ValueError("Unknown run")
    manifest = HERE / "R3.sha256"
    pattern = r"^registered: https://github\.com/lukeli170/pythia-format-prereg/commit/[a-f0-9]{40}(?:[ \t].*)?$"
    if not manifest.is_file():
        raise PermissionError("Held-out R3 requires Luke's pushed registration URL")
    header = (HERE / "R3_PLAN.md").read_text().splitlines()[:4]
    if not header or re.search(r"draft|unregistered", "\n".join(header), re.I):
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
    required = set(FILES) | {"maintrack/r3/" + s for s in ("score.py", "tests.py", "R3_PLAN.md", "verify_r3_claude2b.py", "weight_inventory.py", OID_FILE.name)}
    if not required <= pins.keys():
        raise PermissionError("Incomplete registration")
    for who in ("claude2b", "claude3"):
        if not any(re.fullmatch(rf"maintrack/r3/forecast_r3_{who}\w*\.md", name) for name in pins):
            raise PermissionError(f"Missing forecast for {who}")
    for name, digest in pins.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bad pin for {name}")
    if FROZEN_SCOPE != "410M only" or STEPS != (4000, 64000):
        raise PermissionError("Scope or steps disagree with S6")
    if FROZEN_EPSILON != DEV_EPSILON:
        raise PermissionError("Unfrozen equivalence margin")


@dataclass
class Row:
    ids: list
    values: list
    seps: list
    demo: list
    choices: list
    gold: int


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
    if seq != encode(text) or tok.bos_token_id != 0:
        raise ValueError(f"Token boundary changed in {text!r}")
    choices = [single(" " + a) for a in item["candidates"]]
    if len(set(choices)) != 4:
        raise ValueError("Invalid candidate set")
    return Row([0] + seq, values, seps, demo, choices, item["answer"])


def read_items():
    return tuple(json.loads((ROOT / path).read_text()) for path in FILES)


def blocks(rows):
    groups = defaultdict(list)
    for j, row in enumerate(rows):
        groups[len(row.ids)].append(j)
    for indexes in groups.values():
        for i in range(0, len(indexes), BATCH):
            ix = indexes[i:i + BATCH]
            batch = [rows[j] for j in ix]
            yield ix, batch, torch.tensor([r.ids for r in batch])


def layer_heads(model):
    return list(itertools.product(range(model.config.num_hidden_layers),
                                  range(model.config.num_attention_heads)))


@torch.inference_mode()
def forward(model, ids, cuts=None, add=None, replace=None, capture=False, middle=None):
    """cuts[(layer,head)] is one list of key positions per row, last query only.
    add[layer] is in residual coordinates. replace uses pre-projection head coordinates.
    """
    if model.training or model.config._attn_implementation != "eager" or ids.device.type != "cpu":
        raise ValueError("Need CPU eval and eager attention")
    layers, H = model.gpt_neox.layers, model.config.num_attention_heads
    B, N = ids.shape
    masks, patches, cache = defaultdict(dict), defaultdict(dict), {}
    for src, dest in ((cuts, masks), (replace, patches)):
        for (l, h), data in (src or {}).items():
            if not 0 <= l < len(layers) or not 0 <= h < H:
                raise IndexError((l, h))
            dest[l][h] = data
    if any(l not in range(len(layers)) for l in (add or {})):
        raise IndexError("Patch layer")

    def mask(mod, args, kw):
        m = kw["attention_mask"]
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

    with ExitStack() as stack:
        for l, layer in enumerate(layers):
            a = layer.attention
            if l in masks:
                stack.callback(a.register_forward_pre_hook(mask, with_kwargs=True).remove)
            if capture or l in patches:
                stack.callback(a.dense.register_forward_pre_hook(before(l)).remove)
            if capture:
                stack.callback(a.register_forward_hook(attention).remove)
            if l in (add or {}):
                stack.callback(a.dense.register_forward_hook(after(l)).remove)
            if l == middle:
                stack.callback(layer.register_forward_hook(hidden).remove)
        h = model.gpt_neox(input_ids=ids, use_cache=False).last_hidden_state
        logits = model.get_output_embeddings()(h[:, -1])
    return logits, cache


def project(model, means, heads):
    parts = []
    for l, h in heads:
        z = means[l][h]
        w = model.gpt_neox.layers[l].attention.dense.weight
        parts.append(w[:, h*z.numel():(h+1)*z.numel()] @ z)
    return torch.stack(parts).sum(0)


def match_norm(vector, target):
    if vector.norm() == 0 or target.norm() == 0:
        raise ValueError("No patch direction")
    return vector * (target.norm() / vector.norm())


def induction(model):
    x = np.random.default_rng(0).integers(1000, 20000, (50, 64))
    ids = torch.tensor(np.c_[np.zeros(50, dtype=int), x, x])
    scores = torch.zeros(2, model.config.num_hidden_layers, model.config.num_attention_heads)
    j = torch.arange(64)
    for batch in ids.split(10):
        _, c = forward(model, batch, capture=True)
        for l, a in c["att"].items():
            scores[0, l] += a[:, :, 65+j, 2+j].mean((0, 2)) / 5
            scores[1, l] += a[:, :, 1+j, j].mean((0, 2)) / 5
    return scores


def control_pool(scores, ind, fun):
    previous = np.asarray(scores[1])
    pool = [lh for lh in np.ndindex(previous.shape)
            if lh not in ind and lh not in fun and previous[lh] < .2]
    if len(pool) < len(ind):
        raise ValueError("Too few control heads")
    return pool


def match_control(row, attention, ind, pool, rng):
    """Match total clean answer mass with three non-answer edges in each of k other heads."""
    triples = np.asarray(list(itertools.combinations(sorted(set(row.demo)-set(row.values)), 3)))
    if not len(triples) or len(pool) < len(ind):
        raise ValueError("Insufficient control positions or heads")
    target = sum(float(attention[lh][row.values].sum()) for lh in ind)
    order = rng.permutation(len(pool))
    layers, heads = np.asarray(pool, dtype=int)[order].T
    weights = attention[layers, heads]
    masses = weights[:, triples].sum(axis=2)
    if not np.isfinite(masses).all() or not math.isfinite(target):
        raise ValueError("Invalid clean attention")
    chosen, total = [], 0.
    for remaining in range(len(ind), 0, -1):
        goal = (target - total) / remaining
        a, b = np.unravel_index(np.abs(masses-goal).argmin(), masses.shape)
        chosen.append([int(layers[a]), int(heads[a]), *triples[b].tolist()])
        total += float(masses[a,b])
        masses[a] = np.inf
    return chosen, target, total


@torch.inference_mode()
def measure(model, rows, heads=(), mode=None, add=None, replace=None, donor=False, cosine=False, pool=()):
    """Return candidate log probabilities in input order, plus optional diagnostics."""
    lp, sim, errors, means = torch.empty(len(rows), 4, dtype=torch.double), [], [], {}
    selections = [None] * len(rows)
    rng = np.random.default_rng(307)
    mid = len(model.gpt_neox.layers) // 2 if cosine else None
    for ix, batch, ids in blocks(rows):
        cuts = {}
        if mode in ("control", "audit"):
            _, clean = forward(model, ids, capture=True)
            attention = torch.stack([clean["att"][l][:,:,-1] for l in range(len(clean["att"]))],
                                    dim=1).double().numpy()
            for i, row in enumerate(batch):
                chosen, target, total = match_control(row, attention[i], heads, pool, rng)
                selections[ix[i]] = dict(cuts=chosen, target=target, removed=total)
                errors.append(abs(target-total))
                for l, h, *keys in chosen:
                    cuts.setdefault((l,h), [[] for _ in batch])[i] = keys
            if mode == "audit":
                continue
        elif mode in ("demo", "values"):
            cuts = {lh: [getattr(r, mode) for r in batch] for lh in heads}
        elif mode is not None:
            raise ValueError(mode)
        logits, c = forward(model, ids, cuts, add, replace, donor, mid)
        choices = torch.tensor([r.choices for r in batch])
        lp[ix] = logits.double().log_softmax(-1).gather(1, choices)
        if donor:
            for l, z in c["z"].items():
                means[l] = means.get(l, 0) + z.double().sum(0) / len(rows)
        if cosine:
            for z, row in zip(c["hidden"], batch):
                sim.append(float(F.cosine_similarity(z[-1:].double(), z[row.seps].double()).mean()))
    result = {} if mode == "audit" else {"lp": lp.tolist()}
    if errors:
        result["mass_mae"] = float(np.mean(errors))
        result["control"] = selections
    if cosine:
        result["cos"] = float(np.mean(sim))
    if donor:
        result["means"] = {l: x.float() for l, x in means.items()}
    return result


def fv_scores(model, tok, cities):
    """Causal change in gold probability on corrupted city prompts."""
    table = torch.zeros(model.config.num_hidden_layers, model.config.num_attention_heads)
    for j, task in enumerate(CITIES):
        source = [prompt(tok, i, ":", ":") for i in cities[task][:8]]
        means = measure(model, source, donor=True)["means"]
        corrupt = []
        for i in range(105, 113):
            item = cities[task][i]
            wrong = cities[CITIES[(j+1) % 4]][i]
            if [k for k,v in wrong["demos"]] != [k for k,v in item["demos"]]:
                raise ValueError("Unpaired city keys")
            corrupt.append(prompt(tok, dict(item, demos=wrong["demos"]), ":", ":"))
        def prob(patch):
            lp = np.array(measure(model, corrupt, replace=patch)["lp"])
            return np.exp(lp[np.arange(len(lp)), [r.gold for r in corrupt]]).mean()
        base = prob({})
        for l, h in layer_heads(model):
            table[l,h] += float(prob({(l,h): means[l][h]}) - base) / 4
    return table


def select(model, scores, fv=None):
    heads = layer_heads(model)
    rank = lambda s: sorted(heads, key=lambda x: (-float(s[x]), x))
    ind, fun = rank(scores[0]), []
    if fv is not None:
        fun = rank(fv)
        high = set(ind[:2*K]) & set(fun[:2*K])
        ind, fun = [[x for x in order if x not in high] for order in (ind, fun)]
        if set(ind[:K]) & set(fun[:K]):
            raise ValueError("Head sets overlap after exclusion")
    pool = [x for x in heads if x not in ind[:K]+fun[:K] and
            scores[0][x] < .1 and scores[1][x] < .2]
    if len(pool) < K:
        raise ValueError("Insufficient control heads")
    random = [pool[i] for i in np.random.default_rng(302).choice(len(pool), K, replace=False)]
    return ind[:K], random, fun[:K]


def verb_rows(tok, data, d, q, train=False, zero=False):
    start = 0 if train else 100
    return [prompt(tok, data[t][i], d, q, zero) for t in VERBS for i in range(start, start+100)]


def check_inputs(tok, verbs, cities):
    for i in range(200):
        rows = [verbs[t][i] for t in VERBS]
        if (len({(x["query"], tuple(x["candidates"])) for x in rows}) != 1
                or {x["answer"] for x in rows} != set(range(4))
                or any(x["split"] != ("train" if i < 100 else "test") for x in rows)):
            raise ValueError("Unpaired verb items")
    keys = lambda rows: {w for r in rows for w in [r["query"]]+[k for k,v in r["demos"]]}
    for t in VERBS:
        if keys(verbs[t][:100]) & keys(verbs[t][100:]):
            raise ValueError("Donor leak")
    for pair in PAIRS:
        for d, q in itertools.product(("", *pair), repeat=2):
            verb_rows(tok, verbs, d, q)
        for d in pair:
            for q in pair:
                verb_rows(tok, verbs, d, q, train=True)
            verb_rows(tok, verbs, "", d, zero=True)
    for t in CITIES:
        for i in list(range(8))+list(range(105,113)):
            prompt(tok, cities[t][i], ":", ":")


@torch.inference_mode()
def experiment(model, tok, verbs, cities, large=False, screen_only=False, audit_dev=False):
    scores = induction(model)
    fv = fv_scores(model, tok, cities) if large else None
    ind, random, fun = select(model, scores, fv)
    cells = {}
    all_heads = layer_heads(model)
    at = len(model.gpt_neox.layers) // 2
    def collect(name, rows, **kwargs):
        cell = cells[name] = measure(model, rows, **kwargs)
        if screen_only:
            ix = [100*t+i for t in range(4) for i in (0, 24, 49, 74, 99)]
            cell["single_lp"] = [measure(model, [rows[i]])["lp"][0] for i in ix]
    if not screen_only:
        pool = control_pool(scores, ind, fun)
        if audit_dev:
            audit = {}
            for p, pair in enumerate(PAIRS[:2]):
                for j, d in enumerate(pair):
                    for arm, q in (("MC", d), ("UC", pair[1-j])):
                        audit[f"{p}{j}/{arm}"] = measure(model, verb_rows(tok, verbs, d, q),
                            heads=ind, mode="audit", pool=pool)["mass_mae"]
            print(json.dumps({"clean_mass_audit": audit}, allow_nan=False), flush=True)
            if audit_max(audit) > MASS_LIMIT:
                if audit_dev == SMALL_DEV:
                    return dict(status="mass_stop", clean_mass_audit=audit, block=at,
                                scores=scores.tolist(), induction=ind, random=random,
                                function=fun, fv=None, vectors={}, cells={})
                raise ValueError("Mass screen failed before interventions. Stop for review.")
        collect("none", verb_rows(tok, verbs, "", ""))
    vectors = {}
    for p, pair in enumerate(PAIRS[:2] if screen_only else PAIRS):
        for j, d in enumerate(pair):
            tag = f"{p}{j}/"
            q = pair[1-j]
            matched = verb_rows(tok, verbs, d, d)
            mismatch = verb_rows(tok, verbs, d, q)
            collect(tag+"M", matched, cosine=True)
            collect(tag+"U", mismatch, cosine=True)
            collect(tag+"Z", verb_rows(tok, verbs, "", d, zero=True))
            if screen_only:
                continue
            collect(tag+"D", verb_rows(tok, verbs, d, ""))
            collect(tag+"Q", verb_rows(tok, verbs, "", d))
            if p >= 2:
                continue
            for arm, rows in [("M", matched), ("U", mismatch)]:
                for group, subset in [("I", ind), ("A", all_heads), ("F", fun)]:
                    if subset:
                        collect(tag+arm+group, rows, heads=subset, mode="values")
                collect(tag+arm+"C", rows, heads=ind, mode="control", pool=pool)
            collect(tag+"block", mismatch, heads=all_heads, mode="demo")
            bank, null, other = {}, {}, {}
            for task in VERBS:
                donors = [prompt(tok, r, d, d) for r in verbs[task][:100]]
                means = measure(model, donors, donor=True)["means"]
                bank[task] = project(model, means, ind)
                null[task] = match_norm(project(model, means, random), bank[task])
                donors_u = [prompt(tok, r, d, q) for r in verbs[task][:100]]
                means_u = measure(model, donors_u, donor=True)["means"]
                other[task] = match_norm(project(model, means_u, ind), bank[task])
            vectors[tag] = {k: [bank[k].tolist(), null[k].tolist(), other[k].tolist()] for k in VERBS}
            for name, source in (("rescue", bank), ("random", null), ("donor_u", other)):
                cells[tag+name] = {"lp": []}
                for k, task in enumerate(VERBS):
                    result = measure(model, mismatch[100*k:100*k+100], add={at: source[task]})
                    cells[tag+name]["lp"].extend(result["lp"])
            for name, source in (("swap", bank), ("swap_random", null)):
                vec = match_norm(source["v_ger"], bank["v_past"])
                collect(tag+name, mismatch[:100], add={at: vec})
    if audit_dev and not screen_only:
        for name, error in audit.items():
            if cells[name]["mass_mae"] != error:
                raise ValueError("Clean control audit did not repeat")
    data = dict(block=at, scores=scores.tolist(), fv=None if fv is None else fv.tolist(),
                induction=ind, random=random, function=fun, vectors=vectors, cells=cells)
    if audit_dev and not screen_only:
        data["clean_mass_audit"] = audit
    return data


def archive_path(run, step, full=False):
    folder = "dev" if run in DEV_SHAPES else "results"
    suffix = "-full" if run in DEV_SHAPES and full else ""
    return HERE / folder / f"{run}-t{step}{suffix}.json"


def repo_name(run):
    return "EleutherAI/pythia-" + run.replace("-s0", "").replace("-s", "-seed")


def local_revision(repo, step):
    from huggingface_hub import try_to_load_from_cache
    config = try_to_load_from_cache(repo, "config.json", revision=f"step{step}")
    if not isinstance(config, str):
        raise FileNotFoundError(f"No local config for {repo} step{step}")
    # The cache symlink points into blobs. Its parent names the snapshot commit.
    snapshot = Path(config).parent
    if snapshot.parent.name != "snapshots" or not re.fullmatch("[a-f0-9]{40}", snapshot.name):
        raise ValueError("Invalid local step revision")
    return snapshot.name


def local_weight(run, step, revision):
    from huggingface_hub import try_to_load_from_cache
    repo = repo_name(run)
    for filename in WEIGHT_NAMES:
        path = try_to_load_from_cache(repo, filename, revision=revision)
        if isinstance(path, str):
            if Path(path).parent.name != revision:
                raise ValueError("Weight cache snapshot differs from config")
            with open(path, "rb") as stream:
                oid = hashlib.file_digest(stream, "sha256").hexdigest()
            if run in HELD or OID_FILE.is_file():
                check_weight_oid(read_inventory(OID_FILE)[repo], step, revision, filename, oid)
            return filename, oid
    raise FileNotFoundError("No local single-file checkpoint for this revision")


def check_dev(record, run=DEV):
    if (run not in DEV_SHAPES or record["run"] != run or record["step"] != STEPS[0] or
            record["repo"] != repo_name(run) or
            not re.fullmatch("[a-f0-9]{40}", record["revision"]) or
            record["weight_file"] not in WEIGHT_NAMES or
            not re.fullmatch("[a-f0-9]{64}", record["weight_oid"]) or
            record["block"] != DEV_SHAPES[run][0] // 2 or not 0 < record["seconds"] < math.inf):
        raise ValueError("Wrong or incomplete dev archive")
    if OID_FILE.is_file():
        check_weight_oid(read_inventory(OID_FILE)[record["repo"]], record["step"],
                         record["revision"], record["weight_file"], record["weight_oid"])


def form_means(values):
    return {task: float(part.mean()) for task, part in zip(VERBS, values.reshape(-1, 100))}


def entropy_rows(lp):
    pr = np.exp(lp-lp.max(1, keepdims=True))
    pr /= pr.sum(1, keepdims=True)
    return -(pr*np.log(np.maximum(pr, 1e-300))).sum(1)


def screen_metrics(record, gold, run=DEV):
    check_dev(record, run)
    cells = record["cells"]
    scores = np.asarray(record["scores"], dtype=float)
    if (set(cells) != SCREEN_KEYS or record["vectors"] or scores.shape != (2, *DEV_SHAPES[run])
            or not np.isfinite(scores).all()):
        raise ValueError("Need the unblocked screen for the specified size")
    heads = list(np.ndindex(scores.shape[1:]))
    ind = sorted(heads, key=lambda h: (-scores[0][h], h))[:K]
    eligible = [h for h in heads if h not in ind and scores[0][h] < .1 and scores[1][h] < .2]
    random = [eligible[i] for i in np.random.default_rng(302).choice(len(eligible), K, replace=False)]
    if ind != list(map(tuple, record["induction"])) or random != list(map(tuple, record["random"])):
        raise ValueError("Incorrect screen heads")
    ix = [100*t+i for t in range(4) for i in (0, 24, 49, 74, 99)]
    def labels(a):
        return np.where((a == a.max(1, keepdims=True)).sum(1) == 1, a.argmax(1), -1)
    counts, entropy, error = {}, {}, 0.
    accuracy_by_form, entropy_by_form = {}, {}
    for key in sorted(cells):
        cell = cells[key]
        lp, single = np.asarray(cell["lp"]), np.asarray(cell["single_lp"])
        if (lp.shape != (400, 4) or single.shape != (20, 4)
                or not np.isfinite(lp).all() or not np.isfinite(single).all()
                or not np.array_equal(labels(lp[ix]), labels(single))):
            raise ValueError(f"Invalid rows or batch labels for {key}")
        error = max(error, float(np.max(np.abs(lp[ix]-single))))
        correct = labels(lp) == gold
        accuracy_by_form[key] = form_means(correct)
        if key.endswith("/Z"):
            ent = entropy_rows(lp)
            entropy[key] = float(ent.mean())
            entropy_by_form[key] = form_means(ent)
        else:
            if not np.isfinite(cell["cos"]):
                raise ValueError("Invalid block cosine")
            counts[key] = int(correct.sum())
    if error > .005:
        raise ValueError("Batch discrepancy exceeds .005")
    gaps = [sum(counts[f"{p}{j}/M"]-counts[f"{p}{j}/U"] for j in range(2))/800 for p in range(2)]
    peak = float(scores[0].max())
    ok = min(gaps) >= .10 and peak >= .40
    original = ok and min(entropy.values()) >= .75
    if run == SMALL_DEV:
        return dict(run=run, step=record["step"], revision=record["revision"],
                    original_dev_pass=original, dev_pass=ok)
    epsilon = math.floor(round(1000*min(.04, sum(gaps)/8), 10))/1000 if ok else None
    return dict(step=record["step"], revision=record["revision"], core_gaps=gaps, entropy=entropy, max_prefix=peak,
                batch_max_error=error, seconds=record["seconds"], block=record["block"],
                induction=record["induction"], random=record["random"], dev_pass=ok,
                original_dev_pass=original, accuracy_by_form=accuracy_by_form, entropy_by_form=entropy_by_form,
                fallback_review=not ok and STEPS[0] == 4000, proposed_margin=epsilon)


def read_screen(run=DEV):
    raw = archive_path(run, STEPS[0]).read_bytes()
    record = json.loads(raw)
    verbs, _ = read_items()
    gold = np.array([i["answer"] for t in VERBS for i in verbs[t][100:]])
    return record, dict(screen_sha=hashlib.sha256(raw).hexdigest(), **screen_metrics(record, gold, run))


def require_screen(metrics, digest, epsilon, run=DEV):
    if (run not in DEV_SHAPES or metrics.get("run", DEV) != run or not metrics["dev_pass"]
            or digest != metrics["screen_sha"] or digest != SCREEN_DIGESTS[run]
            or metrics["step"] != STEPS[0] or epsilon != DEV_EPSILON
            or (run == DEV and metrics["proposed_margin"] != epsilon)):
        raise ValueError("Need this run's logged passing screen and the 410M epsilon")


def audit_max(audit):
    keys = {f"{p}/{arm}" for p in ("00", "01", "10", "11") for arm in ("MC", "UC")}
    if not isinstance(audit, dict) or set(audit) != keys:
        raise ValueError("Need all eight clean mass checks")
    if any(type(v) not in (int, float) or not 0 <= v <= K+1e-5 for v in audit.values()):
        raise ValueError("Invalid clean mass audit")
    return max(audit.values())


def check_mass_audit(full):
    audit = full.get("clean_mass_audit")
    if audit_max(audit) > MASS_LIMIT:
        raise ValueError("Interventions after failed audit")
    for key, value in audit.items():
        if full["cells"][key]["mass_mae"] != value:
            raise ValueError(f"Changed clean mass check at {key}")


def check_repeat(screen, full, run=DEV):
    check_dev(full, run)
    if screen["run"] != run or screen["step"] != full["step"]:
        raise ValueError("Wrong screen")
    for key in ("revision", "weight_file", "weight_oid", "torch", "scores", "induction", "random", "block"):
        if screen[key] != full[key]:
            raise ValueError(f"Screen changed at {key}")
    if full.get("status") == "mass_stop":
        if (run != SMALL_DEV or full["cells"] != {} or full["vectors"] != {}
                or full["fv"] is not None or audit_max(full["clean_mass_audit"]) <= MASS_LIMIT):
            raise ValueError("Invalid early stop")
        return
    check_mass_audit(full)
    for key in SCREEN_KEYS:
        if full["cells"][key] != {k:v for k,v in screen["cells"][key].items() if k != "single_lp"}:
            raise ValueError(f"Screen changed at {key}")
    for prefix in ("00/", "01/", "10/", "11/"):
        for task in VERBS:
            vectors = np.asarray(full["vectors"][prefix][task], dtype=float)
            if vectors.shape != (3, 768 if run == SMALL_DEV else 1024) or not np.isfinite(vectors).all():
                raise ValueError("Invalid dev vectors")
            norms = np.linalg.norm(vectors, axis=1)
            if (not np.isfinite(norms).all() or min(norms) <= 0
                    or not math.isclose(min(norms), max(norms), rel_tol=1e-5)):
                raise ValueError("Unmatched dev vector norms")


@torch.inference_mode()
def selftest():
    from unittest.mock import patch
    with patch("huggingface_hub.try_to_load_from_cache") as cached:
        cached.return_value = "/cache/snapshots/" + "a"*40 + "/config.json"
        assert local_revision("fixture", 4000) == "a"*40
        cached.assert_called_once_with("fixture", "config.json", revision="step4000")
        for missing in (None, object(), "/cache/snapshots/step4000/config.json"):
            cached.return_value = missing
            try:
                local_revision("fixture", 4000)
            except (FileNotFoundError, ValueError):
                continue
            raise AssertionError("Accepted invalid snapshot")
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(13)
    torch.set_num_threads(1)
    config = GPTNeoXConfig(vocab_size=97, hidden_size=32, num_hidden_layers=3,
                           num_attention_heads=4, intermediate_size=48, max_position_embeddings=64,
                           attention_dropout=0., hidden_dropout=0., attn_implementation="eager")
    model = GPTNeoXForCausalLM(config).cpu().eval()
    ids = torch.tensor([[0, 5, 6, 8, 2], [0, 6, 7, 9, 3]])
    base, clean = forward(model, ids, capture=True, middle=1)
    # Penultimate source can affect only itself and the final query. Masking it
    # globally therefore gives an independent reference at the final position.
    cuts = {lh: [[3], [3]] for lh in layer_heads(model)}
    blocked, c = forward(model, ids, cuts=cuts, capture=True)
    mask = torch.ones_like(ids)
    mask[:, 3] = 0
    with torch.inference_mode():
        ref = model(ids, attention_mask=mask, use_cache=False).logits[:, -1]
    torch.testing.assert_close(blocked, ref, atol=1e-6, rtol=1e-5)
    assert (blocked-base).abs().max() > 1e-5
    assert torch.equal(forward(model, ids, add={1: torch.zeros(32)})[0], base)
    _, c = forward(model, ids, cuts={(1, 2): [[2], [1]]}, capture=True)
    assert c["att"][1][0,2,-1,2] == c["att"][1][1,2,-1,1] == 0
    for l, h in layer_heads(model):
        if (l,h) != (1,2) and l <= 1:
            assert torch.equal(clean["att"][l][:,h], c["att"][l][:,h])
    # A single pre-output column block must produce exactly its projected update.
    for l, h in layer_heads(model):
        z = clean["z"][l]
        overwrite = torch.randn_like(z[:,h])
        delta = torch.zeros_like(z)
        delta[:,h] = overwrite - z[:,h]
        w = model.gpt_neox.layers[l].attention.dense.weight.detach()
        expected = F.linear(delta.flatten(1), w)
        actual = torch.stack([project(model, {l: r}, [(l,h)]) for r in delta])
        torch.testing.assert_close(expected, actual)
        patched = forward(model, ids, replace={(l,h): overwrite})[0]
        torch.testing.assert_close(patched, forward(model, ids, add={l: actual})[0], atol=1e-6, rtol=1e-5)
    assert torch.equal(forward(model, ids)[0], base)
    print("CPU random NeoX passed masking, zero rescue, 12 head projections and hook cleanup")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?")
    parser.add_argument("step", nargs="?", type=int, choices=STEPS)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--inputs", action="store_true")
    parser.add_argument("--approved-dev", action="store_true")
    parser.add_argument("--screen-only", action="store_true")
    parser.add_argument("--screen-sha")
    parser.add_argument("--epsilon", type=float)
    args = parser.parse_args()
    if args.run:
        authorize(args.run)
    if args.selftest:
        return selftest()
    if not args.inputs and (not args.run or args.step is None):
        parser.error("Need run and step")
    if args.run in DEV_SHAPES and not args.approved_dev and not args.inputs:
        parser.error("Real dev waits for Luke and free compute")
    if args.run not in DEV_SHAPES and (args.approved_dev or args.screen_only or args.screen_sha or args.epsilon is not None):
        parser.error("Dev options require the dev run")
    if args.run in DEV_SHAPES and not args.inputs:
        if args.step != STEPS[0]:
            parser.error("Dev is early only")
        if args.screen_only:
            if args.screen_sha is not None or args.epsilon is not None:
                parser.error("Screen first, without epsilon")
        else:
            if not args.screen_sha or args.epsilon is None:
                parser.error("Need --screen-only or both --screen-sha and --epsilon")
            screen, metrics = read_screen(args.run)
            require_screen(metrics, args.screen_sha, args.epsilon, args.run)
    from transformers import AutoTokenizer
    run = args.run or DEV
    repo = repo_name(run)
    tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
    verbs, cities = read_items()
    check_inputs(tok, verbs, cities)
    if args.inputs:
        print("Token boundaries and split checks passed")
        return
    from transformers import GPTNeoXForCausalLM
    path = archive_path(run, args.step, full=not args.screen_only)
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    start = time.monotonic()
    revision = local_revision(repo, args.step)
    if run in DEV_SHAPES and not args.screen_only and revision != screen["revision"]:
        raise ValueError("Dev revision changed")
    filename, oid = local_weight(run, args.step, revision)
    if run in DEV_SHAPES and not args.screen_only and (filename, oid) != (screen["weight_file"], screen["weight_oid"]):
        raise ValueError("Dev weight file changed")
    model = GPTNeoXForCausalLM.from_pretrained(repo, revision=revision, local_files_only=True,
            use_safetensors=filename == "model.safetensors",
            dtype=torch.float32, attn_implementation="eager").cpu().eval()
    data = experiment(model, tok, verbs, cities, run == "1.4b", args.screen_only,
                      audit_dev=run if run in DEV_SHAPES and not args.screen_only else False)
    data.update(run=run, step=args.step, repo=repo, revision=revision, torch=torch.__version__,
                weight_file=filename, weight_oid=oid, seconds=time.monotonic()-start)
    if run in DEV_SHAPES and not args.screen_only:
        data.update(screen_sha=args.screen_sha, epsilon=args.epsilon)
    payload = json.dumps(data, allow_nan=False)
    with path.open("x") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
