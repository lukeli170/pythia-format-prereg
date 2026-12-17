"""R1 scorer (implementer's; Claude-2b's verifier is written from R1_PLAN.md alone). Frozen at registration.
Implements R1_PLAN.md §2-§6 and §10: items (§4), templates (§5), greedy first-line decoding and teacher-forced
ranks / log-probs (§6), archive (§6.3), batched-vs-single guard (§10).
Held-out runs are refused until maintrack/r1/R1.sha256 records the public registration commit URL.
usage: .venv/bin/python -B maintrack/r1/score.py RUN [--device mps|cpu|cuda] [--batch 32] STEP [STEP ...]
       .venv/bin/python -B maintrack/r1/score.py --selftest
"""
import hashlib, json, os, platform, sys
import torch

JSONL, TASKS_JSON, OUT = "liu_audit/liu_prompts_olmo2_1b_main.jsonl", "maintrack/r1/tasks.json", "maintrack/r1/results"
DEV = {"410m-s0": "EleutherAI/pythia-410m"}
HELD = {**{f"410m-s{s}": f"EleutherAI/pythia-410m-seed{s}" for s in range(1, 10)},
        "1.4b": "EleutherAI/pythia-1.4b", "2.8b": "EleutherAI/pythia-2.8b"}
RUNS = {**DEV, **HELD}
G = [512] + list(range(1000, 21000, 1000)) + [24000, 32000, 48000, 64000]
DESCRIPTIVE = [143000]
N_CAP, MAX_NEW, MAX_TARGET_TOK = 100, 32, 12
TPL = ["T0", "T1drop", "T1bare", "T2", "TLiu", "ZS"]
FEWSHOT = TPL[:5]
CONT = {"sp": " ", "colon": ": "}


def parse(prompt):
    """§4.1. Liu prompt -> (demos [(x, y)], query); None if it does not parse into >= 3 one-line demos."""
    if prompt.startswith("Input: "):
        blocks = prompt.split("\n\n")
        demos = [tuple(b[len("Input: "):].split("\nOutput: ")) for b in blocks[:-1]]
        q = blocks[-1]
        if not (q.startswith("Input: ") and q.endswith("\nOutput:")) or any(len(d) != 2 for d in demos):
            return None
        q = q[len("Input: "):-len("\nOutput:")]
    elif " -> " in prompt.split("\n")[0]:
        lines = prompt.split("\n")
        if not lines[-1].endswith(" ->") or not all(" -> " in l for l in lines[:-1]):
            return None
        demos, q = [tuple(l.split(" -> ", 1)) for l in lines[:-1]], lines[-1][:-3]
    else:
        return None
    if len(demos) < 3 or any("\n" in s for d in demos for s in d) or "\n" in q:
        return None
    return demos, q


def render(tpl, demos, q, native):
    """§5, exact strings."""
    if tpl == "TLiu":
        return native
    if tpl == "T1bare":
        return "".join(f"{x} {y}\n" for x, y in demos) + q
    a, b = {"T0": ("Input: ", "\nOutput:"), "T1drop": ("Input ", "\nOutput"), "T2": ("Input = ", "\nOutput ="),
            "ZS": ("Input: ", "\nOutput:")}[tpl]
    return "".join(f"{a}{x}{b} {y}\n\n" for x, y in ([] if tpl == "ZS" else demos)) + f"{a}{q}{b}"


def load_items():
    """§4: row rules, eligibility (asserted against tasks.json), cap. -> list of item dicts with the jsonl row id."""
    rows = [json.loads(l) for l in open(JSONL)]
    frozen = json.load(open(TASKS_JSON))["tasks"]
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["task"], []).append((i, r))
    items = []
    for task in frozen:
        rs = by[task]
        count = {}
        for _, r in rs:
            count[r["prompt"]] = count.get(r["prompt"], 0) + 1
        keep = [(i, r) for i, r in rs if count[r["prompt"]] == 1 and r["target"].strip()]
        assert len(keep) == frozen[task]["n"] >= 20, task
        parsed = [(i, r, parse(r["prompt"])) for i, r in keep]
        assert all(p is not None for _, _, p in parsed), task
        parsed.sort(key=lambda t: hashlib.sha256(t[1]["prompt"].encode()).hexdigest())
        for i, r, (demos, q) in parsed[:N_CAP]:
            items.append(dict(id=i, task=task, demos=demos, query=q, target=r["target"], native=r["prompt"],
                              cluster=frozen[task]["cluster"]))
    for it in items:   # T-Liu equals T0 for Liu's Input/Output tasks
        if it["native"].startswith("Input: "):
            assert render("T0", it["demos"], it["query"], it["native"]) == it["native"], it["task"]
    sets = {}
    for t in frozen:
        sets.setdefault(frozenset((r["prompt"], r["target"]) for _, r in by[t]), []).append(t)
    assert all(len(v) == 1 for v in sets.values()), "two eligible tasks share an identical row set"
    return items


def selftest():
    d, q = parse("cat -> cats\ndog -> dogs\nhen -> hens\nchild ->")
    assert d == [("cat", "cats"), ("dog", "dogs"), ("hen", "hens")] and q == "child"
    assert parse("cat -> cats\nchild ->") is None                                   # < 3 demos
    io = "Input: a\nOutput: a\n\nInput: b\nOutput: b\n\nInput: c\nOutput: c\n\nInput: d\nOutput:"
    d2, q2 = parse(io)
    assert render("T0", d2, q2, io) == io and render("TLiu", d2, q2, io) == io
    assert render("T1drop", d, q, "") == "Input cat\nOutput cats\n\nInput dog\nOutput dogs\n\nInput hen\nOutput hens\n\nInput child\nOutput"
    assert render("T1bare", d, q, "") == "cat cats\ndog dogs\nhen hens\nchild"
    assert render("T2", d, q, "").endswith("Input = hen\nOutput = hens\n\nInput = child\nOutput =")
    assert render("ZS", d, q, "") == "Input: child\nOutput:"
    items = load_items()
    from collections import Counter
    c = Counter(i["task"] for i in items)
    assert len(c) == 37 and sum(c.values()) == 2776, (len(c), sum(c.values()))
    assert len({i["id"] for i in items}) == len(items)
    print(f"selftest ok: 37 tasks, {len(items)} items")
    return items


if __name__ == "__main__":
    args = sys.argv[1:]
    items = selftest()
    if "--selftest" in args:
        raise SystemExit
    run = args[0]
    device = args[args.index("--device") + 1] if "--device" in args else "cpu"
    batch = int(args[args.index("--batch") + 1]) if "--batch" in args else 32
    steps = [int(a) for a in args[1:] if a.isdigit() and a != str(batch)]
    assert run in RUNS, f"unknown run {run}"
    assert set(steps) <= set(G + DESCRIPTIVE), steps
    if run in HELD:
        assert os.path.exists("maintrack/r1/R1.sha256") and \
            "github.com/lukeli170/pythia-format-prereg/commit/" in open("maintrack/r1/R1.sha256").read(), \
            "held-out runs need the registration commit URL in maintrack/r1/R1.sha256"
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(RUNS[run])
    tok.pad_token = tok.eos_token
    assert max(len(tok.encode(" " + i["target"])) for i in items) <= MAX_TARGET_TOK
    prompt = {(t, it["id"]): render(t, it["demos"], it["query"], it["native"]) for it in items for t in TPL}
    gens = sorted(set(prompt.values()), key=len)
    tf = [(prompt[t, it["id"]], k, it) for it in items for t in TPL for k in CONT if t in FEWSHOT or k == "sp"]
    tf.sort(key=lambda r: len(r[0]))

    class FirstLineDone(StoppingCriteria):
        def __init__(self, n):
            self.n = n

        def __call__(self, ids, scores, **kw):
            return torch.tensor(["\n" in tok.decode(x[self.n:], skip_special_tokens=True).lstrip() for x in ids],
                                device=ids.device)

    def generate(model, ps):
        tok.padding_side = "left"
        enc = tok(ps, return_tensors="pt", padding=True).to(device)
        n = enc["input_ids"].shape[1]
        out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id,
                             stopping_criteria=StoppingCriteriaList([FirstLineDone(n)]))
        return [tok.decode(x[n:], skip_special_tokens=True).strip().split("\n")[0] for x in out]

    def teacher(model, rows):
        """per row: (per-token ranks of the continuation, summed log-prob). Right padding; float64 log-softmax."""
        seqs = [(tok.encode(p), tok.encode(CONT[k] + it["target"])) for p, k, it in rows]
        L = max(len(p) + len(c) for p, c in seqs)
        ids = torch.full((len(seqs), L), tok.eos_token_id)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, (p, c) in enumerate(seqs):
            ids[j, :len(p) + len(c)] = torch.tensor(p + c)
            mask[j, :len(p) + len(c)] = 1
        hid = model.base_model(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state
        rix = torch.tensor([j for j, (p, c) in enumerate(seqs) for _ in c])
        pix = torch.tensor([len(p) - 1 + k for p, c in seqs for k in range(len(c))])
        logits = model.get_output_embeddings()(hid[rix.to(device), pix.to(device)])          # output layer at answer positions only
        lsm = torch.log_softmax(logits.cpu().double(), -1)
        gold = lsm[torch.arange(len(rix)), torch.tensor([t for p, c in seqs for t in c])]
        ranks = (lsm > gold[:, None]).sum(1).tolist()
        res, o = [], 0
        for p, c in seqs:
            res.append((ranks[o:o + len(c)], float(gold[o:o + len(c)].sum())))
            o += len(c)
        return res

    def score(model, dev):
        global device
        device = dev
        import time
        t0 = time.time()
        pred = {}
        for i in range(0, len(gens), batch):
            pred.update(zip(gens[i:i + batch], generate(model, gens[i:i + batch])))
        t1 = time.time()
        tres = []
        for i in range(0, len(tf), batch):
            tres += teacher(model, tf[i:i + batch])
        print(f"  generate {t1 - t0:.0f}s, teacher-forced {time.time() - t1:.0f}s", flush=True)
        return pred, {(p, k, it["id"]): v for (p, k, it), v in zip(tf, tres)}

    def guard(model, pred, tdict):
        idx = list(range(0, len(gens), max(1, len(gens) // 48)))[:48]
        g_ok = sum(generate(model, [gens[i]])[0] == pred[gens[i]] for i in idx)
        sub = tf[::max(1, len(tf) // 48)][:48]
        dlp = max(abs(teacher(model, [r])[0][1] - tdict[r[0], r[1], r[2]["id"]][1]) for r in sub)
        return g_ok, len(idx), dlp

    os.makedirs(OUT, exist_ok=True)
    host = f"{platform.node()}|{platform.machine()}|{device}|torch {torch.__version__}"
    for s in steps:
        path = f"{OUT}/{run}-t{s}.json"
        if os.path.exists(path):
            continue
        model = AutoModelForCausalLM.from_pretrained(RUNS[run], revision=f"step{s}", dtype=torch.float32).to(device).eval()
        dev0 = device
        pred, tdict = score(model, device)
        g_ok, g_n, dlp = guard(model, pred, tdict)
        precision = f"float32 {dev0} batch {batch}"
        if g_ok < g_n or dlp >= .005:      # §10: rescore on CPU, float32, batch 1
            model = model.to("cpu")
            batch_saved, batch = batch, 1
            pred, tdict = score(model, "cpu")
            batch, device = batch_saved, dev0
            precision = "float32 cpu batch 1 (guard fallback)"
        rows = []
        for it in items:
            for t in TPL:
                p = prompt[t, it["id"]]
                r = dict(template=t, item=it["id"], pred=pred[p], lp_sp=tdict[p, "sp", it["id"]][1])
                if t in FEWSHOT:
                    r.update(ranks_sp=tdict[p, "sp", it["id"]][0], ranks_colon=tdict[p, "colon", it["id"]][0],
                             lp_colon=tdict[p, "colon", it["id"]][1])
                rows.append(r)
        json.dump(dict(run=run, step=s, repo=RUNS[run], host=host, precision=precision,
                       guard=dict(gen_equal=g_ok, gen_n=g_n, max_lp_diff=dlp), rows=rows), open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)
        print(f"{run} step{s}: {len(gens)} generations, {len(tf)} teacher-forced; guard {g_ok}/{g_n}, {dlp:.1e}; {precision}",
              flush=True)
        del model
