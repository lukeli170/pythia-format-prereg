"""EXPLORATORY (not part of H). Does trivial layout change WHEN a skill appears, by more than the seed does?

Five tasks x the four phase-1 layouts x training checkpoints, Pythia-160M development seeds 0 and 1 only.
IOI and verbatim retrieval are left out on purpose so Study A forecasts stay blind.
Kill the idea if, for most tasks, the emergence step differs no more across layouts than between seeds,
and no two tasks swap order between layouts.

usage: .venv/bin/python -B exploratory_curriculum.py            # run (appends to results/curriculum.jsonl)
       .venv/bin/python -B exploratory_curriculum.py --report
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

OUT = Path(__file__).parent / "results" / "curriculum.jsonl"
SEEDS, STEPS = (0, 1), (512, 1000, 2000, 3000, 4000, 6000, 8000, 16000, 32000, 64000, 143000)
CELLS = dict(spaces=(" ", " ", ""), spaces_colon=(" ", " ", ":"), lines=("\n", " ", ""), lines_colon=("\n", " ", ":"))
N, K = 200, 4
PAIRS = dict(
    capital="France Paris,Italy Rome,Japan Tokyo,Spain Madrid,Germany Berlin,Russia Moscow,China Beijing,Egypt Cairo,Greece Athens,"
            "England London,Canada Ottawa,Cuba Havana,Peru Lima,Iran Tehran,Iraq Baghdad,Austria Vienna,Ireland Dublin,Poland Warsaw",
    antonym="hot cold,big small,up down,left right,old new,good bad,high low,fast slow,hard soft,long short,rich poor,strong weak,"
            "early late,open closed,full empty,light dark,wet dry,happy sad,true false,above below",
    plural="cat cats,dog dogs,car cars,book books,tree trees,bird birds,door doors,hand hands,city cities,child children,man men,"
           "woman women,day days,year years,game games,girl girls,boy boys,key keys,table tables,school schools",
    successor="Monday Tuesday,Tuesday Wednesday,Wednesday Thursday,Thursday Friday,Friday Saturday,January February,February March,"
              "March April,April May,June July,July August,August September,October November,one two,two three,three four,four five,"
              "five six,six seven,seven eight")
NOUNS = ("apple river chair window forest hammer orange rabbit yellow anchor camera engine bridge castle iron nest bucket "
         "table garden pencil mirror candle button ladder pillow basket jacket silver copper island").split()


def items(tok):
    """200 paired items per task: (context rows, query key, candidate answers, index of the correct one)."""
    one = lambda w: len(tok.encode(" " + w)) == 1      # only the scored answer must be a single token
    out = {}
    for task, text in PAIRS.items():
        pairs = [p for p in (x.split() for x in text.split(",")) if one(p[1])]
        assert len(pairs) >= 8, (task, len(pairs))
        rng = random.Random(task)
        rows = []
        while len(rows) < N:
            pick = rng.sample(pairs, len(pairs))
            query, demos, rest = pick[0], pick[1:4], pick[4:]
            if task == "successor":                        # distractors from the same kind: day, month or number
                kind = lambda w: "day" if w.endswith("day") else "month" if w[0].isupper() else "number"
                rest = rng.sample([p for p in pairs if p != query and kind(p[1]) == kind(query[1])], len(
                    [p for p in pairs if p != query and kind(p[1]) == kind(query[1])]))
            wrong = list(dict.fromkeys(p[1] for p in rest if p[1] != query[1]))[:K - 1]
            cands = rng.sample(wrong + [query[1]], K)
            rows.append((demos, query[0], cands, cands.index(query[1])))
        out[task] = rows
    nouns = [w for w in NOUNS if one(w)]
    rng = random.Random("lookup")
    rows = []
    for _ in range(N):
        w = rng.sample(nouns, 8)
        demos = list(zip(w[:4], w[4:]))
        q = rng.randrange(4)
        rows.append((demos, w[q], w[4:], q))                 # the answer is one of the four values in context
    out["lookup"] = rows
    return out


def prompt(cell, demos, key):
    sep, _, colon = CELLS[cell]
    lead = " " if sep == " " else ""
    kv = ": " if colon else " "
    return lead + sep.join([k + kv + v for k, v in demos] + [key + colon])


def run():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    data = items(tok)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    groups = {}                                              # (task, cell) -> ids by length, candidate ids, truth
    for task, rows in data.items():
        cands = torch.tensor([[tok.encode(" " + c)[0] for c in r[2]] for r in rows])
        truth = torch.tensor([r[3] for r in rows])
        for cell in CELLS:
            ids = [tok.encode(prompt(cell, r[0], r[1])) for r in rows]
            bylen = defaultdict(list)
            for i, x in enumerate(ids):
                bylen[len(x)].append(i)
            groups[task, cell] = [(torch.tensor([ids[i] for i in ix]), cands[ix], truth[ix]) for ix in bylen.values()]
    done = {(r["seed"], r["step"]) for r in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
    for step in STEPS:
        for seed in SEEDS:
            if (seed, step) in done:
                continue
            repo = "EleutherAI/pythia-160m" + (f"-seed{seed}" if seed else "")
            model = AutoModelForCausalLM.from_pretrained(repo, revision=f"step{step}", dtype=torch.float32).to(dev).eval()
            lines = []
            with torch.no_grad():
                for (task, cell), batches in groups.items():
                    hit = lp = 0.0
                    for ids, cands, truth in batches:
                        z = model(input_ids=ids.to(dev)).logits[:, -1].cpu().log_softmax(-1).gather(1, cands)
                        hit += (z.argmax(1) == truth).sum().item()
                        lp += z.gather(1, truth[:, None]).sum().item()
                    lines.append(json.dumps(dict(seed=seed, step=step, task=task, cell=cell, acc=hit / N, logp=lp / N)))
            with OUT.open("a") as f:
                f.write("\n".join(lines) + "\n")
            print(f"seed {seed} step {step} done", flush=True)
            del model


def emergence(acc, frac=0.5):
    """first step (log-interpolated) where accuracy covers `frac` of the way from chance to this curve's best"""
    best = max(acc)
    if best < 1 / K + 0.15:
        return None                                          # never appears
    goal = 1 / K + frac * (best - 1 / K)
    for i, a in enumerate(acc):
        if a >= goal:
            if i == 0:
                return float(STEPS[0])
            x0, x1 = np.log(STEPS[i - 1]), np.log(STEPS[i])
            return float(np.exp(x0 + (goal - acc[i - 1]) / (a - acc[i - 1]) * (x1 - x0)))


def report():
    r = {(x["seed"], x["task"], x["cell"], x["step"]): x["acc"] for x in map(json.loads, OUT.read_text().splitlines())}
    tasks = list(PAIRS) + ["lookup"]
    e = {(s, t, c): emergence([r[s, t, c, st] for st in STEPS]) for s in SEEDS for t in tasks for c in CELLS}
    print("emergence step (seed 0 / seed 1); final accuracy at 143k, seed 0")
    for t in tasks:
        print(f"  {t:9} " + "  ".join(f"{c}: " + "/".join("-" if e[s, t, c] is None else f"{e[s, t, c]:.0f}" for s in SEEDS)
                                      + f" ({r[0, t, c, STEPS[-1]]:.2f})" for c in CELLS))
    print("spread in doublings (log2 of max/min step): across layouts (seed mean) vs between seeds (layout mean)")
    for t in tasks:
        if any(e[s, t, c] is None for s in SEEDS for c in CELLS):
            print(f"  {t:9} not comparable: never appears in some layout")
            continue
        lay = [np.mean([np.log2(e[s, t, c]) for s in SEEDS]) for c in CELLS]
        seed = np.mean([abs(np.log2(e[0, t, c]) - np.log2(e[1, t, c])) for c in CELLS])
        print(f"  {t:9} layouts {max(lay) - min(lay):.2f}   seeds {seed:.2f}")
    for c in CELLS:
        ok = [t for t in tasks if all(e[s, t, c] is not None for s in SEEDS)]
        print(f"  order in {c:13}: " + " < ".join(sorted(ok, key=lambda t: np.mean([np.log(e[s, t, c]) for s in SEEDS]))))


def first_at(acc, bar):
    """first step (log-interpolated) where accuracy reaches a FIXED bar; None if never"""
    for i, a in enumerate(acc):
        if a >= bar:
            x0, x1 = np.log(STEPS[max(i - 1, 0)]), np.log(STEPS[i])
            return float(np.exp(x0 + (bar - acc[i - 1]) / (a - acc[i - 1]) * (x1 - x0))) if i else float(STEPS[0])


def bars():
    r = {(x["seed"], x["task"], x["cell"], x["step"]): x["acc"] for x in map(json.loads, OUT.read_text().splitlines())}
    for bar in (0.5, 0.75):
        print(f"\nfirst step reaching accuracy {bar} (seed 0 / seed 1), '-' never")
        for t in list(PAIRS) + ["lookup"]:
            e = {c: [first_at([r[s, t, c, st] for st in STEPS], bar) for s in SEEDS] for c in CELLS}
            both = {c: v for c, v in e.items() if None not in v}
            row = "  ".join(f"{c}: " + "/".join("-" if x is None else f"{x:.0f}" for x in e[c]) for c in CELLS)
            if len(both) >= 2:
                lay = [np.mean(np.log2(v)) for v in both.values()]
                seed = np.mean([abs(np.log2(v[0]) - np.log2(v[1])) for v in both.values()])
                row += f"   | layouts differ {max(lay) - min(lay):.2f} doublings, seeds {seed:.2f}"
            print(f"  {t:9} {row}")


assert emergence([.25, .25, .6, .95, .95] + [.95] * 6) is not None and emergence([.25] * 11) is None
if __name__ == "__main__":
    (report(), bars()) if "--report" in sys.argv else run()
