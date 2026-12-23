"""R3B analysis (R3B_PLAN.md). CPU, no model inference.

    tests.py              held-out: checks the registration before reading any archive
    tests.py --dev RUN    validates and summarizes one development archive (no tests, no claim)
    tests.py --selftest    synthetic decisions

Sign test and level are R3's. Pythia-410M (nine seeds) is tested first. GPT-2 Small (five seeds) is a test
only if Pythia passes all four steps; otherwise it is descriptive.
"""
import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


scorer = _load("r3b_score", HERE / "score.py")
r3, r3t, TASKS, N = scorer.r3, scorer.r3t, scorer.TASKS, scorer.N
sys.modules["score"] = r3                       # R3's tests.py does "import score"
base = _load("r3_tests", HERE.parent / "r3" / "tests.py")

CORE = tuple(f"{p}{j}/" for p in range(2) for j in range(2))
PATCHES = ("MI", "MA", "MC", "UI", "UA", "UC", "block", "rescue", "random", "donor_u", "cross1", "cross2", "cross3")
CELLS = ({"none"} | {f"{p}{j}/{a}" for p in range(4) for j in range(2) for a in ("M", "U", "Z", "D", "Q")}
         | {tag + a for tag in CORE for a in PATCHES})
LADDER = dict(entry=("pair1", "pair2"), knockout=("I_loss", "extra_loss", "specific"),
              rescue=("rescued", "beats_random", "beats_donor_u"), form_specific=("form_specific",))
CLAIMS = dict(
    entry="the matching advantage is not shown for both separator pairs; nothing about the mechanism",
    knockout="matching helps; dependence on these links not shown",
    rescue="the dependence test also passes; recovery not shown",
    form_specific="dependence and partial recovery pass; task-specific information not shown")
PASSED = "all four tests pass on the city tasks"
MISSING = "not tested: a run is missing"
FAMILIES = dict(pythia=scorer.PYTHIA, gpt2=tuple(scorer.out_name(n) for n in scorer.GPT2))


def correct(lp, gold):
    """1 where the gold candidate uniquely tops the four."""
    top = lp == lp.max(1, keepdims=True)
    return (top[np.arange(len(lp)), gold] & (top.sum(1) == 1)).astype(float)


def contrasts(score):
    """score: {cell: number} for one seed (one task, several tasks or all)."""
    core = lambda arm: float(np.mean([score[t + arm] for t in CORE]))
    x = {a: core(a) for a in ("M", "U") + PATCHES}
    x["pair1"], x["pair2"] = (float(np.mean([score[f"{p}{j}/M"] - score[f"{p}{j}/U"] for j in range(2)]))
                              for p in range(2))
    x["none"] = score["none"]
    x["gap"] = x["M"] - x["U"]
    x["I_loss"] = x["M"] - x["MI"]
    x["extra_loss"] = x["I_loss"] - (x["U"] - x["UI"])
    x["specific"] = x["MC"] - x["MI"]
    x["rescued"] = x["rescue"] - x["U"]
    x["beats_random"] = x["rescue"] - x["random"]
    x["beats_donor_u"] = x["rescue"] - x["donor_u"]
    # equal task sizes: pooling this equals averaging "own patch minus the other three" over tasks
    x["form_specific"] = x["rescue"] - float(np.mean([x[f"cross{k}"] for k in (1, 2, 3)]))
    x["mismatch_block"] = x["block"] - x["U"]
    return x


def gold_labels(data):
    return np.array([item["answer"] for t in TASKS for item in data[t]])


def summarize(record, gold):
    cells = record["cells"]
    if set(cells) != CELLS:
        raise ValueError("Missing or extra cells")
    hit, odds = {}, {}
    for name, cell in cells.items():
        lp = np.asarray(cell["lp"], dtype=float)
        if lp.shape != (4*N, 4) or not np.isfinite(lp).all():
            raise ValueError(f"Bad rows in {name}")
        hit[name] = correct(lp, gold)
        others = np.where(np.eye(4, dtype=bool)[gold], -np.inf, lp)
        odds[name] = lp[np.arange(len(gold)), gold] - np.logaddexp.reduce(others, axis=1)
    pick = lambda table, tasks: {name: float(np.mean(v.reshape(4, N)[list(tasks)])) for name, v in table.items()}
    x = contrasts(pick(hit, range(4)))
    x["worst_mass"] = max(cells[t + a]["mass_mae"] for t in CORE for a in ("MC", "UC"))
    x["recovery_share"] = x["rescued"] / x["gap"] if round(x["gap"], 12) > 0 else None
    # accuracy on each task's recipients (row) under a patch from each task (column)
    table = [[None]*4 for _ in range(4)]
    for k in range(4):
        for shift in range(4):
            arm = "rescue" if shift == 0 else f"cross{shift}"
            table[k][(k+shift) % 4] = float(np.mean([hit[t + arm].reshape(4, N)[k].mean() for t in CORE]))
    per_task = {t: contrasts(pick(hit, [k])) for k, t in enumerate(TASKS)}
    without = {t: contrasts(pick(hit, [j for j in range(4) if j != k])) for k, t in enumerate(TASKS)}
    for k, t in enumerate(TASKS):   # leave the task out as recipient and as patch source
        rest = [j for j in range(4) if j != k]
        without[t]["form_specific"] = float(np.mean([table[i][i] - np.mean([table[i][j] for j in rest if j != i])
                                                     for i in rest]))
    u = [per_task[t]["U"] for t in TASKS]   # each patch task's own part; the four average to form_specific
    part = {t: float(table[j][j] - u[j] - np.mean([table[i][j] - u[i] for i in range(4) if i != j]))
            for j, t in enumerate(TASKS)}
    return dict(values=x, patch_table=table, patch_task_part=part, per_task=per_task, without_task=without,
                gold_log_odds=contrasts(pick(odds, range(4))),
                accuracy={name: float(v.mean()) for name, v in hit.items()},
                induction=record["induction"], random=record["random"], n_control=record["n_control"])


def check_archive(record, name, data):
    fam = scorer.family(name)
    step, block = (4000, 12) if fam == "pythia" else ("main" if name == "gpt2" else 16000, 6)
    if (record["run"] != name or record["family"] != fam or record["step"] != step or record["block"] != block
            or not record["stock_max_diff"] <= 1e-4 or record["donors"] != scorer.donor_sets(data)):
        raise ValueError(f"Wrong or incomplete archive: {name}")
    repo = (r3.repo_name(name) if fam == "pythia" else
            r3t.DEV_REPO if name == "gpt2" else "stanford-crfm/" + name)
    if name not in scorer.DEV and fam == "pythia":
        r3.check_weight_oid(r3.read_inventory(r3.OID_FILE)[repo], step, record["revision"],
                            record["weight_file"], record["weight_oid"])
    elif name not in scorer.DEV:
        r3t.check_weights(json.loads(r3t.OIDS.read_text())[repo], f"checkpoint-{step}",
                          record["revision"], record["weight_oid"])
    scorer.check_heads(r3.torch.tensor(record["scores"]), json.loads(scorer.PRIOR.read_text())[name])
    if record["induction"] != json.loads(scorer.PRIOR.read_text())[name]["induction"]:
        raise ValueError(f"Archive heads differ: {name}")
    if record["repo"] != repo:
        raise ValueError(f"Wrong repository: {name}")
    four = max(c["mass_mae"] for c in record["audits"]["4"].values())
    used = 8 if four > r3.MASS_LIMIT else 4
    if record["n_control"] != used or set(record["audits"]) != ({"4", "8"} if used == 8 else {"4"}):
        raise ValueError(f"Wrong control-head count: {name}")
    for key, value in record["audits"][str(used)].items():
        cell = record["cells"][key]
        if cell["mass_mae"] != value["mass_mae"] or cell["control"] != value["control"]:
            raise ValueError(f"Control cell differs from its audit: {name} {key}")


def decide(rows, n):
    """rows: per-seed value dicts. Every seed stays in n."""
    if len(rows) != n:
        raise ValueError(f"Need all {n} seeds")
    valid = [x["worst_mass"] <= r3.MASS_LIMIT for x in rows]
    p = {k: base.sign([x[k] if (k != "specific" or ok) else 0. for x, ok in zip(rows, valid)])
         for keys in LADDER.values() for k in keys}
    raw = {stage: max(p[k] for k in keys) for stage, keys in LADDER.items()}
    passed, open_ = {}, True
    for stage in LADDER:
        open_ = passed[stage] = open_ and raw[stage] <= base.ALPHA
    failed = next((s for s in LADDER if not passed[s]), None)
    return dict(components=p, raw=raw, passed=passed, all_pass=failed is None,
                claim=CLAIMS[failed] if failed else PASSED, mass_valid_by_seed=valid,
                misdirection_p_descriptive=base.sign([x["mismatch_block"] for x in rows]))


def both(rows):
    """Pythia first; GPT-2 counts as a test only after Pythia passes everything. A family with a
    missing run is not tested."""
    out = {fam: decide(rows[fam], len(names)) if len(rows[fam]) == len(names)
           else dict(claim=MISSING, all_pass=False) for fam, names in FAMILIES.items()}
    out["pythia"]["tested"] = out["pythia"]["claim"] != MISSING
    out["gpt2"]["tested"] = out["pythia"]["all_pass"] and out["gpt2"]["claim"] != MISSING
    if not out["gpt2"]["tested"] and out["gpt2"]["claim"] != MISSING:
        out["gpt2"]["claim"] = "descriptive"
        del out["gpt2"]["passed"], out["gpt2"]["all_pass"]
    return out


def analyse():
    scorer.authorize()
    data = scorer.read_items()[0]
    gold, runs = gold_labels(data), {}
    for names in FAMILIES.values():
        for name in names:
            path = HERE / "results" / f"{name}.json"
            if not path.exists():
                continue
            record = json.loads(path.read_text())
            check_archive(record, name, data)
            runs[name] = summarize(record, gold)
    rows = {fam: [runs[n]["values"] for n in names if n in runs] for fam, names in FAMILIES.items()}
    medians = {}
    for fam, values in rows.items():
        if not values:
            continue
        medians[fam] = {k: median([v[k] for v in values if v[k] is not None]) if any(v[k] is not None for v in values)
                        else None for k in values[0]}
    def spread(values):
        return dict(median=median(values), positive_seeds=sum(round(v, 12) > 0 for v in values))
    beside = {fam: dict(
        form_without_task={t: spread([runs[n]["without_task"][t]["form_specific"] for n in names if n in runs])
                           for t in TASKS},
        patch_task_part={t: spread([runs[n]["patch_task_part"][t] for n in names if n in runs]) for t in TASKS})
        for fam, names in FAMILIES.items() if rows[fam]}
    return dict(decision=both(rows), beside_task_specific=beside, medians=medians, runs=runs)


def selftest():
    lp = np.log(np.array([[.4, .2, .2, .2], [.25, .25, .25, .25], [.1, .7, .1, .1]]))
    assert list(correct(lp, np.array([0, 0, 2]))) == [1., 0., 0.]
    score = {name: .5 for name in CELLS}
    for tag in CORE:
        score.update({tag+"M": .9, tag+"U": .5, tag+"MI": .7, tag+"rescue": .8, tag+"cross1": .5,
                      tag+"cross2": .6, tag+"cross3": .7})
    x = contrasts(score)
    assert np.allclose([x["gap"], x["I_loss"], x["rescued"], x["form_specific"]], [.4, .2, .3, .2])
    good = dict(worst_mass=.05, mismatch_block=-.1, **{k: .1 for keys in LADDER.values() for k in keys})
    rows = dict(pythia=[dict(good) for _ in range(9)], gpt2=[dict(good) for _ in range(5)])
    got = both(rows)
    assert got["pythia"]["all_pass"] and got["gpt2"]["tested"] and got["gpt2"]["all_pass"]
    rows["pythia"][0]["rescued"] = -.1                    # 8 of 9 still passes
    assert both(rows)["pythia"]["all_pass"]
    rows["pythia"][1]["rescued"] = 0.                     # 7 of 9 does not; GPT-2 becomes descriptive
    got = both(rows)
    assert got["pythia"]["claim"] == CLAIMS["rescue"] and not got["gpt2"]["tested"]
    assert not got["pythia"]["passed"]["form_specific"]
    rows["gpt2"][2]["form_specific"] = 0.                 # one tie fails five seeds
    assert both(rows)["gpt2"]["claim"] == "descriptive"
    assert decide(rows["gpt2"], 5)["claim"] == CLAIMS["form_specific"]
    rows["gpt2"][0]["worst_mass"] = .13
    assert both(rows)["gpt2"]["claim"] == "descriptive"          # Pythia is still failing here
    rows["pythia"] = [dict(good) for _ in range(9)]
    assert both(rows)["gpt2"]["claim"] == CLAIMS["knockout"]
    rows["pythia"] = rows["pythia"][:8]
    got = both(rows)
    assert got["pythia"]["claim"] == MISSING and got["gpt2"]["claim"] == "descriptive"
    print("R3B analysis selftest passed: correctness, contrasts, ladder, two-family order, control limit")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", choices=scorer.DEV)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.dev:
        scorer.setup(args.dev)
        data = scorer.read_items()[0]
        record = json.loads((HERE / "dev" / f"{args.dev}.json").read_text())
        check_archive(record, args.dev, data)
        out = summarize(record, gold_labels(data))
    else:
        out = analyse()
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
