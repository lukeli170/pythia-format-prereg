"""R3T analysis (R3T_PLAN.md). CPU, no model inference.

    tests.py              held-out: checks the registration before reading any archive
    tests.py --dev        runs the summary on the gpt2 practice archive (no tests, no claim)
    tests.py --selftest    synthetic decisions

Per-seed summaries are R3's summarize(), unchanged; the step rule, the five-seed tests and the claim
table are R3T's.
"""
import argparse
import hashlib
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


scorer = _load("r3t_score", HERE / "score.py")
sys.modules["score"] = scorer.r3                       # R3's tests.py does "import score"
r3t = _load("r3_tests", HERE.parent / "r3" / "tests.py")

LADDER = dict(entry=("pair1", "pair2"), knockout=("I_loss", "extra_loss", "specific"),
              rescue=("rescued", "beats_random", "beats_donor_u"), form_specific=("form_specific",))
CLAIMS = dict(
    entry="The behavior is not shown at the selected steps; nothing about the mechanism",
    knockout="Behavior present; dependence on these links not shown",
    rescue="The dependence test also passes; recovery not shown",
    form_specific="Dependence and partial recovery tests also pass")
NOT_TESTABLE = "Not testable at these steps; the behavior was not measured in every seed"


def chosen_step(attempts):
    """Re-apply the step rule to every tag tried: unrounded maxima, equality passes."""
    steps = [a["step"] for a in attempts]
    passed = [float(np.max(a["scores"][0])) >= scorer.INDUCTION_MIN for a in attempts]
    if (not attempts or steps != list(scorer.STEPS[:len(steps)]) or any(passed[:-1])
            or not (passed[-1] or len(steps) == len(scorer.STEPS))):
        raise ValueError("Head-score record does not follow the step rule")
    return steps[-1] if passed[-1] else None


def check_archive(record, attempts, heads_sha):
    step = chosen_step(attempts)
    last = attempts[-1]
    if (record["step"] != step or record["revision"] != last["revision"]
            or record["weight_oid"] != last["weight_oid"] or record["weight_file"] != "pytorch_model.bin"
            or record["attempts"] != attempts or record["heads_sha256"] != heads_sha
            or record["scores"] != last["scores"] or record["block"] != 6
            or record["flags"] != dict(scale_attn_by_inverse_layer_idx=True, reorder_and_upcast_attn=True)
            or not record["stock_max_diff"] <= 1e-4):
        raise ValueError(f"Archive disagrees with its head record: {record['run']}")
    four = max(c["mass_mae"] for c in record["audits"]["4"].values())
    used = 8 if four > scorer.MASS_LIMIT else 4
    if record["n_control"] != used or set(record["audits"]) != ({"4", "8"} if used == 8 else {"4"}):
        raise ValueError(f"Wrong control-head count: {record['run']}")
    for key, value in record["audits"][str(used)].items():
        cell = record["cells"][key]
        if cell["mass_mae"] != value["mass_mae"] or cell["control"] != value["control"]:
            raise ValueError(f"Control cell differs from its audit at {key}")


def summarize(record, gold):
    out = r3t.summarize(record, gold, .040)            # R3 requires a margin; the diagnostic is dropped
    x = out["values"]
    x["pair1"], x["pair2"] = x.pop("common"), x.pop("rare")
    x.pop("within_low"), x.pop("within_high")
    return out


def decide(rows, steps):
    """rows: five per-seed value dicts. Every seed stays in n."""
    if len(rows) != 5:
        raise ValueError("Need all five seeds")
    valid = [x["worst_mass"] <= scorer.MASS_LIMIT for x in rows]
    p = {k: r3t.sign([x[k] if (k != "specific" or ok) else 0. for x, ok in zip(rows, valid)])
         for keys in LADDER.values() for k in keys}
    raw = {stage: max(p[k] for k in keys) for stage, keys in LADDER.items()}
    passed, open_ = {}, True
    for stage in LADDER:
        open_ = passed[stage] = open_ and raw[stage] <= r3t.ALPHA
    failed = next((s for s in LADDER if not passed[s]), None)
    claim = CLAIMS[failed] if failed else (
        "All four R3 tests also pass in five CRFM GPT-2 Small runs at step "
        + ", ".join(f"{s:,}" for s in sorted(set(steps))))
    return dict(components=p, raw=raw, passed=passed, claim=claim, mass_valid_by_seed=valid,
                misdirection_p_descriptive=r3t.sign([x["mismatch_block"] for x in rows]))


def gold_labels():
    verbs, _ = scorer.r3.read_items()
    return np.array([i["answer"] for t in scorer.r3.VERBS for i in verbs[t][100:]])


def analyse():
    scorer.authorize()
    path = HERE / "results" / "heads.json"
    heads, heads_sha = json.loads(path.read_text()), hashlib.sha256(path.read_bytes()).hexdigest()
    names = {name: repo.split("/")[1] for name, repo in scorer.RUNS.items()}
    if set(heads) != set(names.values()):
        raise ValueError("Head record must list all five runs")
    inventory = json.loads(scorer.OIDS.read_text())
    gold, runs, steps = gold_labels(), {}, {}
    for name, repo in scorer.RUNS.items():
        attempts = heads[names[name]]
        for a in attempts:
            scorer.check_weights(inventory[repo], f"checkpoint-{a['step']}", a["revision"], a["weight_oid"])
        steps[names[name]] = step = chosen_step(attempts)
        if step is None:
            continue                                   # no archive exists for this run
        record = json.loads((HERE / "results" / f"{names[name]}-t{step}.json").read_text())
        if record["run"] != names[name] or record["repo"] != repo:
            raise ValueError("Wrong archive")
        check_archive(record, attempts, heads_sha)
        runs[names[name]] = summarize(record, gold)
        runs[names[name]]["n_control"] = record["n_control"]
    rows = [r["values"] for r in runs.values()]
    medians = {}
    for key in (rows[0] if rows else ()):
        defined = [row[key] for row in rows if row[key] is not None]
        medians[key] = median(defined) if defined else None
    testable = None not in steps.values()
    decision = decide(rows, steps.values()) if testable else dict(claim=NOT_TESTABLE)
    return dict(steps=steps, decision=decision, medians=medians,
                eight_control_heads=sum(r["n_control"] == 8 for r in runs.values()),
                entered_at_16000=sum(s == 16000 for s in steps.values()), runs=runs)


def selftest():
    good = dict(worst_mass=.05, mismatch_block=-.1,
                **{k: .1 for keys in LADDER.values() for k in keys})
    five = [dict(good) for _ in range(5)]
    got = decide(five, [16000]*5)
    assert all(got["passed"].values()) and got["claim"].endswith("at step 16,000")
    assert got["raw"]["entry"] == 1/32 and got["misdirection_p_descriptive"] == 1.
    for key, stage in (("pair2", "entry"), ("extra_loss", "knockout"), ("beats_random", "rescue"),
                       ("form_specific", "form_specific")):
        rows = [dict(x) for x in five]
        rows[3][key] = 0.                              # one tie is enough to fail
        got = decide(rows, [16000]*5)
        assert got["claim"] == CLAIMS[stage], (key, got["claim"])
        later = list(LADDER)[list(LADDER).index(stage):]
        assert not any(got["passed"][s] for s in later)
    rows = [dict(x) for x in five]
    rows[0]["worst_mass"] = .13                        # unbalanced control forfeits MC>MI only
    got = decide(rows, [16000]*4 + [20000])
    assert got["claim"] == CLAIMS["knockout"] and got["components"]["I_loss"] == 1/32
    rows[0]["worst_mass"] = .12
    assert all(decide(rows, [16000]*5)["passed"].values())
    peak = lambda step, v: dict(step=step, scores=[[[v]], [[0]]])
    assert chosen_step([peak(16000, .4)]) == 16000
    assert chosen_step([peak(16000, .399999), peak(20000, .5)]) == 20000
    assert chosen_step([peak(s, .1) for s in scorer.STEPS]) is None
    for bad in ([], [peak(20000, .5)], [peak(16000, .1)], [peak(16000, .5), peak(20000, .5)]):
        try:
            chosen_step(bad)
        except ValueError:
            continue
        raise AssertionError(f"Accepted {bad}")
    print("R3T analysis selftest passed: ladder, ties, control limit, step rule")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    scorer.install()
    if args.selftest:
        return selftest()
    if args.dev:
        record = json.loads((HERE / "dev" / "gpt2-tmain.json").read_text())
        out = summarize(record, gold_labels())
    else:
        out = analyse()
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
