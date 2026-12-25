"""R4 analysis (R4_PLAN.md): k of 5 per contrast, fixed step order, one sentence per family.

    tests.py              analyse results/
    tests.py --selftest
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ITEMS = HERE.parent / "phase1" / "items_familyB.json"
VERB_ITEMS = HERE.parents[1] / "stage0" / "items_icl.json"
PUBLIC = HERE.parent / "r3" / "results"      # released R3 archives, for the self-test
MODELS = ("1b", "1b-deduped", "1.4b-deduped", "2.8b", "2.8b-deduped")
VERBS = ("v_past", "v_ger", "v_3sg", "v_base")     # r3.VERBS: the row order of every verb cell
CITY = ("b_country", "b_language", "b_continent", "b_capital")
STEPS = (("entry", ("pair1", "pair2")),
         ("knockout", ("I_loss", "extra_loss", "specific")),
         ("rescue", ("rescued", "beats_random", "beats_donor_u")))
CORE = [f"{p}{j}/" for p in range(2) for j in range(2)]
SENTENCE = dict(
    entry="the matching advantage is not shown in all five models; nothing about the mechanism",
    knockout="matching helps in all five; dependence on these links not shown",
    rescue="the dependence test also passes; recovery not shown")
PASSED = "entry, knockout and rescue tests pass"


def gold_and_groups(family):
    """Gold candidate and item group of every row: the country for city, the verb for verbs."""
    if family == "city":
        data = json.loads(ITEMS.read_text())
        gold = [x["answer"] for t in CITY for x in data[t]]
        names = [x["candidates"][x["answer"]] for x in data["b_country"]]
        ids = {c: k for k, c in enumerate(dict.fromkeys(names))}
        return np.array(gold), np.array([ids[c] for _ in CITY for c in names])
    data = json.loads(VERB_ITEMS.read_text())
    gold = [data[t][i]["answer"] for t in VERBS for i in range(100, 200)]
    return np.array(gold), np.array([i for _ in VERBS for i in range(100)])


def correct(lp, gold):
    """1 where the gold candidate uniquely tops the four."""
    top = lp == lp.max(1, keepdims=True)
    return (top[np.arange(len(lp)), gold] & (top.sum(1) == 1)).astype(float)


def item_contrasts(cells, gold):
    """Every contrast as one value per row; its mean is the reported size."""
    def hit(name):
        lp = np.asarray(cells[name]["lp"], dtype=float)
        if lp.shape != (len(gold), 4) or not np.isfinite(lp).all():
            raise ValueError(f"Bad rows in {name}")
        return correct(lp, gold)
    core = lambda arm: np.mean([hit(t+arm) for t in CORE], axis=0)
    m, u, mi, ui, mc = map(core, ("M", "U", "MI", "UI", "MC"))
    patch = core("rescue")
    return dict(pair1=np.mean([hit(f"0{j}/M") - hit(f"0{j}/U") for j in range(2)], axis=0),
                pair2=np.mean([hit(f"1{j}/M") - hit(f"1{j}/U") for j in range(2)], axis=0),
                I_loss=m-mi, extra_loss=(m-mi)-(u-ui), specific=mc-mi, rescued=patch-u,
                beats_random=patch-core("random"), beats_donor_u=patch-core("donor_u"))


def flip_p(values, groups, draws=100000):
    """One-sided sign-flip p on group totals: exact up to 2^20, else (b+1)/(B+1) random flips."""
    totals = np.bincount(groups, weights=values)
    observed, n = totals.sum() - 1e-9, len(totals)
    if n <= 20:
        sums = np.zeros(1)
        for t in totals:
            sums = np.concatenate((sums+t, sums-t))
        return float((sums >= observed).mean())
    signs = np.random.default_rng(0).integers(0, 2, (draws, n))*2 - 1
    return float(((signs @ totals >= observed).sum() + 1) / (draws+1))


def per_model(record, gold, groups):
    values = item_contrasts(record["cells"], gold)
    out = {k: dict(size=float(v.mean()), p=flip_p(v, groups)) for k, v in values.items()}
    mass = max(record["cells"][t+a]["mass_mae"] for t in CORE for a in ("MC", "UC"))
    return out, mass


def decide(models):
    """models: {name: ({contrast: {size, p}}, worst mass error)}. Steps in order; 5 of 5 to pass."""
    steps, open_ = {}, True
    for step, names in STEPS:
        counts = {c: sum(round(v[0][c]["size"], 12) > 0 and not (c == "specific" and v[1] > .12)
                         for v in models.values()) for c in names}
        passed = open_ and len(models) == len(MODELS) and all(k == len(MODELS) for k in counts.values())
        steps[step] = dict(k_of_5=counts, read=open_, passed=passed)
        open_ = passed
    failed = next((s for s, _ in STEPS if not steps[s]["passed"]), None)
    return steps, PASSED if failed is None else SENTENCE[failed]


def analyse():
    report = {}
    results = HERE / "results"
    read = lambda name: json.loads((results / name).read_text())
    heads = {m: read(f"{m}-heads.json") for m in MODELS if (results / f"{m}-heads.json").exists()}
    below = [m for m, h in heads.items() if h["top_score"] < .40]
    records = {f: {m: read(f"{m}-{f}.json") for m in MODELS if (results / f"{m}-{f}.json").exists()}
               for f in ("verbs", "city")}
    for f, by_model in records.items():
        for m, r in by_model.items():       # both families must have cut the gated heads
            if r["status"] == "scored" and any(r[k] != heads[m][k] for k in ("induction", "random")):
                raise ValueError(f"Heads differ from the head file: {m} {f}")
    for family in ("verbs", "city"):
        gold, groups = gold_and_groups(family)
        models = {m: per_model(r, gold, groups) for m, r in records[family].items() if r["status"] == "scored"}
        described = {m: dict(contrasts=v[0], worst_mass=v[1]) for m, v in models.items()}
        if below:
            report[family] = dict(verdict="not testable at step 4000", below_gate=below, models=described)
        elif len(heads) != len(MODELS) or len(models) != len(MODELS):
            report[family] = dict(verdict="withheld: untested", missing=sorted(set(MODELS)-set(models)))
        else:
            steps, verdict = decide(models)
            report[family] = dict(verdict=verdict, steps=steps, models=described)
    verbs = report["verbs"].get("steps", {}).get("rescue", {}).get("passed", False)
    report["city"]["role"] = "test" if verbs else "description only: verbs did not pass"
    with (HERE / "results" / "r4_tests.json").open("x") as stream:
        json.dump(report, stream, indent=1, allow_nan=False)
    print(json.dumps({f: r["verdict"] for f, r in report.items()}))


def selftest():
    good = {c: dict(size=.1, p=.01) for _, names in STEPS for c in names}
    models = {m: (good, .01) for m in MODELS}
    assert decide(models)[1] == PASSED
    steps, verdict = decide(dict(models, **{"2.8b": (good, .2)}))     # mass rule fails one contrast
    assert verdict == SENTENCE["knockout"] and steps["knockout"]["k_of_5"]["specific"] == 4
    assert not steps["rescue"]["read"]
    zero = dict(good, pair2=dict(size=0., p=1.))
    assert decide(dict(models, **{"1b": (zero, .01)}))[1] == SENTENCE["entry"]
    assert not decide({m: models[m] for m in MODELS[:4]})[0]["entry"]["passed"]
    groups = np.arange(17)
    assert flip_p(np.ones(17), groups) == 2.**-17
    assert flip_p(np.zeros(17), groups) == 1.
    assert flip_p(np.ones(100), np.arange(100)) == 1/100001
    brute = [sum(s*v for s, v in zip(signs, (3, 1, -1))) >= 3
             for signs in itertools.product((1, -1), repeat=3)]
    assert flip_p(np.array([3., 1., -1.]), np.arange(3)) == np.mean(brute)
    for family, rows, n in (("city", 840, 17), ("verbs", 400, 100)):
        gold, g = gold_and_groups(family)
        assert len(gold) == len(g) == rows and len(set(g)) == n
    # answer keys and row order against a released run: these contrasts must equal R3's published ones
    gold, _ = gold_and_groups("verbs")
    mine = item_contrasts(json.loads((PUBLIC / "410m-s1-t4000.json").read_text())["cells"], gold)
    published = json.loads((PUBLIC / "r3_tests.json").read_text())["runs"]["410m-s1"]["4000"]["values"]
    names = dict(pair1="common", pair2="rare")
    for name, values in mine.items():
        assert abs(values.mean() - published[names.get(name, name)]) < 1e-9, (name, values.mean())
    print("R4 tests selftest passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    selftest() if parser.parse_args().selftest else analyse()
