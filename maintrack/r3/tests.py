"""R3 v1.6, 410M-only tests. CPU, no model inference. Default verifies registration before reading any archive."""
import argparse
import json
import math
from statistics import median

import numpy as np
import score
from weight_inventory import read_inventory
from score import (DEV, SMALL_DEV, HELD, PAIRS, STEPS, VERBS, FROZEN_EPSILON, SCREEN_KEYS,
                   MASS_LIMIT, control_pool, match_control, Row, OID_FILE, archive_path, authorize, check_repeat, check_weight_oid, read_items, read_screen, repo_name,
                   require_screen, screen_metrics, check_mass_audit, form_means, entropy_rows)

ALPHA = .05


def sign(xs):
    k = sum(round(float(x), 12) > 0 for x in xs)
    n = len(xs)
    if not n:
        raise ValueError("Empty sample")
    return sum(math.comb(n, j) for j in range(k, n+1)) / 2**n


def rank(x):
    a = np.array(x)
    return np.array([(a < v).sum() + .5*(a == v).sum() for v in a])


def rho(x, y):
    a, b = rank(x), rank(y)
    return 0. if min(a.std(), b.std()) == 0 else float(np.corrcoef(a,b)[0,1])


def wins(lp):
    return (lp == lp.max(1, keepdims=True)) & ((lp == lp.max(1, keepdims=True)).sum(1, keepdims=True) == 1)


def contrasts(scores):
    """Core seed contrasts, also used for the descriptive three-form subset."""
    def pair(key, p):
        return (scores[f"{p}0/{key}"] + scores[f"{p}1/{key}"])/2
    def core(key):
        return (pair(key, 0) + pair(key, 1))/2
    m, u, mi, ui = map(core, ("M", "U", "MI", "UI"))
    delta = m - u
    rescued = core("rescue") - u
    return dict(M=m, U=u, gap=delta, common=pair("M",0)-pair("U",0), rare=pair("M",1)-pair("U",1),
                MI=mi, UI=ui, MA=core("MA"), UA=core("UA"), MC=core("MC"), UC=core("UC"),
                I_loss=m-mi, U_I_loss=u-ui, extra_loss=(m-mi)-(u-ui), A_loss=m-core("MA"),
                control_loss=m-core("MC"), specific=core("MC")-mi, mismatch_block=core("block")-u,
                rescued=rescued, beats_random=core("rescue")-core("random"),
                beats_donor_u=core("rescue")-core("donor_u"),
                recovery_share=rescued/delta if round(delta, 12) > 0 else None)


def summarize(record, gold, margin):
    if not .025 <= margin <= .040:
        raise ValueError("Invalid epsilon")
    cells = record["cells"]
    if not np.isfinite(record["scores"]).all() or (record["fv"] is not None and not np.isfinite(record["fv"]).all()):
        raise ValueError("Nonfinite head score")
    if len(cells) != (97 if record["fv"] is not None else 89):
        raise ValueError("Wrong number of R3 v1.6 cells")
    scores, entropy, mass, target_by_arm = {}, [], [], {}
    fractions, accuracy_by_form, entropy_by_form = {}, {}, {}
    for name, cell in cells.items():
        lp = np.array(cell["lp"], dtype=float)
        n = 100 if name.endswith(("/swap", "/swap_random")) else 400
        if lp.shape != (n, 4) or not np.isfinite(lp).all():
            raise ValueError(name)
        ok = wins(lp)
        correct = ok[np.arange(n), gold[:n]]
        scores[name] = float(correct.mean())
        accuracy_by_form[name] = form_means(correct)
        if name.endswith(("/U", "/rescue", "/swap", "/swap_random")):
            fractions[name] = float(ok[np.arange(100), gold[100:200]].mean())
        if name.endswith("/Z"):
            ent = entropy_rows(lp)
            scores[name+"H"] = float(ent.mean())
            entropy_by_form[name] = form_means(ent)
    mean = lambda x: float(np.mean(x))
    def tags(suffix, p):
        return [f"{p}{j}/{suffix}" for j in range(2)]
    def avg(suffix, p):
        return mean([scores[t] for t in tags(suffix,p)])
    gap, gain, affinity = [], [], []
    for p in range(len(PAIRS)):
        gap.append(avg("M", p)-avg("U", p))
        for t in tags("M",p):
            gain.append(scores[t]-scores["none"])
        for t in tags("ZH",p):
            entropy.append(scores[t])
        affinity.append(mean([cells[t]["cos"] for t in tags("M",p)]) -
                        mean([cells[t]["cos"] for t in tags("U",p)]))
        if p < 2:
            for arm in ("MC", "UC"):
                for tag in tags(arm,p):
                    cell = cells[tag]
                    totals = np.array([[r["target"], r["removed"]] for r in cell["control"]], dtype=float)
                    if (totals.shape != (400, 2) or not np.isfinite(totals).all()
                            or np.min(totals) < 0 or np.max(totals) > 4.00001
                            or abs(np.abs(totals[:,0]-totals[:,1]).mean()-cell["mass_mae"]) > 1e-12):
                        raise ValueError(f"Invalid control totals for {tag}")
                    mass.append(cell["mass_mae"])
                    target_by_arm[tag] = float(totals[:, 0].mean())
    core = lambda key: mean([avg(key,p) for p in range(2)])
    x = contrasts(scores)
    # Total clean attention across the four selected heads, before any cuts.
    for arm in ("M", "U"):
        x[arm+"_answer_mass"] = mean([target_by_arm[t] for p in range(2) for t in tags(arm+"C", p)])
    no_base = contrasts({name: mean([by_form[t] for t in VERBS[:3]])
                         for name, by_form in accuracy_by_form.items() if len(by_form) == 4})
    m, u, mi = x["M"], x["U"], x["MI"]
    shift = lambda arm: mean([fractions[t] for p in range(2) for t in tags(arm,p)])
    if (not np.isfinite(mass).all() or min(mass) < 0 or not np.isfinite(affinity).all()):
        raise ValueError("Invalid control mass or cosine")
    x.update(none=scores["none"], G_match=m-scores["none"], G_mismatch=u-scores["none"],
             worst_mass=max(mass), within_low=mi-u+margin, within_high=u-mi+margin,
             ger_vs_clean=shift("swap")-shift("U"),
             ger_vs_same=shift("swap")-shift("rescue"),
             ger_vs_random=shift("swap")-shift("swap_random"),
             mediator=rho(affinity,gap), prior=rho(entropy,gain))
    # For the task swap both endpoints must be restricted to past-tense recipients.
    def past(key):
        return mean([wins(np.array(cells[t]["lp"])[:100])[np.arange(100), gold[:100]].mean()
                     for p in range(2) for t in tags(key,p)])
    x["past_loss"] = past("U") - past("swap")
    x["past_rescue"], x["past_swap"] = past("rescue"), past("swap")
    x["form_specific"] = x["past_rescue"] - x["past_swap"]
    if record["fv"] is not None:
        x["F_loss"] = m-core("MF")
        x["share"] = (x["I_loss"] / (x["I_loss"]+x["F_loss"])
                      if min(x["I_loss"], x["F_loss"]) >= 0 and x["I_loss"]+x["F_loss"] > 0 else None)
    layers = [layer for layer, head in record["induction"]]
    random_layers = [layer for layer, head in record["random"]]
    block = record["block"]
    return dict(induction_layers=layers, block=block, above_block=[l for l in layers if l > block],
                random_layers=random_layers, random_above_block=[l for l in random_layers if l > block],
                answer_mass_by_arm=target_by_arm,
                values=x, accuracy=scores, gerund_rates=fractions,
                accuracy_by_form=accuracy_by_form, entropy_by_form=entropy_by_form,
                without_base=no_base, gaps=gap, cosine_contrasts=affinity, entropy=entropy)


S6_SIGNS = ("I_loss", "extra_loss", "specific", "rescued", "beats_random", "beats_donor_u")


def s6_scope(audit, values=None):
    """A complete, valid mass stop is an outcome. Missing data are not."""
    worst = score.audit_max(audit)
    if worst > MASS_LIMIT:
        if values is not None:
            raise ValueError("Expected audit-only stop")
        return "410M only"
    if values is None or any(not math.isfinite(values[k]) for k in S6_SIGNS):
        raise ValueError("Incomplete S6 contrasts")
    return "both sizes" if all(round(float(values[k]), 12) > 0 for k in S6_SIGNS) else "410M only"


def tested_sizes():
    if score.FROZEN_SCOPE == "410M only":
        return ("410m",)
    if score.FROZEN_SCOPE == "both sizes":
        return ("160m", "410m")
    raise PermissionError("S6 scope not frozen")


def decide(sizes):
    expected = [8 if size == "160m" else 9 for size in tested_sizes()]
    if [len(rows) for rows in sizes] != expected:
        raise ValueError("Need exactly the frozen panels")
    per_size = []
    for rows in sizes:
        valid = [x["worst_mass"] <= MASS_LIMIT for x in rows]
        components = {k:sign([x[k] for x in rows]) for k in (
            "common", "rare", "I_loss", "extra_loss", "within_low", "within_high",
            "rescued", "beats_random", "beats_donor_u", "mismatch_block",
            "form_specific")}
        # Keep every seed in n. An unbalanced control forfeits its specificity sign only.
        components["specific"] = sign([x["specific"] if ok else 0. for x, ok in zip(rows, valid)])
        def joint_p(*keys):
            return max(components[k] for k in keys)
        per_size.append(dict(swap=joint_p("common", "rare"),
            knockout=joint_p("I_loss", "extra_loss", "specific"),
            rescue=joint_p("rescued", "beats_random", "beats_donor_u"),
            misdirection=components["mismatch_block"],
            form_specific=components["form_specific"],
            mass_valid_by_seed=valid, components=components))
    ladder = ("swap", "knockout", "rescue", "form_specific")
    raw = {key:max(s[key] for s in per_size) for key in (*ladder, "misdirection")}
    ordered, high = {}, 0.
    for key in ladder:
        high = max(high, raw[key])
        ordered[key] = high
    passed = {key:v <= ALPHA for key,v in ordered.items()}
    passed["misdirection"] = passed["swap"] and raw["misdirection"] <= ALPHA
    equiv = max(s["components"][key] for s in per_size for key in ("within_low", "within_high"))
    claim = ("none" if not passed["knockout"] else "dependence" if not passed["rescue"]
             else "recovery only" if not passed["form_specific"] else "partial recovery with some form-specific information")
    return dict(scope=score.FROZEN_SCOPE, tested_sizes=tested_sizes(), per_size=per_size, raw=raw, ordered=ordered,
                passed=passed, joint=claim == "partial recovery with some form-specific information", claim=claim,
                equivalence_p=equiv, equivalence_consistent=passed["knockout"] and equiv <= ALPHA,
                equivalence_failed=passed["swap"] and equiv > ALPHA)


def dev_full(screen, metrics, record, gold, run=DEV):
    require_screen(metrics, record["screen_sha"], record["epsilon"], run)
    check_repeat(screen, record, run)
    audit = record["clean_mass_audit"]
    if record.get("status") == "mass_stop":
        return dict(screen=metrics, status="mass_stop", seconds=record["seconds"], mass_valid=False,
                    clean_mass_audit=audit, s6_scope=s6_scope(audit))
    if len(record["cells"]) != 89 or record["fv"] is not None:
        raise ValueError("Expected complete dev archive")
    result = summarize(record, gold, record["epsilon"])
    x = result["values"]
    signs = ("rescued", "beats_random", "beats_donor_u", "ger_vs_clean", "ger_vs_same", "ger_vs_random", "past_loss")
    weak = [key for key in signs if round(x[key], 12) <= 0]
    if run == SMALL_DEV:
        result["s6_scope"] = s6_scope(audit, x)
        result["s6_failed_signs"] = [key for key in S6_SIGNS if round(x[key], 12) <= 0]
    return dict(screen=metrics, seconds=record["seconds"], mass_valid=x["worst_mass"] <= MASS_LIMIT,
                weak_vectors=bool(weak), failed_vector_signs=weak, MI_minus_U=x["MI"]-x["U"], **result)


def analyse(dev=False, *, small_dev=False):
    dev_run = SMALL_DEV if small_dev else DEV
    dev = dev or small_dev
    runs = [dev_run] if dev else HELD
    for run in runs:
        authorize(run)
    verbs, _ = read_items()
    gold = np.array([i["answer"] for task in VERBS for i in verbs[task][100:]])
    if dev:
        screen, metrics = read_screen(dev_run)
        if not metrics["dev_pass"]:
            raise ValueError("Dev screen failed")
        record = json.loads(archive_path(dev_run, STEPS[0], full=True).read_text())
        return dev_full(screen, metrics, record, gold, dev_run)
    inventory = read_inventory(OID_FILE)
    out = {}
    for run in runs:
        out[run] = {}
        for step in STEPS:
            record = json.loads(archive_path(run, step).read_text())
            if record["run"] != run or record["step"] != step or (record["fv"] is not None) != (run == "1.4b"):
                raise ValueError("Wrong archive")
            if record["repo"] != repo_name(run):
                raise ValueError("Wrong repository")
            check_weight_oid(inventory[record["repo"]], step, record["revision"],
                             record["weight_file"], record["weight_oid"])
            out[run][step] = summarize(record, gold, FROZEN_EPSILON)
    sizes = [[out[r][STEPS[0]]["values"] for r in runs if r.startswith(s)] for s in tested_sizes()]
    a,b = (out["1.4b"][step]["values"]["share"] for step in STEPS)
    medians, share_counts = {}, {}
    for size in ("160m", "410m"):
        medians[size], share_counts[size] = {}, {}
        for step in STEPS:
            rows = [out[r][step]["values"] for r in runs if r.startswith(size)]
            medians[size][step] = {}
            for key in rows[0]:
                defined = [row[key] for row in rows if row[key] is not None]
                medians[size][step][key] = median(defined) if defined else None
                if key == "recovery_share":
                    share_counts[size][step] = len(defined)
    return dict(runs=out, decision=decide(sizes), share_fell=None if a is None or b is None else a>b,
                medians=medians, recovery_share_counts=share_counts)


def selftest():
    from unittest.mock import patch
    assert tested_sizes() == ("410m",) and STEPS == (4000, 64000) and FROZEN_EPSILON == .040
    try:
        decide([[passing_fixture() for _ in range(n)] for n in (8, 9)])
    except ValueError:
        pass
    else:
        raise AssertionError("The 410M-only decision included a 160M panel")
    with patch.object(score, "FROZEN_SCOPE", "both sizes"):
        test_both()
    with patch.object(score, "FROZEN_SCOPE", "410M only"):
        rows = [passing_fixture() for _ in range(9)]
        rows[0]["common"] = 0
        d = decide([rows])
        assert d["joint"] and d["raw"]["swap"] == 10/512 and d["tested_sizes"] == ("410m",)
        rows[1]["common"] = 0
        assert not any(decide([rows])["passed"].values())
    with patch.object(score, "FROZEN_SCOPE", None):
        try:
            tested_sizes()
        except PermissionError:
            pass
        else:
            raise AssertionError("No scope pin")
    test_s6()
    print("Both decision scopes, form specificity, S6 boundaries and dev guards passed")


def test_s6():
    audit = {f"{p}/{arm}": MASS_LIMIT for p in ("00","01","10","11") for arm in ("MC","UC")}
    good = {k: 1. for k in S6_SIGNS}
    assert s6_scope(audit, good) == "both sizes"
    for key in S6_SIGNS:
        for miss in (0., -1., 4e-13):
            assert s6_scope(audit, {**good, key: miss}) == "410M only"
        assert s6_scope(audit, {**good, key: 6e-13}) == "both sizes"
    assert s6_scope({**audit, "11/UC": .120001}) == "410M only"
    for bad, vals in [({}, None), (audit, None), (audit, dict(good, rescued=float("nan")))]:
        try:
            s6_scope(bad, vals)
        except ValueError:
            continue
        raise AssertionError("Technical failure treated as outcome")


def test_both():
    assert sign([1]*7+[0]) == 9/256 and sign([1]*8+[0]) == 10/512
    assert not wins(np.zeros((1,4))).any()
    assert rho([0,1,2],[3,2,1]) == -1 and rho([0]*3,[1,2,3]) == 0
    good = passing_fixture()
    panels = [[good.copy() for i in range(n)] for n in [8,9]]
    assert decide(panels)["joint"]
    assert "A_loss" not in decide(panels)["per_size"][0]["components"]
    assert not {"ger_vs_clean","ger_vs_same","ger_vs_random","past_loss"} & decide(panels)["per_size"][0]["components"].keys()
    test_contrasts()
    test_mass_audit()
    for x in panels[0]:
        x["within_high"] = 0
    decision = decide(panels)
    assert decision["passed"]["knockout"] and decision["equivalence_failed"]
    assert not decision["equivalence_consistent"]
    assert list(decision["ordered"]) == ["swap", "knockout", "rescue", "form_specific"]
    assert not {"prior", "mediator"} & decision["per_size"][0]["components"].keys()
    for x in panels[1]:
        x["rare"] = 0
    assert not any(decide(panels)["passed"].values())
    for key, expected in [("extra_loss", "none"), ("rescued", "dependence"), ("beats_donor_u","dependence"), ("form_specific", "recovery only"), ("specific", "none")]:
        panel = [[dict(good, **{key: 0.}) for _ in range(n)] for n in (8, 9)]
        assert decide(panel)["claim"] == expected
    panel = [[dict(good, worst_mass=.12) for _ in range(n)] for n in (8, 9)]
    assert decide(panel)["joint"] and MASS_LIMIT == .12
    panel[1][0]["worst_mass"] = .120001
    panel[0][0]["worst_mass"] = .120001
    d = decide(panel)
    assert d["joint"] and d["ordered"]["form_specific"] == 9/256
    assert [x["components"]["specific"] for x in d["per_size"]] == [9/256, 10/512]
    assert [x["components"]["I_loss"] for x in d["per_size"]] == [1/256, 1/512]
    panel[1][1]["worst_mass"] = .120001
    d = decide(panel)
    assert d["passed"] == dict(swap=True, knockout=False, rescue=False, form_specific=False, misdirection=True)
    assert d["raw"]["rescue"] < .05 < d["ordered"]["rescue"]
    panel[1][1]["worst_mass"] = .12
    panel[0][0]["beats_random"] = panel[0][1]["beats_random"] = 0.
    d = decide(panel)
    assert d["passed"]["knockout"] and not d["passed"]["form_specific"] and d["raw"]["form_specific"] < .05
    panel[0][0]["within_high"] = panel[0][1]["within_high"] = 0
    assert decide(panel)["equivalence_failed"]
    from unittest.mock import patch
    with patch("score.OID_FILE") as inventory:
        inventory.is_file.return_value = False
        test_screen()
    test_control()
    print("Claim ladder, fixed sequence, diagnostic equivalence, donor comparison, control and dev gates passed")


def test_contrasts():
    arms = dict(M=.70, U=.50, MI=.50, UI=.30, MA=.70, UA=.40, MC=.65, UC=.45,
                block=.51, rescue=.51, random=.49, donor_u=.50)
    def panels(**updates):
        cells = {f"{p}/{key}": value for p in ("00","01","10","11")
                 for key, value in (arms | updates).items()}
        row = passing_fixture() | contrasts(cells)
        return [[row.copy() for _ in range(n)] for n in (8,9)]
    assert not decide(panels())["passed"]["knockout"]  # equal losses
    panel = panels(UI=.45)
    assert decide(panel)["joint"] and math.isclose(panel[0][0]["recovery_share"], .05)
    assert not decide(panels(UI=.45, rescue=.50))["passed"]["rescue"]
    assert panels(M=.50)[0][0]["recovery_share"] is None
    assert panels(M=.49)[0][0]["recovery_share"] is None
    assert panels(rescue=.8)[0][0]["recovery_share"] > 1
    assert panels(rescue=.4)[0][0]["recovery_share"] < 0


def test_mass_audit():
    values = {f"{p}/{arm}": .12 for p in ("00","01","10","11") for arm in ("MC","UC")}
    cells = {k: {"mass_mae": v} for k, v in values.items()}
    check_mass_audit(dict(cells=cells, clean_mass_audit=values))
    for bad in (None, {}, {**values,"00/MC": .11}, {**values, "00/MC": float("nan")},
                {**values,"00/MC": .1201}, {**values, "20/MC": .12}):
        try:
            check_mass_audit(dict(cells=cells, clean_mass_audit=bad))
        except ValueError:
            continue
        raise AssertionError("Accepted invalid clean mass audit")


def test_control():
    ind = [(0,h) for h in range(4)]
    scores = np.zeros((2, 3, 4))
    scores[1, 2, 0] = .2
    pool = control_pool(scores, ind, [(2,1)])
    assert (2,0) not in pool and (2,1) not in pool and not set(pool).intersection(ind)
    row = Row(list(range(10)), [2,4,6], [], list(range(1,8)), [], 0)
    # Each target head places .75 on answers. Same-head controls miss by at least .50.
    attention = np.zeros((3, 4, 10))
    attention[0,:,2] = .75
    attention[0,:,0] = .25
    attention[1:,:,1] = .75
    attention[1:,:,0] = .25
    def check():
        return match_control(row, attention, ind, pool, np.random.default_rng(307))
    cuts, target, removed = check()
    assert check() == (cuts, target, removed) and target == removed == 3.
    assert len({(l,h) for l,h,*keys in cuts}) == 4
    for l,h,*keys in cuts:
        assert (l,h) in pool and len(set(keys)) == 3 and set(keys) <= {1,3,5,7}
    attention[1:,:,1] = .5
    attention[1:,:,0] = .5
    _, target, removed = check()
    assert target-removed == 1. > MASS_LIMIT


def test_screen():
    def reject(f, *args):
        try:
            f(*args)
        except (ValueError, PermissionError):
            return
        raise AssertionError("Missing guard")
    filename, oid, rev = "pytorch_model.bin", "a"*64, "a"*40
    branches = {name: dict(revision=c*40, weights={filename: c*64})
                for name,c in zip([f"step{s}" for s in STEPS]+["main"], "abc")}
    check_weight_oid(branches, STEPS[0], rev, filename, oid)
    reject(check_weight_oid, branches, STEPS[0], rev, filename, "d"*64)
    reject(check_weight_oid, branches, STEPS[0], "d"*40, filename, oid)
    reject(check_weight_oid, branches, STEPS[0], rev, "model.safetensors", oid)
    other = {**branches, f"step{STEPS[0]}": dict(revision=rev,
             weights={filename: oid, "model.safetensors": "d"*64})}
    reject(check_weight_oid, other, STEPS[0], rev, filename, oid)
    check_weight_oid(other, STEPS[0], rev, "model.safetensors", "d"*64)
    branches["main"]["weights"]["model.safetensors"] = oid
    reject(check_weight_oid, branches, STEPS[0], rev, filename, oid)
    scores = np.zeros((2, 24, 16))
    scores[0, 0, :4] = .4
    pool = list(np.ndindex(24, 16))[4:]
    random = [pool[i] for i in np.random.default_rng(302).choice(len(pool), 4, replace=False)]
    cells = {}
    gold = np.zeros(400, dtype=int)
    for key in SCREEN_KEYS:
        lp = np.zeros((400, 4))
        if not key.endswith("/Z"):
            lp[:140 if key.endswith("/M") else 100, 0] = 1
        cells[key] = dict(lp=lp, cos=.2,
                          single_lp=lp[[100*t+i for t in range(4) for i in (0,24,49,74,99)]])
    a = dict(run=DEV, step=STEPS[0], repo="EleutherAI/pythia-410m", revision="a"*40,
             weight_file=filename, weight_oid=oid, block=12, seconds=1., scores=scores, induction=[(0,j) for j in range(4)],
             random=random, vectors={}, cells=cells)
    m = dict(screen_sha=score.SCREEN_DIGESTS[DEV], **screen_metrics(a, gold))
    assert m["dev_pass"] and m["proposed_margin"] == .025
    reject(require_screen, m, m["screen_sha"], .025)
    m["proposed_margin"] = .040
    require_screen(m, m["screen_sha"], .040)
    reject(require_screen, m, "other", .040)
    reject(screen_metrics, dict(a, cells=dict(cells, extra={})), gold)
    reject(screen_metrics, dict(a, seconds=0), gold)
    pool160 = list(np.ndindex(12, 12))[4:]
    small = dict(a, run=SMALL_DEV, repo="EleutherAI/pythia-160m-seed1", block=6,
                 scores=scores[:, :12, :12],
                 random=[pool160[i] for i in np.random.default_rng(302).choice(len(pool160), 4, replace=False)])
    small_result = screen_metrics(small, gold, SMALL_DEV)
    assert small_result["dev_pass"] and set(small_result) == {"run", "step", "revision", "dev_pass", "original_dev_pass"}
    reject(require_screen, small_result, "logged", .025)
    reject(screen_metrics, small, gold)
    reject(screen_metrics, a, gold, SMALL_DEV)
    assert archive_path(SMALL_DEV, STEPS[0], True).name == "160m-s1-t4000-full.json"
    small_result["screen_sha"] = score.SCREEN_DIGESTS[SMALL_DEV]
    require_screen(small_result, small_result["screen_sha"], .04, SMALL_DEV)
    reject(require_screen, small_result, m["screen_sha"], .04, SMALL_DEV)
    reject(require_screen, small_result, small_result["screen_sha"], .039, SMALL_DEV)
    cells["00/M"]["single_lp"][0, 0] += .006
    reject(screen_metrics, a, gold)
    cells["00/M"]["single_lp"][0, 0] = 1
    cells["00/M"]["lp"][139, 0] = 0
    m = screen_metrics(a, gold)
    assert not screen_metrics(small, gold, SMALL_DEV)["dev_pass"]
    assert not m["dev_pass"] and m["proposed_margin"] is None and m["fallback_review"] == (STEPS[0] == 4000)
    cells["00/M"]["lp"][139, 0] = 1
    scores[0, 0, :4] = .39
    assert not screen_metrics(a, gold)["dev_pass"]
    scores[0, 0, :4] = .4
    cells["11/Z"]["lp"][:, 0] = cells["11/Z"]["single_lp"][:, 0] = 10
    m = screen_metrics(a, gold)
    assert m["dev_pass"] and not m["original_dev_pass"] and not m["fallback_review"]
    assert m["proposed_margin"] == .025 and m["entropy_by_form"]["11/Z"]["v_base"] < .75
    sm = screen_metrics(small, gold, SMALL_DEV)
    assert sm["dev_pass"] and not sm["original_dev_pass"]
    scores[0, 0, :4] = .39
    m = screen_metrics(a, gold)
    assert not m["dev_pass"] and m["fallback_review"] == (STEPS[0] == 4000)


def passing_fixture():
    return dict.fromkeys(("common rare I_loss extra_loss specific within_low within_high rescued beats_random beats_donor_u "
        "mismatch_block form_specific").split(), 1.) | {"worst_mass":0.}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--dev", action="store_true")
    flags.add_argument("--dev-160", action="store_true")
    flags.add_argument("--dev-full", action="store_true")
    flags.add_argument("--dev-full-160", action="store_true")
    flags.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
    else:
        if args.dev or args.dev_160:
            output = read_screen(SMALL_DEV if args.dev_160 else DEV)[1]
        else:
            output = analyse(args.dev_full, small_dev=args.dev_full_160)
        print(json.dumps(output, allow_nan=False, indent=2))
