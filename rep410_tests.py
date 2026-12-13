"""410M replication tests T1 and T2 (PHASE2_PLAN_410M.md), from results/rep410 archives only.

Probe: the Gate 0 conditional two-candidate softmax (gate0_probe.probe, unchanged) on `final`.
- Lookup target: the label of the queried key's row.
- First-row target: the label shown in the first displayed row.
T1: per direction, z = mean(m)/SD(m) (ddof=1) over that direction's held-out margins; z is the mean of the two directions.
  Delta = z(2000) - z(1000); C = Delta(lines) - Delta(plain); D = C(lookup) - C(first row).
  A run replicates iff D > 0 (not if D == 0, SD == 0, or a fit is unconverged).
T2: M = mean signed first-cue logit margin of the model; a run replicates iff M(lines) rises AND M(plain) falls.
Each test passes iff >= 8 of 9 runs replicate. Also reported: the catch-up check, and descriptives.

usage: .venv/bin/python -B rep410_tests.py [--dir results/rep410] SEED [SEED ...]
"""
import json, sys
import numpy as np

args = sys.argv[1:]
root = "results/rep410"
if args and args[0] == "--dir":
    root, args = args[1], args[2:]
seeds = [int(s) for s in args]
sys.argv = ["x"]
import gate0_probe as g

STEPS, STYLES, NBOOT = (512, 1000, 2000, 3000), ("lines", "plain"), 2000


def zscore(m, idx=None):
    """Mean over the two directions of mean/SD of held-out margins; a direction's test set = one panel's blocks."""
    zs = []
    for te in (0, 1):
        blocks = np.where(g.panel == te)[0] if idx is None else idx[te]
        x = m[blocks].ravel()
        sd = x.std(ddof=1)
        if sd == 0:
            return float("nan")
        zs.append(x.mean() / sd)
    return float(np.mean(zs))


rng = np.random.default_rng(0)
per_run, n1, n2 = {}, 0, 0
for s in seeds:
    flags0 = len(g.flags)
    m, M, acc_model = {}, {}, {}
    for st in STYLES:
        for t in STEPS:
            z = np.load(f"{root}/s{s}-t{t}-{st}.npz")
            acts = z["final"][None]                                   # one "site"
            m[("lookup", st, t)] = g.probe(acts, z["labels"], [0], tag=f"410m s{s} {st} t{t} lookup")[0]
            m[("first", st, t)] = g.probe(acts, z["labels"], [0], target="first_row", tag=f"410m s{s} {st} t{t} first")[0]
            sm = z["d"] * g.T[None]
            M[(st, t)] = float(sm.mean()); acc_model[(st, t)] = float((sm > 0).mean())
    Z = {k: zscore(v) for k, v in m.items()}
    C = {tg: (Z[(tg, "lines", 2000)] - Z[(tg, "lines", 1000)]) - (Z[(tg, "plain", 2000)] - Z[(tg, "plain", 1000)]) for tg in ("lookup", "first")}
    D = C["lookup"] - C["first"]
    unconv = len(g.flags) > flags0
    t1 = bool(np.isfinite(D) and D > 0 and not unconv)
    t2 = M[("lines", 2000)] > M[("lines", 1000)] and M[("plain", 2000)] < M[("plain", 1000)]
    n1 += t1; n2 += t2
    # descriptive bootstrap SE of D: resample test blocks within each panel, probes fixed
    pan = [np.where(g.panel == te)[0] for te in (0, 1)]
    Db = []
    for _ in range(NBOOT):
        idx = [rng.choice(p, len(p)) for p in pan]
        Zb = {k: zscore(v, idx) for k, v in m.items()}
        Cb = {tg: (Zb[(tg, "lines", 2000)] - Zb[(tg, "lines", 1000)]) - (Zb[(tg, "plain", 2000)] - Zb[(tg, "plain", 1000)]) for tg in ("lookup", "first")}
        Db.append(Cb["lookup"] - Cb["first"])
    seD = float(np.std(Db, ddof=1))
    catch = {kind: {t: (vals[("lines", t)] > vals[("plain", t)]) for t in (1000, 2000, 3000)}
             for kind, vals in (("probe_z", {(st, t): Z[("lookup", st, t)] for st in STYLES for t in STEPS}),
                                ("model_acc", acc_model), ("model_margin", M))}
    per_run[s] = dict(D=D, seD=seD, C_lookup=C["lookup"], C_first=C["first"], T1=t1, unconverged=unconv,
                      M={f"{st}-{t}": M[(st, t)] for st in STYLES for t in STEPS}, T2=t2,
                      z={f"{tg}-{st}-{t}": Z[(tg, st, t)] for tg in ("lookup", "first") for st in STYLES for t in STEPS},
                      model_acc={f"{st}-{t}": acc_model[(st, t)] for st in STYLES for t in STEPS},
                      probe_acc={f"{tg}-{st}-{t}": float((m[(tg, st, t)] > 0).mean()) for tg in ("lookup", "first") for st in STYLES for t in STEPS},
                      lines_ahead=catch)
    print(f"s{s}: D {D:+.4f} (SE {seD:.4f}) [C lookup {C['lookup']:+.4f}, first row {C['first']:+.4f}] -> T1 {'yes' if t1 else 'no'}"
          f"{' (UNCONVERGED: rerun at 1e-9)' if unconv else ''} | M lines {M[('lines', 1000)]:+.3f}->{M[('lines', 2000)]:+.3f}, "
          f"plain {M[('plain', 1000)]:+.3f}->{M[('plain', 2000)]:+.3f} -> T2 {'yes' if t2 else 'no'}", flush=True)

if len(seeds) == 9:
    print(f"\nT1: {n1}/9 replicate -> {'PASS' if n1 >= 8 else 'FAIL'}   T2: {n2}/9 replicate -> {'PASS' if n2 >= 8 else 'FAIL'}")
    if n1 >= 8:
        over = [sum(per_run[s]['lines_ahead']['probe_z'][t] and not per_run[s]['lines_ahead']['probe_z'][1000] for s in seeds) for t in (2000, 3000)]
        print(f"catch-up check: lines overtakes the probe's plain score (plain ahead at 1k) in {over[0]}/9 at 2k and {over[1]}/9 at 3k"
              + ("  -> wording: 'one-line format learned earlier, line format catches up'" if max(over) < 5 else ""))
json.dump(per_run, open(f"results/rep410_tests_{'-'.join(map(str, seeds))}.json", "w"), indent=1)
