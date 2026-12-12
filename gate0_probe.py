"""Gate 0 probes and decision (PHASE2_PLAN.md v2), from activation archives only.

Primary probe: conditional two-candidate softmax. Each of the 17 pool label words gets a vector u and a bias c.
The logit is (u_p - u_q).x + (c_p - c_q); binary cross-entropy + lambda/2 sum ||u||^2, with lambda = 1e-2; standardized
features; float64 L-BFGS from zero to max|grad| < 1e-6 (5,000 iterations); convergence logged.
Train on panel A, test on B, and the reverse. margin = logit(correct) - logit(other).
Primary (v3): site 12, held-out log-likelihood G = -mean log(1 + e^-margin). A run replicates iff G(lines, 2k) > G(lines, 1k)
AND G(plain, 2k) < G(plain, 1k). Raw margin M is descriptive.
Pass iff >= 7 of the 8 held-out runs (seeds 2-9) replicate.
Descriptive: accuracy, a 17-way multinomial readout, best site, all sites and steps, a lookup-free control (target = the
label of the first displayed row), and logit margins. A block-bootstrap SE (test blocks resampled, probes fixed)
is given for each Δ.

usage: .venv/bin/python -B gate0_probe.py [--dir results/gate0] [--out results/gate0_summary.json] SEED [SEED ...]
"""
import json, sys
import numpy as np
import torch

sys.path.insert(0, "cue-study")
from design import TABLES

args, root, out = sys.argv[1:], "results/gate0", "results/gate0_summary.json"
while args and args[0].startswith("--"):
    if args[0] == "--dir": root = args[1]
    if args[0] == "--out": out = args[1]
    args = args[2:]
seeds = [int(s) for s in args]
STEPS, STYLES, SITES, LAM, FIXED, NBOOT = (512, 1000, 2000, 3000), ("lines", "plain"), 13, 1e-2, 12, 2000
blocks = json.load(open("cue-study/data/blocks.json"))
panel = np.array([b["panel"] for b in blocks])
first_row = np.array([b["order"][0] for b in blocks])  # canonical row index shown first
T = TABLES[:2]  # [2 tables, 4 queries] in {-1, +1}; +1 = word p
flags = []


def lbfgs(params, loss_fn, tag):
    opt = torch.optim.LBFGS(params, lr=1, max_iter=5000, max_eval=6250, tolerance_grad=1e-6, tolerance_change=0,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(); loss = loss_fn(); loss.backward(); return loss
    opt.step(closure)
    for p in params: p.grad = None
    loss_fn().backward()  # fresh gradient at the solution, for the convergence log
    g = max(float(p.grad.abs().max()) for p in params)
    n = opt.state[opt._params[0]].get("n_iter", -1)
    if g > 1e-5: flags.append((tag, g, n))
    return g, n


def fit_pair(X, wa, wb, y, K, tag):
    """Conditional softmax over candidates (wa, wb); y = 1 if wa is correct. Returns (U, c)."""
    X = torch.tensor(X); wa = torch.tensor(wa); wb = torch.tensor(wb); y = torch.tensor(y, dtype=torch.float64)
    U = torch.zeros(K, X.shape[1], dtype=torch.float64, requires_grad=True)
    c = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    f = lambda: torch.nn.functional.binary_cross_entropy_with_logits(
        ((U[wa] - U[wb]) * X).sum(1) + c[wa] - c[wb], y) + LAM / 2 * (U ** 2).sum()
    lbfgs([U, c], f, tag)
    return U.detach().numpy(), c.detach().numpy()


def fit_multi(X, y, K, tag):
    X = torch.tensor(X); y = torch.tensor(y)
    W = torch.zeros(X.shape[1], K, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    f = lambda: torch.nn.functional.cross_entropy(X @ W + b, y) + LAM / 2 * (W ** 2).sum()
    lbfgs([W, b], f, tag)
    return W.detach().numpy().T, b.detach().numpy()   # same (U, c) shape as fit_pair


def probe(acts, labels, sites, target="lookup", multi=False, tag=""):
    """Returns {site: per-test-prompt margins [384, 2, 4]} (each block tested once, when its panel is held out)."""
    vocab = sorted(set(labels.ravel())); K = len(vocab)
    widx = np.vectorize(vocab.index)(labels)                       # [384, 2]  (p, q)
    if target == "lookup":
        is_p = (T[None] == 1) & np.ones((384, 1, 1), bool)          # correct = p where table value +1
    else:                                                           # label of the first displayed row
        is_p = np.broadcast_to((T[:, first_row].T == 1)[:, :, None], (384, 2, 4))
    corr = np.where(is_p, widx[:, :1, None], widx[:, 1:, None]); oth = np.where(is_p, widx[:, 1:, None], widx[:, :1, None])
    res = {}
    for site in sites:
        X = acts[site].astype(np.float64)
        m = np.zeros((384, 2, 4))
        for tr, te in ((0, 1), (1, 0)):
            Xtr = X[panel == tr].reshape(-1, X.shape[-1]); Xte = X[panel == te].reshape(-1, X.shape[-1])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
            ctr, otr = corr[panel == tr].ravel(), oth[panel == tr].ravel()
            if multi:
                U, c = fit_multi(Ztr, ctr, K, f"{tag} site{site} multi tr{tr}")
            else:  # candidate order (p, q) with y = [p is correct]; equivalent to (correct, other) with y = 1
                U, c = fit_pair(Ztr, ctr, otr, np.ones(len(ctr)), K, f"{tag} site{site} tr{tr}")
            ce, oe = corr[panel == te].ravel(), oth[panel == te].ravel()
            m[panel == te] = (((U[ce] - U[oe]) * Zte).sum(1) + c[ce] - c[oe]).reshape(-1, 2, 4)
        res[site] = m
    return res


def boot_se(m1, m2, rng):
    """SE of mean(m2) - mean(m1) over 384 test blocks resampled with replacement (paired, probes fixed)."""
    ll = lambda m: -np.logaddexp(0, -m)  # per-prompt log-likelihood of the correct candidate
    diff = (ll(m2) - ll(m1)).reshape(384, -1).mean(1)
    idx = rng.integers(0, 384, (NBOOT, 384))
    return float(diff[idx].mean(1).std(ddof=1))



if __name__ == "__main__":
    R = {}
    for s in seeds:
        for st in STYLES:
            for t in STEPS:
                z = np.load(f"{root}/s{s}-t{t}-{st}.npz")
                tag = f"s{s} {st} t{t}"
                main = probe(z["acts"], z["labels"], range(SITES), tag=tag)
                R[(s, st, t)] = dict(
                    M=[float(main[k].mean()) for k in range(SITES)],
                    G=[float(-np.logaddexp(0, -main[k]).mean()) for k in range(SITES)],
                    acc=[float((main[k] > 0).mean()) for k in range(SITES)],
                    m12=main[FIXED],
                    multiM=float(probe(z["acts"], z["labels"], [FIXED], multi=True, tag=tag)[FIXED].mean()),
                    ctrlM=float(probe(z["acts"], z["labels"], [FIXED], target="first_row", tag=tag)[FIXED].mean()),
                    logitM=float((z["d"] * T[None]).mean()), logit_acc=float(((z["d"] * T[None]) > 0).mean()))
                r = R[(s, st, t)]
                print(f"{tag:22s} site12 G {r['G'][FIXED]:+.4f} M {r['M'][FIXED]:+.3f} acc {r['acc'][FIXED]:.3f} | multi M {r['multiM']:+.3f} "
                      f"| ctrl M {r['ctrlM']:+.3f} | logit M {r['logitM']:+.3f} acc {r['logit_acc']:.3f}", flush=True)

    rng = np.random.default_rng(0)
    print("\nGate 0 (site 12, held-out log-likelihood G, 1k -> 2k):")
    summary, rep = {}, []
    for s in seeds:
        g = lambda st, t, k="M": R[(s, st, t)][k][FIXED] if isinstance(R[(s, st, t)][k], list) else R[(s, st, t)][k]
        dL, dP = g("lines", 2000, "G") - g("lines", 1000, "G"), g("plain", 2000, "G") - g("plain", 1000, "G")
        seL = boot_se(R[(s, "lines", 1000)]["m12"], R[(s, "lines", 2000)]["m12"], rng)
        seP = boot_se(R[(s, "plain", 1000)]["m12"], R[(s, "plain", 2000)]["m12"], rng)
        ok = dL > 0 and dP < 0
        rep.append((s, ok))
        best = {st: int(np.argmax(np.mean([R[(s, st, t)]["G"] for t in STEPS], 0))) for st in STYLES}
        d = lambda st, k: R[(s, st, 2000)][k] - R[(s, st, 1000)][k]
        summary[s] = dict(dL=dL, dP=dP, seL=seL, seP=seP, replicates=ok,
                          M_dL=g("lines", 2000) - g("lines", 1000), M_dP=g("plain", 2000) - g("plain", 1000),
                          acc_dL=g("lines", 2000, "acc") - g("lines", 1000, "acc"), acc_dP=g("plain", 2000, "acc") - g("plain", 1000, "acc"),
                          multi_dL=d("lines", "multiM"), multi_dP=d("plain", "multiM"), ctrl_dL=d("lines", "ctrlM"), ctrl_dP=d("plain", "ctrlM"),
                          logit_dL=d("lines", "logitM"), logit_dP=d("plain", "logitM"), best_sites=best,
                          best_dL=R[(s, "lines", 2000)]["G"][best["lines"]] - R[(s, "lines", 1000)]["G"][best["lines"]],
                          best_dP=R[(s, "plain", 2000)]["G"][best["plain"]] - R[(s, "plain", 1000)]["G"][best["plain"]])
        print(f"  s{s}: dL {dL:+.4f} (SE {seL:.4f})  dP {dP:+.4f} (SE {seP:.4f})  -> {'replicates' if ok else 'does NOT replicate'}")
    held = [ok for s, ok in rep if s >= 2]
    if held:
        verdict = "INCOMPLETE" if len(held) < 8 else "PASS" if sum(held) >= 7 else "FAIL"
        if verdict == "FAIL":
            under = all((summary[s]["dL"] <= 0 and abs(summary[s]["dL"]) < 2 * summary[s]["seL"]) or
                        (summary[s]["dP"] >= 0 and abs(summary[s]["dP"]) < 2 * summary[s]["seP"])
                        for s, ok in rep if s >= 2 and not ok)
            verdict += " (underpowered)" if under else " (see frozen-readout test for the three-way verdict)"
        print(f"\nheld-out runs replicating: {sum(held)}/{len(held)} -> {verdict}")
    print(f"convergence flags (max|grad| > 1e-5): {len(flags)}" + "".join(f"\n  {f}" for f in flags))
    json.dump({"per_run": {str(k): v for k, v in summary.items()}, "flags": flags,
               "trajectories": {f"s{s}-{st}-t{t}": {k: v for k, v in r.items() if k != "m12"} for (s, st, t), r in R.items()}},
              open(out, "w"), indent=1)
