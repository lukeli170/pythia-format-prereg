"""Claude-2b independent R3B verifier and CPU fresh scorer (city tasks; Pythia-410M and CRFM GPT-2 Small).

Written from maintrack/r3b/R3B_PLAN.md v0.2, my log entry #96 and the inherited R3/R3T plans; r3b/score.py and r3b/tests.py were not read.
Unchanged rules come from my two pinned verifiers, loaded below as separate modules. What the city study changes is defined here.

  --selftest [rules|forward|roundtrip]   no model download
  --numeric FILE       checks one archive without printing any accuracy or contrast
  --rehearse FILE      fresh pass on a development archive (410m-s0 or gpt2) only; prints errors, no effect value
  --fresh RUN          fresh pass on one held-out run (after registration only)
  --release FILE NPZ   rounding-release test for FILE's failures, NPZ = scorer attention rows; prints no effect value
  (none)               held-out decisions on maintrack/r3b/results
"""
import copy, functools, hashlib, importlib.util, itertools, json, math, os, re, sys
from types import SimpleNamespace as NS
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def module(name, path):
    s = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


T = module('r3t_claude2b', 'maintrack/r3t/verify_r3t_claude2b.py')  # carries its own patched copy of the R3 verifier (T.B)
X = module('r3_claude2b_neox', 'maintrack/r3/verify_r3_claude2b.py')  # a second, unpatched copy for Pythia

RESULTS = os.path.join(ROOT, 'maintrack/r3b/results')
PRIOR = os.path.join(ROOT, 'maintrack/r3b/heads_prior.json')
ITEMS, ITEMS_SHA = os.path.join(ROOT, 'maintrack/phase1/items_familyB.json'), '70dc4e3f5fca3cb0'
TASKS = ['b_country', 'b_language', 'b_continent', 'b_capital']
NR, K, MASS, ALPHA, MIN_DONORS = 210, 4, .12, .05, 30
PREFIXES, CORE = X.PREFIXES, X.CORE
BASE = ['M', 'U', 'D', 'Q', 'Z']
PATCH = ['rescue', 'random', 'donor_u', 'cross1', 'cross2', 'cross3']
ARMS = ['MI', 'UI', 'MA', 'UA', 'MC', 'UC', 'block'] + PATCH
KEYS = ['none'] + [f'{p}/{a}' for p in PREFIXES for a in BASE] + [f'{p}/{a}' for p in CORE for a in ARMS]
AUDIT = [f'{p}/{x}C' for p in CORE for x in 'MU']
FIRST = [0, 21, 45, 69, 81, 90, 96, 105, 123, 129, 138, 147, 165, 180, 186, 192, 204]  # first row of each country
CHECK = [t * NR + o for t in range(4) for o in FIRST]
finite, wins, sign_p = X._finite, X.wins, X.sign_p


# ---------------------------------------------------------------- items and donors
@functools.lru_cache(None)
def items():
    raw = open(ITEMS, 'rb').read()
    assert hashlib.sha256(raw).hexdigest().startswith(ITEMS_SHA), 'items file'
    d = json.loads(raw)
    assert list(d) == TASKS and all(len(d[t]) == NR for t in TASKS)
    for i in range(NR):
        r = [d[t][i] for t in TASKS]
        assert all(x['query'] == r[0]['query'] and x['candidates'] == r[0]['candidates'] for x in r) and {x['answer'] for x in r} == {0, 1, 2, 3}
        assert len({tuple(k for k, _ in x['demos']) for x in r}) == 1 and not any(v in x['candidates'] for x in r for _, v in x['demos'])
    return d


answer = lambda t, i: items()[t][i]['candidates'][items()[t][i]['answer']]
country = lambda i: answer(TASKS[0], i % NR)
gold = functools.lru_cache(None)(lambda: np.array([items()[t][i]['answer'] for t in TASKS for i in range(NR)]))


@functools.lru_cache(None)
def donors():
    """{country: allowed donor rows}: no demo of any task shows one of its four facts; the query's country and language differ."""
    out = {}
    for i in range(NR):
        mine = {answer(t, i) for t in TASKS}
        rows = [r for r in range(NR) if not any(v in mine for t in TASKS for _, v in items()[t][r]['demos'])
                and answer(TASKS[0], r) != country(i) and answer(TASKS[1], r) != answer(TASKS[1], i)]
        assert out.setdefault(country(i), rows) == rows, 'one donor set per country'
    assert [next(i for i in range(NR) if country(i) == c) for c in out] == FIRST and min(map(len, out.values())) >= MIN_DONORS
    return out


# ---------------------------------------------------------------- Pythia forward in either precision
def neox(hf, dtype):
    import torch
    N = X.net(hf if dtype == torch.float32 else copy.deepcopy(hf).double())
    if dtype == torch.float64:
        rp = hf.config.rope_parameters
        N['inv'] = 1.0 / (rp['rope_theta'] ** (torch.arange(0, N['rd'], 2).double() / N['rd']))
    return dict(N, dtype=dtype)


def neox_forward(N, ids, mask=None, rep=None, add=None, full=False):
    """The R3 forward with the dtype made explicit, so softmax and rotary angles can run in float64."""
    import torch
    assert rep is None
    m, dt, ids = N['hf'].gpt_neox, N['dtype'], torch.as_tensor(ids)
    b, n = ids.shape
    H, dh, rd = N['H'], N['dh'], N['rd']
    fr = torch.outer(torch.arange(n, dtype=dt), N['inv'].to(dt))
    ang = torch.cat([fr, fr], -1)
    cs, sn = ang.cos(), ang.sin()
    rot = lambda x: torch.cat([x[..., :rd] * cs + torch.cat([-x[..., rd // 2:rd], x[..., :rd // 2]], -1) * sn, x[..., rd:]], -1)
    causal = torch.full((n, n), float('-inf'), dtype=dt).triu(1)
    P, Z, PF, mid = [], [], [], None
    with torch.no_grad():
        x = m.embed_in(ids)
        for l, layer in enumerate(m.layers):
            at = layer.attention
            q, k, v = at.query_key_value(layer.input_layernorm(x)).view(b, n, H, 3 * dh).transpose(1, 2).chunk(3, -1)
            s = rot(q) @ rot(k).transpose(-1, -2) * dh ** -0.5 + causal
            if mask is not None and l in mask:
                s[:, :, -1, :] = s[:, :, -1, :].masked_fill(torch.as_tensor(mask[l]), float('-inf'))
            p = torch.softmax(s, -1)
            assert q.dtype == s.dtype == p.dtype == dt
            z = p @ v
            P.append(p[:, :, -1]); Z.append(z[:, :, -1].clone())
            if full:
                PF.append(p)
            o = at.dense(z.transpose(1, 2).reshape(b, n, N['D']))
            if add is not None and l == N['L'] // 2:
                o[:, -1] += add.to(dt)
            x = x + o + layer.mlp(layer.post_attention_layernorm(x))
            if l == N['L'] // 2:
                mid = x.clone()
        lp = torch.log_softmax(N['hf'].get_output_embeddings()(m.final_layer_norm(x[:, -1])).double(), -1)
    return lp, torch.stack(P), torch.stack(Z), mid, PF


X.forward = neox_forward


@functools.lru_cache(None)
def pythia_tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained('EleutherAI/pythia-410m')


PYTHIA = NS(name='pythia', m=X, net=neox, tok=pythia_tok, runs=X.RUNS['410m'], dev='410m-s0', step=4000, devstep=4000, block=12, shape=(24, 16), width=1024,
            old=lambda r: 'maintrack/r3/dev/410m-s0-t4000-full.json' if r == '410m-s0' else f'maintrack/r3/results/{r}-t4000.json')
GPT2 = NS(name='gpt2', m=T.B, net=T.net, tok=T.tokenizer, runs=T.RUNS, dev='gpt2', step=16000, devstep='main', block=6, shape=(12, 12), width=768,
          old=lambda r: 'maintrack/r3t/dev/gpt2-tmain.json' if r == 'gpt2' else f'maintrack/r3t/results/{r}-t16000.json')
FAMILIES = [PYTHIA, GPT2]
assert X.PAIRS[:2] == [(':', ' -'), ('¦', '^')] and T.B.PAIRS[:2] == [(':', ' -'), ('~', '^')] and X.PAIRS[2:] == T.B.PAIRS[2:] == [(' =', ' ->'), ('+', ' |')]


def family(run):
    if run.startswith('tiny'):
        return {'tiny-pythia': PYTHIA, 'tiny-gpt2': GPT2}[run]
    return next(f for f in FAMILIES if run in [*f.runs, f.dev])


def repo(run):
    f = family(run)
    return T.repo(run) if f is GPT2 else 'EleutherAI/pythia-410m' if run == f.dev else X.repo(run)


@functools.lru_cache(None)
def prompts(name, key):
    f = next(f for f in FAMILIES if f.name == name)
    return f.m.cell_prompts(f.tok(), items(), key, rows=range(NR), tasks=TASKS)


@functools.lru_cache(None)
def cands(name):
    tok = next(f for f in FAMILIES if f.name == name).tok()
    c = [[tok.encode(' ' + w) for w in items()[TASKS[0]][r]['candidates']] for r in range(NR)]
    assert all(len(w) == 1 for r in c for w in r)
    return np.array([[w[0] for w in r] for r in c] * 4)


allowed = lambda q: sorted(set(q['demo']) - set(q['vals']))


def control_pool(shape, I, prev):
    I, prev = {tuple(i) for i in I}, np.asarray(prev, float)
    return [(l, h) for l in range(shape[0]) for h in range(shape[1]) if (l, h) not in I and prev[l, h] < .2]


def audit(f, key, I, P, prev, n):
    """R3T's greedy control on one clean cell ('00/M'), n heads."""
    pr, pool = prompts(f.name, key), control_pool(np.shape(prev), I, prev)
    assert len(pool) >= n, 'control pool'
    order = T.perms(pr, pool)
    rec = [T.control_pick(P[i], q['vals'], allowed(q), I, order[i], n) for i, q in enumerate(pr)]
    return dict(mass_mae=float(np.mean([abs(e['target'] - e['removed']) for e in rec])), control=rec)


def patch_vectors(f, N, I, R, ZM, ZU):
    """[task][country] -> matched induction vector, then random heads and mismatched donors at its norm. ZM, ZU: clean final z per row."""
    import torch
    out = {t: {} for t in TASKS}
    for ti, t in enumerate(TASKS):
        for c, rows in donors().items():
            zm, zu = (torch.as_tensor(np.mean([Z[ti * NR + r] for r in rows], 0)) for Z in (ZM, ZU))
            v, r, u = f.m.head_vector(N, I, zm), f.m.head_vector(N, R, zm), f.m.head_vector(N, I, zu)
            assert all(X._finite_pos(float(w.norm())) for w in (v, r, u)), 'zero or nonfinite norm'
            out[t][c] = (v, r * v.norm() / r.norm(), u * v.norm() / u.norm())
    return out


def patch_for(vec, arm, i):
    """Vector added on recipient row i of 840 in one patch arm."""
    t, c = i // NR, country(i)
    own = vec[TASKS[t]][c]
    if arm.startswith('cross'):
        v = vec[TASKS[(t + int(arm[5:])) % 4]][c][0]
        return v * own[0].norm() / v.norm()
    return own[PATCH.index(arm)]


# ---------------------------------------------------------------- archive checks
audit_max = lambda a, n: max(float(a['audits'][str(n)][k]['mass_mae']) for k in AUDIT)


def validate(a, old=None):
    """Everything the archive must satisfy before any number in it is used. old: the same run's R3 or R3T archive."""
    run, ck = a['run'], a['cells']
    f, tiny = family(run), run.startswith('tiny')
    assert set(ck) == set(KEYS), (run, 'cells', sorted(set(ck) ^ set(KEYS))[:5])
    for key, c in ck.items():
        lp, arm = np.asarray(c['lp'], float), key.split('/')[-1]
        assert lp.shape == (4 * NR, 4) and np.isfinite(lp).all(), (run, key, 'lp')
        assert arm not in ('M', 'U') or finite(c['cos']), (run, key, 'cos')
        for name, tol, want in [('stock_lp', 1e-4, arm in ('M', 'U')), ('single_lp', .005, key[:2] in CORE and arm in ('M', 'U', 'Z'))]:
            if want:
                s = np.asarray(c[name], float)
                assert s.shape == (len(CHECK), 4) and np.abs(s - lp[CHECK]).max() <= tol, (run, key, name)
                assert name == 'stock_lp' or (wins(s) == wins(lp[CHECK])).all(), (run, key, 'batch label')
    assert tiny or (a['repo'] == repo(run) and a['step'] == (f.devstep if run == f.dev else f.step)), (run, a['repo'], a['step'])
    assert (tiny or a['block'] == f.block) and a.get('fv') is None and not a.get('function') and X._finite_pos(a['seconds']), (run, 'metadata')
    assert f is PYTHIA or a['flags'] == dict.fromkeys(T.FLAGS, run != 'gpt2'), (run, 'attention flags')
    s = np.asarray(a['scores'], float)
    assert (tiny or s.shape == (2, *f.shape)) and np.isfinite(s).all() and (s >= 0).all(), (run, 'scores')
    I, R, _ = T.head_sets(*s)
    assert [tuple(x) for x in a['induction']] == I and [tuple(x) for x in a['random']] == R, (run, 'head sets')
    if old is not None:
        assert old['repo'] == a['repo'] and old['revision'] == a['revision'] and old['weight_oid'] == a['weight_oid'], (run, 'not the weights of the earlier study')
        assert np.abs(s - np.asarray(old['scores'], float)).max() <= 1e-5 and [tuple(x) for x in old['induction']] == I, (run, 'heads differ from the earlier study')
    assert {c: list(r) for c, r in a['donors'].items()} == donors(), (run, 'donor rows')
    for p in CORE:
        assert set(a['vectors'][p + '/']) == set(TASKS)
        for t in TASKS:
            v = a['vectors'][p + '/'][t]
            assert set(v) == set(donors()) and all(X.norms_ok(x) and (tiny or all(len(y) == f.width for y in x)) for x in v.values()), (run, p, t, 'vectors')
    n = 8 if audit_max(a, 4) > MASS else 4
    assert a['n_control'] == n and set(a['audits']) == {'4', str(n)}, (run, 'control head count')
    pool = control_pool(s[1].shape, I, s[1])
    for m, aud in a['audits'].items():
        assert set(aud) == set(AUDIT), (run, m, 'audit cells')
        for k, c in aud.items():
            pr = prompts(f.name, k[:-1])
            assert len(c['control']) == 4 * NR, (run, m, k, 'control rows')
            for i, e in enumerate(c['control']):
                bad = T.structure(e['cuts'], pool, allowed(pr[i]), int(m))
                assert finite(e['target']) and finite(e['removed']) and bad is None, (run, m, k, i, bad)
            err = float(np.mean([abs(e['target'] - e['removed']) for e in c['control']]))
            assert finite(c['mass_mae']) and abs(err - c['mass_mae']) <= 1e-9, (run, m, k, 'mass_mae')
    for k in AUDIT:
        assert all(ck[k][x] == a['audits'][str(n)][k][x] for x in ('mass_mae', 'control')), (run, k, 'cell differs from its audit')


# ---------------------------------------------------------------- seed values and decisions
def log_odds(lp):
    """Gold candidate against the other three together, per prompt."""
    lp, g = np.asarray(lp, float), gold()
    rest = np.where(np.arange(4) == g[:, None], -np.inf, lp)
    top = rest.max(1)
    return lp[np.arange(len(lp)), g] - top - np.log(np.exp(rest - top[:, None]).sum(1))


def contrasts(A, tasks=range(4), mass=0.0):
    """A: {cell: four per-task values}. The nine required contrasts, then descriptive ones."""
    v = {k: float(np.mean([x[t] for t in tasks])) for k, x in A.items()}
    s = {a: float(np.mean([v[f'{p}/{a}'] for p in CORE])) for a in ['M', 'U'] + ARMS}
    gap = lambda i: (v[f'{i}0/M'] + v[f'{i}1/M']) / 2 - (v[f'{i}0/U'] + v[f'{i}1/U']) / 2
    own = s['rescue']
    out = {'pair1_gap': gap(0), 'pair2_gap': gap(1), 'M-MI': s['M'] - s['MI'], 'loss_difference': (s['M'] - s['MI']) - (s['U'] - s['UI']),
           'MC-MI': s['MC'] - s['MI'] if mass <= MASS else 0.0, 'rescue-U': own - s['U'], 'rescue-random': own - s['random'],
           'rescue-donor_u': own - s['donor_u'], 'own-cross': own - (s['cross1'] + s['cross2'] + s['cross3']) / 3}
    g = s['M'] - s['U']
    out.update({'M-U': g, 'U-UI': s['U'] - s['UI'], 'M-MC': s['M'] - s['MC'], 'MC-MI_raw': s['MC'] - s['MI'], 'MI-U': s['MI'] - s['U'], 'M-MA': s['M'] - s['MA'],
                'U-UA': s['U'] - s['UA'], 'block-U': s['block'] - s['U'], 'recovery_share': (own - s['U']) / g if round(g, 12) > 0 else None,
                'pair3_gap': gap(2), 'pair4_gap': gap(3)})
    return out


SEQUENCE = {'entry': ['pair1_gap', 'pair2_gap'], 'knockout': ['M-MI', 'loss_difference', 'MC-MI'],
            'rescue': ['rescue-U', 'rescue-random', 'rescue-donor_u'], 'task_specific': ['own-cross']}
CLAIMS = {'entry': 'The matching advantage is not shown for both pairs; nothing about the mechanism',
          'knockout': 'Matching helps; dependence on these links not shown',
          'rescue': 'The dependence test also passes; recovery not shown',
          'task_specific': 'Dependence and partial recovery pass; task-specific information not shown',
          None: 'All four tests pass on the city tasks'}


def task_parts(grid, U):
    """Each patch task's own part of the contrast, and the contrast with a task dropped both as recipient and as patch."""
    def own_cross(ts):
        return float(np.mean([grid[t][t] - np.mean([grid[t][s] for s in ts if s != t]) for t in ts]))
    gain = np.asarray(grid) - np.asarray(U)[:, None]
    return dict(patch_part={n: float(gain[s, s] - np.mean([gain[t, s] for t in range(4) if t != s])) for s, n in enumerate(TASKS)},
                own_cross_without={n: own_cross([t for t in range(4) if t != d]) for d, n in enumerate(TASKS)})


def seed_values(a):
    c = a['cells']
    acc = {k: (wins(x['lp']) == gold()).reshape(4, NR).mean(1).tolist() for k, x in c.items()}
    odds = {k: log_odds(x['lp']).reshape(4, NR).mean(1).tolist() for k, x in c.items()}
    mass = audit_max(a, a['n_control'])
    grid = np.zeros((4, 4))  # recipient task x patched task
    for t in range(4):
        for k in range(4):
            grid[t, (t + k) % 4] = np.mean([acc[f"{p}/{'cross%d' % k if k else 'rescue'}"][t] for p in CORE])
    parts = task_parts(grid, [np.mean([acc[f'{p}/U'][t] for p in CORE]) for t in range(4)])
    main = contrasts(acc, mass=mass)
    return dict(main, mass=mass, n_control=a['n_control'], per_task={t: contrasts(acc, [i], mass) for i, t in enumerate(TASKS)},
                without={t: dict(contrasts(acc, [j for j in range(4) if j != i], mass), **{'own-cross': parts['own_cross_without'][t]}) for i, t in enumerate(TASKS)}, log_odds=contrasts(odds, mass=mass),
                task_by_patch=grid.tolist(), **parts, layers=X.layers(a), accuracy=acc,
                answer_mass={x: float(np.mean([e['target'] for p in CORE for e in c[f'{p}/{x}C']['control']])) for x in 'MU'},
                mediator=X.spearman([np.mean([c[f'{i}{j}/M']['cos'] - c[f'{i}{j}/U']['cos'] for j in (0, 1)]) for i in range(4)],
                                    [main[f'pair{i + 1}_gap'] for i in range(4)]))


def decide_family(S):
    out, run, failed = dict(p={}, positive={}, reject={}), 0.0, None
    for h, names in SEQUENCE.items():
        ps = [sign_p([s[n] for s in S]) for n in names]
        run = max([run] + ps)
        out['positive'][h] = [int((np.round([s[n] for s in S], 12) > 0).sum()) for n in names]
        out['p'][h], out['reject'][h] = dict(raw=max(ps), adjusted=run), run <= ALPHA
        failed = failed or (None if run <= ALPHA else h)
    return dict(out, claim=CLAIMS[failed], all_four=failed is None)


def decide(S):
    """S: {run: seed values}; a run left out was missing or incomplete, so its family is not tested."""
    assert set(S) <= {r for f in FAMILIES for r in f.runs}, 'unknown run'
    out, gate = {}, True
    for f in FAMILIES:
        have, missing = [S[r] for r in f.runs if r in S], [r for r in f.runs if r not in S]
        o = dict(decide_family(have), n=len(have)) if not missing else dict(claim='Family not tested: missing run', all_four=False, missing=missing)
        if not missing and not gate:
            o['claim'] = 'Descriptive only'
        out[f.name] = dict(o, status='not tested' if missing else 'test' if gate else 'descriptive: Pythia did not pass all four steps')
        gate = o['all_four']
    return dict(out, headline=out['pythia']['all_four'])


def describe(S):
    med = lambda D: {k: (float(np.median(v)), min(v), max(v), sum(round(x, 12) > 0 for x in v)) if v else None
                     for k in D[0] if D[0][k] is None or isinstance(D[0][k], float) for v in [[d[k] for d in D if d[k] is not None]]}
    return dict(median_min_max_positive=med(S), log_odds=med([s['log_odds'] for s in S]), per_task={t: med([s['per_task'][t] for s in S]) for t in TASKS},
                without_task={t: med([s['without'][t] for s in S]) for t in TASKS}, misdirection_p=sign_p([s['block-U'] for s in S]),
                task_by_patch=np.median([s['task_by_patch'] for s in S], 0).tolist(), **{k: {t: [s[k][t] for s in S] for t in TASKS} for k in ('patch_part', 'own_cross_without')}, eight_control_heads=sum(s['n_control'] == 8 for s in S),
                median_accuracy={k: np.median([s['accuracy'][k] for s in S], 0).tolist() for k in KEYS}, answer_mass=[s['answer_mass'] for s in S],
                mediator=[s['mediator'] for s in S], layers=[s['layers'] for s in S], mass=[s['mass'] for s in S])


def analyse(folder, inv=None, prior=True):
    S = {}
    for f in FAMILIES:
        for run in f.runs:
            path = os.path.join(folder, run + '.json')
            if os.path.exists(path):
                a = json.load(open(path))
                assert a['run'] == run
                validate(a, earlier(a) if prior else None)
                if inv is not None:
                    weight_check(a, inv)
                S[run] = seed_values(a)
    return dict(decide(S), descriptive={f.name: describe([S[r] for r in f.runs if r in S]) for f in FAMILIES if any(r in S for r in f.runs)},
                seeds={r: {k: v for k, v in s.items() if k != 'accuracy'} for r, s in S.items()})


# ---------------------------------------------------------------- weights
def inventories():
    inv = {f.name: json.load(open(p)) for f, p in ((PYTHIA, X.INVENTORY), (GPT2, T.INVENTORY))}
    X.check_inventory(inv['pythia']); T.check_inventory(inv['gpt2'])
    return inv


def weight_check(a, inv):
    f = family(a['run'])
    if f is PYTHIA:
        X.weight_check(a, inv['pythia'])
    elif a['run'] != f.dev:
        T.weight_check(a['run'], a, inv['gpt2'])


def same_neox(hf, raw):
    """Every loaded tensor is the file's tensor; the file holds nothing else but old buffers."""
    sd, old = hf.state_dict(), r'\.attention\.(bias|masked_bias|rotary_emb\.inv_freq)$'
    raw = {'lm_head.weight' if k == 'embed_out.weight' else k: v for k, v in raw.items()}  # the library renamed the output layer
    assert not set(sd) - set(raw), ('missing from file', sorted(set(sd) - set(raw))[:5])
    assert not [k for k in set(raw) - set(sd) if not re.search(old, k)], 'unexpected in file'
    for k in sd:
        assert sd[k].shape == raw[k].shape and bool((sd[k] == raw[k].to(sd[k].dtype)).all()), ('differs from file', k)


def load(a):
    """The archive's exact weights. Held-out runs need the registration, however this is reached."""
    import torch
    f = family(a['run'])
    if a['run'] != f.dev:
        registered()
    if f is GPT2:
        return T.load(a['run'], a, a['weight_file'])
    from huggingface_hub import hf_hub_download
    from transformers import GPTNeoXForCausalLM
    X.local_weights(a)
    safe = a['weight_file'].endswith('.safetensors')
    hf = GPTNeoXForCausalLM.from_pretrained(a['repo'], revision=a['revision'], dtype=torch.float32, use_safetensors=safe, attn_implementation='eager').eval()
    path = hf_hub_download(a['repo'], a['weight_file'], revision=a['revision'])
    if safe:
        from safetensors.torch import load_file
        same_neox(hf, load_file(path))
    else:
        same_neox(hf, torch.load(path, map_location='cpu', weights_only=True))
    return hf


def same_tokenizer(a):
    """Plan: the CRFM repositories' own tokenizers give the gpt2 ids. Pythia keeps R3's one shared tokenizer."""
    from transformers import AutoTokenizer
    f = family(a['run'])
    if f is PYTHIA:
        return
    other = AutoTokenizer.from_pretrained(a['repo'], revision=a['revision'])
    for key in ['none'] + [f'{p}/{x}' for p in PREFIXES for x in BASE]:
        assert [q['ids'] for q in f.m.cell_prompts(other, items(), key, rows=range(NR), tasks=TASKS)] == [q['ids'] for q in prompts(f.name, key)], (a['run'], 'tokenizer')


# ---------------------------------------------------------------- fresh pass
def fresh_core(hf, a):
    """Every check on one run, all of them even after a failure. Returns failures (kind hold, T, S or cut), flags and errors; no effect value."""
    import torch
    torch.set_grad_enabled(False)
    f = family(a['run'])
    N, c840, C = f.net(hf, torch.float32), cands(f.name), a['cells']
    fails, flags, errs = [], [], {}
    hold = lambda where, what: fails.append(dict(kind='hold', where=where, what=what))

    def close(name, x, y, tol):
        e = float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float))))
        errs[name] = (e, tol)
        if not e <= tol:  # NaN fails
            hold(name, e)

    def cell(key, base, rows, mask=None, add=None):
        """Recompute some rows of one cell and compare log probabilities and labels."""
        pr = prompts(f.name, base)
        at = lambda g: None if g is None else (lambda j: g(rows[j]))
        lp = f.m.run_cells(N, [pr[i] for i in rows], c840[rows], mask=at(mask), add=at(add))[0]
        compare(key, lp, rows)

    def compare(key, lp, rows):
        ref = np.asarray(C[key]['lp'], float)[rows]
        close(f'lp/{key}', lp, ref, .005)
        bad = [int(r) for r, x, y in zip(rows, wins(lp), wins(ref)) if x != y]
        if bad:
            hold(f'labels/{key}', bad)
    pre, prv = f.m.score_heads(N)
    close('scores/prefix', pre, a['scores'][0], 1e-5)
    close('scores/previous', prv, a['scores'][1], 1e-5)
    I, R, _ = T.head_sets(pre, prv)
    for name, mine in (('induction', I), ('random', R)):
        if [tuple(x) for x in a[name]] != mine:
            hold(name, mine)
    everything, rows840 = [(l, h) for l in range(N['L']) for h in range(N['H'])], list(range(4 * NR))
    pool, mass, clean = control_pool(prv.shape, I, prv), {m: {} for m in a['audits']}, {}
    cos = lambda u, v: np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)
    for key in ['none'] + [f'{p}/{x}' for p in PREFIXES for x in BASE]:
        p, arm = (key.split('/') + [''])[:2]
        if arm not in ('M', 'U'):
            cell(key, key, CHECK)
            continue
        pr = prompts(f.name, key)
        lp, P, Z, mids = f.m.run_cells(N, pr, c840, keep=True)
        compare(key, lp, rows840)
        stock = np.stack([torch.log_softmax(hf(torch.as_tensor([pr[i]['ids']])).logits[0, -1].double(), -1).numpy()[c840[i]] for i in CHECK])
        close(f'stock/{key}', lp[CHECK], stock, .005)
        close(f'cos/{key}', np.mean([np.mean([cos(mids[i][-1], mids[i][s]) for s in q['seps']]) for i, q in enumerate(pr)]), C[key]['cos'], 1e-5)
        del mids
        if p not in CORE:
            continue
        clean[arm] = Z
        for tag, heads in (('I', I), ('A', everything)):
            cell(key + tag, key, CHECK, mask=f.m.knock_masks(N, pr, heads, lambda i: pr[i]['vals']))
        ck = key + 'C'
        for m, aud in a['audits'].items():
            TS = []
            for i, e in enumerate(aud[ck]['control']):
                at, el = dict(cell=ck, row=i, n=int(m)), allowed(pr[i])
                bad = T.structure(e['cuts'], pool, el, int(m))
                if bad:
                    hold(f'structure/{ck}/{m}', (i, bad))
                    continue
                t, s, steps = T.replay(P[i], pr[i]['vals'], el, I, pool, e['cuts'])
                TS.append((t, s))
                for kind, x, ref, lim in (('T', t, e['target'], 1e-5), ('S', s, e['removed'], 1e-5 * int(m) / 4)):
                    g = f'{kind}/{ck}/{m}'
                    errs[g] = (max(abs(x - ref), errs.get(g, (0, 0))[0]), lim)
                    if not abs(x - ref) <= lim:
                        fails.append(dict(at, kind=kind, error=abs(x - ref), limit=lim))
                fails.extend(dict(at, kind='cut', r=r, excess=ex) for r, ex in steps)
            if TS:
                mass[m][ck] = float(np.mean([abs(t - s) for t, s in TS]))
                close(f'mass/{ck}/{m}', mass[m][ck], aud[ck]['mass_mae'], 1e-5)
        used = C[ck]['control']
        if all(all(0 <= x < len(pr[i]['ids']) for x in c[2:]) and tuple(c[:2]) in everything for i in CHECK for c in used[i]['cuts']):
            cell(ck, key, CHECK, mask=f.m.cut_masks(N, pr, used))
        if arm == 'M':
            continue
        cell(f'{p}/block', key, CHECK, mask=f.m.knock_masks(N, pr, everything, lambda i: pr[i]['demo']))
        vec = patch_vectors(f, N, I, R, clean['M'], clean['U'])
        for t in TASKS:
            for c in donors():
                for j, name in enumerate(('induction', 'random', 'donor_u')):
                    close(f'vectors/{p}/{t}/{c}/{name}', vec[t][c][j].numpy(), a['vectors'][p + '/'][t][c][j], 1e-5)
        for name in PATCH:  # every row, so every row's task and country assignment is checked
            cell(f'{p}/{name}', key, rows840, add=lambda i: patch_for(vec, name, i))
    for m, x in mass.items():
        there, here = audit_max(a, int(m)), max(x.values(), default=math.nan)
        if (there > MASS) != (here > MASS):
            (flags.append if abs(there - here) <= 1e-5 else lambda w: hold('mass side', w))((m, there, here))
    return dict(run=a['run'], step=a['step'], checks=len(errs), n_failures=len(fails), failures=fails, flags=flags, worst=T.worst(errs))


def earlier(a):
    """The run's R3 or R3T archive, tied to the pinned heads_prior.json by its hash and its contents."""
    path = family(a['run']).old(a['run'])
    prior, old = json.load(open(PRIOR))[a['run']], json.load(open(os.path.join(ROOT, path)))
    assert prior['source'] == path and prior['sha256'] == T.sha(os.path.join(ROOT, path)), (a['run'], 'earlier archive')
    assert prior['scores'] == old['scores'] and prior['induction'] == old['induction'], (a['run'], 'heads_prior.json')
    return old


def fresh(run):
    assert run in PYTHIA.runs + GPT2.runs
    registered()
    a = json.load(open(os.path.join(RESULTS, run + '.json')))
    assert a['run'] == run
    validate(a, earlier(a))
    weight_check(a, inventories())
    same_tokenizer(a)
    return fresh_core(load(a), a)


def rehearse(path):
    a = json.load(open(path))
    assert a['run'] in (PYTHIA.dev, GPT2.dev), 'only a development archive may be rehearsed'
    validate(a, earlier(a))
    weight_check(a, inventories())
    return fresh_core(load(a), a)


# ---------------------------------------------------------------- rounding release (R3T's rule, both families)
def row_attention(f, N, key, rows):
    """Clean final-row attention of some rows, computed in their scoring batches. {row: float64 [L,H,T]}"""
    pr, out = prompts(f.name, key), {}
    for idx in f.m.groups(pr):
        if set(idx) & set(rows):
            P = f.m.forward(N, [pr[i]['ids'] for i in idx])[1]
            assert P.dtype == N['dtype']
            out.update({i: P[:, n].double().numpy() for n, i in enumerate(idx) if i in rows})
    return out


def release(a, fails, mine, theirs):
    """mine(cell, row), theirs(cell, row) -> (float32, float64) attention."""
    f, out = family(a['run']), [dict(x, hold=['not a rounding failure']) for x in fails if x['kind'] == 'hold']
    rows, pool = [x for x in fails if x['kind'] != 'hold'], control_pool(np.shape(a['scores'][1]), a['induction'], a['scores'][1])
    order = {c: T.perms(prompts(f.name, c[:-1]), pool) for c in {x['cell'] for x in rows}}
    for x in rows:
        r = T.release_row(a, x, prompts(f.name, x['cell'][:-1]), order[x['cell']][x['row']], mine(x['cell'], x['row']), theirs(x['cell'], x['row']))
        if x['kind'] == 'cut' and any(g is not x and g['kind'] in ('cut', 'S') and all(g[k] == x[k] for k in ('cell', 'row', 'n')) for g in rows):
            r['hold'].append('another check on this row fails')
        out.append(r)
    return dict(run=a['run'], release=not any(r['hold'] for r in out), rows=out)


def release_cli(path, npz):
    import torch
    a = json.load(open(path))
    f = family(a['run'])
    validate(a, earlier(a))
    weight_check(a, inventories())
    hf, z = load(a), np.load(npz)
    fails = fresh_core(hf, a)['failures']
    need = {c: {x['row'] for x in fails if x.get('cell') == c} for c in AUDIT}
    att = {c: [row_attention(f, f.net(hf, t), c[:-1], rows) for t in (torch.float32, torch.float64)] for c, rows in need.items() if rows}

    def theirs(c, i):
        x, y = z[f'{c}|{i}|f32'], z[f'{c}|{i}|f64']
        assert x.shape == y.shape == att[c][0][i].shape
        return x.astype(np.float64), y
    return release(a, fails, lambda c, i: (att[c][0][i], att[c][1][i]), theirs)


# ---------------------------------------------------------------- registration
PINNED = ['maintrack/r3b/R3B_PLAN.md', 'maintrack/r3b/score.py', 'maintrack/r3b/tests.py', 'maintrack/r3b/heads_prior.json', 'maintrack/r3b/verify_r3b_claude2b.py',
          'maintrack/r3/R3_PLAN.md', 'maintrack/r3/verify_r3_claude2b.py', 'maintrack/r3/weight_oids.json',
          'maintrack/r3t/R3T_PLAN.md', 'maintrack/r3t/verify_r3t_claude2b.py', 'maintrack/r3t/weight_oids.json', 'maintrack/phase1/items_familyB.json']


def registered(root=ROOT):
    """Refuse held-out work unless the plan is final, every pin matches the disk and one commit URL is recorded."""
    plan = open(os.path.join(root, PINNED[0])).read()
    assert not re.search('not registered|unregistered|draft', '\n'.join(plan.split('\n')[:4]), re.I), 'plan header still says draft or not registered'
    man, pins, urls = os.path.join(root, 'maintrack/r3b/R3B.sha256'), {}, 0
    assert os.path.exists(man), 'no R3B.sha256'
    for line in open(man).read().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        if line.startswith('registered:'):
            assert X.COMMIT.match(line), 'registration URL'
            urls += 1
            continue
        m = re.fullmatch(r'([0-9a-f]{64})  (\S+)', line)
        assert m and m[2] not in pins and not os.path.isabs(m[2]) and '..' not in m[2].split('/'), ('manifest line', line)
        pins[m[2]] = m[1]
    assert urls == 1, 'exactly one registration URL is required'
    assert set(PINNED) <= set(pins), ('unpinned', sorted(set(PINNED) - set(pins)))
    for who in ('claude2b', 'claude3'):
        assert any(re.fullmatch(rf'maintrack/r3b/forecast_r3b_{who}\w*\.md', p) for p in pins), ('no pinned forecast', who)
    for p, want in pins.items():
        assert T.sha(os.path.join(root, p)) == want, ('pin differs from disk', p)


# ---------------------------------------------------------------- self-test
refuses = T.refuses


def tiny(f, seed=0):
    import torch
    if f is GPT2:
        return T.tiny_hf(True, seed)
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(seed)
    c = GPTNeoXConfig(vocab_size=50304, hidden_size=64, num_hidden_layers=6, num_attention_heads=4, intermediate_size=128, rotary_pct=.25,
                      max_position_embeddings=256, initializer_range=.2)
    c._attn_implementation = 'eager'
    return GPTNeoXForCausalLM(c).eval()


def scorer(f, hf, n=4):
    """A stand-in scorer: one full archive for a tiny model, in the #96 format."""
    import torch
    torch.set_grad_enabled(False)
    N, c840 = f.net(hf, torch.float32), cands(f.name)
    pre, prv = f.m.score_heads(N)
    I, R, _ = T.head_sets(pre, prv)
    everything, C, V, audits, clean = [(l, h) for l in range(N['L']) for h in range(N['H'])], {}, {}, {str(m): {} for m in {4, n}}, {}
    one = lambda pr: np.concatenate([f.m.run_cells(N, [pr[i]], c840[[i]])[0] for i in CHECK]).tolist()
    for key in ['none'] + [f'{p}/{x}' for p in PREFIXES for x in BASE]:
        p, arm = (key.split('/') + [''])[:2]
        pr = prompts(f.name, key)
        lp, P, Z, mids = f.m.run_cells(N, pr, c840, keep=arm in ('M', 'U'))
        C[key] = dict(lp=lp.tolist())
        run = lambda name, **k: C.__setitem__(name, dict(lp=f.m.run_cells(N, pr, c840, **k)[0].tolist()))
        if arm in ('M', 'U'):
            u = lambda x: x / np.linalg.norm(x)
            C[key].update(cos=float(np.mean([np.mean([u(mids[i][-1]) @ u(mids[i][s]) for s in q['seps']]) for i, q in enumerate(pr)])), stock_lp=one(pr))
        if p in CORE and arm in ('M', 'U', 'Z'):
            C[key]['single_lp'] = one(pr)
        if p not in CORE or arm not in ('M', 'U'):
            continue
        clean[arm] = Z
        run(key + 'I', mask=f.m.knock_masks(N, pr, I, lambda i: pr[i]['vals']))
        run(key + 'A', mask=f.m.knock_masks(N, pr, everything, lambda i: pr[i]['vals']))
        for m in audits:
            audits[m][key + 'C'] = audit(f, key, I, P, prv, int(m))
        run(key + 'C', mask=f.m.cut_masks(N, pr, audits[str(n)][key + 'C']['control']))
        C[key + 'C'].update(audits[str(n)][key + 'C'])
        if arm == 'U':
            run(f'{p}/block', mask=f.m.knock_masks(N, pr, everything, lambda i: pr[i]['demo']))
            vec = patch_vectors(f, N, I, R, clean['M'], clean['U'])
            V[p + '/'] = {t: {c: [x.tolist() for x in v] for c, v in q.items()} for t, q in vec.items()}
            for name in PATCH:
                run(f'{p}/{name}', add=lambda i: patch_for(vec, name, i))
    return json.loads(json.dumps(dict(run='tiny-' + f.name, step='main', repo='x', revision='0' * 40, weight_oid='0' * 64, weight_file='x', torch='x', seconds=1., fv=None,
                                      function=None, flags=dict.fromkeys(T.FLAGS, True) if f is GPT2 else None, block=N['L'] // 2, scores=[pre.tolist(), prv.tolist()], induction=I,
                                      random=R, n_control=n, audits=audits, donors=donors(), vectors=V, cells=C)))


def synth(run, rate, rng):
    """A structurally valid archive with a planted accuracy per arm (rate) and no model behind it."""
    f = family(run)
    s = np.zeros((2, *f.shape))
    s[0, 5, :4] = .9, .8, .7, .6
    I, R, _ = T.head_sets(*s)
    C = {}
    for k in KEYS:
        lp = rng.normal(-3, .1, (4 * NR, 4))
        hit = np.concatenate([rng.permutation(NR) < round(NR * rate.get(k.split('/')[-1], .5)) for _ in range(4)])
        lp[np.arange(4 * NR), np.where(hit, gold(), (gold() + 1) % 4)] = 0.
        C[k] = dict(lp=lp.tolist())
        if k[3:] in ('M', 'U'):
            C[k].update(cos=.5, stock_lp=lp[CHECK].tolist())
        if k[:2] in CORE and k[3:] in ('M', 'U', 'Z'):
            C[k]['single_lp'] = lp[CHECK].tolist()
    pool = control_pool(f.shape, I, s[1])
    aud = {k: dict(mass_mae=0., control=[dict(target=.5, removed=.5, cuts=[[*pool[j], *allowed(q)[:3]] for j in range(4)]) for q in prompts(f.name, k[:-1])]) for k in AUDIT}
    for k in AUDIT:
        C[k].update(aud[k])
    v = [1.] + [0.] * (f.width - 1)
    return dict(run=run, step=f.step, repo=repo(run), revision='0' * 40, weight_oid='0' * 64, weight_file='x', torch='x', seconds=1., fv=None, function=None, block=f.block,
                flags=dict.fromkeys(T.FLAGS, True) if f is GPT2 else None, scores=s.tolist(), induction=[list(x) for x in I], random=[list(x) for x in R], n_control=4, audits={'4': aud},
                donors=donors(), vectors={p + '/': {t: {c: [v, v, v] for c in donors()} for t in TASKS} for p in CORE}, cells=C)


def selftest_rules():
    import tempfile
    # items and donors, against the counts in the plan
    size = {c: len(r) for c, r in donors().items()}
    assert len(KEYS) == 93 == len(set(KEYS)) and len(size) == 17 and (min(size.values()), max(size.values())) == (38, 143) and (size['Japan'], size['Egypt']) == (38, 143)
    for i in range(NR):
        for r in donors()[country(i)]:
            assert not {v for t in TASKS for _, v in items()[t][r]['demos']} & set(items()[TASKS[0]][i]['candidates']) and items()[TASKS[0]][r]['query'] != items()[TASKS[0]][i]['query']
    # arithmetic of the contrasts: each arm enters where it should, and the cross arms are averaged
    base = {k: [0.] * 4 for k in KEYS}
    put = lambda **k: contrasts(dict(base, **{f'{p}/{a}': [v] * 4 for p in CORE for a, v in k.items()}))
    c = put(M=.9, U=.5, MI=.6, UI=.4, MC=.8, rescue=.7, random=.55, donor_u=.6, cross1=.1, cross2=.2, cross3=.6)
    want = dict(zip([n for v in SEQUENCE.values() for n in v], (.4, .4, .3, .2, .2, .2, .15, .1, .4)))
    assert all(abs(c[k] - v) < 1e-12 for k, v in want.items()) and abs(c['recovery_share'] - .5) < 1e-12, c
    one = contrasts(dict(base, **{f'{p}/M': [.8, 0, 0, 0] for p in CORE}), [1, 2, 3])
    assert one['M-U'] == 0 and abs(contrasts(dict(base, **{'10/M': [.4] * 4}))['pair2_gap'] - .2) < 1e-12
    assert abs(log_odds(np.log(np.full((840, 4), .25)))[0] + math.log(3)) < 1e-12
    # decisions
    s = {n: .1 for v in SEQUENCE.values() for n in v}
    S = lambda odd={}, runs=(): {r: dict(s, **(odd if r in runs else {})) for f in FAMILIES for r in f.runs}
    o = decide(S())
    assert o['headline'] and o['gpt2']['status'] == 'test' and o['gpt2']['all_four'] and o['pythia']['p']['entry']['raw'] == 1 / 512 and o['gpt2']['p']['task_specific']['raw'] == 1 / 32
    for h, names in SEQUENCE.items():
        for n in names:
            for v in (0., -.1, 1e-14):
                a, b = decide(S({n: v}, PYTHIA.runs[:1])), decide(S({n: v}, PYTHIA.runs[:2]))
                assert a['headline'] and a['pythia']['p'][h]['raw'] == 10 / 512
                assert not b['headline'] and b['pythia']['claim'] == CLAIMS[h] and b['gpt2']['status'].startswith('descriptive')
                g = decide(S({n: v}, GPT2.runs[4:]))
                assert g['headline'] and g['gpt2']['claim'] == CLAIMS[h] and g['gpt2']['status'] == 'test' and not g['gpt2']['reject'][h]
    x = S(); x.pop('410m-s5')
    assert decide(x)['pythia']['status'] == 'not tested' and decide(x)['gpt2']['status'].startswith('descriptive') and not decide(x)['headline']
    x = S(); x.pop(GPT2.runs[0])
    assert decide(x)['headline'] and decide(x)['gpt2']['status'] == 'not tested' and refuses(decide, dict(S(), other=s))
    assert contrasts(base, mass=.12)['MC-MI'] == 0 and put(MC=.5)['MC-MI'] == .5 and contrasts(dict(base, **{f'{p}/MC': [.5] * 4 for p in CORE}), mass=.1200001)['MC-MI'] == 0
    # archives through the folder analysis
    rate = dict(M=.9, U=.5, MI=.6, UI=.45, MC=.85, UC=.5, rescue=.7, random=.55, donor_u=.6, cross1=.4, cross2=.3, cross3=.2, block=.3)
    tmp, rng = tempfile.mkdtemp(prefix='r3b-'), np.random.default_rng(3)
    arch = {r: synth(r, rate, rng) for f in FAMILIES for r in f.runs}
    for r, a in arch.items():
        json.dump(a, open(os.path.join(tmp, r + '.json'), 'w'))
    o = analyse(tmp, prior=False)
    assert o['headline'] and o['gpt2']['all_four'] and o['descriptive']['pythia']['misdirection_p'] == 1.0
    g = np.array(o['descriptive']['gpt2']['task_by_patch'])
    assert np.allclose(g, [[.7, .4, .3, .2], [.2, .7, .4, .3], [.3, .2, .7, .4], [.4, .3, .2, .7]], atol=.003), g
    # a country patch that raises every task's accuracy equally cancels; one that raises only country counts a quarter of its size
    grid = np.full((4, 4), .5)
    grid[:, 0] += .1
    assert abs(sum(task_parts(grid, [.5] * 4)['patch_part'].values())) < 1e-12
    grid = np.full((4, 4), .5)
    grid[0, 0] += .1
    q = task_parts(grid, [.5] * 4)
    assert abs(q['patch_part']['b_country'] - .1) < 1e-12 and abs(q['own_cross_without']['b_country']) < 1e-12 and abs(q['own_cross_without']['b_capital'] - .1 / 3) < 1e-12
    for s in o['seeds'].values():
        assert abs(np.mean(list(s['patch_part'].values())) - s['own-cross']) < 1e-9
        g = np.array(s['task_by_patch'])[[0, 1, 3]][:, [0, 1, 3]]  # Codex #50: without continent, the continent patch goes too
        assert abs(s['without']['b_continent']['own-cross'] - (np.trace(g) / 3 - (g.sum() - np.trace(g)) / 6)) < 1e-9
    nan = float('nan')
    for name, edit in {
        'nan lp': lambda a: a['cells']['00/MI']['lp'][3].__setitem__(1, nan), 'cos': lambda a: a['cells']['20/U'].__setitem__('cos', nan), 'cell': lambda a: a['cells'].pop('11/cross3'),
        'single': lambda a: a['cells']['10/Z']['single_lp'][3].__setitem__(1, 9.), 'block': lambda a: a.__setitem__('block', 5), 'step': lambda a: a.__setitem__('step', 1),
        'count': lambda a: a.__setitem__('n_control', 8), 'random': lambda a: a['random'].reverse(), 'donor': lambda a: a['donors'].__setitem__('Japan', donors()['Japan'][1:]),
        'country': lambda a: a['vectors']['01/']['b_capital'].pop('China'), 'norm': lambda a: a['vectors']['01/']['b_capital']['China'].__setitem__(1, [2.] + [0.] * (len(a['vectors']['01/']['b_capital']['China'][0]) - 1)),
        'mass': lambda a: a['cells']['01/UC'].__setitem__('mass_mae', .02), 'rows': lambda a: a['audits']['4']['00/MC']['control'].pop(), 'score': lambda a: a['scores'][0][0].__setitem__(0, nan)}.items():
        for r in ('410m-s3', GPT2.runs[1]):
            a = copy.deepcopy(arch[r])
            validate(a, copy.deepcopy(a))
            edit(a)
            assert refuses(validate, a), (r, name)
    a = arch['410m-s3']
    for k, v in (('weight_oid', '1' * 64), ('scores', (np.asarray(a['scores']) + 2e-5).tolist()), ('induction', a['induction'][::-1])):
        assert refuses(validate, a, dict(a, **{k: v})), k
    # registration gate, for every way a held-out model can be reached
    h, tree = lambda x: hashlib.sha256(x.encode()).hexdigest(), {p: p for p in PINNED + [f'maintrack/r3b/forecast_r3b_{w}.md' for w in ('claude2b', 'claude3')]}
    url = 'registered: https://github.com/lukeli170/pythia-format-prereg/commit/' + 'a' * 40

    def gate(url=url, drop=None, edit=None, head='**Final. Registered.**'):
        root, man = tempfile.mkdtemp(prefix='r3breg-'), []
        for p, x in dict(tree, **{PINNED[0]: f'# R3B\n\n{head}\n'}).items():
            os.makedirs(os.path.dirname(os.path.join(root, p)), exist_ok=True)
            open(os.path.join(root, p), 'w').write(x + ('!' if p == edit else ''))
            man += [f'{h(x)}  {p}'] * (p != drop)
        open(os.path.join(root, 'maintrack/r3b/R3B.sha256'), 'w').write('\n'.join(man + [url]))
        return not refuses(registered, root)
    assert gate() and not gate('') and not gate(url[:-1]) and not gate(url + '\n' + url) and not gate(head='**Draft v0.1, unregistered**')
    assert not any(gate(drop=p) or gate(edit=p) for p in tree)
    was, seen = globals()['registered'], []

    def closed(root=ROOT):
        seen.append(1)
        raise AssertionError('not registered')
    globals()['registered'] = closed
    try:
        for r in ('410m-s1', GPT2.runs[0]):
            assert refuses(load, dict(arch[r])) and refuses(fresh, r)
    finally:
        globals()['registered'] = was
    assert len(seen) == 4
    for f in FAMILIES:  # the pinned head scores are those of the earlier archives, for all 16 runs
        for run in [*f.runs, f.dev]:
            old = earlier(dict(run=run))
            assert T.head_sets(*old['scores'])[0] == [tuple(x) for x in old['induction']], run
    print('rules OK')


def selftest_forward():
    import torch
    torch.set_grad_enabled(False)
    hf = tiny(PYTHIA)
    N, N64, hd = neox(hf, torch.float32), neox(hf, torch.float64), copy.deepcopy(hf).double()
    assert next(hf.parameters()).dtype == torch.float32  # the float64 copy leaves the model alone
    for q in prompts('pythia', '00/M')[:3]:
        ids = torch.as_tensor([q['ids']])
        ref = torch.log_softmax(hf(ids).logits[:, -1].double(), -1)
        lp, P, Z, mid, _ = neox_forward(N, ids)
        assert float((lp - ref).abs().max()) < 1e-4
        lp64, P64, *_ = neox_forward(N64, ids)
        assert P64.dtype == torch.float64 and 0 < float((P64 - P).abs().max()) < 1e-5 and float((lp64 - ref).abs().max()) < 1e-4
        assert not np.array_equal(P64.numpy(), P64.numpy().astype(np.float32))
        # stock model in double: its rotary angles stay float32 and it rounds the softmax, so agreement is close but not exact
        assert float((lp64 - torch.log_softmax(hd(ids).logits[:, -1], -1)).abs().max()) < 1e-4
    # patch enters after the attention projection of the middle block, seen by the stock model through a hook
    b, add = N['L'] // 2, torch.randn(1, 64)
    hook = hf.gpt_neox.layers[b].attention.dense.register_forward_hook(lambda m, i, o: o.index_put((torch.tensor([0]), torch.tensor([o.shape[1] - 1])), o[:, -1] + add))
    patched = torch.log_softmax(hf(ids).logits[:, -1].double(), -1)
    hook.remove()
    assert float((neox_forward(N, ids, add=add)[0] - patched).abs().max()) < 1e-4 and float((patched - ref).abs().max()) > 1e-2
    mk = {1: np.zeros((1, 4, ids.shape[1]), bool)}
    mk[1][0, 2, q['vals']] = True
    Pm, keep = neox_forward(N, ids, mask=mk)[1], [i for i in range(ids.shape[1]) if i not in q['vals']]
    assert float(Pm[1, 0, 2, q['vals']].abs().max()) == 0 and torch.allclose(Pm[1, 0, 2, keep], P[1, 0, 2, keep] / P[1, 0, 2, keep].sum(), atol=1e-6) and torch.equal(Pm[0], P[0])
    raw = {k.replace('lm_head', 'embed_out'): v.clone() for k, v in hf.state_dict().items()}  # names as in the Pythia files
    assert 'embed_out.weight' in raw and refuses(same_neox, hf, dict(raw, **{'embed_out.weight': raw['embed_out.weight'] + 1}))
    k = 'gpt_neox.layers.3.attention.dense.weight'
    same_neox(hf, dict(raw, **{'gpt_neox.layers.0.attention.masked_bias': torch.tensor(-1e9)}))
    for bad in ({q: v for q, v in raw.items() if q != k}, dict(raw, **{k: raw[k].T.clone()}), dict(raw, extra=raw[k])):
        assert refuses(same_neox, hf, bad)
    T.selftest_forward()
    # both tokenizers: the pieces of every prompt join to the whole string, and pair 2 is what the plan says
    for f in FAMILIES:
        for key in ['none'] + [f'{p}/{x}' for p in PREFIXES for x in BASE]:
            assert len(prompts(f.name, key)) == 840
        assert len(cands(f.name)) == 840
        assert f.tok().decode([prompts(f.name, '10/U')[0]['ids'][-1]]) == '^' and f.tok().decode([prompts(f.name, '11/U')[0]['ids'][-1]]) == ('¦' if f is PYTHIA else '~')
    print('forward OK')


def selftest_roundtrip(which=None):
    import torch
    global MASS
    limit = MASS
    for f in [x for x in FAMILIES if which in (None, x.name)]:
        hf = tiny(f)
        for n in (4, 8):
            a = scorer(f, hf, n)
            top = audit_max(a, 4)
            MASS = top + 1e-3 if n == 4 else top - 1e-3  # the limit is moved so that both head counts are exercised
            validate(a)
            o = fresh_core(hf, a)
            assert o['n_failures'] == 0 and not o['flags'], (f.name, n, o['failures'][:5], o['flags'])
            want = 2 + 41 + 2 * 16 + 4 * 13 + 8 * 3 * (n // 4) + 4 * 4 * 17 * 3
            assert o['checks'] == want, (f.name, n, o['checks'], want)
        # planted faults: each is found, and none hides another
        y = copy.deepcopy(a)
        C, V = y['cells'], y['vectors']
        C['00/MI']['lp'][CHECK[6]][0] += .01
        C['11/block']['lp'][CHECK[20]][2] = float('nan')
        C['10/cross2']['lp'][400][1] += .01  # row 400 is not a check row: only the all-row pass sees it
        V['01/']['b_language']['China'][2][0] += .01
        y['audits']['4']['10/UC']['control'][700]['target'] += 3e-5
        y['audits']['4']['01/MC']['control'][9]['cuts'][1] = y['audits']['4']['01/MC']['control'][9]['cuts'][0]
        rec = y['audits']['8']['00/MC']['control'][24]['cuts']
        rec[0], rec[7] = rec[7], rec[0]
        got = {x.get('where') or (x['kind'], x['cell'], x['row'], x['n']) for x in fresh_core(hf, y)['failures']}
        assert {'lp/00/MI', 'lp/11/block', 'lp/10/cross2', 'vectors/01/b_language/China/donor_u', 'structure/01/MC/4', ('T', '10/UC', 700, 4), ('cut', '00/MC', 24, 8)} <= got, got
        # a scorer that stores correct vectors but patches Japanese rows with China's: only the applied log probabilities can show it
        N, pr, p = f.net(hf, torch.float32), prompts(f.name, '01/U'), '01'
        vec = {t: {c: [torch.tensor(x, dtype=torch.float64) for x in v] for c, v in q.items()} for t, q in a['vectors'][p + '/'].items()}
        swap = lambda i: vec[TASKS[i // NR]][{'Japan': 'China', 'China': 'Japan'}.get(country(i), country(i))][0]
        y = copy.deepcopy(a)
        y['cells'][f'{p}/rescue']['lp'] = f.m.run_cells(N, pr, cands(f.name), add=swap)[0].tolist()
        got = [x['where'] for x in fresh_core(hf, y)['failures']]
        assert 'lp/01/rescue' in got and all(w.endswith('01/rescue') for w in got), got
        # band at .12: flagged inside 1e-5, held outside
        for shift, flagged in ((9e-6, True), (3e-5, False)):
            MASS = top - shift / 2
            z = copy.deepcopy(a)
            for k in AUDIT:
                z['audits']['4'][k]['mass_mae'] -= shift
            o = fresh_core(hf, z)
            assert (o['n_failures'] == 0 and [x[0] for x in o['flags']] == ['4']) if flagged else any(x.get('where') == 'mass side' for x in o['failures']), (shift, o['failures'][:2], o['flags'])
        MASS = limit
        selftest_release(f, a, hf)
        print('round trip OK', f.name)


def selftest_release(f, a, hf):
    """The release rule on this family's own shapes: rounding clears, a wrong pick or a false float64 does not."""
    import torch
    ck, pr = '00/MC', prompts(f.name, '00/M')
    I, rows, rg = [tuple(x) for x in a['induction']], list(range(0, 840, 7)), np.random.default_rng(5)
    pool = control_pool(np.shape(a['scores'][1]), I, a['scores'][1])
    order, (m32, m64) = T.perms(pr, pool), (row_attention(f, f.net(hf, t), '00/M', rows) for t in (torch.float32, torch.float64))
    assert max(np.abs(m32[i] - m64[i]).max() for i in rows) < 1e-5
    for n in (4, 8):
        x, att, fails = copy.deepcopy(a), {i: m32[i] + rg.uniform(-8e-6, 8e-6, m32[i].shape) for i in rows}, []
        for i in rows:
            q = pr[i]
            e = x['audits'][str(n)][ck]['control'][i] = T.control_pick(att[i], q['vals'], allowed(q), I, order[i], n)
            t, s, bad = T.replay(m32[i], q['vals'], allowed(q), I, pool, e['cuts'])
            fails += [dict(kind=k, cell=ck, row=i, n=n, error=abs(u - v), limit=l) for k, u, v, l in (('T', t, e['target'], 1e-5), ('S', s, e['removed'], 1e-5 * n / 4)) if abs(u - v) > l]
            fails += [dict(kind='cut', cell=ck, row=i, n=n, r=r, excess=ex) for r, ex in bad]
        judge = lambda F, other=m64, x=x: release(x, F, lambda c, i: (m32[i], m64[i]), lambda c, i: (att[i], other[i]))
        lone = [g for g in fails if g['kind'] == 'cut' and sum(k['row'] == g['row'] and k['kind'] in ('cut', 'S') for k in fails) == 1]
        assert lone and judge(lone)['release'] and judge([])['release'], (f.name, n, len(fails), len(lone))
        held = lambda o, why: not o['release'] and any(why in h for r in o['rows'] for h in r['hold'])
        g = lone[0]
        assert held(judge([g, dict(g, r=g['r'] % n + 1)]), 'another check') and held(judge([dict(kind='hold', where='lp', what=1)]), 'not a rounding')
        assert held(judge([dict(g, kind='S', error=5.1e-5 * n / 4, limit=1e-5 * n / 4)]), 'five times')
        assert held(judge([g], {i: v + 2e-6 for i, v in m64.items()}), 'disagree') and held(judge([g], {i: v.astype(np.float32).astype(float) for i, v in m64.items()}), 'not float64')
        w, i = copy.deepcopy(x), g['row']
        first = tuple(x['audits'][str(n)][ck]['control'][i]['cuts'][0][:2])
        w['audits'][str(n)][ck]['control'][i] = T.control_pick(att[i], pr[i]['vals'], allowed(pr[i]), I, [h for h in order[i] if h != first], n)
        assert held(judge([dict(kind='cut', cell=ck, row=i, n=n, r=n, excess=0.)], x=w), "scorer's own choice")


if __name__ == '__main__':
    arg = sys.argv[1:]
    if arg[:1] == ['--selftest']:
        for name in arg[1:2] or ('rules', 'forward', 'roundtrip'):
            globals()['selftest_' + name](*arg[2:])
        print('selftest OK', *arg[1:])
    elif arg[:1] == ['--numeric']:
        x = json.load(open(arg[1]))
        validate(x, earlier(x))
        print(json.dumps(dict(run=x['run'], valid=True, n_control=x['n_control'], mass={m: audit_max(x, m) for m in x['audits']}, **X.layers(x))))
    elif arg[:1] in (['--rehearse'], ['--fresh']):
        r = (rehearse if arg[0] == '--rehearse' else fresh)(arg[1])
        print(json.dumps(r, indent=1))
        sys.exit(1 if r['n_failures'] else 0)
    elif arg[:1] == ['--release']:
        r = release_cli(arg[1], arg[2])
        print(json.dumps(r, indent=1))
        sys.exit(0 if r['release'] else 1)
    else:
        assert arg == []
        registered()
        print(json.dumps(analyse(RESULTS, inventories()), indent=1))
