"""Claude-2b independent R3 verifier and CPU fresh scorer.

Written from maintrack/r3/R3_PLAN.md text alone (v0.2 P1–P20, v1 Dev A/B, v1.1 R-B–D, v1.2 R-A and R-F–H, v1.3 S1 and S3, v1.4 S2, S4, entropy,
v1.5 S5-B, S6);
score.py, tests.py and weight_inventory.py were not read.
The forward pass is my own GPT-NeoX implementation (only layer norms, MLP and linear weights come
from the HF modules), so masks, head outputs and patches do not share code with the scorer.

  --selftest        decision-layer and forward-pass checks (tiny random NeoX on CPU, no download)
  --synth DIR       decisions on archives in DIR, no registration check
  --dev FILE        v1 Dev A screen gates and the epsilon rule (maintrack/r3/dev/...-t4000.json)
  --dev-full F S    v1 Dev B feasibility on full dev archive F against screen S
  --describe FILE   descriptive summaries for one full archive (any step or size)
  --rehearse [check] P12 pass on the 410m-s0 dev archive only, with measured errors; 'check' stops before loading the model
  --fresh SIZE      P12 CPU fresh pass for 160m, 410m or 1.4b (after registration only)
  (none)            held-out decisions on maintrack/r3/results
Run with HF_HUB_OFFLINE=1.
"""
import functools, hashlib, itertools, json, math, os, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLAN = os.path.join(ROOT, 'maintrack/r3/R3_PLAN.md')
RESULTS = os.path.join(ROOT, 'maintrack/r3/results')
INVENTORY = os.path.join(ROOT, 'maintrack/r3/weight_oids.json')
# v1: only EARLY (4000, or approved fallback 2000) and EPS remain [dev]; pin both at freeze.
EPS, K, MASS, EARLY, ALPHA = .04, 4, .12, 4000, .05
FROZEN_SCOPE = '410M only'  # S6 outcome, 160m-s1 archive fc8a7185 (mass stop); must equal score.py at freeze
SCOPES = {'both sizes': ['160m', '410m'], '410M only': ['410m']}
WIDTH = {'160m': 768, '410m': 1024}
LATE = 64000  # descriptive only. MASS above: MASS: summed over the four control heads (S1)
PAIRS = [(':', ' -'), ('¦', '^'), (' =', ' ->'), ('+', ' |')]
TASKS = ['v_past', 'v_ger', 'v_3sg', 'v_base']
FTASKS = ['b_country', 'b_language', 'b_continent', 'b_capital']
PREFIXES = [f'{p}{l}' for p in range(4) for l in range(2)]
CORE = PREFIXES[:4]
BASE_ARMS = ['M', 'U', 'D', 'Q', 'Z']
CORE_ARMS = ['MI', 'UI', 'MA', 'UA', 'MC', 'UC', 'block', 'rescue', 'random', 'donor_u', 'swap', 'swap_random']
RUNS = {'160m': [f'160m-s{i}' for i in range(2, 10)], '410m': [f'410m-s{i}' for i in range(1, 10)]}
OFFSETS = [0, 24, 49, 74, 99]


# ---------------------------------------------------------------- inputs
def items():
    d = json.load(open(os.path.join(ROOT, 'stage0/items_icl.json')))
    assert list(d) == TASKS and all(len(d[t]) == 200 for t in TASKS)
    for i in range(200):
        rows = [d[t][i] for t in TASKS]
        assert all(r['split'] == ('train' if i < 100 else 'test') for r in rows)
        assert all(r['candidates'] == rows[0]['candidates'] and r['query'] == rows[0]['query'] for r in rows)
        assert len({r['answer'] for r in rows}) == 4
    return d


def golds(d):
    g = {t: np.array([d[t][100 + i]['answer'] for i in range(100)]) for t in TASKS}
    return g, np.concatenate([g[t] for t in TASKS])


def cell_keys(large):
    keys = {'none'} | {f'{p}/{a}' for p in PREFIXES for a in BASE_ARMS}
    keys |= {f'{p}/{a}' for p in CORE for a in CORE_ARMS + (['MF', 'UF'] if large else [])}
    assert len(keys) == (97 if large else 89)
    return keys


# ---------------------------------------------------------------- statistics
def wins(lp):
    lp = np.asarray(lp, dtype=float)
    top = lp.argmax(1)
    return np.where((lp == lp.max(1, keepdims=True)).sum(1) == 1, top, -1)


def sign_p(x):
    x = np.round(np.asarray(x, dtype=float), 12)
    n, k = len(x), int((x > 0).sum())
    return sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n


def ranks(x):
    x = np.asarray(x, dtype=float)
    o = np.argsort(x, kind='stable')
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[o[j + 1]] == x[o[i]]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    a, b = ranks(x), ranks(y)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def entropy4(lp):
    lp = np.asarray(lp, dtype=float)
    p = np.exp(lp - lp.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return float(np.mean(-(p * np.log(np.where(p > 0, p, 1))).sum(1)))


# ---------------------------------------------------------------- head sets (from stored or rebuilt scores)
def order_heads(m):
    m = np.asarray(m, dtype=float)
    return sorted(((l, h) for l in range(m.shape[0]) for h in range(m.shape[1])), key=lambda x: (-m[x], x))


def head_sets(prefix, prev, k=K, fv=None):
    prefix, prev = np.asarray(prefix, dtype=float), np.asarray(prev, dtype=float)
    oi = order_heads(prefix)
    F = []
    if fv is not None:
        of = order_heads(fv)
        both = set(oi[:2 * k]) & set(of[:2 * k])
        oi = [x for x in oi if x not in both]
        of = [x for x in of if x not in both]
        F = of[:k]
    I = oi[:k]
    assert len(I) == k and not set(I) & set(F), 'overlapping or insufficient heads'
    el = sorted(x for x in order_heads(prefix) if x not in I and x not in F and prefix[x] < .1 and prev[x] < .2)
    assert len(el) >= k, 'insufficient random heads'
    R = [el[i] for i in np.random.default_rng(302).choice(len(el), k, replace=False)]
    return I, R, F


# ---------------------------------------------------------------- one archive -> seed values
def norms_ok(vs):
    """v1.2 B: three finite nonzero donor vectors, largest and smallest norm within 1e-5 of the largest."""
    n = [float(np.linalg.norm(np.asarray(v, dtype=float))) for v in vs]
    return len(n) == 3 and all(map(_finite_pos, n)) and max(n) - min(n) <= 1e-5 * max(n)


@functools.lru_cache(None)
def allowed_keys():
    """Per core cell, per recipient row: the non-answer demo positions C may cut."""
    from transformers import AutoTokenizer
    tok, d = AutoTokenizer.from_pretrained('EleutherAI/pythia-410m'), items()
    return {f'{p}/{x}': [set(q['demo']) - set(q['vals']) for q in cell_prompts(tok, d, f'{p}/{x}')] for p in CORE for x in 'MU'}


def check_control(a):
    """P11 from the archive alone: 4 distinct pool heads per row, legal increasing triples, mass_mae = mean |T-S|."""
    prev = np.asarray(a['scores'][1], dtype=float)
    out = {tuple(x) for x in a['induction']} | {tuple(x) for x in a.get('function') or []}
    for p in CORE:
        for x in 'MU':
            c, ok = a['cells'][f'{p}/{x}C'], allowed_keys()[f'{p}/{x}']
            assert len(c['control']) == 400, (a['run'], p, x, 'control rows')
            for i, e in enumerate(c['control']):
                assert _finite(e['target']) and _finite(e['removed']), (a['run'], p, x, i, 'control mass')
                heads = [tuple(q[:2]) for q in e['cuts']]
                assert len(heads) == 4 == len(set(heads)) and not set(heads) & out and all(prev[h] < .2 for h in heads), (a['run'], p, x, i, 'control heads')
                assert all(len(q) == 5 and q[2] < q[3] < q[4] and set(q[2:]) <= ok[i] for q in e['cuts']), (a['run'], p, x, i, 'control keys')
            m = float(np.mean([abs(e['target'] - e['removed']) for e in c['control']]))
            assert abs(m - c['mass_mae']) <= 1e-9, (a['run'], p, x, 'mass_mae', m, c['mass_mae'])


def validate(a, run, step):
    large = run == '1.4b'
    assert a['run'] == run and int(a['step']) == step, (a.get('run'), a.get('step'))
    assert set(a['cells']) == cell_keys(large), set(a['cells']) ^ cell_keys(large)
    for key, c in a['cells'].items():
        n = 100 if key.endswith('/swap') or key.endswith('/swap_random') else 400
        lp = np.asarray(c['lp'], dtype=float)
        assert lp.shape == (n, 4) and np.isfinite(lp).all(), (run, key, 'lp')
        arm = key.split('/')[-1]
        if arm in ('MC', 'UC'):
            assert _finite(c['mass_mae']) and c['mass_mae'] >= 0, (run, key, 'mass_mae')
        if arm in ('M', 'U'):
            assert _finite(c['cos']), (run, key, 'cos')
    for m in list(a['scores']) + ([a['fv']] if large else []):
        m = np.asarray(m, dtype=float)
        assert m.ndim == 2 and np.isfinite(m).all(), (run, 'scores')
    assert len(a['scores']) == 2
    assert (a['fv'] is None) != large and (a.get('function') in (None, [])) != large
    I, R, F = head_sets(a['scores'][0], a['scores'][1], K, a['fv'])
    assert [tuple(x) for x in a['induction']] == I and [tuple(x) for x in a['random']] == R, run
    if large:
        assert [tuple(x) for x in a['function']] == F, run
    for p in CORE:
        for t in TASKS:
            assert norms_ok(a['vectors'][p + '/'][t]), (run, p, t, 'vector norms')
    check_control(a)


def pooled(c, G, forms=4):
    """Cell accuracies, pooled arms and pair gaps on the first `forms` tasks (3 drops v_base, which is last)."""
    g, g400 = G
    A = {k: float(np.mean(wins(v['lp']) == g['v_past'] if len(v['lp']) == 100 else (wins(v['lp']) == g400)[:100 * forms]))
         for k, v in c.items()}
    s = {arm: float(np.mean([A[f'{p}/{arm}'] for p in CORE])) for arm in ['M', 'U'] + CORE_ARMS}
    s['delta'] = [(A[f'{i}0/M'] + A[f'{i}1/M']) / 2 - (A[f'{i}0/U'] + A[f'{i}1/U']) / 2 for i in range(4)]
    return A, s


def contrasts(s):
    """Named v1.4 contrasts from pooled arms."""
    gap = s['M'] - s['U']
    return {'common_gap': s['delta'][0], 'rare_gap': s['delta'][1], 'M-U': gap, 'M-MI': s['M'] - s['MI'], 'U-UI': s['U'] - s['UI'],
            'loss_difference': (s['M'] - s['MI']) - (s['U'] - s['UI']), 'M-MC': s['M'] - s['MC'], 'MC-MI': s['MC'] - s['MI'],
            'rescue-U': s['rescue'] - s['U'], 'rescue-random': s['rescue'] - s['random'], 'rescue-donor_u': s['rescue'] - s['donor_u'],
            'recovery_share': (s['rescue'] - s['U']) / gap if round(gap, 12) > 0 else None, 'block-U': s['block'] - s['U']}


def per_form(c, G):
    """Accuracy by recipient form for every cell (swaps are past only) and Z entropy by form."""
    out = {'accuracy': {}, 'entropy': {}}
    for k, v in c.items():
        if k.split('/')[-1] in ('swap', 'swap_random'):
            out['accuracy'][k] = {'v_past': float(np.mean(wins(v['lp']) == G[0]['v_past']))}
            continue
        ok = wins(v['lp']) == G[1]
        out['accuracy'][k] = {t: float(np.mean(ok[100 * n:100 * n + 100])) for n, t in enumerate(TASKS)}
        if k.endswith('/Z'):
            out['entropy'][k] = {t: entropy4(v['lp'][100 * n:100 * n + 100]) for n, t in enumerate(TASKS)}
    return out


def seed_values(a, G):
    g = G[0]
    c = a['cells']
    A, s = pooled(c, G)
    s['without_base'] = contrasts(pooled(c, G, 3)[1])
    gp, gg = g['v_past'], g['v_ger']
    sw = lambda arm, gold: float(np.mean([np.mean(wins(c[f'{p}/{arm}']['lp'][:100]) == gold) for p in CORE]))
    s['switch'] = [sw('swap', gg) - sw('U', gg), sw('swap', gg) - sw('rescue', gg),
                   sw('swap', gg) - sw('swap_random', gg), sw('U', gp) - sw('swap', gp)]
    s['past_rate'] = {'rescue': sw('rescue', gp), 'swap': sw('swap', gp)}
    s['form_specific'] = s['past_rate']['rescue'] - s['past_rate']['swap']  # S5-B
    s['answer_mass_by_arm'] = {f'{p}/{x}C': float(np.mean([e['target'] for e in c[f'{p}/{x}C']['control']])) for p in CORE for x in 'MU'}
    for x in 'MU':
        s[f'{x}_answer_mass'] = float(np.mean([s['answer_mass_by_arm'][f'{p}/{x}C'] for p in CORE]))
    cos = lambda k: float(np.mean(c[k]['cos']))
    s['mediator'] = spearman([(cos(f'{i}0/M') + cos(f'{i}1/M')) / 2 - (cos(f'{i}0/U') + cos(f'{i}1/U')) / 2
                              for i in range(4)], s['delta'])
    s['prior'] = spearman([entropy4(c[f'{p}/Z']['lp']) for p in PREFIXES], [A[f'{p}/M'] - A['none'] for p in PREFIXES])
    s['mass'] = max(float(c[f'{p}/{arm}']['mass_mae']) for p in CORE for arm in ('MC', 'UC'))
    s['acc'] = A
    return s


# ---------------------------------------------------------------- decisions
def scope_rule(mass_max, six=None):
    """S6: the 160M dev pilot selects which sizes are tested. six is None when the clean audit stopped the run."""
    if mass_max > MASS:
        return '410M only'
    assert six is not None and len(six) == 6 and all(map(math.isfinite, six)), 'no scope from incomplete data'
    return 'both sizes' if all(round(x, 12) > 0 for x in six) else '410M only'


def decide(S, scope):
    """S: {size: [seed values]} for the two early sizes. Only the sizes in scope enter any sign or p value."""
    every, S = S, {size: S[size] for size in SCOPES[scope]}
    comps = {
        'entry': lambda s: [s['delta'][0], s['delta'][1]],
        'knockout': lambda s: [s['M'] - s['MI'], (s['M'] - s['MI']) - (s['U'] - s['UI']),  # S2
                               s['MC'] - s['MI'] if s['mass'] <= MASS else 0.0],  # S1: that seed fails MC>MI
        'rescue': lambda s: [s['rescue'] - s['U'], s['rescue'] - s['random'], s['rescue'] - s['donor_u']],  # S4
        'misdirection': lambda s: [s['block'] - s['U']],
        'form_specific': lambda s: [s['form_specific']],  # S5-B; the original switch is descriptive
    }
    out = {'scope': scope, 'per_size': {}, 'raw_p': {}}
    for name, f in comps.items():
        per = {size: [sign_p([f(s)[j] for s in seeds]) for j in range(len(f(seeds[0])))] for size, seeds in S.items()}
        out['per_size'][name] = per
        out['raw_p'][name] = max(max(v) for v in per.values())
    out['mass'] = {size: [{'max': s['mass'], 'valid': s['mass'] <= MASS, 'MC-MI': s['MC'] - s['MI']} for s in seeds] for size, seeds in S.items()}
    # S3: fixed sequence, each at .05, adjusted p = running maximum; misdirection separate after entry.
    out['adj_p'], out['reject'], run = {}, {}, 0.0
    for h in ('entry', 'knockout', 'rescue', 'form_specific'):
        run = max(run, out['raw_p'][h])
        out['adj_p'][h], out['reject'][h] = run, run <= ALPHA
    entry = out['reject']['entry']
    out['reject']['misdirection'] = entry and out['raw_p']['misdirection'] <= ALPHA
    r = out['reject']
    out['claim'] = ('partial recovery with some form-specific information' if r['form_specific'] else
                    'partial recovery' if r['rescue'] else
                    'dependence' if r['knockout'] else 'none')
    # R-A: equivalence is a separate unadjusted diagnostic; it changes no decision.
    out['equivalence_p'] = max(sign_p([EPS + g * (s['MI'] - s['U']) for s in seeds]) for seeds in S.values() for g in (1, -1))
    out['equivalence_unresolved'] = entry and out['equivalence_p'] > ALPHA
    out['may_say_consistent_with_mismatch_level'] = r['knockout'] and out['equivalence_p'] <= ALPHA
    out['descriptive'] = {size: describe(seeds) for size, seeds in every.items()}
    return out


def describe(seeds):
    """Untested summaries for one size and step (R-G, S4)."""
    con = [contrasts(s) for s in seeds]
    share = [x['recovery_share'] for x in con if x['recovery_share'] is not None]
    return {'contrasts': con, 'MI-U': [s['MI'] - s['U'] for s in seeds], 'M-MA': [s['M'] - s['MA'] for s in seeds],
            'U-UA': [s['U'] - s['UA'] for s in seeds], 'recovery_share_median': float(np.median(share)) if share else None,
            'recovery_share_defined': len(share), 'original_switch': [s['switch'] for s in seeds],
            **{k: [s[k] for s in seeds] for k in ('form_specific', 'past_rate', 'M_answer_mass', 'U_answer_mass', 'answer_mass_by_arm')}, 'without_base': [s['without_base'] for s in seeds],
            'mediator_median': float(np.median([s['mediator'] for s in seeds])),
            'prior_median': float(np.median([s['prior'] for s in seeds]))}


def weight_check(a, inv):
    """R-C: archive weight file and OID match the inventory and the OID is unique to its branch."""
    br = inv[a['repo']]
    e = br[f"step{int(a['step'])}"]
    assert e['revision'] == a['revision'], (a['run'], 'revision')
    want = 'model.safetensors' if 'model.safetensors' in e['weights'] else 'pytorch_model.bin'
    assert a['weight_file'] == want and e['weights'].get(want) == a['weight_oid'], (a['run'], 'weight file/oid')
    shared = [b for b, f in br.items() if b != f"step{int(a['step'])}" and a['weight_oid'] in f['weights'].values()]
    assert not shared, (a['run'], 'oid shared with', shared)


# Refs holding tokenizer files only; commits checked against live refs and git trees by Claude-2b, 2026-12-21.
NO_WEIGHTS = {('EleutherAI/pythia-160m-seed6', 'step115400'): '75a0f73ab56598afc9c13246702f1ab462efcfab',
              ('EleutherAI/pythia-410m-seed2', 'step111000'): '7c49155f74224c42d66135df37b889b0d5343c27',
              ('EleutherAI/pythia-410m-seed6', 'step88000'): 'd29ef2c5b35b30341c426181571b55d105fafcc2',
              ('EleutherAI/pythia-410m-seed9', 'step40000'): 'db4323e5d96ae607d64df2a06154076cda03f5f7'}


def check_inventory(inv):
    """R-C coverage: every R3 repo, main + the 154-step grid, weights everywhere except the four pinned refs."""
    grid = {'main', 'step0'} | {f'step{2 ** k}' for k in range(10)} | {f'step{1000 * k}' for k in range(1, 144)}
    repos = {repo(x) for x in RUNS['160m'] + RUNS['410m'] + ['160m-s1', '1.4b']} | {'EleutherAI/pythia-410m'}
    assert repos <= set(inv), ('missing repos', repos - set(inv))
    hexed = lambda x, n: isinstance(x, str) and len(x) == n and set(x) <= set('0123456789abcdef')
    for rp in repos:
        assert grid <= set(inv[rp]), (rp, 'missing refs', sorted(grid - set(inv[rp]))[:5])
        for b, e in inv[rp].items():
            assert hexed(e['revision'], 40), (rp, b, 'revision')
            if (rp, b) in NO_WEIGHTS:
                assert e['revision'] == NO_WEIGHTS[rp, b] and e['weights'] == {}, (rp, b)
            else:
                assert e['weights'] and all(hexed(o, 64) for o in e['weights'].values()), (rp, b, 'weights')
    assert all(b in inv[rp] for rp, b in NO_WEIGHTS), 'missing exceptional ref'


def dev_identity(a, fail):
    """Once the inventory exists, dev archives must match it too."""
    if os.path.exists(INVENTORY):
        inv = json.load(open(INVENTORY))
        try:
            check_inventory(inv); weight_check(a, inv)
        except (AssertionError, KeyError) as e:
            fail.append(f'weight identity {e}')
    return os.path.exists(INVENTORY)


def layers(a):
    """R-D: layers of both head lists in archive order, and those above the injection block."""
    out = {'block': a['block']}
    for k in ('induction', 'random'):
        out[k] = [h[0] for h in a[k]]
        out[k + '_above_block'] = [l for l in out[k] if l > a['block']]
    return out


def load_size(folder, runs, G, check=True, inv=None, rep=None, step=EARLY, forms=None):
    seeds = []
    for run in runs:
        a = json.load(open(os.path.join(folder, f'{run}-t{step}.json')))
        if check:
            validate(a, run, step)
        if inv is not None:
            weight_check(a, inv)
        if rep is not None:
            rep[f'{run}-t{step}'] = layers(a)
        if forms is not None:
            forms[f'{run}-t{step}'] = per_form(a['cells'], G)
        seeds.append(seed_values(a, G))
    return seeds


def analyse(folder, check=True, weights=False, scope=None):
    scope = FROZEN_SCOPE if weights else scope
    assert scope in SCOPES, 'scope not pinned'
    G = golds(items())
    inv = json.load(open(INVENTORY)) if weights else None  # held-out: a missing inventory stops verification
    if weights:
        check_inventory(inv)
    rep, forms = {}, {}
    S = {size: load_size(folder, runs, G, check, inv, rep, EARLY, forms) for size, runs in RUNS.items()}
    out = decide(S, scope)
    if weights:  # held-out: late steps and 1.4b are required too, and stay descriptive
        out['untested'] = {f'{size}-t{step}': describe(load_size(folder, runs, G, check, inv, rep, step, forms))
                           for size, runs, step in [('160m', RUNS['160m'], LATE), ('410m', RUNS['410m'], LATE),
                                                    ('1.4b', ['1.4b'], EARLY), ('1.4b', ['1.4b'], LATE)]}
    out['per_form'] = forms
    out['layers'] = rep
    out['seed_values'] = {size: [{k: v for k, v in s.items() if k != 'acc'} for s in seeds] for size, seeds in S.items()}
    return out


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _finite_pos(x):
    return _finite(x) and x > 0


def dev(path):
    """v1 Dev A screen: 12 core M/U/Z cells only, before any blocked cell exists."""
    g = golds(items())[1]
    a = json.load(open(path))
    c = a['cells']
    fail = []
    want = {f'{p}/{x}' for p in CORE for x in 'MUZ'}
    if set(c) != want:
        fail.append(f'cells {sorted(set(c) ^ want)}')
    n = lambda k: int(np.sum(wins(c[k]['lp']) == g))
    cnt = [n(f'{i}0/M') + n(f'{i}1/M') - n(f'{i}0/U') - n(f'{i}1/U') for i in range(2)]  # over 800 per pair
    delta = [x / 800 for x in cnt]
    d = float(np.mean(delta))
    eps = math.floor(round(1000 * min(.04, d / 4), 10)) / 1000
    ent = {p: entropy4(c[f'{p}/Z']['lp']) for p in CORE}
    pre = np.asarray(a['scores'][0], dtype=float)
    I, R, _ = head_sets(a['scores'][0], a['scores'][1], K, None)
    if [tuple(x) for x in a['induction']] != I or [tuple(x) for x in a['random']] != R:
        fail.append('head sets')
    if len(set(I)) != K or len(set(R)) != K or set(I) & set(R):
        fail.append('head distinctness')
    if a.get('block') != pre.shape[0] // 2:
        fail.append(f"block {a.get('block')}")
    if a.get('vectors') not in ({}, None) or not a.get('revision') or not _finite_pos(a.get('seconds')):
        fail.append('metadata')
    rows = [t * 100 + o for t in range(4) for o in OFFSETS]
    single = 0.0
    for k in want & set(c):
        lp, sl = np.asarray(c[k]['lp'], dtype=float)[rows], np.asarray(c[k].get('single_lp', np.full((20, 4), np.nan)), dtype=float)
        if not (np.isfinite(lp).all() and sl.shape == (20, 4) and np.isfinite(sl).all()):
            fail.append(f'{k} non-finite or missing single_lp'); continue
        single = max(single, float(np.abs(lp - sl).max()))
        if (wins(lp) != wins(sl)).any():
            fail.append(f'{k} batch/single label')
        if k[-1] in 'MU' and not math.isfinite(c[k].get('cos', float('nan'))):
            fail.append(f'{k} cos')
    if single > .005:
        fail.append(f'batch/single lp {single}')
    out = {'technical_fail': fail, 'batch_single_max': single, 'entropy': ent,
           'prior_ok': all(v >= .75 for v in ent.values()), 'max_prefix': float(pre.max()),
           'pair_count_diff': cnt, 'pair_delta': delta, 'pooled_core_delta': d, 'eps_rule': eps}
    out['step_ok'] = out['max_prefix'] >= .4 and all(x >= 80 for x in cnt)
    out['eps_ok'] = .025 <= eps <= .040
    out['per_form'] = per_form(c, golds(items()))
    if not (a.get('weight_file') and a.get('weight_oid')):
        fail.append('weight_file/weight_oid')
    out['inventory_checked'] = dev_identity(a, fail)
    small = a.get('run', '').startswith('160m')  # R-B: 160m-s1 screen is pass/fail only, no eps
    out['dev_pass'] = not fail and out['step_ok'] and (small or out['eps_ok'])  # v1.4: entropy is reported, not a gate
    out['original_dev_pass'] = out['dev_pass'] and out['prior_ok']                 # the rule both saved screens failed
    if small or not out['dev_pass']:
        out['eps_rule'] = None
    out.update(run=a.get('run'), step=a.get('step'), revision=a.get('revision'), weight_oid=a.get('weight_oid'))
    out['screen_sha256'] = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    if small:  # pass/fail only
        out = {k: out[k] for k in ('run', 'step', 'revision', 'screen_sha256', 'original_dev_pass', 'dev_pass', 'technical_fail')}
    print(json.dumps(out, indent=1))
    return out


def dev_full(path, screen):
    """Dev B against its logged screen: 410m-s0 (feasibility) or 160m-s1 (S6 scope rule, including a mass stop)."""
    G = golds(items())
    a, s0 = json.load(open(path)), json.load(open(screen))
    size, fail = s0['run'].split('-')[0], []
    if s0['run'] not in ('410m-s0', '160m-s1') or int(s0['step']) != EARLY:
        fail.append('not a dev run')
    scr = dev(screen)
    if not scr['dev_pass'] or (size == '410m' and scr['eps_rule'] != EPS):
        fail.append('screen')
    if a.get('screen_sha') != scr['screen_sha256'] or a.get('epsilon') != EPS:  # eps always from 410M
        fail.append('screen_sha/epsilon')
    for f in ('repo', 'scores', 'induction', 'random', 'torch', 'revision', 'run', 'step', 'block', 'weight_file', 'weight_oid', 'fv', 'function'):
        if a.get(f) != s0.get(f):
            fail.append(f)
    if not _finite_pos(a.get('seconds')):
        fail.append('seconds')
    dev_identity(a, fail)
    audit, names = a.get('clean_mass_audit') or {}, {f'{p}/{x}C' for p in CORE for x in 'MU'}
    if set(audit) != names or not all(_finite(v) and v >= 0 for v in audit.values()):
        fail.append('clean_mass_audit')
    out = {'run': a.get('run'), 'sha256': hashlib.sha256(open(path, 'rb').read()).hexdigest(), 'technical_fail': fail,
           'mass_max': max(audit.values(), default=None)}
    if a.get('status') == 'mass_stop':
        if a.get('cells') != {} or a.get('vectors') != {} or a.get('fv') is not None or not (out['mass_max'] or 0) > MASS:
            fail.append('mass_stop archive')
        six = None
    else:
        if a.get('status') is not None:
            fail.append(f"status {a['status']}")
        for k, v in s0['cells'].items():
            if a['cells'][k]['lp'] != v['lp'] or a['cells'][k].get('cos') != v.get('cos'):
                fail.append(f'{k} not repeated')
        try:
            validate(a, a['run'], int(a['step']))
        except AssertionError as e:
            fail.append(f'validate {e}')
        if any(len(v) != WIDTH[size] for p in a['vectors'].values() for t in p.values() for v in t):
            fail.append('vector width')
        if any(audit.get(k) != a['cells'][k]['mass_mae'] for k in names) or (out['mass_max'] or 0) > MASS:
            fail.append('clean_mass_audit')  # above the limit the run must have stopped
        s = seed_values(a, G)
        con = contrasts(s)
        six = [con[k] for k in ('M-MI', 'loss_difference', 'MC-MI', 'rescue-U', 'rescue-random', 'rescue-donor_u')]
        out.update(six=six, contrasts=con, form_specific=s['form_specific'], past_rate=s['past_rate'], switch=s['switch'],
                   M_answer_mass=s['M_answer_mass'], U_answer_mass=s['U_answer_mass'], answer_mass_by_arm=s['answer_mass_by_arm'],
                   layers=layers(a), without_base=s['without_base'], per_form=per_form(a['cells'], G),
                   **{'M-MA': s['M'] - s['MA'], 'U-UA': s['U'] - s['UA'], 'MI-U': s['MI'] - s['U']})
        out['weak_vectors'] = not all(round(x, 12) > 0 for x in six[3:] + s['switch'])
    if size == '160m':  # a technical failure selects neither outcome
        out['S6_scope'] = None if fail else scope_rule(out['mass_max'], six)
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- prompts and positions
def build(tok, demos, query, ds, qs):
    """BOS + 'key{ds} value' lines + 'query{qs}'; returns ids and positions."""
    enc = lambda s: tok.encode(s) if s else []
    ids, vals, seps, newlines = [0], [], [], []
    for kk, vv in demos:
        ids += enc(kk)
        if ds:
            seps.append(len(ids))
        ids += enc(ds)
        vals.append(len(ids))
        ids += enc(' ' + vv)
        assert len(ids) == vals[-1] + 1
        newlines.append(len(ids))
        ids += enc('\n')
    q0 = len(ids)
    ids += enc(query) + enc(qs)
    text = '\n'.join([f'{a}{ds} {b}' for a, b in demos] + [query + qs])
    assert ids[1:] == tok.encode(text), text
    assert not ds or all(len(enc(ds)) == 1 for _ in [0])
    assert not qs or len(enc(qs)) == 1
    return dict(ids=ids, vals=vals, seps=seps, qstart=q0, demo=[i for i in range(1, q0)])


def cell_prompts(tok, d, key, rows=range(100, 200), tasks=TASKS):
    """Recipient prompts for a base cell key ('none' or 'pl/X' with X in M, U, D, Q, Z)."""
    if key == 'none':
        ds = qs = ''
        zero = False
    else:
        p, arm = key.split('/')
        a, b = PAIRS[int(p[0])][int(p[1])], PAIRS[int(p[0])][1 - int(p[1])]
        ds, qs = {'M': (a, a), 'U': (a, b), 'D': (a, ''), 'Q': ('', a), 'Z': ('', a)}[arm]
        zero = arm == 'Z'
    return [build(tok, [] if zero else d[t][r]['demos'], d[t][r]['query'], ds, qs) for t in tasks for r in rows]


def cand_ids(tok, d):
    c = [[tok.encode(' ' + w) for w in d['v_past'][r]['candidates']] for r in range(200)]
    assert all(len(x) == 1 for row in c for x in row)
    return np.array([[x[0] for x in row] for row in c])


# ---------------------------------------------------------------- own NeoX forward
def net(hf):
    import torch
    c = hf.config
    assert c.use_parallel_residual and c.hidden_act == 'gelu'
    rp = c.rope_parameters
    H, D = c.num_attention_heads, c.hidden_size
    dh = D // H
    rd = int(dh * rp.get('partial_rotary_factor', 1.0))
    inv = 1.0 / (rp['rope_theta'] ** (torch.arange(0, rd, 2, dtype=torch.int64).float() / rd))
    return dict(hf=hf, L=c.num_hidden_layers, H=H, D=D, dh=dh, rd=rd, inv=inv)


def forward(N, ids, mask=None, rep=None, add=None, full=False):
    """ids [B,T] equal length. mask {layer: bool[B,H,T]} keys blocked for the final row.
    rep {layer: {head: tensor[B,dh]}} replaces the final pre-projection head output.
    add tensor[B,D] added to block L//2 attention output at the final position.
    Returns lp (float64 [B,V]), last-row probs [L,B,H,T], final z [L,B,H,dh], mid hidden [B,T,D], (full probs)."""
    import torch
    m = N['hf'].gpt_neox
    ids = torch.as_tensor(ids)
    B, T = ids.shape
    H, dh, rd = N['H'], N['dh'], N['rd']
    fr = torch.outer(torch.arange(T, dtype=torch.float32), N['inv'])
    emb = torch.cat([fr, fr], -1)
    cs, sn = emb.cos(), emb.sin()
    rot = lambda x: torch.cat([x[..., :rd] * cs + torch.cat([-x[..., rd // 2:rd], x[..., :rd // 2]], -1) * sn, x[..., rd:]], -1)
    causal = torch.full((T, T), float('-inf')).triu(1)
    x = m.embed_in(ids)
    P, Z, PF, mid = [], [], [], None
    with torch.no_grad():
        for l, layer in enumerate(m.layers):
            at = layer.attention
            qkv = at.query_key_value(layer.input_layernorm(x)).view(B, T, H, 3 * dh).transpose(1, 2)
            q, k, v = qkv.chunk(3, -1)
            s = rot(q) @ rot(k).transpose(-1, -2) * dh ** -0.5 + causal
            if mask is not None and l in mask:
                s[:, :, -1, :] = s[:, :, -1, :].masked_fill(torch.as_tensor(mask[l]), float('-inf'))
            p = torch.softmax(s.float(), -1)
            z = p @ v
            if rep is not None and l in rep:
                for h, val in rep[l].items():
                    z[:, h, -1] = val
            P.append(p[:, :, -1])
            Z.append(z[:, :, -1].clone())
            if full:
                PF.append(p)
            o = at.dense(z.transpose(1, 2).reshape(B, T, N['D']))
            if add is not None and l == N['L'] // 2:
                o[:, -1] += add
            x = x + o + layer.mlp(layer.post_attention_layernorm(x))
            if l == N['L'] // 2:
                mid = x.clone()
        lp = torch.log_softmax(N['hf'].get_output_embeddings()(m.final_layer_norm(x[:, -1])).double(), -1)
    return lp, torch.stack(P), torch.stack(Z), mid, PF


def head_vector(N, heads, zmean):
    """sum over heads of W_dense[:, head cols] @ mean z, no bias."""
    import torch
    v = torch.zeros(N['D'], dtype=torch.float64)
    for l, h in heads:
        W = N['hf'].gpt_neox.layers[l].attention.dense.weight.detach().double()
        v += W[:, h * N['dh']:(h + 1) * N['dh']] @ zmean[l][h].double()
    return v


def groups(prompts):
    """Length groups in first-occurrence order, then batches of 16 in item order."""
    by = {}
    for i, pr in enumerate(prompts):
        by.setdefault(len(pr['ids']), []).append(i)
    return [g[j:j + 16] for g in by.values() for j in range(0, len(g), 16)]


def score_heads(N):
    import torch
    rows = np.random.default_rng(0).integers(1000, 20000, (50, 64))
    pre, prv = [], []
    for b in range(5):
        seq = np.concatenate([np.zeros((10, 1), int), rows[10 * b:10 * b + 10], rows[10 * b:10 * b + 10]], 1)
        _, _, _, _, PF = forward(N, torch.as_tensor(seq), full=True)
        j = np.arange(64)
        pre.append(np.stack([p[:, :, 65 + j, 2 + j].double().mean((0, 2)).numpy() for p in PF]))
        prv.append(np.stack([p[:, :, 1 + j, j].double().mean((0, 2)).numpy() for p in PF]))
    return np.mean(pre, 0), np.mean(prv, 0)


def run_cells(N, prompts, cands, mask=None, add=None, rep=None, keep=None):
    """lp over the 4 candidates, plus clean last-row probs, final z and mid hidden when keep is set."""
    import torch
    lp4 = np.zeros((len(prompts), 4))
    P, Zs, mids = {}, {}, {}
    for idx in groups(prompts):
        ids = torch.as_tensor([prompts[i]['ids'] for i in idx])
        mk = None if mask is None else {l: np.stack([mask(i)[l] for i in idx]) for l in mask(idx[0])}
        ad = None if add is None else torch.stack([add(i) for i in idx]).float()
        lp, p, z, mid, _ = forward(N, ids, mk, rep, ad)
        lp4[idx] = np.take_along_axis(lp.numpy(), cands[idx], 1)
        if keep:
            for n, i in enumerate(idx):
                P[i], Zs[i], mids[i] = p[:, n].double().numpy(), z[:, n].double().numpy(), mid[n].double().numpy()
    return lp4, P, Zs, mids


def knock_masks(N, prompts, heads, targets):
    """targets(i) -> key positions to block, same for every listed head."""
    def f(i):
        out = {}
        for l, h in heads:
            out.setdefault(l, np.zeros((N['H'], len(prompts[i]['ids'])), bool))[h, targets(i)] = True
        return out
    return f


def control_pick(att, vals, el, I, pool, perm):
    """P11 steps 2-3 for one row. att float64 [L,H,T]; returns target, removed, cuts in selection order."""
    T = 0.0
    for l, h in I:
        T += float(att[l, h, vals].sum())
    tr = np.array(list(itertools.combinations(el, 3)))
    hs = np.array(pool)[perm]
    row = att[hs[:, 0], hs[:, 1]]                                   # heads in permuted order
    mass = row[:, tr[:, 0]] + row[:, tr[:, 1]] + row[:, tr[:, 2]]   # [head, triple]
    free, S, cuts = np.ones(len(hs), bool), 0.0, []
    for r in (4, 3, 2, 1):
        d = np.where(free[:, None], np.abs(mass - (T - S) / r), np.inf)
        n, t = np.unravel_index(int(np.argmin(d)), d.shape)         # first minimum: head order, then triple order
        S += float(mass[n, t]); free[n] = False
        cuts.append([int(x) for x in (*hs[n], *tr[t])])
    return T, S, cuts


def control_pool(N, I, F, prev):
    return [(l, h) for l in range(N['L']) for h in range(N['H']) if (l, h) not in set(I) | set(F) and prev[l, h] < .2]


def control_masks(N, prompts, I, P, prev, F=()):
    """P11: three cuts in each of four other heads, matched on total removed mass. Returns mask fn, mass_mae, records."""
    pool = control_pool(N, I, F, prev)
    assert len(pool) >= 4, 'control pool'
    rng, rec = np.random.default_rng(307), [None] * len(prompts)
    for idx in groups(prompts):
        for i in idx:
            pr = prompts[i]
            T, S, cuts = control_pick(P[i], pr['vals'], sorted(set(pr['demo']) - set(pr['vals'])), I, pool, rng.permutation(len(pool)))
            rec[i] = dict(target=T, removed=S, cuts=cuts)

    return cut_masks(N, prompts, rec), float(np.mean([abs(e['target'] - e['removed']) for e in rec])), rec


def cut_masks(N, prompts, rec):
    def f(i):
        out = {l: np.zeros((N['H'], len(prompts[i]['ids'])), bool) for l in range(N['L'])}
        for l, h, *ks in rec[i]['cuts']:
            out[l][h, ks] = True
        return out
    return f


def control_verify(att, vals, el, I, pool, cuts, tol=1e-5):
    """P12: replay archived cuts on fresh attention. Returns fresh T, fresh S and None, or the reason a cut is wrong."""
    T, S, left = 0.0, 0.0, list(pool)
    for l, h in I:
        T += float(att[l, h, vals].sum())
    tr = np.array(list(itertools.combinations(el, 3)))
    legal = {tuple(t) for t in tr.tolist()}
    if len(cuts) != 4:
        return T, S, 'number of cuts'
    for r, (l, h, *ks) in zip((4, 3, 2, 1), cuts):
        if (l, h) not in left or tuple(ks) not in legal:
            return T, S, f'illegal cut at r={r}'
        hs = np.array(left)
        row = att[hs[:, 0], hs[:, 1]]
        best = float(np.abs(row[:, tr[:, 0]] + row[:, tr[:, 1]] + row[:, tr[:, 2]] - (T - S) / r).min())
        m = float(att[l, h, ks[0]] + att[l, h, ks[1]] + att[l, h, ks[2]])
        if abs(m - (T - S) / r) > best + tol:
            return T, S, f'not nearest at r={r}'
        S += m
        left.remove((l, h))
    return T, S, None


def fv_scores(N, tok, k):
    import torch
    b = json.load(open(os.path.join(ROOT, 'maintrack/phase1/items_familyB.json')))
    assert list(b) == FTASKS
    L, H = N['L'], N['H']
    zmean = {}
    for t in FTASKS:
        pr = [build(tok, b[t][r]['demos'], b[t][r]['query'], ':', ':') for r in range(8)]
        zs = []
        for idx in groups(pr):
            zs.append(forward(N, torch.as_tensor([pr[i]['ids'] for i in idx]))[2].double().sum(1))
        zmean[t] = sum(zs) / 8
    gain = np.zeros((L, H))
    for ti, t in enumerate(FTASKS):
        nxt = FTASKS[(ti + 1) % 4]
        pr = [build(tok, [(kk, b[nxt][r]['demos'][j][1]) for j, (kk, _) in enumerate(b[t][r]['demos'])],
                    b[t][r]['query'], ':', ':') for r in range(105, 113)]
        gold = [tok.encode(' ' + b[t][r]['candidates'][b[t][r]['answer']])[0] for r in range(105, 113)]
        for idx in groups(pr):
            ids = torch.as_tensor([pr[i]['ids'] for i in idx])
            g = torch.as_tensor([gold[i] for i in idx])
            base = forward(N, ids)[0].exp()[torch.arange(len(idx)), g]
            for l in range(L):
                for h in range(H):
                    rep = {l: {h: zmean[t][l, h].float().expand(len(idx), -1)}}
                    gain[l, h] += float((forward(N, ids, rep=rep)[0].exp()[torch.arange(len(idx)), g] - base).sum())
    return gain / 32


def repo(run):
    if run == '1.4b':
        return 'EleutherAI/pythia-1.4b'
    size, s = run.split('-s')
    return f'EleutherAI/pythia-{size}-seed{s}'


def fresh(size):
    registered()
    runs = RUNS.get(size, ['1.4b'] if size == '1.4b' else None)
    run = runs[int(hashlib.sha256(size.encode()).hexdigest()[:8], 16) % len(runs)]
    a = json.load(open(os.path.join(RESULTS, f'{run}-t{EARLY}.json')))
    validate(a, run, EARLY)
    assert a['repo'] == repo(run), (a['repo'], run)
    inv = json.load(open(INVENTORY))
    check_inventory(inv)
    weight_check(a, inv)
    return fresh_model(a, run)


def local_weights(a):
    """Hash the cached single-file weights of the archived commit."""
    from huggingface_hub import hf_hub_download
    f = hf_hub_download(a['repo'], a['weight_file'], revision=a['revision'])
    h = hashlib.sha256()
    with open(f, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 24), b''):
            h.update(b)
    assert h.hexdigest() == a['weight_oid'], (a['run'], 'local weights differ from archived oid')


def fresh_model(a, run):
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    local_weights(a)
    torch.set_grad_enabled(False)
    hf = GPTNeoXForCausalLM.from_pretrained(a['repo'], revision=a['revision'], torch_dtype=torch.float32,
                                            use_safetensors=a['weight_file'] == 'model.safetensors',
                                            attn_implementation='eager').eval()
    tok, errs = AutoTokenizer.from_pretrained('EleutherAI/pythia-410m'), {}
    fails = fresh_core(net(hf), tok, a, run, errs=errs)
    worst = {}
    for name, (e, tol) in errs.items():
        g = name.split('/')[0]
        if g not in worst or not e <= worst[g]['max_error']:
            worst[g] = {'max_error': e, 'tolerance': tol, 'at': name}
    print(json.dumps({'run': run, 'step': a['step'], 'checks': len(errs), 'worst': worst, 'failures': fails[:200], 'n_failures': len(fails)}, indent=1))
    return fails


REHEARSAL = ('maintrack/r3/dev/410m-s0-t4000-full.json', '5cdae72ae32991f0321067b4ae0fb4d9367b3f4eb8b595679cad5f49cd36fa81')


def rehearse(check_only=False):
    """V3: the P12 pass on one pinned dev archive. Cannot be pointed at a held-out run. Needs Luke's approval to load the model."""
    path = os.path.join(ROOT, REHEARSAL[0])
    assert hashlib.sha256(open(path, 'rb').read()).hexdigest() == REHEARSAL[1], 'not the pinned dev archive'
    a = json.load(open(path))
    assert (a['run'], a['step'], a['repo']) == ('410m-s0', EARLY, 'EleutherAI/pythia-410m')
    validate(a, '410m-s0', EARLY)
    inv = json.load(open(INVENTORY))
    check_inventory(inv)
    weight_check(a, inv)
    if check_only:
        local_weights(a)
        print('rehearsal inputs OK; model not loaded')
        return []
    return fresh_model(a, '410m-s0')


def fresh_core(N, tok, a, run, k=K, errs=None):
    import torch
    d = items()
    cands = cand_ids(tok, d)
    c400 = np.concatenate([cands[100:200]] * 4)
    fails = []

    def close(name, x, y, tol):
        e = float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float))))  # NaN stays NaN and fails
        if errs is not None:
            errs[name] = (e, tol)
        if not e <= tol:
            fails.append((name, e))
    pre, prv = score_heads(N)
    close('scores/prefix', pre, a['scores'][0], 1e-5)
    close('scores/previous', prv, a['scores'][1], 1e-5)
    fv = None
    if run == '1.4b':
        fv = fv_scores(N, tok, k)
        close('fv', fv, a['fv'], 1e-5)
    I, R, F = head_sets(pre, prv, k, fv)
    for name, mine in [('induction', I), ('random', R)] + ([('function', F)] if fv is not None else []):
        if [tuple(x) for x in a[name]] != mine:
            fails.append((name, mine))
    sub = [t * 100 + o for t in range(4) for o in OFFSETS]

    def cmp(key, lp, rows):
        ref = np.asarray(a['cells'][key]['lp'], float)[rows]
        close(f'cells/{key}', lp[rows], ref, .005)
        bad = [int(r) for r, x, y in zip(rows, wins(lp[rows]), wins(ref)) if x != y]
        if bad:
            fails.append((f'labels/{key}', bad))
    for key in ['none'] + [f'{p}/{x}' for p in PREFIXES for x in BASE_ARMS]:
        pr = cell_prompts(tok, d, key)
        full = key.endswith('/M') or key.endswith('/U')  # cos and control masks need every row
        lp, P, _, mids = run_cells(N, pr if full else [pr[i] for i in sub], c400 if full else c400[sub], keep=full)
        if not full:
            lp = _scatter(lp, sub)
        cmp(key, lp, sub)
        if full:
            cs = [np.mean([np.dot(mids[i][-1], mids[i][s]) / np.linalg.norm(mids[i][-1]) / np.linalg.norm(mids[i][s])
                           for s in pr[i]['seps']]) for i in range(len(pr))]
            close(f'cos/{key}', np.mean(cs), np.mean(a['cells'][key]['cos']), 1e-5)
        if key.split('/')[0] in CORE and key.split('/')[-1] in ('M', 'U'):
            fresh_interventions(N, tok, d, a, key, pr, P, I, R, F, cands, c400, sub, close, cmp, fails, prv)
    return fails


def _scatter(lp, sub):
    out = np.full((400, 4), np.nan)
    out[sub] = lp
    return out


def donor_vectors(N, tok, d, p, I, R, cands):
    """Per task: matched-donor I vector, random heads on the same donors, I on mismatched donors (R-H), equal norms."""
    import torch
    z = {}
    for x in 'MU':  # M = AA donors, U = AB donors (demos first), train rows
        Zd = run_cells(N, cell_prompts(tok, d, f'{p}/{x}', rows=range(100)), np.concatenate([cands[:100]] * 4), keep=True)[2]
        z[x] = {t: torch.as_tensor(np.mean([Zd[i] for i in range(ti * 100, ti * 100 + 100)], 0)) for ti, t in enumerate(TASKS)}
    vec = {}
    for t in TASKS:
        vi, vr, vu = head_vector(N, I, z['M'][t]), head_vector(N, R, z['M'][t]), head_vector(N, I, z['U'][t])
        assert all(_finite_pos(float(v.norm())) for v in (vi, vr, vu)), 'zero or nonfinite norm'
        vec[t] = (vi, vr * vi.norm() / vr.norm(), vu * vi.norm() / vu.norm())
    return vec


def fresh_interventions(N, tok, d, a, key, pr, P, I, R, F, cands, c400, sub, close, cmp, fails, prv):
    import torch
    p, arm = key.split('/')
    S = [pr[i] for i in sub]
    sel = lambda f: (lambda j: f(sub[j]))
    for tag, heads in [('I', I), ('A', [(l, h) for l in range(N['L']) for h in range(N['H'])])] + ([('F', F)] if F else []):
        lp = run_cells(N, S, c400[sub], mask=sel(knock_masks(N, pr, heads, lambda i: pr[i]['vals'])))[0]
        cmp(f'{p}/{arm}{tag}', _scatter(lp, sub), sub)
    ref, pool, T, S_, bad = a['cells'][f'{p}/{arm}C'], control_pool(N, I, F, prv), [], [], []
    for i, e in enumerate(ref['control']):
        t, r_, why = control_verify(P[i], pr[i]['vals'], sorted(set(pr[i]['demo']) - set(pr[i]['vals'])), I, pool, e['cuts'])
        T.append(t); S_.append(r_)
        if why:
            bad.append((i, why))
    if bad:
        fails.append((f'cuts/{p}/{arm}C', bad))
    else:  # validated archived cuts are the ones applied
        close(f'target/{p}/{arm}C', T, [e['target'] for e in ref['control']], 1e-5)
        close(f'removed/{p}/{arm}C', S_, [e['removed'] for e in ref['control']], 1e-5)
        close(f'mass/{p}/{arm}C', np.mean(np.abs(np.subtract(T, S_))), ref['mass_mae'], 1e-5)
        cmp(f'{p}/{arm}C', _scatter(run_cells(N, S, c400[sub], mask=sel(cut_masks(N, pr, ref['control'])))[0], sub), sub)
    if arm != 'U':
        return
    allh = [(l, h) for l in range(N['L']) for h in range(N['H'])]
    keep = lambda i: [0] + list(range(pr[i]['qstart'], len(pr[i]['ids'])))
    blk = knock_masks(N, pr, allh, lambda i: sorted(set(range(len(pr[i]['ids']))) - set(keep(i))))
    cmp(f'{p}/block', _scatter(run_cells(N, S, c400[sub], mask=sel(blk))[0], sub), sub)
    vec = donor_vectors(N, tok, d, p, I, R, cands)
    for t in TASKS:
        for j, name in enumerate(['I', 'random', 'donor_u']):
            close(f'vectors/{p}/{t}/{name}', vec[t][j].numpy(), a['vectors'][p + '/'][t][j], 1e-5)
    task_of = lambda i: TASKS[i // 100]
    for name, j in [('rescue', 0), ('random', 1), ('donor_u', 2)]:
        cmp(f'{p}/{name}', _scatter(run_cells(N, S, c400[sub], add=sel(lambda i: vec[task_of(i)][j]))[0], sub), sub)
    past = vec['v_past'][0].norm()
    S5 = [pr[o] for o in OFFSETS]
    for name, j in [('swap', 0), ('swap_random', 1)]:
        v = vec['v_ger'][j] * past / vec['v_ger'][j].norm()
        lp = np.full((100, 4), np.nan)
        lp[OFFSETS] = run_cells(N, S5, cands[[100 + o for o in OFFSETS]], add=lambda i: v)[0]
        cmp(f'{p}/{name}', lp, OFFSETS)


# ---------------------------------------------------------------- registration
PINNED = ['maintrack/r3/' + x for x in ('R3_PLAN.md', 'score.py', 'tests.py', 'verify_r3_claude2b.py', 'weight_inventory.py', 'weight_oids.json')] + [
    'stage0/items_icl.json', 'maintrack/phase1/items_familyB.json']
COMMIT = re.compile(r'^registered: https://github\.com/lukeli170/pythia-format-prereg/commit/[0-9a-f]{40}(?: .*)?$')


def registered(root=ROOT):
    """Refuse held-out work unless the plan is final, every manifest pin matches the disk and the commit URL is recorded."""
    plan = open(os.path.join(root, 'maintrack/r3/R3_PLAN.md')).read()
    assert FROZEN_SCOPE in SCOPES, 'scope not pinned'
    assert not re.search('unregistered|draft', '\n'.join(plan.split('\n')[:4]), re.I), 'plan header still says draft or unregistered'
    for phrase in [f'k={K}', 'default_rng(302)', 'default_rng(307)', 'floor(L/2)', f'step {EARLY}', f'{MASS}', FROZEN_SCOPE]:
        assert phrase in plan, phrase
    man = os.path.join(root, 'maintrack/r3/R3.sha256')
    assert os.path.exists(man), 'no R3.sha256'
    pins, urls = {}, 0
    for line in open(man).read().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        if line.startswith('registered:'):
            assert COMMIT.match(line), 'registration URL'
            urls += 1
            continue
        m = re.fullmatch(r'([0-9a-f]{64})  (\S+)', line)
        assert m and m[2] not in pins and not os.path.isabs(m[2]) and '..' not in m[2].split('/'), ('manifest line', line)
        pins[m[2]] = m[1]
    assert urls == 1, 'exactly one registration URL is required'
    assert set(PINNED) <= set(pins), ('unpinned', sorted(set(PINNED) - set(pins)))
    for who in ('claude2b', 'claude3'):
        assert any(re.fullmatch(rf'maintrack/r3/forecast_r3_{who}\w*\.md', p) for p in pins), ('no pinned forecast', who)
    for p, want in pins.items():
        assert hashlib.sha256(open(os.path.join(root, p), 'rb').read()).hexdigest() == want, ('pin differs from disk', p)


# ---------------------------------------------------------------- self-test
@functools.lru_cache(None)
def synth_control():
    """Legal control records with |T-S| = .01 on every row, in heads no synthetic archive uses for I."""
    return {k: [dict(target=.5, removed=.49, cuts=[[0, h] + sorted(ok)[:3] for h in range(4)]) for ok in rows]
            for k, rows in allowed_keys().items()}


def synth_archive(rng, run, eff, large=False):
    """Random archive whose per-seed effects are planted through which candidate wins."""
    g, g400 = golds(items())
    L, H = (24, 16) if large else (12, 12)
    pre = rng.uniform(0, .09, (L, H)); prv = rng.uniform(0, .19, (L, H))
    for n, (l, h) in enumerate([(5, 1), (6, 2), (7, 3), (8, 4)]):
        pre[l, h] = .5 + .1 * n
    fv = rng.uniform(0, 1, (L, H)) if large else None
    I, R, F = head_sets(pre, prv, K, fv)

    def lp_for(acc, gold):
        n = len(gold)
        lp = rng.normal(0, 1, (n, 4)) - 5
        hit = rng.permutation(n) < round(acc * n)  # exact accuracy, so planted contrasts are exact
        lp[np.arange(n), gold] = np.where(hit, 0.0, -20.0)
        return lp.tolist()
    base = {'M': .8, 'U': .5, 'D': .6, 'Q': .5, 'Z': .3}
    acc = {'MI': .5 if eff else .8, 'UI': .5, 'MA': .3, 'UA': .3, 'MC': .8, 'UC': .5,
           'block': .6 if eff else .5, 'rescue': .8 if eff else .5, 'random': .5, 'donor_u': .5, 'swap': .5, 'swap_random': .5}
    cells = {'none': {'lp': lp_for(.2, g400)}}
    for p in PREFIXES:
        for x in BASE_ARMS:
            cells[f'{p}/{x}'] = {'lp': lp_for(base[x] if (p in CORE or x != 'M') else .7, g400)}
        cells[f'{p}/M']['cos'] = .5 + (.1 if eff else 0) * (int(p[0]) < 2); cells[f'{p}/U']['cos'] = .5
    for p in CORE:
        for x in CORE_ARMS + (['MF', 'UF'] if large else []):
            if x in ('swap', 'swap_random'):
                gold = g['v_ger'] if (x == 'swap' and eff) else g['v_past']
                cells[f'{p}/{x}'] = {'lp': lp_for(.6, gold)}
            else:
                cells[f'{p}/{x}'] = {'lp': lp_for(acc.get(x, .5), g400)}
        for x in 'MU':
            cells[f'{p}/{x}C'].update(mass_mae=.01, control=synth_control()[f'{p}/{x}'])
    v = rng.normal(0, 1, WIDTH.get(run.split('-')[0], 8)).round(3)
    return dict(run=run, step=EARLY, revision='x', block=L // 2, scores=[pre.tolist(), prv.tolist()], fv=None if fv is None else fv.tolist(),
                induction=I, random=R, function=F if large else None,
                vectors={p + '/': {t: [v.tolist()] * 3 for t in TASKS} for p in CORE}, cells=cells)


def dev_file(path, a):
    json.dump(a, open(path, 'w'))
    return dev(path)


def selftest():
    import torch
    from transformers import AutoTokenizer, GPTNeoXConfig, GPTNeoXForCausalLM
    global INVENTORY
    INVENTORY = os.devnull + '/none'  # synthetic archives never meet the real inventory
    torch.set_grad_enabled(False)
    assert sign_p([1] * 8) == 1 / 256 and sign_p([1] * 7 + [0]) == 9 / 256 and abs(sign_p([1] * 8 + [-1]) - 10 / 512) < 1e-15
    assert sign_p([1e-13] * 9) == 1.0  # rounded to zero: fails
    assert spearman([1, 2, 3, 4], [1, 1, 1, 1]) == 0 and abs(spearman([1, 2, 3, 4], [1, 3, 2, 4]) - .8) < 1e-12
    assert list(ranks([3, 1, 3, 2])) == [3.5, 1, 3.5, 2]
    assert list(wins([[0, 0, -1, -1], [0, 1, 1, -1], [0, 2, 1, -1]])) == [-1, -1, 1]
    assert abs(entropy4([[0, 0, 0, 0]]) - math.log(4)) < 1e-12
    # P12 draws
    pick = lambda s, r: r[int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) % len(r)]
    assert pick('160m', RUNS['160m']) == '160m-s9' and pick('410m', RUNS['410m']) == '410m-s1'
    # inputs and prompts
    d = items()
    tok = AutoTokenizer.from_pretrained('EleutherAI/pythia-410m')
    cand_ids(tok, d)
    for key in ['none'] + [f'{p}/{x}' for p in PREFIXES for x in BASE_ARMS]:
        pr = cell_prompts(tok, d, key)
        assert len(pr) == 400
        if key.split('/')[-1] in ('M', 'U', 'D'):
            assert all(len(x['seps']) == 3 and len(x['vals']) == 3 for x in pr)
    assert len(cell_keys(False)) == 89 and len(cell_keys(True)) == 97
    # decisions on planted vs null synthetic sets
    for eff in (True, False):
        rng = np.random.default_rng(1 + eff)
        S = {size: [seed_values(synth_archive(rng, run, eff), golds(d)) for run in RUNS[size]] for size in RUNS}
        for size in RUNS:  # also through validate
            validate(synth_archive(np.random.default_rng(9), RUNS[size][0], eff), RUNS[size][0], EARLY)
        out = decide(S, 'both sizes')
        assert out['reject']['entry']
        if eff:
            assert out['reject']['knockout'] and out['reject']['rescue'] and out['reject']['form_specific'], out['raw_p']
            assert out['claim'] == 'partial recovery with some form-specific information'
        else:
            assert not out['reject']['knockout'] and not out['reject']['rescue'] and not out['reject']['form_specific']
            assert out['claim'] == 'none'
    validate(synth_archive(np.random.default_rng(3), '1.4b', True, large=True), '1.4b', EARLY)
    import tempfile
    tmp = tempfile.mkdtemp(prefix='r3dev-')
    full = synth_archive(np.random.default_rng(4), '410m-s0', True)
    full.update(seconds=1.5, torch='x', weight_file='model.safetensors', weight_oid='ab' * 32)
    scr = {k: v for k, v in full.items() if k not in ('cells', 'vectors')}
    rows = [t * 100 + o for t in range(4) for o in OFFSETS]
    scr['vectors'] = {}
    scr['cells'] = {f'{p}/{x}': dict(full['cells'][f'{p}/{x}']) for p in CORE for x in 'MUZ'}
    for c in scr['cells'].values():
        c['single_lp'] = [list(c['lp'][r]) for r in rows]
    sp, fp = os.path.join(tmp, 'screen.json'), os.path.join(tmp, 'full.json')
    json.dump(scr, open(sp, 'w'))
    o = dev(sp)
    assert o['technical_fail'] == [] and o['dev_pass'] and not o['original_dev_pass'] and o['step_ok'] and o['pair_count_diff'] == [240, 240] and o['eps_rule'] == .04, o
    full.update(screen_sha=o['screen_sha256'], epsilon=o['eps_rule'], clean_mass_audit={f'{p}/{x}C': .01 for p in CORE for x in 'MU'})
    json.dump(full, open(fp, 'w'))
    b = dev_full(fp, sp)
    assert b['technical_fail'] == [] and not b['weak_vectors'] and 'S6_scope' not in b, b['technical_fail']
    assert abs(b['contrasts']['recovery_share'] - 1) < 1e-9 and set(b['per_form']['accuracy']['00/swap']) == {'v_past'}
    for wrong in (None, {'00/MC': .01}, {f'{p}/{x}C': .011 for p in CORE for x in 'MU'}):
        json.dump(dict(full, clean_mass_audit=wrong), open(fp, 'w'))
        assert 'clean_mass_audit' in dev_full(fp, sp)['technical_fail']
    json.dump(full, open(fp, 'w'))
    s6 = synth_archive(np.random.default_rng(8), '160m-s1', True)
    s6.update(seconds=2.5, torch='x', weight_file='pytorch_model.bin', weight_oid='cd' * 32, repo='r')
    sc6 = {k: v for k, v in s6.items() if k not in ('cells', 'vectors')}
    sc6.update(vectors={}, cells={k: dict(full_c, single_lp=[full_c['lp'][q] for q in rows]) for k, full_c in s6['cells'].items()
                                  if k[:2] in CORE and k[3:] in ('M', 'U', 'Z')})
    p6, q6 = os.path.join(tmp, 's160.json'), os.path.join(tmp, 'f160.json')
    s6.update(screen_sha=dev_file(p6, sc6)['screen_sha256'], epsilon=.04, clean_mass_audit={f'{p}/{x}C': .01 for p in CORE for x in 'MU'})

    def run6(**k):
        json.dump(dict(s6, **k), open(q6, 'w'))
        return dev_full(q6, p6)
    o = run6()
    assert o['technical_fail'] == [] and o['S6_scope'] == 'both sizes' and len(o['six']) == 6, o['technical_fail']
    flat = dict(s6['cells'], **{f'{p}/donor_u': s6['cells'][f'{p}/rescue'] for p in CORE})
    assert run6(cells=flat)['S6_scope'] == '410M only'
    stop = dict(status='mass_stop', cells={}, vectors={}, clean_mass_audit=dict(s6['clean_mass_audit'], **{'10/MC': .1201}))
    o = run6(**stop)
    assert o['technical_fail'] == [] and o['S6_scope'] == '410M only' and 'six' not in o
    for wrong in (dict(stop, clean_mass_audit=s6['clean_mass_audit']), dict(stop, cells=s6['cells']), dict(stop, seconds=0), dict(stop, induction=[]),
                  dict(epsilon=.039), dict(screen_sha='0'), dict(clean_mass_audit=stop['clean_mass_audit']), dict(status='partial'),
                  dict(vectors={p: {t: [w[:8] for w in vs] for t, vs in q.items()} for p, q in s6['vectors'].items()})):
        o = run6(**wrong)
        assert o['technical_fail'] and o['S6_scope'] is None, wrong.keys()
    small = dev_file(p6, sc6)
    assert small['dev_pass'] and not small['original_dev_pass'] and not {'entropy', 'pair_delta', 'eps_rule', 'per_form'} & set(small)
    weak = dev_file(sp, dict(scr, scores=[(np.asarray(scr['scores'][0]) * .4).tolist(), scr['scores'][1]]))
    assert not weak['dev_pass'] and weak['eps_rule'] is None
    scr['cells']['00/M']['single_lp'][0][0] += .01  # batch/single disagreement is caught
    json.dump(scr, open(sp, 'w'))
    assert any('batch/single' in f for f in dev(sp)['technical_fail'])
    inv = {'r': {'step4000': {'revision': 'v', 'weights': {'model.safetensors': 'o1', 'pytorch_model.bin': 'o2'}},
                 'step64000': {'revision': 'w', 'weights': {'model.safetensors': 'o3'}}}}
    ok = dict(repo='r', step=4000, revision='v', weight_file='model.safetensors', weight_oid='o1', run='t')
    weight_check(ok, inv)
    for bad in [dict(ok, weight_file='pytorch_model.bin', weight_oid='o2'), dict(ok, weight_oid='o3'), dict(ok, revision='w')]:
        try:
            weight_check(bad, inv); raise RuntimeError('weight_check missed %s' % bad)
        except AssertionError:
            pass
    inv['r']['step64000']['weights']['model.safetensors'] = 'o1'  # stale shared file
    try:
        weight_check(ok, inv); raise RuntimeError('shared oid missed')
    except AssertionError:
        pass
    assert layers(dict(induction=[[5, 1], [8, 4]], random=[[9, 0], [9, 1]], block=6)) == dict(
        block=6, induction=[5, 8], induction_above_block=[8], random=[9, 9], random_above_block=[9, 9])
    # v1.2 decision rules on planted seed values
    base = dict(delta=[.2, .2, 0, 0], M=.7, U=.5, MI=.5, UI=.3, MA=.5, UA=.3, without_base=None, MC=.65, rescue=.7, random=.5, donor_u=.5,
                block=.6, switch=[.1] * 4, form_specific=.05, past_rate=None, M_answer_mass=3., U_answer_mass=.3, answer_mass_by_arm=None, mediator=1.0, prior=1.0, mass=.01)
    D = lambda **k: decide({z: [dict(base, **k)] * len(RUNS[z]) for z in RUNS}, 'both sizes')
    o = D(UI=.4)
    assert o['reject']['knockout'] and o['descriptive']['410m']['recovery_share_defined'] == 9
    assert not D()['reject']['knockout']  # S2: equal losses on M and U no longer pass
    base['UI'] = .4
    o = D()
    assert o['reject']['knockout'] and o['equivalence_p'] <= .05 and o['may_say_consistent_with_mismatch_level']
    assert set(o['adj_p']) == {'entry', 'knockout', 'rescue', 'form_specific'} and o['descriptive']['160m']['mediator_median'] == 1
    assert all(abs(x['loss_difference'] - .1) < 1e-12 for x in o['descriptive']['160m']['contrasts'])
    # S4: any positive recovery passes, share reported; undefined when there is no gap
    o = D(rescue=.52)
    assert o['reject']['rescue'] and abs(o['descriptive']['160m']['recovery_share_median'] - .1) < 1e-9
    assert not D(rescue=.5, random=.4, donor_u=.4)['reject']['rescue']
    assert D(M=.5, MI=.3)['descriptive']['160m']['recovery_share_median'] is None
    o = D(MI=.6, UI=.45)  # R-A: failed equivalence no longer blocks the knockout, but licenses no "mismatch level" wording
    assert o['reject']['knockout'] and o['equivalence_unresolved'] and not o['may_say_consistent_with_mismatch_level']
    o = D(donor_u=.7)  # R-H: no donor advantage means no rescue
    assert not o['reject']['rescue'] and o['claim'] == 'dependence'
    assert not D(MC=.5)['reject']['knockout'] and D(form_specific=0)['claim'] == 'partial recovery'
    assert D(switch=[-1] * 4)['claim'].endswith('form-specific information')  # the failed switch is descriptive
    # archive-level control and vector checks catch bad records
    import copy
    a0 = synth_archive(np.random.default_rng(5), '160m-s2', True)
    c0 = a0['cells']['00/MC']['control']
    ok = allowed_keys()['00/M'][0]
    val = next(x for x in range(1, max(ok)) if x not in ok)
    I0 = list(a0['induction'][0])
    for cuts in ([I0 + c0[0]['cuts'][0][2:]] + c0[0]['cuts'][1:], [c0[0]['cuts'][1]] + c0[0]['cuts'][1:],
                 [[0, 0] + sorted([val] + sorted(ok)[:2])] + c0[0]['cuts'][1:], c0[0]['cuts'][:3]):
        b1 = dict(a0, cells=dict(a0['cells'], **{'00/MC': dict(a0['cells']['00/MC'], control=[dict(c0[0], cuts=cuts)] + c0[1:])}))
        try:
            check_control(b1); raise RuntimeError('bad control missed %s' % cuts)
        except AssertionError:
            pass
    try:
        check_control(dict(a0, cells=dict(a0['cells'], **{'00/MC': dict(a0['cells']['00/MC'], mass_mae=.02)}))); raise RuntimeError('mass_mae missed')
    except AssertionError:
        pass
    assert norms_ok([[3, 4], [5, 0], [0, 5]]) and not norms_ok([[3, 4], [5, 0], [0, 5.001]]) and not norms_ok([[0, 0]] * 3) and not norms_ok([[3, 4]] * 2)
    # P11 greedy against a plain-loop reference, with coarse values so ties occur
    rg = np.random.default_rng(11)
    for n in range(60):
        att = rg.integers(0, 5, (3, 4, 9)) / 16
        Ih, pool = [(0, 1), (2, 3)], [(l, h) for l in range(3) for h in range(4) if (l, h) not in [(0, 1), (2, 3)]]
        perm, el, vals = rg.permutation(len(pool)), [1, 2, 4, 5, 7], [3, 6, 8]
        T = sum(sum(att[l, h, v] for v in vals) for l, h in Ih)
        left, got_s, want = [pool[q] for q in perm], 0.0, []
        for r_ in (4, 3, 2, 1):
            best = None
            for l, h in left:
                for t in itertools.combinations(el, 3):
                    e = abs(att[l, h, t[0]] + att[l, h, t[1]] + att[l, h, t[2]] - (T - got_s) / r_)
                    if best is None or e < best[0]:
                        best = (e, l, h, t)
            _, l, h, t = best
            got_s += att[l, h, t[0]] + att[l, h, t[1]] + att[l, h, t[2]]; left.remove((l, h)); want.append([l, h, *t])
        assert control_pick(att, vals, el, Ih, pool, perm) == (T, got_s, want), n
        # P12: the exact picks, and picks made under another tie order, both replay cleanly; a worse cut does not
        assert control_verify(att, vals, el, Ih, pool, want) == (T, got_s, None)
        assert control_verify(att, vals, el, Ih, pool, control_pick(att, vals, el, Ih, pool, perm[::-1])[2])[2] is None
        m1 = {(l, h, *t): abs(att[l, h, list(t)].sum() - T / 4) for l, h in pool for t in itertools.combinations(el, 3)}
        far = max(m1, key=m1.get)
        assert m1[far] > min(m1.values()) + 1e-5 and control_verify(att, vals, el, Ih, pool, [list(far)] + want[1:])[2] == 'not nearest at r=4'
        assert 'illegal' in control_verify(att, vals, el, Ih, pool, [want[0]] * 4)[2]
    # V1: a nonfinite number anywhere in an archive is refused, not scored as wrong
    def refused(what, **k):
        try:
            validate(dict(a0, **k), '160m-s2', EARLY)
        except AssertionError:
            return
        raise RuntimeError('nonfinite accepted: ' + what)
    validate(a0, '160m-s2', EARLY)
    nan, C = float('nan'), a0['cells']
    for key in ('none', '30/D', '00/MI', '00/swap'):
        for bad in (nan, float('inf')):
            refused(key, cells=dict(C, **{key: dict(C[key], lp=[[bad, 0, 0, 0]] + C[key]['lp'][1:])}))
    refused('cos', cells=dict(C, **{'20/U': dict(C['20/U'], cos=nan)}))
    refused('mass', cells=dict(C, **{'00/MC': dict(C['00/MC'], mass_mae=nan)}))
    refused('target', cells=dict(C, **{'00/MC': dict(C['00/MC'], control=[dict(c0[0], target=nan)] + c0[1:])}))
    refused('scores', scores=[a0['scores'][0], [[nan] + a0['scores'][1][0][1:]] + a0['scores'][1][1:]])
    # V2: registration gate on a mock tree
    import tempfile
    root = tempfile.mkdtemp(prefix='r3reg-')
    head = '# R3\n\n**Final. Registered.**\n\n'
    body = f'k={K} default_rng(302) default_rng(307) floor(L/2) step {EARLY} {MASS} {FROZEN_SCOPE} earlier draft'
    tree = {p: p for p in PINNED + ['maintrack/r3/forecast_r3_claude2b.md', 'maintrack/r3/forecast_r3_claude3.md']}
    tree['maintrack/r3/R3_PLAN.md'] = head + body
    url = 'registered: https://github.com/lukeli170/pythia-format-prereg/commit/' + 'a' * 40

    def gate(files=tree, drop=(), url=url, extra='', **disk):
        for p, x in files.items():
            os.makedirs(os.path.dirname(os.path.join(root, p)), exist_ok=True)
            open(os.path.join(root, p), 'w').write(x)
        man = [f"{hashlib.sha256(x.encode()).hexdigest()}  {p}" for p, x in files.items() if p not in drop]
        open(os.path.join(root, 'maintrack/r3/R3.sha256'), 'w').write('\n'.join(['# R3 manifest'] + man + [url, extra]))
        for p, x in disk.get('after', {}).items():
            open(os.path.join(root, p), 'w').write(x)
        try:
            registered(root)
            return True
        except AssertionError:
            return False
    assert gate() and gate(url=url + ' (pushed 2026-12-22)')
    assert not any(gate(drop=(p,)) for p in tree) and not any(gate(after={p: 'edited'}) for p in tree)
    assert not gate(url='') and not gate(url=url[:-1]) and not gate(url=url.replace('lukeli170', 'other')) and not gate(extra=url)
    assert not gate(extra='junk') and not gate(extra='a' * 64 + '  ../x')
    for h in ('**Unregistered.**', '**Referee draft.**'):
        assert not gate(dict(tree, **{'maintrack/r3/R3_PLAN.md': '# R3\n\n' + h + '\n\n' + body}))
    assert not gate(dict(tree, **{'maintrack/r3/R3_PLAN.md': head + body.replace(FROZEN_SCOPE, '')}))
    # inventory coverage
    names = ['main', 'step0'] + [f'step{2 ** k}' for k in range(10)] + [f'step{1000 * k}' for k in range(1, 144)]
    sha = lambda x, n: hashlib.sha256(x.encode()).hexdigest()[:n]
    full_inv = {rp: {b: {'revision': sha(rp + b, 40), 'weights': {'pytorch_model.bin': sha(b + rp, 64)}} for b in names}
                for rp in [repo(x) for x in RUNS['160m'] + RUNS['410m'] + ['160m-s1', '1.4b']] + ['EleutherAI/pythia-410m']}
    for (rp, b), c in NO_WEIGHTS.items():
        full_inv[rp][b] = {'revision': c, 'weights': {}}
    check_inventory(full_inv)
    for rp, b, e in [('EleutherAI/pythia-1.4b', 'step5000', None), ('EleutherAI/pythia-410m', 'main', {'revision': 'a' * 40, 'weights': {}}),
                     ('EleutherAI/pythia-160m-seed6', 'step115400', {'revision': 'a' * 40, 'weights': {}})]:
        bad = copy.deepcopy(full_inv)
        if e is None:
            del bad[rp][b]
        else:
            bad[rp][b] = e
        try:
            check_inventory(bad); raise RuntimeError('inventory gap missed %s' % b)
        except AssertionError:
            pass
    # S1: an invalid seed fails MC>MI only; 410M tolerates one failure of nine, 160M one of eight
    def bad_mass(size, n, m=.1201):
        T = {z: [dict(base) for _ in RUNS[z]] for z in RUNS}
        for q in T[size][:n]:
            q['mass'] = m
        return decide(T, 'both sizes')
    assert all(bad_mass(z, 1)['reject']['knockout'] and not bad_mass(z, 2)['reject']['knockout'] for z in RUNS)
    assert bad_mass('160m', 8, .12)['raw_p']['knockout'] == 1 / 256
    o = bad_mass('410m', 2)
    assert o['per_size']['knockout']['410m'] == [1 / 512, 1 / 512, 46 / 512] and o['mass']['410m'][0]['valid'] is False
    # S3: a failed stage stops later ones; misdirection depends on entry only
    assert not o['reject']['rescue'] and not o['reject']['form_specific'] and o['reject']['misdirection'] and o['claim'] == 'none'
    assert o['adj_p']['form_specific'] == o['raw_p']['knockout'] > o['raw_p']['form_specific']
    o = D(delta=[.2, 0, 0, 0])
    assert not any(o['reject'].values()) and o['claim'] == 'none'
    assert not D(donor_u=.7)['reject']['form_specific']
    # S6: scope changes every test from entry onward; 160M signs never enter under 410M only
    zero = dict(base, delta=[0, 0, 0, 0], M=.5, MI=.6, rescue=.4, form_specific=-1, block=.1, mass=.5)
    T = {'160m': [zero] * 8, '410m': [base] * 8 + [zero]}
    o, q = decide(T, '410M only'), decide(T, 'both sizes')
    assert all(o['reject'].values()) and set(o['raw_p'].values()) == {10 / 512} and not any(q['reject'].values())
    assert set(o['per_size']['entry']) == {'410m'} and set(o['descriptive']) == {'160m', '410m'} and o['equivalence_p'] == 10 / 512
    T['410m'] = [base] * 7 + [zero] * 2
    assert not any(decide(T, '410M only')['reject'].values())
    assert scope_rule(.12, [.1] * 6) == 'both sizes' and scope_rule(.1200001) == '410M only' and scope_rule(.5, [.1] * 6) == '410M only'
    for n in range(6):
        for x in (0.0, 1e-13, -.01):
            assert scope_rule(.01, [.1] * n + [x] + [.1] * (5 - n)) == '410M only'
    for args in ((.01,), (.01, [.1] * 5), (.01, [.1] * 5 + [float('nan')])):
        try:
            scope_rule(*args); raise RuntimeError('scope from incomplete data')
        except AssertionError:
            pass
    # forward pass: own NeoX equals HF on a tiny random model
    torch.manual_seed(0)
    cfg = GPTNeoXConfig(vocab_size=50304, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                        intermediate_size=256, rotary_pct=.25, max_position_embeddings=256)
    hf = GPTNeoXForCausalLM(cfg).eval()
    hf.config._attn_implementation = 'eager'
    N = net(hf)
    pr = cell_prompts(tok, d, '00/M')[:8]
    ids = torch.as_tensor([pr[0]['ids']])
    ref = torch.log_softmax(hf(ids).logits[:, -1].double(), -1)
    lp, P, Z, mid, _ = forward(N, ids)
    assert float((lp - ref).abs().max()) < 1e-4, float((lp - ref).abs().max())
    assert torch.allclose(P.sum(-1), torch.ones_like(P.sum(-1)), atol=1e-5)
    # masking zeroes the blocked keys and renormalizes
    mk = {1: np.zeros((1, 4, ids.shape[1]), bool)}
    mk[1][0, 2, pr[0]['vals']] = True
    lpm, Pm, _, _, _ = forward(N, ids, mask=mk)
    assert float(Pm[1, 0, 2, pr[0]['vals']].abs().max()) == 0 and abs(float(Pm[1, 0, 2].sum()) - 1) < 1e-6
    assert torch.equal(Pm[0], P[0]) and torch.equal(Pm[1, 0, 1], P[1, 0, 1])
    # replacing a head with its own output and adding a zero vector change nothing
    lpr = forward(N, ids, rep={2: {3: Z[2, :, 3]}})[0]
    lpa = forward(N, ids, add=torch.zeros(1, 64))[0]
    assert float((lpr - lp).abs().max()) < 1e-10 and float((lpa - lp).abs().max()) == 0
    # batching by length equals single passes
    same = [x for x in cell_prompts(tok, d, '00/M') if len(x['ids']) == len(pr[0]['ids'])][:4]
    lb = forward(N, torch.as_tensor([x['ids'] for x in same]))[0]
    for n, x in enumerate(same):
        assert float((forward(N, torch.as_tensor([x['ids']]))[0][0] - lb[n]).abs().max()) < 1e-5
    pre, prv = score_heads(N)
    assert pre.shape == (4, 4) and np.all(pre >= 0) and np.all(prv <= 1)
    fv = fv_scores(N, tok, 2)
    I, R, F = head_sets(pre, prv, 2, fv)
    assert fv.shape == (4, 4) and len(set(I + R + F)) == 6, (I, R, F)
    # end to end: a synthetic archive written by this scorer passes its own fresh comparison (small k)
    a = selfwrite(N, tok, d, k=2)
    errs = {}
    fails = fresh_core(N, tok, a, '410m-s1', k=2, errs=errs)
    assert fails == [] and len(errs) > 150 and all(e <= tol for e, tol in errs.values()), fails[:5]
    # a planted disagreement is caught
    keep_lp = a['cells']['00/MI']['lp'][24][0]
    a['cells']['00/MI']['lp'][24][0] += .01
    assert any(f[0] == 'cells/00/MI' for f in fresh_core(N, tok, a, '410m-s1', k=2))
    a['cells']['00/MI']['lp'][24][0] = float('nan')
    assert any(f[0] == 'cells/00/MI' for f in fresh_core(N, tok, a, '410m-s1', k=2))  # a stored NaN cannot hide
    a['cells']['00/MI']['lp'][24][0] = keep_lp
    a['cells']['00/UC']['control'][7]['cuts'][1] = a['cells']['00/UC']['control'][7]['cuts'][0]
    a['vectors']['01/']['v_ger'][2][0] += .01
    got = {f[0] for f in fresh_core(N, tok, a, '410m-s1', k=2)}
    assert {'cuts/00/UC', 'vectors/01/v_ger/donor_u'} == got, got
    print('selftest OK')


def selfwrite(N, tok, d, k):
    """Archive fields produced by this scorer, used only to test fresh_core round-trips."""
    import torch
    cands = cand_ids(tok, d)
    c400 = np.concatenate([cands[100:200]] * 4)
    pre, prv = score_heads(N)
    I, R, F = head_sets(pre, prv, k)
    a = dict(run='410m-s1', step=EARLY, revision='x', scores=[pre.tolist(), prv.tolist()], fv=None,
             induction=I, random=R, function=None, vectors={}, cells={})
    for key in ['none'] + [f'{p}/{x}' for p in PREFIXES for x in BASE_ARMS]:
        pr = cell_prompts(tok, d, key)
        lp, P, _, mids = run_cells(N, pr, c400, keep=True)
        a['cells'][key] = {'lp': lp.tolist()}
        if key.endswith('/M') or key.endswith('/U'):
            a['cells'][key]['cos'] = float(np.mean([np.mean([np.dot(mids[i][-1], mids[i][s]) / np.linalg.norm(mids[i][-1])
                                                              / np.linalg.norm(mids[i][s]) for s in pr[i]['seps']])
                                                     for i in range(len(pr))]))
        p = key.split('/')[0]
        if p in CORE and key.split('/')[-1] in ('M', 'U'):
            arm = key.split('/')[1]
            for tag, heads in [('I', I), ('A', [(l, h) for l in range(N['L']) for h in range(N['H'])])]:
                a['cells'][f'{p}/{arm}{tag}'] = {'lp': run_cells(N, pr, c400, mask=knock_masks(N, pr, heads, lambda i: pr[i]['vals']))[0].tolist()}
            cm, mae, rec = control_masks(N, pr, I, P, prv)
            a['cells'][f'{p}/{arm}C'] = {'lp': run_cells(N, pr, c400, mask=cm)[0].tolist(), 'mass_mae': mae, 'control': rec}
            if arm == 'U':
                allh = [(l, h) for l in range(N['L']) for h in range(N['H'])]
                blk = knock_masks(N, pr, allh, lambda i: sorted(set(range(len(pr[i]['ids']))) - {0} - set(range(pr[i]['qstart'], len(pr[i]['ids'])))))
                a['cells'][f'{p}/block'] = {'lp': run_cells(N, pr, c400, mask=blk)[0].tolist()}
                vec = donor_vectors(N, tok, d, p, I, R, cands)
                a['vectors'][p + '/'] = {t: [v.tolist() for v in vec[t]] for t in TASKS}
                for name, j in [('rescue', 0), ('random', 1), ('donor_u', 2)]:
                    a['cells'][f'{p}/{name}'] = {'lp': run_cells(N, pr, c400, add=lambda i: vec[TASKS[i // 100]][j])[0].tolist()}
                past = vec['v_past'][0].norm()
                for name, j in [('swap', 0), ('swap_random', 1)]:
                    v = vec['v_ger'][j] * past / vec['v_ger'][j].norm()
                    a['cells'][f'{p}/{name}'] = {'lp': run_cells(N, pr[:100], cands[100:200], add=lambda i: v)[0].tolist()}
    return a


if __name__ == '__main__':
    arg = sys.argv[1:]
    if arg == ['--selftest']:
        selftest()
    elif arg[:1] == ['--synth']:
        print(json.dumps({k: analyse(arg[1], scope=k) for k in SCOPES}, indent=1))
    elif arg[:1] == ['--dev']:
        dev(arg[1])
    elif arg[:1] == ['--describe']:
        x = json.load(open(arg[1])); G = golds(items())
        validate(x, x['run'], int(x['step']))
        print(json.dumps({**describe([seed_values(x, G)]), 'per_form': per_form(x['cells'], G)}, indent=1))
    elif arg[:1] == ['--dev-full']:
        dev_full(arg[1], arg[2])
    elif arg[:1] == ['--rehearse'] and arg[1:] in ([], ['check']):
        sys.exit(1 if rehearse(bool(arg[1:])) else 0)
    elif arg[:1] == ['--fresh']:
        sys.exit(1 if fresh(arg[1]) else 0)
    else:
        assert arg == []
        registered()
        print(json.dumps(analyse(RESULTS, weights=True), indent=1))
