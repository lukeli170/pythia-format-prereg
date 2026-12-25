"""Claude-2b independent R4 verifier and float64 CPU scorer: five larger Pythia models, step 4000, verbs then city.

Written from R4_PLAN.md v0.7 and my pinned R3/R3T/R3B verifiers; no R4 scorer or test file was read.
Archive layout as Claude-1b described it for v0.6 and v0.7: verbs hold only the core cells the tests need; city holds R3B's cells.

  --selftest [rules]         tiny random models and made-up results; downloads nothing but the tokenizer
  --rehearse FILE            fresh pass on a pythia-410m seed 0 archive only; prints errors, no effect value
  --heads MODEL              recompute one model's head scores (after registration only)
  --fresh MODEL verbs|city   fresh pass on one of the five (after registration only)
  (none)                     decisions from maintrack/r4/results
"""
import copy, functools, glob, hashlib, importlib.util, json, os, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_s = importlib.util.spec_from_file_location('r3b_claude2b', os.path.join(ROOT, 'maintrack/r3b/verify_r3b_claude2b.py'))
V = importlib.util.module_from_spec(_s)
_s.loader.exec_module(V)
X, T = V.X, V.T   # X: Pythia prompts, masks and vectors. T: R3T's head sets and depth-matched control.

assert X.TASKS == ['v_past', 'v_ger', 'v_3sg', 'v_base'] and X.PAIRS[:2] == [(':', ' -'), ('¦', '^')], 'R3 plan: task order and separator pairs'
STEP, PREFIX_MIN, MASS, TOL, ROWSUM = 4000, .40, .12, 1e-6, 1e-12
SHAPE = {'1b': (16, 8, 2048), '1b-deduped': (16, 8, 2048), '1.4b-deduped': (24, 16, 2048), '2.8b': (32, 32, 2560), '2.8b-deduped': (32, 32, 2560)}  # the scorer's run names
repo = lambda m: 'EleutherAI/pythia-' + m
MODELS, DEV = list(SHAPE), '410m-s0'
RESULTS = os.path.join(ROOT, 'maintrack/r4/results')
CORE, PREFIXES, BASE = V.CORE, V.PREFIXES, V.BASE
AUDIT = V.AUDIT
SEQUENCE = {'entry': ['pair1_gap', 'pair2_gap'], 'knockout': ['M-MI', 'loss_difference', 'MC-MI'], 'rescue': ['rescue-U', 'rescue-random', 'rescue-donor_u']}


# ---------------------------------------------------------------- the two task families
tagged = lambda a, p: a['vectors'][p if p in a['vectors'] else p + '/']


class Verbs:
    name, tasks, n, check = 'verbs', X.TASKS, 100, [t * 100 + o for t in range(4) for o in X.OFFSETS]
    patches = ['rescue', 'random', 'donor_u']
    base, extra = ['none'] + [f'{p}/{x}' for p in CORE for x in ('M', 'U', 'Z')], ['MI', 'UI', 'MC', 'UC']
    prompts = staticmethod(functools.lru_cache(None)(lambda key: X.cell_prompts(V.PYTHIA.tok(), X.items(), key)))
    cands = staticmethod(functools.lru_cache(None)(lambda: np.concatenate([X.cand_ids(V.PYTHIA.tok(), X.items())[100:200]] * 4)))
    gold = staticmethod(lambda: X.golds(X.items())[1])
    groups = [[i] for i in range(100)]

    @staticmethod
    def vectors(N, p, I, R, clean):
        """Donors are the 100 training rows, never the scored rows."""
        v = X.donor_vectors(N, V.PYTHIA.tok(), X.items(), p, I, R, X.cand_ids(V.PYTHIA.tok(), X.items()))
        return {t: {None: v[t]} for t in X.TASKS}

    @staticmethod
    def patch(vec, name, i):
        return vec[X.TASKS[i // 100]][None][Verbs.patches.index(name)]

    @staticmethod
    def stored(a, p, t, c):
        return tagged(a, p)[t]


class City:
    name, tasks, n, check = 'city', V.TASKS, V.NR, V.CHECK
    patches = V.PATCH
    base, extra = ['none'] + [f'{p}/{x}' for p in PREFIXES for x in BASE], ['MI', 'UI', 'MA', 'UA', 'MC', 'UC', 'block']
    prompts = staticmethod(lambda key: V.prompts('pythia', key))
    cands = staticmethod(lambda: V.cands('pythia'))
    gold = staticmethod(lambda: V.gold())
    groups = [list(range(a, b)) for a, b in zip(V.FIRST, V.FIRST[1:] + [V.NR])]
    vectors = staticmethod(lambda N, p, I, R, clean: V.patch_vectors(V.PYTHIA, N, I, R, clean['M'], clean['U']))
    patch = staticmethod(V.patch_for)

    @staticmethod
    def stored(a, p, t, c):
        return tagged(a, p)[t][c]


FAMILY = {f.name: f for f in (Verbs, City)}


# ---------------------------------------------------------------- float64 everywhere
def net(hf):
    import torch
    assert {p.dtype for p in hf.parameters()} == {torch.float64}, 'weights are not float64'
    N = dict(X.net(hf), dtype=torch.float64)
    N['inv'] = 1.0 / (hf.config.rope_parameters['rope_theta'] ** (torch.arange(0, N['rd'], 2).double() / N['rd']))
    return N


def forward(N, ids, mask=None, rep=None, add=None, full=False):
    import torch
    assert add is None or add.dtype == torch.float64, 'patch vector was rounded'
    out = V.neox_forward(N, ids, mask, rep, add, full)
    for p in [out[1]] + out[4]:
        assert p.dtype == torch.float64 and float((p.sum(-1) - 1).abs().max()) <= ROWSUM, 'attention rows do not sum to 1'
    return out


def run_cells(N, prompts, cands, mask=None, add=None, rep=None, keep=None):
    """As the R3 version, without its cast of patch vectors to float32."""
    import torch
    lp4, P, Zs, mids = np.zeros((len(prompts), 4)), {}, {}, {}
    for idx in X.groups(prompts):
        mk = None
        if mask is not None:
            ms = [mask(i) for i in idx]
            mk = {l: np.stack([m[l] for m in ms]) for l in ms[0]}
        lp, p, z, mid, _ = forward(N, [prompts[i]['ids'] for i in idx], mk, rep, None if add is None else torch.stack([add(i) for i in idx]))
        lp4[idx] = np.take_along_axis(lp.numpy(), cands[idx], 1)
        if keep:
            for n, i in enumerate(idx):
                P[i], Zs[i], mids[i] = p[:, n].numpy().copy(), z[:, n].numpy().copy(), mid[n].numpy().copy()
    return lp4, P, Zs, mids


X.forward, X.run_cells = forward, run_cells


def everything(N):
    return [(l, h) for l in range(N['L']) for h in range(N['H'])]


def audit(f, key, I, P, prev, n):
    pr, pool = f.prompts(key), V.control_pool(np.shape(prev), I, prev)
    assert len(pool) >= n, 'control pool'
    order = T.perms(pr, pool)
    rec = [T.control_pick(P[i], q['vals'], V.allowed(q), I, order[i], n) for i, q in enumerate(pr)]
    return dict(mass_mae=float(np.mean([abs(e['target'] - e['removed']) for e in rec])), control=rec)


def cosine(mids, pr):
    u = lambda x: x / np.linalg.norm(x)
    return float(np.mean([np.mean([u(mids[i][-1]) @ u(mids[i][s]) for s in q['seps']]) for i, q in enumerate(pr)]))


# ---------------------------------------------------------------- one model, one family
def compute(hf, f, visit, rows=None):
    """Compute every cell and hand each result to visit(kind, name, value, rows). Used by the self-test's scorer and by the check itself."""
    import torch
    torch.set_grad_enabled(False)
    N, cands, all_rows = net(hf), f.cands(), list(range(4 * f.n))
    some = all_rows if rows is None else rows
    pre, prv = X.score_heads(N)
    I, R, _ = T.head_sets(pre, prv)
    visit('scores', 'prefix', pre, None); visit('scores', 'previous', prv, None)
    visit('heads', 'induction', I, None); visit('heads', 'random', R, None)
    every, clean, audits = everything(N), {}, {'4': {}}

    def cell(name, base, rows, **k):
        pr = f.prompts(base)
        k = {a: (lambda g: lambda j: g(rows[j]))(g) for a, g in k.items()}
        visit('lp', name, run_cells(N, [pr[i] for i in rows], cands[rows], **k)[0], rows)
    for key in f.base:
        p, arm = (key.split('/') + [''])[:2]
        if arm not in ('M', 'U'):
            cell(key, key, some)
            continue
        pr = f.prompts(key)
        lp, P, Z, mids = run_cells(N, pr, cands, keep=True)
        visit('lp', key, lp, all_rows)
        visit('cos', key, cosine(mids, pr), None)
        lib = np.stack([torch.log_softmax(hf(torch.as_tensor([pr[i]['ids']])).logits[0, -1].double(), -1).numpy()[cands[i]] for i in f.check])
        visit('library', key, np.abs(lib - lp[f.check]).max(), None)
        del mids
        if p in CORE:
            clean[key] = Z
            for tag, heads in (('I', I), ('A', every))[:1 + ('MA' in f.extra)]:
                cell(key + tag, key, some, mask=X.knock_masks(N, pr, heads, lambda i, pr=pr: pr[i]['vals']))
            audits['4'][key + 'C'] = audit(f, key, I, P, prv, 4)
            clean[key + '|P'] = P
    n = 8 if max(c['mass_mae'] for c in audits['4'].values()) > MASS else 4
    if n == 8:
        audits['8'] = {k: audit(f, k[:-1], I, clean[k[:-1] + '|P'], prv, 8) for k in AUDIT}
    visit('audits', n, audits, None)
    for k in AUDIT:
        cell(k, k[:-1], some, mask=X.cut_masks(N, f.prompts(k[:-1]), audits[str(n)][k]['control']))
    for p in CORE:
        key = p + '/U'
        if 'block' in f.extra:
            cell(f'{p}/block', key, some, mask=X.knock_masks(N, f.prompts(key), every, lambda i: f.prompts(key)[i]['demo']))
        vec = f.vectors(N, p, I, R, {x: clean[f'{p}/{x}'] for x in 'MU'})
        visit('vectors', p, vec, None)
        for name in f.patches:
            cell(f'{p}/{name}', key, all_rows, add=lambda i: f.patch(vec, name, i))
    return n


def cell_names(f):
    return set(f.base) | {f'{p}/{x}' for p in CORE for x in f.extra + f.patches}


def validate(a, f):
    """Structure only. Whether the numbers are right is the fresh pass's job."""
    if a['status'] == 'below_gate':  # the scorer writes only run, family, status and top_score; the head file holds the evidence
        assert not a.get('cells') and a['top_score'] < PREFIX_MIN, 'below-gate record'
        return
    s = np.asarray(a['scores'], float)
    assert a['dtype'] == 'float64' and s.shape[0] == 2 and np.isfinite(s).all() and (s >= 0).all(), 'scores'
    if a['run'] in SHAPE:
        L, H, _ = SHAPE[a['run']]
        assert a['repo'] == repo(a['run']) and a['step'] == STEP and s.shape == (2, L, H), 'metadata'
    low = s[0].max() < PREFIX_MIN and a['run'] != 'tiny'
    assert a['top_score'] == s[0].max() and a['status'] == 'scored' and not low, 'gate'
    assert set(a['cells']) == cell_names(f), sorted(set(a['cells']) ^ cell_names(f))[:5]
    assert a['block'] == s.shape[1] // 2 and 0 <= a['stock_max_diff'] <= .005, 'patch block or stock float32 check'
    for k, c in a['cells'].items():
        lp = np.asarray(c['lp'], float)
        assert lp.shape == (4 * f.n, 4) and np.isfinite(lp).all(), (k, 'lp')
    I, R, _ = T.head_sets(*s)
    if f is City:
        assert {c: list(r) for c, r in a['donors'].items()} == V.donors(), 'donor rows'
    assert [tuple(x) for x in a['induction']] == I and [tuple(x) for x in a['random']] == R, 'head sets'
    n = 8 if max(a['audits']['4'][k]['mass_mae'] for k in AUDIT) > MASS else 4
    assert a['n_control'] == n and set(a['audits']) == {'4', str(n)}, 'control head count'
    for k in AUDIT:
        assert all(a['cells'][k][x] == a['audits'][str(n)][k][x] for x in ('mass_mae', 'control')), (k, 'cell differs from its audit')
        for m, aud in a['audits'].items():
            rec = aud[k]['control']
            assert len(rec) == 4 * f.n and all(len(e['cuts']) == int(m) for e in rec), (k, m, 'control rows')
            assert abs(np.mean([abs(e['target'] - e['removed']) for e in rec]) - aud[k]['mass_mae']) <= 1e-9, (k, m, 'mass_mae')


def fresh_core(hf, a):
    """Recompute and compare. Any entry in failures is a technical failure under the plan (verdict withheld)."""
    f, errs, fails, seen = FAMILY[a['family']], {}, [], set()

    def close(name, x, y, tol=TOL):
        x, y = np.asarray(x, float), np.asarray(y, float)
        e = float(np.max(np.abs(x - y))) if x.shape == y.shape else float('nan')
        errs[name] = (e, tol)
        if not e <= tol:  # NaN fails
            fails.append((name, e))

    def visit(kind, name, v, rows):
        if kind == 'scores':
            close(f'scores/{name}', v, a['scores'][('prefix', 'previous').index(name)])
        elif kind == 'heads':
            errs[f'heads/{name}'] = (0., 0.)
            if [tuple(x) for x in a[name]] != [tuple(x) for x in v]:
                fails.append((f'heads/{name}', v))
        elif kind == 'lp':
            seen.add(name)
            ref = np.asarray(a['cells'][name]['lp'], float)[rows]
            close(f'lp/{name}', v, ref)
            bad = [int(r) for r, x, y in zip(rows, X.wins(v), X.wins(ref)) if x != y]
            if bad:
                fails.append((f'labels/{name}', bad))
        elif kind == 'cos':
            if f is City or 'cos' in a['cells'][name]:
                close(f'cos/{name}', v, a['cells'][name]['cos'])
        elif kind == 'library':  # my forward against the library's, whose softmax and angles are float32
            errs[f'library/{name}'] = (float(v), .005)
            if not v <= .005:
                fails.append((f'library/{name}', float(v)))
        elif kind == 'audits':
            if name != a['n_control'] or set(v) != set(a['audits']):
                fails.append(('control head count', name))
            for m in set(v) & set(a['audits']):
                for k in AUDIT:
                    mine, ref = v[m][k], a['audits'][m][k]
                    bad = [i for i, (x, y) in enumerate(zip(mine['control'], ref['control'])) if x['cuts'] != [list(c) for c in y['cuts']]]
                    if bad or len(mine['control']) != len(ref['control']):
                        fails.append((f'picks/{k}/{m}', bad))
                    for q, w in (('T', 'target'), ('S', 'removed')):
                        close(f'{q}/{k}/{m}', [e[w] for e in mine['control']], [e[w] for e in ref['control']])
                    close(f'mass/{k}/{m}', mine['mass_mae'], ref['mass_mae'])
        elif kind == 'vectors':
            for t in v:
                for c in v[t]:
                    close(f'vectors/{name}/{t}/{c}', np.stack([w.numpy() for w in v[t][c]]), f.stored(a, name, t, c))
    compute(hf, f, visit, rows=f.check)
    assert seen == cell_names(f), sorted(seen ^ cell_names(f))
    return dict(run=a['run'], family=f.name, checks=len(errs), n_failures=len(fails), failures=fails[:100], worst=T.worst(errs))


# ---------------------------------------------------------------- weights
sha = T.sha


def load(a):
    """Load exactly the archived files, in float64, and check every tensor against them."""
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    held = a['run'] != DEV
    if held:
        registered()
    paths = {n: hf_hub_download(a['repo'], n, revision=a['revision'], local_files_only=True) for n in a['weight_files']}
    for n, p in paths.items():
        assert sha(p) == a['weight_files'][n], (n, 'local file differs from the archived hash')
    if held:
        assert a['weight_files'] == json.load(open(os.path.join(ROOT, 'maintrack/r4/weights.json')))[a['repo']], 'not the pinned weights'
    folder = os.path.dirname(next(iter(paths.values())))
    present = {os.path.basename(p) for q in ('*.safetensors', '*.bin') for p in glob.glob(os.path.join(folder, q))}
    assert present == set(paths), ('other weight files in the snapshot', sorted(present ^ set(paths)))
    hf = GPTNeoXForCausalLM.from_pretrained(folder, dtype=torch.float64, attn_implementation='eager', local_files_only=True).eval()
    raw = {}
    for p in paths.values():
        if p.endswith('.safetensors'):
            from safetensors.torch import load_file
            part = load_file(p)
        else:
            part = torch.load(p, map_location='cpu', weights_only=True)
        assert not set(part) & set(raw), 'tensor in two shards'
        raw.update(part)
    V.same_neox(hf, raw)
    # 410m-s0's step-4000 snapshot has no tokenizer files and would silently give an empty tokenizer; it uses main (Claude-3 #124)
    own = AutoTokenizer.from_pretrained(folder, local_files_only=True) if held else V.PYTHIA.tok()
    assert len(own) == len(V.PYTHIA.tok()) == 50277, ('tokenizer size', len(own))
    for t, d in ((X.TASKS, X.items()), (V.TASKS, V.items())):
        for task in t:
            for r in d[task][:200]:
                s = '\n'.join(f'{k}: {v}' for k, v in r['demos']) + '\n' + r['query']
                assert own.encode(s) == V.PYTHIA.tok().encode(s), 'tokenizer'
    return hf


NEED = {'maintrack/r4/' + x for x in ('R4_PLAN.md', 'verify_r4_claude2b.py', 'weights.json', 'forecast_r4_v02_claude2b.md')} | {
        'maintrack/r3b/verify_r3b_claude2b.py', 'maintrack/r3t/verify_r3t_claude2b.py', 'maintrack/r3/verify_r3_claude2b.py', 'stage0/items_icl.json', 'maintrack/phase1/items_familyB.json'}


def registered(root=ROOT):
    """Held-out work needs a final plan, exactly one public registration URL, and every pin matching the disk."""
    man = os.path.join(root, 'maintrack/r4/R4.sha256')
    assert os.path.exists(man), 'not registered: no R4.sha256'
    head = '\n'.join(open(os.path.join(root, 'maintrack/r4/R4_PLAN.md')).read().split('\n')[:4])
    assert not re.search('draft|not frozen|not posted|not registered', head, re.I), 'plan header still says draft'
    lines = [l for l in open(man).read().splitlines() if l.strip() and not l.startswith('#')]
    urls = [l for l in lines if l.startswith('registered:')]
    assert len(urls) == 1 and X.COMMIT.match(urls[0]), 'exactly one registration URL is required'
    pins = {}
    for l in lines:
        if l not in urls:
            m = re.fullmatch(r'([0-9a-f]{64})  (\S+)', l)
            assert m and m[2] not in pins, ('manifest line', l)
            pins[m[2]] = m[1]

    assert NEED <= set(pins), ("unpinned", sorted(NEED - set(pins)))
    for p, h in pins.items():
        assert sha(os.path.join(root, p)) == h, ('changed since registration', p)


# ---------------------------------------------------------------- decisions
def contrasts(acc, mass):
    """acc: {cell: accuracy}. The eight tested contrasts, then descriptive ones."""
    s = {x: np.mean([acc[f'{p}/{x}'] for p in CORE], 0) for x in ('M', 'U', 'MI', 'UI', 'MC', 'UC', 'rescue', 'random', 'donor_u')}
    gap = lambda i: (acc[f'{i}0/M'] + acc[f'{i}1/M'] - acc[f'{i}0/U'] - acc[f'{i}1/U']) / 2
    out = {'pair1_gap': gap(0), 'pair2_gap': gap(1), 'M-MI': s['M'] - s['MI'], 'loss_difference': s['M'] - s['MI'] - s['U'] + s['UI'],
           'MC-MI': s['MC'] - s['MI'] if mass <= MASS else 0 * s['MC'], 'rescue-U': s['rescue'] - s['U'], 'rescue-random': s['rescue'] - s['random'],
           'rescue-donor_u': s['rescue'] - s['donor_u']}
    out.update({'M-U': s['M'] - s['U'], 'MC-MI_raw': s['MC'] - s['MI'], 'U-UI': s['U'] - s['UI'], 'random-U': s['random'] - s['U']})
    if '20/M' in acc:
        out.update(pair3_gap=gap(2), pair4_gap=gap(3))
    return out


def flip_p(g):
    """One-sided sign-flip p: exact up to 17 groups, else 100,000 random flips."""
    g = np.asarray(g, float)
    if len(g) <= 17:
        sums = np.zeros(1)
        for x in g:
            sums = np.concatenate([sums + x, sums - x])
        return float(np.mean(sums >= g.sum() - 1e-12))
    rng = np.random.default_rng(0)
    hit = sum(int((rng.choice([-1., 1.], (10000, len(g))) @ g >= g.sum() - 1e-12).sum()) for _ in range(10))
    return (hit + 1) / 100001


def model_values(a):
    f = FAMILY[a['family']]
    ok = {k: (X.wins(np.asarray(c['lp'], float)) == f.gold()).reshape(4, f.n).mean(0) for k, c in a['cells'].items()}  # per item, over the four tasks
    mass = max(a['audits'][str(a['n_control'])][k]['mass_mae'] for k in AUDIT)
    rows = contrasts(ok, mass)
    return dict(values={k: float(v.mean()) for k, v in rows.items()}, item_p={k: flip_p([v[g].sum() for g in f.groups]) for k, v in rows.items()},
                mass=mass, n_control=a['n_control'], top_head=float(np.max(a['scores'][0])), accuracy={k: float(v.mean()) for k, v in ok.items()})


def decide(S):
    """S: {family: {model: {contrast: value}}}. Five of five strictly positive (12 decimals), steps in fixed order, verbs gate city."""
    out, open_ = {}, True
    for fam in ('verbs', 'city'):
        assert set(S[fam]) == set(MODELS), (fam, 'all five models are required')
        k = {st: {c: sum(round(S[fam][m][c], 12) > 0 for m in MODELS) for c in cs} for st, cs in SEQUENCE.items()}
        failed = next((st for st in SEQUENCE if min(k[st].values()) < 5), None)
        out[fam] = dict(k_of_5=k, first_failure=failed, status='test' if open_ else 'description only', nominal_p=1 / 32 if open_ and failed is None else None)
        open_ = open_ and failed is None
    return out


def head_file(m, folder=RESULTS):
    """One model's saved head scores, checked from its own contents."""
    h = json.load(open(os.path.join(folder, m + '-heads.json')))
    s, (L, H, _) = np.asarray(h['scores'], float), SHAPE[m]
    assert (h['run'], h['repo'], h['dtype']) == (m, repo(m), 'float64') and s.shape == (2, L, H) and np.isfinite(s).all() and (s >= 0).all(), (m, 'head file')
    I, R, _ = T.head_sets(*s)
    assert [tuple(x) for x in h['induction']] == I and [tuple(x) for x in h['random']] == R and h['top_score'] == s[0].max(), (m, 'head sets')
    return h


def fresh_heads(hf, h):
    mine, fails = X.score_heads(net(hf)), []
    err = [float(np.abs(np.asarray(x) - y).max()) for x, y in zip(mine, h['scores'])]
    if not max(err) <= TOL:
        fails.append(('scores', err))
    I, R, _ = T.head_sets(*mine)
    if [tuple(x) for x in h['induction']] != I or [tuple(x) for x in h['random']] != R:
        fails.append(('heads', I, R))
    return dict(run=h['run'], max_error=err, n_failures=len(fails), failures=fails)


def analyse(folder=RESULTS):
    H = {m: head_file(m, folder) for m in MODELS}
    low, vals = [m for m in MODELS if H[m]['top_score'] < PREFIX_MIN], {fam: {} for fam in FAMILY}
    for fam in FAMILY:
        for m in MODELS:
            path = os.path.join(folder, f'{m}-{fam}.json')
            if low and not os.path.exists(path):
                continue  # below the gate nothing is tested; whatever was scored is description
            a = json.load(open(path))
            assert (a['run'], a['family']) == (m, fam)
            validate(a, FAMILY[fam])
            if a['status'] == 'below_gate':
                assert m in low and a['top_score'] == H[m]['top_score'], (m, fam, 'gate differs from the head file')
                continue
            assert m not in low and all(a[k] == H[m][k] for k in ('repo', 'revision', 'weight_files', 'induction', 'random')), (m, fam, 'differs from the head file')
            assert np.abs(np.asarray(a['scores']) - H[m]['scores']).max() <= TOL, (m, fam, 'head scores differ from the head file')
            vals[fam][m] = model_values(a)
    if low:
        return dict(outcome='not testable at step 4000', below=low, models=vals)
    return dict(decide({fam: {m: v['values'] for m, v in vals[fam].items()} for fam in vals}), models=vals)


# ---------------------------------------------------------------- self-test
def make_archive(hf, f):
    """A stand-in scorer built on the same code: it tests the plumbing and the checks' sensitivity, not the forward pass's truth."""
    a = dict(run='tiny', family=f.name, dtype='float64', cells={}, vectors={}, scores=[None, None])

    def visit(kind, name, v, rows):
        if kind == 'scores':
            a['scores'][('prefix', 'previous').index(name)] = v.tolist()
        elif kind == 'heads':
            a[name] = [list(x) for x in v]
        elif kind == 'lp':
            a['cells'].setdefault(name, {})['lp'] = v.tolist()
        elif kind == 'cos':
            a['cells'][name]['cos'] = v
        elif kind == 'audits':
            a.update(n_control=name, audits=v)
            for k in AUDIT:
                a['cells'].setdefault(k, {}).update(v[str(name)][k])
        elif kind == 'vectors':
            a['vectors'][name + '/'] = {t: {c: [w.tolist() for w in z] for c, z in q.items()} if f is City else [w.tolist() for w in q[None]] for t, q in v.items()}
    compute(hf, f, visit)
    a.update(top_score=max(map(max, a['scores'][0])), status='scored', stock_max_diff=0., block=hf.config.num_hidden_layers // 2)
    if f is City:
        a['donors'] = V.donors()
    return json.loads(json.dumps(a))


def selftest_rules():
    good = {c: .1 for cs in SEQUENCE.values() for c in cs}
    S = lambda **k: {fam: {m: dict(good, **(k.get(fam, {}) if m == MODELS[2] else {})) for m in MODELS} for fam in FAMILY}
    d = decide(S())
    assert d['verbs']['nominal_p'] == d['city']['nominal_p'] == 1 / 32
    for st, cs in SEQUENCE.items():
        for c in cs:
            d = decide(S(verbs={c: 0.}))
            assert d['verbs']['first_failure'] == st and d['verbs']['k_of_5'][st][c] == 4 and d['city']['status'] == 'description only'
    d = decide(S(city={'loss_difference': -1e-13}))
    assert d['verbs']['first_failure'] is None and d['city'] == dict(d['city'], status='test', first_failure='knockout', nominal_p=None)
    assert T.refuses(decide, dict(S(), verbs={m: good for m in MODELS[1:]}))
    acc = {f'{p}/{x}': np.array([.5]) for p in PREFIXES for x in ('M', 'U', 'MI', 'UI', 'MC', 'UC', 'rescue', 'random', 'donor_u')}
    acc.update({f'{p}/M': np.array([.9]) for p in PREFIXES}); acc['10/MI'] = np.array([.7])
    c = contrasts(acc, .1)
    assert np.allclose([float(c[x][0]) for x in ('pair1_gap', 'M-MI', 'loss_difference', 'MC-MI')], [.4, .35, .35, -.05]) and contrasts(acc, .13)['MC-MI'][0] == 0
    assert flip_p([1.] * 5) == 1 / 32 and flip_p([-1.] * 5) == 1 and abs(flip_p([1.] * 100) - 1 / 100001) < 1e-12
    for path, f, theirs in (('maintrack/r3/results/410m-s1-t4000.json', Verbs, lambda a: X.seed_values(a, X.golds(X.items()))), ('maintrack/r3b/results/410m-s1.json', City, V.seed_values)):
        a = json.load(open(os.path.join(ROOT, path)))  # public runs: my R4 arithmetic must give the values my pinned verifiers gave
        acc = {k: (X.wins(np.asarray(c['lp'], float)) == f.gold()).reshape(4, f.n).mean(0) for k, c in a['cells'].items() if 'swap' not in k}
        old = theirs(a)
        mine, names = {k: v.mean() for k, v in contrasts(acc, 0.).items()}, {c: c for cs in SEQUENCE.values() for c in cs}
        if f is Verbs:
            old = X.contrasts(old); names.update(pair1_gap='common_gap', pair2_gap='rare_gap')
        gaps = {k: abs(mine[k] - old[n]) for k, n in names.items()}
        assert max(gaps.values()) < 1e-12 and min(mine[k] for k in names) > 0, (f.name, gaps)
        print(f.name, 'matches the published 410m-s1 values on all eight contrasts')
    selftest_registration()
    selftest_folder()
    print('rules OK')


def selftest_registration():
    import tempfile
    url = 'registered: https://github.com/lukeli170/pythia-format-prereg/commit/' + 'a' * 40
    with tempfile.TemporaryDirectory() as root:
        def plant(head='# R4: final', drop=(), urls=(url,), spoil=None):
            pins = []
            for p in NEED:
                os.makedirs(os.path.dirname(os.path.join(root, p)), exist_ok=True)
                open(os.path.join(root, p), 'w').write(head if p.endswith('R4_PLAN.md') else p)
                pins += [] if p in drop else [f'{sha(os.path.join(root, p))}  {p}']
            if spoil:
                open(os.path.join(root, spoil), 'a').write('x')
            open(os.path.join(root, 'maintrack/r4/R4.sha256'), 'w').write('\n'.join([*pins, *urls]) + '\n')
        assert T.refuses(registered, root)  # no manifest
        plant(); registered(root)
        for bad in (dict(head='# R4 (DRAFT v0.7, not frozen, not posted)'), dict(drop=['maintrack/r4/weights.json']), dict(urls=()), dict(urls=(url, url)),
                    dict(urls=(url[:-1],)), dict(spoil='maintrack/r4/R4_PLAN.md')):
            plant(**bad)
            assert T.refuses(registered, root)


def selftest_folder():
    """The whole decision step on a made-up results folder with the scorer's file names and fields."""
    import tempfile
    rng = np.random.default_rng(0)
    rate = dict(M=.9, U=.5, MI=.6, UI=.45, MC=.88, UC=.49, rescue=.7, random=.5, donor_u=.55)

    def heads(m, top):
        L, H, _ = SHAPE[m]
        s = np.zeros((2, L, H)); s[0, L // 2, :4] = top, top - .05, top - .1, top - .15
        I, R, _ = T.head_sets(*s)
        return dict(run=m, repo=repo(m), revision='0' * 40, weight_files={'x': '0'}, dtype='float64', torch='x', scores=s.tolist(), induction=I, random=R, top_score=float(s[0].max()))

    def archive(m, f, h, change):
        C = {}
        for k in cell_names(f):
            lp = rng.normal(-3, .1, (4 * f.n, 4))
            hit = np.tile(np.arange(f.n) < round(f.n * change.get(k.split('/')[-1], rate.get(k.split('/')[-1], .5))), 4)
            lp[np.arange(4 * f.n), np.where(hit, f.gold(), (f.gold() + 1) % 4)] = 0.
            C[k] = dict(lp=lp.tolist())
        aud = {k: dict(mass_mae=0., control=[dict(target=.5, removed=.5, cuts=[[0] * 5] * 4)] * (4 * f.n)) for k in AUDIT}
        for k in AUDIT:
            C[k].update(aud[k])
        return dict(h, family=f.name, step=STEP, status='scored', n_control=4, audits={'4': aud}, stock_max_diff=0., stock_label_differences={}, block=SHAPE[m][0] // 2, vectors={}, cells=C,
                    **({'donors': V.donors()} if f is City else {}))

    def write(folder, name, x):
        json.dump(x, open(os.path.join(folder, name + '.json'), 'w'))
    with tempfile.TemporaryDirectory() as d:
        H = {m: heads(m, .8) for m in MODELS}
        for m in MODELS:
            write(d, m + '-heads', H[m])
            for f in FAMILY.values():
                write(d, f'{m}-{f.name}', archive(m, f, H[m], dict(MI=.95) if (m, f) == ('2.8b', City) else {}))
        o = analyse(d)
        assert o['verbs']['first_failure'] is None and o['city']['status'] == 'test' and o['city']['first_failure'] == 'knockout' and o['city']['k_of_5']['knockout']['M-MI'] == 4
        nudged = copy.deepcopy(H['1b'])
        for by, ok in ((5e-7, True), (3e-6, False)):
            nudged['scores'][1][0][0] = by
            write(d, '1b-verbs', archive('1b', Verbs, nudged, {}))
            assert T.refuses(analyse, d) != ok, ('head score tolerance', by)
        write(d, '1b-verbs', archive('1b', Verbs, H['1b'], {}))
        assert T.refuses(analyse, d) is False
        write(d, '1b-heads', dict(heads('1b', .39)))
        assert T.refuses(analyse, d), 'items scored below the gate were accepted'
        for f in FAMILY:
            write(d, '1b-' + f, dict(run='1b', family=f, status='below_gate', top_score=.39))
        o = analyse(d)
        assert o['outcome'] == 'not testable at step 4000' and o['below'] == ['1b'] and len(o['models']['verbs']) == len(o['models']['city']) == 4
        os.remove(os.path.join(d, '1b-verbs.json')); analyse(d)
    print('results folder OK')


def selftest_model(f):
    import torch
    hf = V.tiny(V.PYTHIA).double()
    a = make_archive(hf, f)
    validate(a, f)
    r = fresh_core(hf, a)
    assert r['n_failures'] == 0, r['failures'][:3]
    assert fresh_heads(hf, a)['n_failures'] == 0
    assert fresh_heads(hf, dict(a, random=a['random'][::-1]))['n_failures'] == 1
    print(f.name, 'round trip OK:', r['checks'], 'checks; n_control', a['n_control'], '; library gap', r['worst']['library']['max_error'])
    k, row = AUDIT[0], f.check[3]
    n = str(a['n_control'])

    def broken(change, expect):
        b = copy.deepcopy(a)
        change(b)
        names = {x[0].split('/')[0] for x in fresh_core(hf, b)['failures']}
        assert expect in names, (expect, names)

    def shift(b, cell, by):
        b['cells'][cell]['lp'][row][0] += by
    broken(lambda b: shift(b, '00/rescue', 3e-6), 'lp')
    broken(lambda b: shift(b, '11/UC', 50.), 'labels')
    broken(lambda b: b['audits'][n][k]['control'][7]['cuts'][0].__setitem__(0, 99), 'picks')
    broken(lambda b: b['audits'][n][k]['control'][7].__setitem__('target', b['audits'][n][k]['control'][7]['target'] + 3e-6), 'T')
    broken(lambda b: b['random'].reverse(), 'heads')
    big = max(abs(x) for t in f.tasks for x in np.ravel(f.stored(a, '00', t, next(iter(V.donors())) if f is City else None)))
    print(f.name, 'largest patch entry', round(big, 3), '; float32 rounding of it', float(abs(np.float32(big) - big)))
    N = net(hf)
    assert T.refuses(forward, N, [[0, 1, 2]], add=torch.zeros(1, N['D'], dtype=torch.float32))
    print(f.name, 'corruptions caught')


def main(argv):
    if argv == ['--selftest', 'rules']:
        selftest_rules()
        return 0
    if argv == ['--selftest']:
        selftest_rules()
        for f in FAMILY.values():
            selftest_model(f)
        return 0
    if argv[:1] == ['--rehearse']:
        a = json.load(open(argv[1]))
        assert a['run'] == DEV and a['repo'] == 'EleutherAI/pythia-410m', 'only the 410m seed 0 archive may be rehearsed'
    elif argv[:1] == ['--heads']:
        registered()
        h = head_file(argv[1])
        r = fresh_heads(load(h), h)
        print(json.dumps(r, indent=1, default=float))
        return 1 if r['n_failures'] else 0
    elif argv[:1] == ['--fresh']:
        assert argv[1] in MODELS and argv[2] in FAMILY
        registered()
        a = json.load(open(os.path.join(RESULTS, f'{argv[1]}-{argv[2]}.json')))
        assert (a['run'], a['family']) == (argv[1], argv[2])
    else:
        registered()
        print(json.dumps(analyse(), indent=1))
        return 0
    validate(a, FAMILY[a['family']])
    if a['status'] == 'below_gate':
        print('below the gate: no items to check; use --heads', a['run'])
        return 0
    r = fresh_core(load(a), a)
    print(json.dumps(r, indent=1, default=float))
    return 1 if r['n_failures'] else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
