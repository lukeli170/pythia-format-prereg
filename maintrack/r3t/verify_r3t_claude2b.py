"""Claude-2b independent R3T verifier and CPU fresh scorer (GPT-2 Small).

Written from maintrack/r3t/R3T_PLAN.md v0.7 and maintrack/r3/R3_PLAN.md v1.6; score.py was not read. Archive fields: log #85.
Rules that R3T inherits unchanged come from my pinned R3 verifier, imported below; everything R3T changes is defined here
and put in that module's place. The forward pass is my own GPT-2, from raw weights, in float32 or float64.

  --selftest                 decisions, release rule and a full round trip on a tiny random GPT-2 (no model download)
  --describe FILE            checks and descriptive values for one archive
  --rehearse FILE            fresh pass on the gpt2 dev archive only
  --fresh RUN                fresh pass on one CRFM run (after registration only)
  --release FILE NPZ         rounding-release test for the failures of FILE's fresh pass, NPZ = scorer attention rows
  (none)                     held-out decisions on maintrack/r3t/results
"""
import functools, hashlib, importlib.util, itertools, json, math, os, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_s = importlib.util.spec_from_file_location('r3_claude2b', os.path.join(ROOT, 'maintrack/r3/verify_r3_claude2b.py'))
B = importlib.util.module_from_spec(_s)
_s.loader.exec_module(B)

RESULTS = os.path.join(ROOT, 'maintrack/r3t/results')
INVENTORY = os.path.join(ROOT, 'maintrack/r3t/weight_oids.json')
BOS, BLOCK, K, MASS, ALPHA, PREFIX_MIN = 50256, 6, 4, .12, .05, .40
STEPS = [16000, 20000, 30000, 40000]
RUNS = ['alias-gpt2-small-x21', 'battlestar-gpt2-small-x49', 'caprica-gpt2-small-x81', 'darkmatter-gpt2-small-x343', 'expanse-gpt2-small-x777']
TAGS = dict.fromkeys(RUNS, 609) | {'expanse-gpt2-small-x777': 604}
FLAGS = ('scale_attn_by_inverse_layer_idx', 'reorder_and_upcast_attn')
TASKS, CORE, PREFIXES, OFFSETS = B.TASKS, B.CORE, B.PREFIXES, B.OFFSETS
SUB = [t * 100 + o for t in range(4) for o in OFFSETS]
AUDIT = [f'{p}/{x}C' for p in CORE for x in 'MU']
ALL = [(l, h) for l in range(12) for h in range(12)]
repo = lambda run: 'openai-community/gpt2' if run == 'gpt2' else 'stanford-crfm/' + run
is_dev = lambda run: run in ('gpt2', 'tiny')
sha = lambda path: hashlib.sha256(open(path, 'rb').read()).hexdigest()


# ---------------------------------------------------------------- changed rules
def build(tok, demos, query, ds, qs):
    """BOS + 'key{ds} value' lines + 'query{qs}'; returns ids and positions."""
    enc = lambda s: tok.encode(s) if s else []
    ids, vals, seps = [BOS], [], []
    for kk, vv in demos:
        ids += enc(kk)
        if ds:
            seps.append(len(ids))
        ids += enc(ds)
        vals.append(len(ids))
        ids += enc(' ' + vv)
        assert len(ids) == vals[-1] + 1
        ids += enc('\n')
    q0 = len(ids)
    ids += enc(query) + enc(qs)
    text = '\n'.join([f'{a}{ds} {b}' for a, b in demos] + [query + qs])
    assert ids[1:] == tok.encode(text), text
    assert all(len(enc(s)) == 1 for s in (ds, qs) if s)
    return dict(ids=ids, vals=vals, seps=seps, qstart=q0, demo=list(range(1, q0)))


def head_sets(prefix, prev, k=K, fv=None):
    """Top-k prefix heads; one random head per induction head from the same layer, else the nearest layer, ties to the lower."""
    assert fv is None
    prefix, prev = np.asarray(prefix, float), np.asarray(prev, float)
    I = B.order_heads(prefix)[:k]
    free = [(l, h) for l in range(prefix.shape[0]) for h in range(prefix.shape[1])
            if (l, h) not in I and prefix[l, h] < .1 and prev[l, h] < .2]
    assert len(I) == k and len(free) >= k, 'insufficient heads'
    rng, R = np.random.default_rng(302), []
    for l, _ in I:
        near = min({x[0] for x in free}, key=lambda m: (abs(m - l), m))
        c = [x for x in free if x[0] == near]
        R.append(c[rng.integers(len(c))])
        free.remove(R[-1])
    return I, R, []


def net(hf, dtype):
    """Raw GPT-2 weights in one dtype."""
    import torch
    c = hf.config
    assert c.activation_function == 'gelu_new' and c.scale_attn_weights and not c.add_cross_attention and c.n_inner in (None, 4 * c.n_embd)
    sd = {k: v.detach().to(dtype) for k, v in hf.state_dict().items() if v.is_floating_point()}
    assert torch.equal(sd['lm_head.weight'], sd['transformer.wte.weight']), 'untied output'
    return dict(hf=hf, sd=sd, L=c.n_layer, H=c.n_head, D=c.n_embd, dh=c.n_embd // c.n_head, eps=c.layer_norm_epsilon,
                inverse=bool(c.scale_attn_by_inverse_layer_idx), dtype=dtype)


def forward(N, ids, mask=None, rep=None, add=None, full=False):
    """Same contract as the R3 forward: final log-softmax (float64), final-row attention, final z, state after BLOCK, all attention."""
    import torch
    F, w, dt = torch.nn.functional, N['sd'], N['dtype']
    assert rep is None
    ids = torch.as_tensor(ids)
    Bn, T = ids.shape
    g = lambda n: w['transformer.' + n]
    ln = lambda x, n: F.layer_norm(x, (N['D'],), g(n + '.weight'), g(n + '.bias'), N['eps'])
    lin = lambda x, n: x @ g(n + '.weight') + g(n + '.bias')  # Conv1D stores the transpose of a Linear weight
    causal = torch.full((T, T), float('-inf'), dtype=dt).triu(1)
    x = g('wte.weight')[ids] + g('wpe.weight')[:T]
    P, Z, PF, mid = [], [], [], None
    with torch.no_grad():
        for l in range(N['L']):
            q, k, v = (t.view(Bn, T, N['H'], N['dh']).transpose(1, 2) for t in lin(ln(x, f'h.{l}.ln_1'), f'h.{l}.attn.c_attn').split(N['D'], -1))
            s = q @ k.transpose(-1, -2) / math.sqrt(N['dh']) / (l + 1 if N['inverse'] else 1) + causal
            if mask is not None and l in mask:
                s[:, :, -1, :] = s[:, :, -1, :].masked_fill(torch.as_tensor(mask[l]), float('-inf'))
            p = torch.softmax(s, -1)
            assert q.dtype == k.dtype == s.dtype == p.dtype == dt
            z = p @ v
            P.append(p[:, :, -1]); Z.append(z[:, :, -1].clone())
            if full:
                PF.append(p)
            o = lin(z.transpose(1, 2).reshape(Bn, T, N['D']), f'h.{l}.attn.c_proj')
            if add is not None and l == BLOCK:
                o[:, -1] += add.to(dt)
            x = x + o
            u = lin(ln(x, f'h.{l}.ln_2'), f'h.{l}.mlp.c_fc')
            x = x + lin(.5 * u * (1 + torch.tanh(math.sqrt(2 / math.pi) * (u + .044715 * u ** 3))), f'h.{l}.mlp.c_proj')
            if l == BLOCK:
                mid = x.clone()
        lp = torch.log_softmax((ln(x[:, -1], 'ln_f') @ g('wte.weight').T).double(), -1)
    return lp, torch.stack(P), torch.stack(Z), mid, PF


def head_vector(N, heads, zmean):
    """Sum over heads of mean z @ that head's rows of c_proj, no bias."""
    return sum(zmean[l][h].double() @ N['sd'][f'transformer.h.{l}.attn.c_proj.weight'][h * N['dh']:(h + 1) * N['dh']].double() for l, h in heads)


def score_heads(N):
    rows = np.random.default_rng(0).integers(1000, 20000, (50, 64))
    pre, prv, j = [], [], np.arange(64)
    for b in range(5):
        r = rows[10 * b:10 * b + 10]
        PF = forward(N, np.concatenate([np.full((10, 1), BOS), r, r], 1), full=True)[4]
        pre.append(np.stack([p[:, :, 65 + j, 2 + j].double().mean((0, 2)).numpy() for p in PF]))
        prv.append(np.stack([p[:, :, 1 + j, j].double().mean((0, 2)).numpy() for p in PF]))
    return np.mean(pre, 0), np.mean(prv, 0)


@functools.lru_cache(None)
def tokenizer():
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained('gpt2')
    assert t.encode('a') == [64] and t.convert_tokens_to_ids('<|endoftext|>') == BOS
    return t


@functools.lru_cache(None)
def core_prompts():
    d = B.items()
    return {f'{p}/{x}': B.cell_prompts(tokenizer(), d, f'{p}/{x}') for p in CORE for x in 'MU'}


@functools.lru_cache(None)
def allowed_keys():
    return {k: [set(q['demo']) - set(q['vals']) for q in v] for k, v in core_prompts().items()}


def named_contrasts(s, _f=B.contrasts):
    c = _f(s)
    return {'pair1_gap': c.pop('common_gap'), 'pair2_gap': c.pop('rare_gap'), **c}


B.PAIRS = [B.PAIRS[0], ('~', '^')] + B.PAIRS[2:]
for _f in (build, head_sets, forward, head_vector, score_heads, allowed_keys):
    setattr(B, _f.__name__, _f)
B.contrasts = named_contrasts


# ---------------------------------------------------------------- mass control with 4 or 8 heads
def triples(el):
    return np.array(list(itertools.combinations(el, 3)))


def masses(att, heads, tr):
    hs = np.array(heads)
    row = att[hs[:, 0], hs[:, 1]]
    return row[:, tr[:, 0]] + row[:, tr[:, 1]] + row[:, tr[:, 2]]


def total(att, I, vals):
    T = 0.0
    for l, h in I:
        T += float(att[l, h, vals].sum())
    return T


def control_pool(I, prev):
    prev = np.asarray(prev, float)
    return [x for x in ALL if x not in {tuple(i) for i in I} and prev[x] < .2]


def perms(prompts, pool):
    """P11 generator order: one head permutation per row, length groups then batches of 16; restarts for every cell."""
    rng = np.random.default_rng(307)
    return {i: [pool[j] for j in rng.permutation(len(pool))] for idx in B.groups(prompts) for i in idx}


def control_pick(att, vals, el, I, heads, n):
    T, S, cuts, tr = total(att, I, vals), 0.0, [], triples(el)
    m, free = masses(att, heads, tr), np.ones(len(heads), bool)
    for r in range(n, 0, -1):
        d = np.where(free[:, None], np.abs(m - (T - S) / r), np.inf)
        a, b = np.unravel_index(int(np.argmin(d)), d.shape)  # first minimum: head order, then triple order
        S += float(m[a, b]); free[a] = False
        cuts.append([int(x) for x in (*heads[a], *tr[b])])
    return dict(target=T, removed=S, cuts=cuts)


def run_audit(prompts, I, P, prev, n):
    pool = control_pool(I, prev)
    assert len(pool) >= n, 'control pool'
    order = perms(prompts, pool)
    rec = [control_pick(P[i], q['vals'], sorted(set(q['demo']) - set(q['vals'])), I, order[i], n) for i, q in enumerate(prompts)]
    return dict(mass_mae=float(np.mean([abs(e['target'] - e['removed']) for e in rec])), control=rec)


def control_masks(N, prompts, I, P, prev, F=(), n=4):
    a = run_audit(prompts, I, P, prev, n)
    return B.cut_masks(N, prompts, a['control']), a['mass_mae'], a['control']


B.control_masks = control_masks


def structure(cuts, pool, el, n):
    """Reason the cuts are illegal whatever the attention values, or None."""
    heads = [tuple(c[:2]) for c in cuts]
    if len(cuts) != n or len(set(heads)) != n or not set(heads) <= set(pool):
        return 'heads'
    if not all(len(c) == 5 and c[2] < c[3] < c[4] and set(c[2:]) <= set(el) for c in cuts):
        return 'keys'


def replay(att, vals, el, I, pool, cuts, tol=1e-5):
    """P12: structurally legal archived cuts on fresh attention. T, S and every step that is not nearest, as (r, excess)."""
    T, S, left, tr, bad = total(att, I, vals), 0.0, list(pool), triples(el), []
    for r, (l, h, *ks) in zip(range(len(cuts), 0, -1), cuts):
        m = float(att[l, h, ks[0]] + att[l, h, ks[1]] + att[l, h, ks[2]])
        ex = abs(m - (T - S) / r) - float(np.abs(masses(att, left, tr) - (T - S) / r).min())
        if not ex <= tol:
            bad.append((r, ex))
        S += m
        left.remove((l, h))
    return T, S, bad


# ---------------------------------------------------------------- archive checks
def audit_max(a, n):
    return max(float(a['audits'][str(n)][k]['mass_mae']) for k in AUDIT)


def check_attempts(run, att):
    """Order, completeness and the .40 decision for one run. True if a step qualified."""
    assert att, (run, 'no attempts')
    for e in att:
        s = np.asarray(e['scores'], float)
        assert s.shape == (2, 12, 12) and np.isfinite(s).all() and (s >= 0).all(), (run, e['step'], 'scores')
    top = [float(np.max(e['scores'][0])) for e in att]
    if is_dev(run):
        assert [e['step'] for e in att] == ['main']
        return True
    assert [e['step'] for e in att] == STEPS[:len(att)] and all(x < PREFIX_MIN for x in top[:-1]), (run, 'attempt order')
    assert top[-1] >= PREFIX_MIN or len(att) == len(STEPS), (run, 'missing attempt')
    return top[-1] >= PREFIX_MIN


def validate(a, heads=None, heads_sha=None):
    run, ck = a['run'], a['cells']
    assert set(ck) == B.cell_keys(False), set(ck) ^ B.cell_keys(False)
    for key, c in ck.items():
        lp, arm = np.asarray(c['lp'], float), key.split('/')[-1]
        assert lp.shape == (100 if arm in ('swap', 'swap_random') else 400, 4) and np.isfinite(lp).all(), (run, key, 'lp')
        if arm in ('M', 'U'):
            assert B._finite(c['cos']), (run, key, 'cos')
        for name, tol, want in [('stock_lp', 1e-4, arm in ('M', 'U')), ('single_lp', .005, key[:2] in CORE and arm in ('M', 'U', 'Z'))]:
            if want:
                s = np.asarray(c[name], float)
                assert s.shape == (20, 4) and np.abs(s - lp[SUB]).max() <= tol, (run, key, name)
                assert name == 'stock_lp' or (B.wins(s) == B.wins(lp[SUB])).all(), (run, key, 'batch label')
    assert a['repo'] == repo(run) or run == 'tiny', a['repo']
    assert a['block'] == BLOCK and a['fv'] is None and not a.get('function') and B._finite_pos(a['seconds']), (run, 'metadata')
    assert a['flags'] == dict.fromkeys(FLAGS, run != 'gpt2'), (run, 'attention flags')
    qual, last = check_attempts(run, a['attempts']), a['attempts'][-1]
    assert qual and all(a[k] == last[k] for k in ('step', 'revision', 'weight_oid', 'scores')), (run, 'archive is not the qualifying attempt')
    if heads is not None:
        assert heads[run] == a['attempts'] and a['heads_sha256'] == heads_sha, (run, 'heads.json')
    I, R, _ = head_sets(*a['scores'])
    assert [tuple(x) for x in a['induction']] == I and [tuple(x) for x in a['random']] == R, (run, 'head sets')
    for p in CORE:
        for t in TASKS:
            v = a['vectors'][p + '/'][t]
            assert B.norms_ok(v) and (run == 'tiny' or all(len(x) == 768 for x in v)), (run, p, t, 'vectors')
    n = 8 if audit_max(a, 4) > MASS else 4
    assert a['n_control'] == n and set(a['audits']) == {'4', str(n)}, (run, 'control head count')
    pool = control_pool(I, a['scores'][1])
    for m, aud in a['audits'].items():
        assert set(aud) == set(AUDIT), (run, m, 'audit cells')
        for k, c in aud.items():
            assert len(c['control']) == 400
            for i, e in enumerate(c['control']):
                assert B._finite(e['target']) and B._finite(e['removed']), (run, m, k, i)
                bad = structure(e['cuts'], pool, allowed_keys()[k[:-1]][i], int(m))
                assert bad is None, (run, m, k, i, bad)
            err = float(np.mean([abs(e['target'] - e['removed']) for e in c['control']]))
            assert B._finite(c['mass_mae']) and abs(err - c['mass_mae']) <= 1e-9, (run, m, k, 'mass_mae')
    for k in AUDIT:
        assert all(ck[k][f] == a['audits'][str(n)][k][f] for f in ('mass_mae', 'control')), (run, k, 'cell differs from its audit')


# ---------------------------------------------------------------- decisions
SEQUENCE = {
    'entry': lambda s: [s['delta'][0], s['delta'][1]],
    'knockout': lambda s: [s['M'] - s['MI'], (s['M'] - s['MI']) - (s['U'] - s['UI']), s['MC'] - s['MI'] if s['mass'] <= MASS else 0.0],
    'rescue': lambda s: [s['rescue'] - s['U'], s['rescue'] - s['random'], s['rescue'] - s['donor_u']],
    'form_specific': lambda s: [s['form_specific']]}
CLAIMS = {None: 'All four R3 tests also pass in five CRFM GPT-2 Small runs at the selected steps',
          'entry': 'The behavior is not shown at the selected steps; nothing about the mechanism',
          'knockout': 'Behavior present; dependence on these links not shown',
          'rescue': 'The dependence test also passes; recovery not shown',
          'form_specific': 'Dependence and partial recovery tests also pass'}


def decide(S):
    """S: {run: seed values, or None when no step reached .40}."""
    assert set(S) == set(RUNS), 'missing run'
    have = [s for s in S.values() if s is not None]
    out = {'descriptive': B.describe(have) if have else None}
    if len(have) < len(RUNS):
        return dict(out, testable=False, claim='Not testable at these steps; the behavior was not measured in that seed', unmeasured=[r for r in S if S[r] is None])
    out.update(testable=True, p={}, positive={}, reject={})
    run, failed = 0.0, None
    for h, f in SEQUENCE.items():
        x = np.array([f(s) for s in have])
        ps = [B.sign_p(x[:, j]) for j in range(x.shape[1])]
        run = max([run] + ps)
        out['positive'][h] = (np.round(x, 12) > 0).sum(0).tolist()
        out['p'][h], out['reject'][h] = {'raw': max(ps), 'adjusted': run}, run <= ALPHA
        failed = failed or (None if run <= ALPHA else h)
    return dict(out, claim=CLAIMS[failed])


def analyse(folder, inv=None):
    path = os.path.join(folder, 'heads.json')
    heads, G, S, rep = json.load(open(path)), B.golds(B.items()), {}, {}
    assert set(heads) == set(RUNS), 'heads.json runs'
    for run in RUNS:
        if not check_attempts(run, heads[run]):
            S[run] = None
            continue
        a = json.load(open(os.path.join(folder, f"{run}-t{heads[run][-1]['step']}.json")))
        validate(a, heads, sha(path))
        for e in heads[run] if inv is not None else []:
            weight_check(run, e, inv)
        S[run] = B.seed_values(a, G)
        rep[run] = dict(step=a['step'], n_control=a['n_control'], mass=S[run]['mass'], mass_valid=S[run]['mass'] <= MASS,
                        layers=B.layers(a), per_form=B.per_form(a['cells'], G))
    return dict(decide(S), runs=rep, eight_control_heads=sum(r['n_control'] == 8 for r in rep.values()),
                at_16000=[r for r in rep if rep[r]['step'] == 16000])


# ---------------------------------------------------------------- weights
def check_inventory(inv):
    hexed = lambda x, n: isinstance(x, str) and re.fullmatch(f'[0-9a-f]{{{n}}}', x)
    for run in RUNS:
        t = {k: v for k, v in inv[repo(run)].items() if k.startswith('checkpoint-')}
        assert len(t) == TAGS[run] and {f'checkpoint-{s}' for s in STEPS} <= set(t), (run, 'tags', len(t))
        for k, e in inv[repo(run)].items():
            assert hexed(e['revision'], 40) and set(e['weights']) == {'pytorch_model.bin'} and hexed(e['weights']['pytorch_model.bin'], 64), (run, k)
        for s in STEPS:
            oid = t[f'checkpoint-{s}']['weights']['pytorch_model.bin']
            assert [k for k, e in inv[repo(run)].items() if e['weights']['pytorch_model.bin'] == oid] == [f'checkpoint-{s}'], (run, s, 'shared weights')


def weight_check(run, e, inv):
    want = inv[repo(run)][f"checkpoint-{e['step']}"]
    assert e['revision'] == want['revision'] and e['weight_oid'] == want['weights']['pytorch_model.bin'], (run, e['step'], 'weight identity')


def same_tensors(hf, raw):
    """The loaded model holds exactly the file's tensors: nothing missing, reinitialised, reshaped or left over."""
    raw = {k if k.startswith(('transformer.', 'lm_head.')) else 'transformer.' + k: v for k, v in raw.items()}
    sd = {k: v for k, v in hf.state_dict().items() if not re.search(r'\.attn\.(masked_)?bias$', k)}
    assert set(sd) - set(raw) <= {'lm_head.weight'}, ('missing from file', sorted(set(sd) - set(raw))[:5])
    extra = [k for k in raw if k not in sd and not re.search(r'\.attn\.(masked_)?bias$', k)]
    assert not extra, ('unexpected in file', extra[:5])
    for k in set(sd) & set(raw):
        assert sd[k].shape == raw[k].shape and bool((sd[k] == raw[k].to(sd[k].dtype)).all()), ('differs from file', k)


def load(run, e, weight_file):
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import GPT2LMHeadModel
    B.local_weights(dict(run=run, repo=repo(run), revision=e['revision'], weight_file=weight_file, weight_oid=e['weight_oid']))
    hf = GPT2LMHeadModel.from_pretrained(repo(run), revision=e['revision'], dtype=torch.float32, attn_implementation='eager',
                                         use_safetensors=weight_file.endswith('.safetensors')).eval()
    assert all(bool(getattr(hf.config, f)) == (run != 'gpt2') for f in FLAGS), (run, 'attention flags')
    assert (hf.config.n_layer, hf.config.n_head, hf.config.n_embd) == (12, 12, 768) and hf.dtype == torch.float32
    path = hf_hub_download(repo(run), weight_file, revision=e['revision'])
    if weight_file.endswith('.safetensors'):
        from safetensors.torch import load_file
        same_tensors(hf, load_file(path))
    else:
        same_tensors(hf, torch.load(path, map_location='cpu', weights_only=True))
    return hf


# ---------------------------------------------------------------- fresh pass
def fresh_core(hf, a, load_attempt=None):
    """Every check on one run. Returns failures (kind hold, T, S or cut), flags and the errors measured."""
    import torch
    torch.set_grad_enabled(False)
    N, tok, d = net(hf, torch.float32), tokenizer(), B.items()
    cands = B.cand_ids(tok, d)
    c400, fails, flags, errs = np.concatenate([cands[100:200]] * 4), [], [], {}
    hold = lambda where, what: fails.append(dict(kind='hold', where=where, what=what))

    def close(name, x, y, tol):
        e = float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float))))
        errs[name] = (e, tol)
        if not e <= tol:  # NaN fails
            hold(name, e)

    def cmp(key, lp, rows):
        ref = np.asarray(a['cells'][key]['lp'], float)[rows]
        close(f'lp/{key}', lp, ref, .005)
        bad = [int(r) for r, x, y in zip(rows, B.wins(lp), B.wins(ref)) if x != y]
        if bad:
            hold(f'labels/{key}', bad)
    for e in a['attempts']:
        last = e is a['attempts'][-1]
        pre, prv = score_heads(N if last else net(load_attempt(e), torch.float32))
        close(f"prefix/{e['step']}", pre, e['scores'][0], 1e-5)
        close(f"previous/{e['step']}", prv, e['scores'][1], 1e-5)
        if (pre.max() >= PREFIX_MIN) != (np.max(e['scores'][0]) >= PREFIX_MIN) and not is_dev(a['run']):
            hold(f"step decision/{e['step']}", float(pre.max()))
    I, R, _ = head_sets(pre, prv)
    for name, mine in (('induction', I), ('random', R)):
        if [tuple(x) for x in a[name]] != mine:
            hold(name, mine)
    fresh_mass, C, sel = {m: {} for m in a['audits']}, a['cells'], lambda f: (lambda j: f(SUB[j]))
    pool = control_pool(I, prv)
    for key in ['none'] + [f'{p}/{x}' for p in PREFIXES for x in B.BASE_ARMS]:
        p, arm = (key.split('/') + [''])[:2]
        pr = B.cell_prompts(tok, d, key)
        full = arm in ('M', 'U')
        if not full:
            cmp(key, B.run_cells(N, [pr[i] for i in SUB], c400[SUB])[0], SUB)
            continue
        lp, P, _, mids = B.run_cells(N, pr, c400, keep=True)
        cmp(key, lp[SUB], SUB)
        stock = np.stack([torch.log_softmax(hf(torch.as_tensor([pr[i]['ids']])).logits[0, -1].double(), -1).numpy()[c400[i]] for i in SUB])
        close(f'stock/{key}', lp[SUB], stock, .005)  # P12's limit; the plan's 1e-4 is for the adapter's stock_lp
        cos = lambda u, v: np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)
        close(f'cos/{key}', np.mean([np.mean([cos(mids[i][-1], mids[i][s]) for s in q['seps']]) for i, q in enumerate(pr)]), C[key]['cos'], 1e-5)
        if p not in CORE:
            continue
        S = [pr[i] for i in SUB]
        arms = lambda name, **k: cmp(f'{p}/{name}', B.run_cells(N, S, c400[SUB], **k)[0], SUB)
        for tag, hs in (('I', I), ('A', ALL)):
            arms(arm + tag, mask=sel(B.knock_masks(N, pr, hs, lambda i: pr[i]['vals'])))
        ck = key + 'C'
        for m, aud in a['audits'].items():
            TS = []
            for i, e in enumerate(aud[ck]['control']):
                at = dict(cell=ck, row=i, n=int(m))
                el = sorted(set(pr[i]['demo']) - set(pr[i]['vals']))
                bad = structure(e['cuts'], pool, el, int(m))
                if bad:
                    hold(f'structure/{ck}/{m}', (i, bad))
                    continue
                t, s, steps = replay(P[i], pr[i]['vals'], el, I, pool, e['cuts'])
                TS.append((t, s))
                for kind, x, ref, lim in (('T', t, e['target'], 1e-5), ('S', s, e['removed'], 1e-5 * int(m) / 4)):
                    g = f'{kind}/{ck}/{m}'
                    errs[g] = (max(abs(x - ref), errs.get(g, (0, 0))[0]), lim)
                    if not abs(x - ref) <= lim:
                        fails.append(dict(at, kind=kind, error=abs(x - ref), limit=lim))
                fails.extend(dict(at, kind='cut', r=r, excess=ex) for r, ex in steps)
            if TS:
                fresh_mass[m][ck] = float(np.mean([abs(t - s) for t, s in TS]))
                close(f'mass/{ck}/{m}', fresh_mass[m][ck], aud[ck]['mass_mae'], 1e-5)
        used = C[ck]['control']  # replayed even when a cut check failed; impossible positions are already on hold
        if all(all(0 <= x < len(pr[i]['ids']) for x in c[2:]) and tuple(c[:2]) in ALL for i in SUB for c in used[i]['cuts']):
            arms(arm + 'C', mask=sel(B.cut_masks(N, pr, used)))
        if arm == 'M':
            continue
        arms('block', mask=sel(B.knock_masks(N, pr, ALL, lambda i: pr[i]['demo'])))
        vec = B.donor_vectors(N, tok, d, p, I, R, cands)
        for t in TASKS:
            for j, name in enumerate(('I', 'random', 'donor_u')):
                close(f'vectors/{p}/{t}/{name}', vec[t][j].numpy(), a['vectors'][p + '/'][t][j], 1e-5)
        for j, name in enumerate(('rescue', 'random', 'donor_u')):
            arms(name, add=sel(lambda i: vec[TASKS[i // 100]][j]))
        for j, name in enumerate(('swap', 'swap_random')):
            v = vec['v_ger'][j] * vec['v_past'][0].norm() / vec['v_ger'][j].norm()
            cmp(f'{p}/{name}', B.run_cells(N, [pr[o] for o in OFFSETS], cands[[100 + o for o in OFFSETS]], add=lambda i: v)[0], OFFSETS)
    for m, f in fresh_mass.items():
        x, y = audit_max(a, int(m)), max(f.values(), default=math.nan)
        if (x > MASS) != (y > MASS):
            (flags.append if abs(x - y) <= 1e-5 else lambda w: hold('mass side', w))((m, x, y))
    return dict(run=a['run'], step=a['step'], checks=len(errs), n_failures=len(fails), failures=fails, flags=flags, worst=worst(errs), errs=errs)


def worst(errs):
    out = {}
    for name, (e, tol) in errs.items():
        g = name.split('/')[0]
        if g not in out or not e <= out[g]['max_error']:
            out[g] = {'max_error': e, 'limit': tol, 'at': name}
    return out


def fresh(run):
    assert run in RUNS
    registered()
    path = os.path.join(RESULTS, 'heads.json')
    heads, inv = json.load(open(path)), json.load(open(INVENTORY))
    check_inventory(inv)
    for e in heads[run]:
        weight_check(run, e, inv)
    same_tokenizer(run, heads[run][-1]['revision'])
    step = heads[run][-1]['step']
    if not check_attempts(run, heads[run]):  # no archive: the four rejected steps are still recomputed
        import torch
        bad = []
        for e in heads[run]:
            pre, prv = score_heads(net(load(run, e, 'pytorch_model.bin'), torch.float32))
            if not np.abs(np.stack([pre, prv]) - e['scores']).max() <= 1e-5 or pre.max() >= PREFIX_MIN:
                bad.append(dict(kind='hold', where=f"attempt/{e['step']}", what=float(pre.max())))
        return dict(run=run, step=None, n_failures=len(bad), failures=bad)
    a = json.load(open(os.path.join(RESULTS, f'{run}-t{step}.json')))
    validate(a, heads, sha(path))
    get = lambda e: load(run, e, 'pytorch_model.bin')
    return fresh_core(get(a['attempts'][-1]), a, get)


def same_tokenizer(run, rev):
    from transformers import AutoTokenizer
    other, d = AutoTokenizer.from_pretrained(repo(run), revision=rev), B.items()
    for key in ['none'] + [f'{p}/{x}' for p in PREFIXES for x in B.BASE_ARMS]:
        f = lambda t: [q['ids'] for q in B.cell_prompts(t, d, key, rows=range(200))]
        assert f(tokenizer()) == f(other), (run, 'tokenizer')


def rehearse(path):
    a = json.load(open(path))
    assert a['run'] == 'gpt2', 'only the gpt2 dev archive may be rehearsed'
    hp = os.path.join(os.path.dirname(path), 'heads.json')
    validate(a, json.load(open(hp)), sha(hp))
    return fresh_core(load('gpt2', a['attempts'][-1], a['weight_file']), a)


# ---------------------------------------------------------------- rounding release
def row_attention(N, prompts, rows):
    """Clean final-row attention for some rows, computed in their scoring batches. {row: float64 [L,H,T]}"""
    out = {}
    for idx in B.groups(prompts):
        if set(idx) & set(rows):
            P = forward(N, [prompts[i]['ids'] for i in idx])[1]
            assert P.dtype == N['dtype']
            out.update({i: P[:, n].double().numpy() for n, i in enumerate(idx) if i in rows})
    return out


def release_row(a, f, prompts, order, mine, theirs):
    """One failure. mine, theirs = (float32, float64) attention from verifier and scorer. Returns reasons to keep the hold."""
    q, e = prompts[f['row']], a['audits'][str(f['n'])][f['cell']]['control'][f['row']]
    el, I, why = sorted(set(q['demo']) - set(q['vals'])), [tuple(x) for x in a['induction']], []
    if not all(np.isfinite(x).all() for x in (*mine, *theirs)):
        return dict(f, hold=['nonfinite attention'])
    tr, out = triples(el), {}
    cutsum = lambda att, cuts: sum(float(att[l, h, x] + att[l, h, y] + att[l, h, z]) for l, h, x, y, z in cuts)
    if abs(total(theirs[0], I, q['vals']) - e['target']) > 1e-9 or abs(cutsum(theirs[0], e['cuts']) - e['removed']) > 1e-9:
        why.append('scorer attention does not reproduce its archive')
    if theirs[1].dtype != np.float64 or np.array_equal(theirs[1], theirs[1].astype(np.float32)):
        why.append('scorer rerun is not float64')
    d64 = max(abs(total(mine[1], I, q['vals']) - total(theirs[1], I, q['vals'])), abs(cutsum(mine[1], e['cuts']) - cutsum(theirs[1], e['cuts'])),
              float(np.abs(masses(mine[1], order, tr) - masses(theirs[1], order, tr)).max()))
    out['float64_difference'] = d64
    if not d64 <= 1e-6:
        why.append('float64 reruns disagree')
    if f['kind'] in 'TS' and not f['error'] <= 5 * f['limit']:
        why.append('error above five times its limit')
    if f['kind'] == 'cut':
        done, r = e['cuts'][:f['n'] - f['r']], f['r']
        pick = e['cuts'][f['n'] - r]
        left = [h for h in order if h not in {tuple(c[:2]) for c in done}]
        at = (left.index(tuple(pick[:2])), tr.tolist().index(pick[2:]))
        D, D1 = (np.abs(masses(x, left, tr) - (total(x, I, q['vals']) - cutsum(x, done)) / r) for x in (mine[0], theirs[0]))
        if at != np.unravel_index(int(np.argmin(D1)), D1.shape):  # first minimum in P11 order: head order, then triple order
            why.append("archived pick is not the scorer's own choice")
        gap = float(np.abs(D - D1).max())
        out.update(max_difference=gap, excess=float(D[at] - D.min()))
        if not gap <= 1e-4 or not D[at] - D.min() <= 2 * gap:
            why.append('distance difference too large for rounding')
    return dict(f, **out, hold=why)


def release(a, fails, prompts_of, mine, theirs):
    """prompts_of(cell) -> prompts; mine(cell, row), theirs(cell, row) -> (float32, float64) attention."""
    out = [dict(f, hold=['not a rounding failure']) for f in fails if f['kind'] == 'hold']
    rows = [f for f in fails if f['kind'] != 'hold']
    orders = {c: perms(prompts_of(c), control_pool(a['induction'], a['scores'][1])) for c in {f['cell'] for f in rows}}
    for f in rows:
        r = release_row(a, f, prompts_of(f['cell']), orders[f['cell']][f['row']], mine(f['cell'], f['row']), theirs(f['cell'], f['row']))
        if f['kind'] == 'cut' and any(g is not f and g['kind'] in ('cut', 'S') and all(g[k] == f[k] for k in ('cell', 'row', 'n')) for g in rows):
            r['hold'].append('another check on this row fails')
        out.append(r)
    return dict(run=a['run'], release=not any(r['hold'] for r in out), rows=out)


def release_cli(path, npz):
    import torch
    a = json.load(open(path))
    hp = os.path.join(os.path.dirname(path), 'heads.json')
    if a['run'] != 'gpt2':
        registered()
    validate(a, json.load(open(hp)), sha(hp))
    get = lambda e: load(a['run'], e, a['weight_file'])
    hf, z = get(a['attempts'][-1]), np.load(npz)
    fails = fresh_core(hf, a, get)['failures']
    nets, pr = [net(hf, t) for t in (torch.float32, torch.float64)], lambda c: core_prompts()[c[:-1]]
    need = {c: {f['row'] for f in fails if f.get('cell') == c} for c in AUDIT}
    att = {c: [row_attention(n, pr(c), rows) for n in nets] for c, rows in need.items() if rows}

    def theirs(c, i):
        x, y = z[f'{c}|{i}|f32'], z[f'{c}|{i}|f64']
        assert x.shape == y.shape == att[c][0][i].shape
        return x.astype(np.float64), y
    return release(a, fails, pr, lambda c, i: (att[c][0][i], att[c][1][i]), theirs)


# ---------------------------------------------------------------- registration
PINNED = ['maintrack/r3t/' + x for x in ('R3T_PLAN.md', 'score.py', 'verify_r3t_claude2b.py', 'weight_oids.json')] + [
    'maintrack/r3/R3_PLAN.md', 'maintrack/r3/verify_r3_claude2b.py', 'stage0/items_icl.json']


def registered(root=ROOT):
    """Refuse any CRFM work unless the plan is final, every pin matches the disk and one commit URL is recorded."""
    plan = open(os.path.join(root, 'maintrack/r3t/R3T_PLAN.md')).read()
    assert not re.search('not registered|unregistered|draft', '\n'.join(plan.split('\n')[:4]), re.I), 'plan header still says draft or not registered'
    man, pins, urls = os.path.join(root, 'maintrack/r3t/R3T.sha256'), {}, 0
    assert os.path.exists(man), 'no R3T.sha256'
    for line in open(man).read().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        if line.startswith('registered:'):
            assert B.COMMIT.match(line), 'registration URL'
            urls += 1
            continue
        m = re.fullmatch(r'([0-9a-f]{64})  (\S+)', line)
        assert m and m[2] not in pins and not os.path.isabs(m[2]) and '..' not in m[2].split('/'), ('manifest line', line)
        pins[m[2]] = m[1]
    assert urls == 1, 'exactly one registration URL is required'
    assert set(PINNED) <= set(pins), ('unpinned', sorted(set(PINNED) - set(pins)))
    for who in ('claude2b', 'claude3'):
        assert any(re.fullmatch(rf'maintrack/r3t/forecast_r3t_{who}\w*\.md', p) for p in pins), ('no pinned forecast', who)
    for p, want in pins.items():
        assert sha(os.path.join(root, p)) == want, ('pin differs from disk', p)


# ---------------------------------------------------------------- self-test
def refuses(f, *a, **k):
    try:
        f(*a, **k)
    except (AssertionError, KeyError):
        return True
    return False


def tiny_hf(on=True, seed=0):
    """Tiny random GPT-2 with the real layer and head counts and weights large enough for uneven attention."""
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(seed)
    c = GPT2Config(n_embd=48, n_layer=12, n_head=12, n_positions=256, initializer_range=.3, **dict.fromkeys(FLAGS, on))
    c._attn_implementation = 'eager'
    return GPT2LMHeadModel(c).eval()


def finish(a, run, step, lp=None):
    """Add the R3T fields to an R3-style archive."""
    a.update(run=run, repo=repo(run), step=step, revision='0' * 40, weight_oid='0' * 64, weight_file='pytorch_model.bin', torch='x', seconds=1.0,
             block=BLOCK, fv=None, function=None, flags=dict.fromkeys(FLAGS, True), n_control=4)
    a['induction'], a['random'] = [list(map(list, x)) for x in (a['induction'], a['random'])]
    a['attempts'] = [dict(step=step, revision=a['revision'], weight_oid=a['weight_oid'], scores=a['scores'])]
    a['audits'] = {'4': {k: {f: a['cells'][k][f] for f in ('mass_mae', 'control')} for k in AUDIT}}
    for key, c in a['cells'].items():
        if key[3:] in ('M', 'U'):
            c['stock_lp'] = [list(c['lp'][r]) for r in SUB]
        if key[:2] in CORE and key[3:] in ('M', 'U', 'Z'):
            c['single_lp'] = [list(c['lp'][r]) for r in SUB]
    return a


def selftest_rules():
    import copy, tempfile
    # depth-matched draw: same layer, then nearest with ties to the lower, never reused, repeatable
    pre, prv = np.full((12, 12), .5), np.zeros((12, 12))
    pre[5, 0], pre[5, 1], pre[8, 2], pre[8, 3] = .9, .8, .7, .6
    pre[5, 4] = pre[3, 1] = pre[7, 6] = pre[9, 7] = pre[11, 0] = .05
    I, R, _ = head_sets(pre, prv)
    assert I == [(5, 0), (5, 1), (8, 2), (8, 3)] and R == [(5, 4), (3, 1), (7, 6), (9, 7)], (I, R)
    prv[9, 7] = .2
    assert head_sets(pre, prv)[1][3] == (11, 0)
    pre[11, 0] = .1
    assert refuses(head_sets, pre, prv)
    # greedy control against a plain loop, 4 and 8 heads, with exact ties
    rg = np.random.default_rng(11)
    for n in (4, 8) * 15:
        att = rg.integers(0, 5, (3, 4, 9)) / 16
        Ih, vals, el = [(0, 1), (2, 3)], [3, 6, 8], [1, 2, 4, 5, 7]
        pool = [(l, h) for l in range(3) for h in range(4) if (l, h) not in Ih]
        order = [pool[j] for j in rg.permutation(len(pool))]
        T, S, left, want = sum(att[l, h, v] for l, h in Ih for v in vals), 0.0, list(order), []
        for r in range(n, 0, -1):
            _, i, t = min((abs(sum(att[h][k] for k in t) - (T - S) / r), i, t) for i, h in enumerate(left) for t in itertools.combinations(el, 3))
            h = left.pop(i)
            S += sum(att[h][k] for k in t); want.append([*h, *t])
        assert control_pick(att, vals, el, Ih, order, n) == dict(target=T, removed=S, cuts=want)
        assert replay(att, vals, el, Ih, pool, want) == (T, S, []) and structure(want, pool, el, n) is None
        assert structure(want[:-1] + want[:1], pool, el, n) == 'heads' and structure(want, pool, el[1:], n) in ('keys', None)
        assert structure([[*Ih[0], 1, 2, 4]] + want[1:], pool, el, n) == 'heads' and structure([want[0][:2] + [2, 1, 4]] + want[1:], pool, el, n) == 'keys'
    # decisions
    s = dict(delta=[.2, .2, 0, 0], M=.7, U=.5, MI=.5, UI=.4, MA=.5, UA=.3, MC=.65, UC=.5, rescue=.6, random=.5, donor_u=.5, block=.4, switch=[0] * 4,
             form_specific=.05, past_rate=None, M_answer_mass=3., U_answer_mass=.3, answer_mass_by_arm=None, without_base=None, mediator=0., prior=0., mass=.12)
    D = lambda **k: decide({r: dict(s, **(k if i == 2 else {})) for i, r in enumerate(RUNS)})  # one odd seed of five
    assert D()['claim'] == CLAIMS[None] and D()['p']['form_specific']['adjusted'] == 1 / 32
    for h, ks in {'entry': [dict(delta=[.2, 0, 1, 1]), dict(delta=[-.1, .2, 0, 0])],
                  'knockout': [dict(MI=.7), dict(UI=.3), dict(MC=.5), dict(mass=.1200001)],
                  'rescue': [dict(rescue=.5), dict(random=.6), dict(donor_u=.6 + 1e-14)], 'form_specific': [dict(form_specific=0)]}.items():
        for k in ks:
            o = D(**k)
            assert o['claim'] == CLAIMS[h] and not o['reject'][h] and o['p'][h]['raw'] == 6 / 32, (h, k)
            assert [x for x in SEQUENCE if o['reject'][x]] == list(SEQUENCE)[:list(SEQUENCE).index(h)]
    o = decide({r: None if i == 4 else s for i, r in enumerate(RUNS)})
    assert not o['testable'] and 'p' not in o and o['unmeasured'] == RUNS[4:] and len(o['descriptive']['contrasts']) == 4
    assert refuses(decide, {r: s for r in RUNS[1:]})
    # attempts
    sc = lambda top: [(np.full((12, 12), .01) + top * np.eye(12)[:, :12] * np.eye(12)[0]).tolist(), np.zeros((12, 12)).tolist()]
    A = lambda *tops, steps=STEPS: [dict(step=st, scores=sc(t - .01)) for st, t in zip(steps, tops)]
    assert check_attempts(RUNS[0], A(.41)) and check_attempts(RUNS[0], A(.1, .2, .5)) and not check_attempts(RUNS[0], A(.1, .2, .3, .39))
    for bad in (A(.1), A(.1, .2), A(.5, .6), A(.1, .5, steps=[16000, 30000]), A(.5, steps=[20000]), []):
        assert refuses(check_attempts, RUNS[0], bad)
    edge = A(.41); edge[0]['scores'][0] = (np.full((12, 12), .40)).tolist()
    assert check_attempts(RUNS[0], edge)
    # archives, end to end through the folder analysis
    tmp = tempfile.mkdtemp(prefix='r3t-')

    def write(eff=True, edit=None, drop=None):
        arch = {}
        for i, r in enumerate(RUNS):
            arch[r] = finish(B.synth_archive(np.random.default_rng(20 + i), r, eff), r, 16000)
        if edit:
            edit(arch)
        json.dump({r: x['attempts'] for r, x in arch.items() if r != drop}, open(os.path.join(tmp, 'heads.json'), 'w'))
        for r, x in arch.items():
            x['vectors'] = {p: {t: [(v * 768)[:768] for v in vs] for t, vs in q.items()} for p, q in x['vectors'].items()}
            x['heads_sha256'] = sha(os.path.join(tmp, 'heads.json'))
            json.dump(x, open(os.path.join(tmp, f"{r}-t{x['step']}.json"), 'w'))
        return tmp
    o = analyse(write())
    assert o['claim'] == CLAIMS[None] and o['eight_control_heads'] == 0 and o['at_16000'] == RUNS, (o['claim'], o['positive'])
    assert 'pair1_gap' in o['descriptive']['contrasts'][0] and 'common_gap' not in o['descriptive']['contrasts'][0]
    assert analyse(write(False))['claim'] == CLAIMS['knockout'] and refuses(analyse, write(drop=RUNS[1]))

    def edits(f):
        return lambda arch: f(arch[RUNS[3]])
    nan = float('nan')
    cells = lambda k, f, v: edits(lambda x: x['cells'][k].__setitem__(f, v))
    row = lambda x, k, f, v: x['cells'][k][f][3].__setitem__(1, v)
    for name, bad in {
        'nan lp': edits(lambda x: row(x, '00/MI', 'lp', nan)), 'nan cos': cells('20/U', 'cos', nan), 'stock': edits(lambda x: row(x, '30/M', 'stock_lp', 9.)),
        'single': edits(lambda x: row(x, '10/Z', 'single_lp', 9.)), 'flags': edits(lambda x: x['flags'].__setitem__(FLAGS[0], False)),
        'block': edits(lambda x: x.__setitem__('block', 5)), 'count': edits(lambda x: x.__setitem__('n_control', 8)),
        'random heads': edits(lambda x: x['random'].reverse()), 'revision': edits(lambda x: x.__setitem__('revision', 'f' * 40)),
        'missing cell': edits(lambda x: x['cells'].pop('11/swap')), 'mass': cells('01/UC', 'mass_mae', .02),
        'audit cell': edits(lambda x: x['audits']['4'].pop('00/MC')), 'no single': edits(lambda x: x['cells']['00/M'].pop('single_lp')),
        'late step': edits(lambda x: (x.__setitem__('step', 20000), x['attempts'][0].__setitem__('step', 20000)))}.items():
        assert refuses(analyse, write(edit=bad)), name

    def over(arch, final=.01):  # four heads miss the limit, eight are used
        x = arch[RUNS[3]]
        ok = allowed_keys()
        x['audits'] = {'4': {k: dict(mass_mae=.2, control=[dict(target=.5, removed=.3, cuts=e['cuts']) for e in x['cells'][k]['control']]) for k in AUDIT},
                       '8': {k: dict(mass_mae=final, control=[dict(target=.5, removed=.5 - final, cuts=[[0, h] + sorted(s)[:3] for h in range(8)]) for s in ok[k[:-1]]]) for k in AUDIT}}
        x['n_control'] = 8
        for k in AUDIT:
            x['cells'][k].update(x['audits']['8'][k])
    o = analyse(write(edit=over))
    assert o['claim'] == CLAIMS[None] and o['eight_control_heads'] == 1
    o = analyse(write(edit=lambda x: over(x, .125)))
    assert o['claim'] == CLAIMS['knockout'] and o['positive']['knockout'] == [5, 5, 4] and not o['runs'][RUNS[3]]['mass_valid']
    # inventory and registration gate
    h = lambda x, n: hashlib.sha256(x.encode()).hexdigest()[:n]
    inv = {repo(r): {t: dict(revision=h(r + t, 40), weights={'pytorch_model.bin': h(t + r, 64)})
                     for t in [f'checkpoint-{s}' for s in STEPS] + [f'checkpoint-{i}' for i in range(TAGS[r] - 4)]} for r in RUNS}
    check_inventory(inv)
    e = dict(step=16000, revision=h(RUNS[0] + 'checkpoint-16000', 40), weight_oid=h('checkpoint-16000' + RUNS[0], 64))
    weight_check(RUNS[0], e, inv)
    assert refuses(weight_check, RUNS[0], dict(e, step=20000), inv)
    for f in (lambda x: x.pop('checkpoint-7'), lambda x: x['checkpoint-7']['weights'].__setitem__('pytorch_model.bin', e['weight_oid']),
              lambda x: x['checkpoint-7']['weights'].__setitem__('training_args.bin', 'a' * 64)):
        bad = copy.deepcopy(inv)
        f(bad[repo(RUNS[0])])
        assert refuses(check_inventory, bad)
    url = 'registered: https://github.com/lukeli170/pythia-format-prereg/commit/' + 'a' * 40
    tree = {p: p for p in PINNED + [f'maintrack/r3t/forecast_r3t_{w}.md' for w in ('claude2b', 'claude3')]}

    def gate(url=url, drop=None, edit=None, head='**Final. Registered.**'):
        root = tempfile.mkdtemp(prefix='r3treg-')
        files, man = dict(tree, **{PINNED[0]: f'# R3T\n\n{head}\n'}), []
        for p, x in files.items():
            os.makedirs(os.path.dirname(os.path.join(root, p)), exist_ok=True)
            open(os.path.join(root, p), 'w').write(x + ('!' if p == edit else ''))
            man += [f'{h(x, 64)}  {p}'] * (p != drop)
        open(os.path.join(root, 'maintrack/r3t/R3T.sha256'), 'w').write('\n'.join(man + [url]))
        return not refuses(registered, root)
    assert gate() and not gate('') and not gate(url[:-1]) and not gate(url + '\n' + url) and not gate(head='Draft for review. Not registered.')
    assert not any(gate(drop=p) or gate(edit=p) for p in tree)
    print('rules OK')


def selftest_forward():
    import torch
    torch.set_grad_enabled(False)
    pr = B.cell_prompts(tokenizer(), B.items(), '00/M')[:3]
    for on in (True, False):
        hf = tiny_hf(on)
        N, N64 = net(hf, torch.float32), net(hf, torch.float64)
        for q in pr:
            ids = torch.as_tensor([q['ids']])
            ref = torch.log_softmax(hf(ids).logits[:, -1].double(), -1)
            assert float((forward(N, ids)[0] - ref).abs().max()) < 1e-4
            assert float((forward(dict(N, inverse=not on), ids)[0] - ref).abs().max()) > 1e-2  # the flag matters here
        # float64: against the stock model in double, on its path without the float32 cast
        hd = tiny_hf(on).double()
        for b in hd.transformer.h:
            b.attn.reorder_and_upcast_attn = False
        o = hd(ids, output_attentions=True)
        lp, P, *_ = forward(N64, ids)
        assert P.dtype == torch.float64 and float((lp - torch.log_softmax(o.logits[:, -1].double(), -1)).abs().max()) < 1e-9
        assert float((P[:, 0] - torch.stack([x[0, :, -1] for x in o.attentions])).abs().max()) < 1e-12
        if on:  # the stock reordered path cannot run in float64, so it can never serve as the diagnostic
            hd.transformer.h[0].attn.reorder_and_upcast_attn = True
            try:
                hd(ids); raise AssertionError('stock path now accepts float64')
            except RuntimeError:
                pass
    # weights compared with the file
    hf = tiny_hf()
    raw = {k.removeprefix('transformer.'): v.clone() for k, v in hf.state_dict().items() if k != 'lm_head.weight'}
    same_tensors(hf, raw)
    same_tensors(hf, dict(raw, **{'h.0.attn.masked_bias': torch.tensor(-1e4)}))
    k = 'h.3.attn.c_proj.weight'
    for bad in ({q: v for q, v in raw.items() if q != k}, dict(raw, **{k: raw[k].T}), dict(raw, **{k: raw[k][:-1]}), dict(raw, extra=raw[k])):
        assert refuses(same_tensors, hf, bad)
    # masks, patch position and head vectors
    hf = tiny_hf()
    N, ids = net(hf, torch.float32), torch.as_tensor([pr[0]['ids']])
    lp, P, Z, mid, _ = forward(N, ids)
    mk = {1: np.zeros((1, 12, ids.shape[1]), bool)}
    mk[1][0, 2, pr[0]['vals']] = True
    Pm = forward(N, ids, mask=mk)[1]
    keep = [i for i in range(ids.shape[1]) if i not in pr[0]['vals']]
    assert float(Pm[1, 0, 2, pr[0]['vals']].abs().max()) == 0 and torch.allclose(Pm[1, 0, 2, keep], P[1, 0, 2, keep] / P[1, 0, 2, keep].sum(), atol=1e-6)
    assert torch.equal(Pm[0], P[0]) and torch.equal(Pm[1, 0, 1], P[1, 0, 1])
    add = torch.randn(1, 48)
    seen = {}
    hook = hf.transformer.h[BLOCK].attn.c_proj.register_forward_hook(lambda m, i, o: o.index_put((torch.tensor([0]), torch.tensor([o.shape[1] - 1])), o[:, -1] + add))
    h2 = hf.transformer.h[BLOCK].attn.c_proj.register_forward_pre_hook(lambda m, i: seen.update(z=i[0]))
    ref = torch.log_softmax(hf(ids).logits[:, -1].double(), -1)  # stock model, patch added after the attention projection
    hook.remove(); h2.remove()
    assert float((forward(N, ids, add=add)[0] - ref).abs().max()) < 1e-4 and float((ref - lp).abs().max()) > 1e-2
    allh = head_vector(N, [(BLOCK, h) for h in range(12)], {BLOCK: Z[BLOCK, 0]})
    c = hf.transformer.h[BLOCK].attn.c_proj
    assert float((allh - (c(seen['z'])[0, -1] - c.bias).double()).abs().max()) < 1e-5  # all heads together give the projection without bias
    print('forward OK')


def selftest_roundtrip():
    import copy, torch
    global MASS
    torch.set_grad_enabled(False)
    hf, tok, d = tiny_hf(), tokenizer(), B.items()
    N = net(hf, torch.float32)
    a = finish(B.selfwrite(N, tok, d, K), 'tiny', 'main')
    limit = MASS
    cands = np.concatenate([B.cand_ids(tok, d)[100:200]] * 4)

    def eight(x):
        x = copy.deepcopy(x)
        x['audits']['8'], x['n_control'] = {}, 8
        for k in AUDIT:
            pr = core_prompts()[k[:-1]]
            aud = run_audit(pr, [tuple(i) for i in x['induction']], B.run_cells(N, pr, cands, keep=True)[1], np.asarray(x['scores'][1]), 8)
            x['audits']['8'][k] = aud
            x['cells'][k].update(aud, lp=B.run_cells(N, pr, cands, mask=B.cut_masks(N, pr, aud['control']))[0].tolist())
        return json.loads(json.dumps(x))
    a = json.loads(json.dumps(a))
    top = audit_max(a, 4)
    for x, lim in ((a, top + 1e-3), (eight(a), top - 1e-3)):  # the limit is moved so that both head counts are exercised
        MASS = lim
        validate(x)
        o = fresh_core(hf, x)
        assert o['n_failures'] == 0 and not o['flags'] and o['checks'] == (195 if x['n_control'] == 4 else 219), (o['failures'][:5], o['flags'], o['checks'])
    b = x
    # planted errors are each found, and cut checks do not hide later checks
    y = copy.deepcopy(b)
    y['cells']['00/MI']['lp'][24][0] += .01
    y['cells']['11/block']['lp'][49][2] = float('nan')
    y['vectors']['01/']['v_ger'][2][0] += .01
    y['audits']['4']['10/UC']['control'][7]['target'] += 3e-5
    rec = y['audits']['8']['00/MC']['control'][24]
    rec['cuts'][0], rec['cuts'][7] = rec['cuts'][7], rec['cuts'][0]
    y['audits']['4']['01/MC']['control'][9]['cuts'][1] = y['audits']['4']['01/MC']['control'][9]['cuts'][0]
    y['cells']['00/MC']['lp'][24][1] += .01
    got = fresh_core(hf, y)['failures']
    names = {f.get('where') or (f['kind'], f['cell'], f['row'], f['n']) for f in got}
    assert {'lp/00/MI', 'lp/11/block', 'vectors/01/v_ger/donor_u', 'lp/00/MC', 'structure/01/MC/4', ('T', '10/UC', 7, 4), ('cut', '00/MC', 24, 8)} <= names, names
    for f, v in (('random', y['random'][::-1]), ('flags', dict(b['flags'], **{FLAGS[0]: False}))):
        assert refuses(validate, dict(b, **{f: v}))
    # band at the limit: flagged inside 1e-5, held outside
    MASS = top - 5e-6
    z = copy.deepcopy(b)
    for k in AUDIT:
        z['audits']['4'][k]['mass_mae'] -= 9e-6
    o = fresh_core(hf, z)
    assert o['n_failures'] == 0 and [f[0] for f in o['flags']] == ['4'], (o['failures'][:3], o['flags'])
    MASS = top - 1e-3
    # a rejected earlier step is recomputed, and a flipped .40 decision holds the verdict even inside 1e-5
    global PREFIX_MIN
    keep, other = PREFIX_MIN, tiny_hf(seed=1)
    pre, prv = score_heads(net(other, torch.float32))
    y = dict(copy.deepcopy(b), run=RUNS[0])
    y['attempts'] = [dict(step=16000, scores=[pre.tolist(), prv.tolist()]), dict(y['attempts'][0], step=20000)]
    o = fresh_core(hf, y, lambda e: other)
    assert o['n_failures'] == 0 and o['checks'] == 221, (o['failures'][:3], o['checks'])
    PREFIX_MIN = float(pre.max()) + 2e-6
    y['attempts'][0]['scores'][0] = (pre + 4e-6).tolist()
    assert [f['where'] for f in fresh_core(hf, y, lambda e: other)['failures']] == ['step decision/16000']
    PREFIX_MIN, MASS = keep, limit
    selftest_release(a, N, net(hf, torch.float64))
    print('round trip OK')


def selftest_release(a, N, N64):
    import copy
    cell = '00/MC'
    pr, I = core_prompts()[cell[:-1]], [tuple(x) for x in a['induction']]
    pool = control_pool(I, a['scores'][1])
    order, rows = perms(pr, pool), list(range(60))
    m32, m64 = row_attention(N, pr, rows), row_attention(N64, pr, rows)
    assert max(np.abs(m32[i] - m64[i]).max() for i in rows) < 1e-5
    rg = np.random.default_rng(5)
    el = lambda i: sorted(set(pr[i]['demo']) - set(pr[i]['vals']))
    pr1 = lambda c: pr

    def scorer(eps):
        """A scorer whose float32 attention is off by up to eps, choosing cuts from its own values."""
        x, att = copy.deepcopy(a), {i: m32[i] + rg.uniform(-eps, eps, m32[i].shape) for i in rows}
        fails = []
        for i in rows:
            e = x['audits']['4'][cell]['control'][i] = control_pick(att[i], pr[i]['vals'], el(i), I, order[i], 4)
            t, s, bad = replay(m32[i], pr[i]['vals'], el(i), I, pool, e['cuts'])
            fails += [dict(kind=k, cell=cell, row=i, n=4, error=abs(p - q), limit=1e-5) for k, p, q in (('T', t, e['target']), ('S', s, e['removed'])) if abs(p - q) > 1e-5]
            fails += [dict(kind='cut', cell=cell, row=i, n=4, r=r, excess=ex) for r, ex in bad]
        return x, att, fails
    judge = lambda x, att, f, other=m64: release(x, f, pr1, lambda c, i: (m32[i], m64[i]), lambda c, i: (att[i], other[i]))
    x, att, fails = scorer(8e-6)
    cuts = [f for f in fails if f['kind'] == 'cut']
    lone = [f for f in cuts if sum(g['row'] == f['row'] and g['kind'] in ('cut', 'S') for g in fails) == 1]
    assert lone and [f for f in fails if f['kind'] == 'T'], (len(fails), len(cuts))
    o = judge(x, att, lone)
    assert o['release'], o['rows']
    o = judge(x, att, [f for f in fails if f['kind'] == 'T'])
    assert all((r['hold'] == []) == (r['error'] <= 5e-5) for r in o['rows']) and any(r['hold'] == [] for r in o['rows']) and judge(x, att, [])['release']
    f = lone[0]
    held = lambda o, why: not o['release'] and any(why in h for r in o['rows'] for h in r['hold'])
    assert held(judge(x, att, [f, dict(f, r=f['r'] % 4 + 1)]), 'another check') and held(judge(x, att, [f, dict(f, kind='S', error=2e-5, limit=1e-5)]), 'another check')
    assert held(judge(x, att, [f, dict(kind='hold', where='structure', what=0)]), 'not a rounding')
    assert held(judge(x, att, [dict(f, kind='T', error=5.1e-5, limit=1e-5)]), 'five times')
    assert held(judge(x, att, [f], {i: v + 2e-6 for i, v in m64.items()}), 'disagree')
    assert held(judge(x, att, [f], {i: v.astype(np.float32).astype(np.float64) for i, v in m64.items()}), 'not float64')
    assert held(judge(x, m32, [f]), 'reproduce')
    w = copy.deepcopy(x)  # a scorer that takes its second-best head at the first step: a real error, whatever the rounding
    i = f['row']
    c0 = control_pick(att[i], pr[i]['vals'], el(i), I, [h for h in order[i] if h != tuple(x['audits']['4'][cell]['control'][i]['cuts'][0][:2])], 4)
    w['audits']['4'][cell]['control'][i] = c0
    g = dict(kind='cut', cell=cell, row=i, n=4, r=4, excess=0.)
    assert held(judge(w, att, [g]), "scorer's own choice")
    # Codex #42/#43: an exact tie must go to the first head in P11 order, and a nonfinite value in an unused triple blocks release
    q, hs, e = dict(vals=[1, 2, 3], demo=[1, 2, 3, 4, 5, 6]), pool[:5], 2. ** -13
    base = np.zeros((12, 12, 8)); base[I[0]][1] = 1.
    for h, m in zip(hs, (.25, .25, .25, .25 + e, .25 + e)):
        base[h][4] = m
    base[..., 7] = .1  # not a float32 number, and never used
    for case, last, want in (('valid', 3, []), ('tie', 4, ["archived pick is not the scorer's own choice"]), ('nan', 3, ['nonfinite attention']), ('worse', 3, ["archived pick is not the scorer's own choice"])):
        cuts, me, th = [[*hs[j], 4, 5, 6] for j in (0, 1, 2, last)], base.copy(), base.copy()
        if case == 'worse':  # the pick is worse than the next head by about 5e-13
            th[hs[4]][4] -= 5e-13
        me[hs[4 if last == 3 else 3]][4] -= 2. ** -16
        th64 = me.copy()
        if case == 'nan':
            th64[hs[4]][4] = np.nan
        arch = dict(induction=I, audits={'4': {cell: dict(control=[dict(target=1., removed=sum(th[h[0], h[1], 4] for h in cuts), cuts=cuts)])}})
        got = release_row(arch, dict(kind='cut', cell=cell, row=0, n=4, r=1, excess=2. ** -16), [q], hs, (me, me), (th, th64))
        assert got['hold'] == want, (case, got)
    x, att, fails = scorer(3e-3)
    assert held(judge(x, att, [f for f in fails if f['kind'] == 'cut']), 'too large')


if __name__ == '__main__':
    arg = sys.argv[1:]
    if arg == ['--selftest'] or arg[:1] == ['--selftest'] and arg[1] in ('rules', 'forward', 'roundtrip'):
        for name in arg[1:] or ('rules', 'forward', 'roundtrip'):
            globals()['selftest_' + name]()
        print('selftest OK', *arg[1:])
    elif arg[:1] == ['--describe']:
        x = json.load(open(arg[1]))
        validate(x)
        G = B.golds(B.items())
        print(json.dumps({**B.describe([B.seed_values(x, G)]), 'layers': B.layers(x), 'n_control': x['n_control'], 'mass_4': audit_max(x, 4), 'per_form': B.per_form(x['cells'], G)}, indent=1))
    elif arg[:1] in (['--rehearse'], ['--fresh']):
        r = (rehearse if arg[0] == '--rehearse' else fresh)(arg[1])
        r.pop('errs', None)
        print(json.dumps(r, indent=1))
        sys.exit(1 if r['n_failures'] else 0)
    elif arg[:1] == ['--release']:
        r = release_cli(arg[1], arg[2])
        print(json.dumps(r, indent=1))
        sys.exit(0 if r['release'] else 1)
    else:
        assert arg == []
        registered()
        inv = json.load(open(INVENTORY))
        check_inventory(inv)
        print(json.dumps(analyse(RESULTS, inv), indent=1))
