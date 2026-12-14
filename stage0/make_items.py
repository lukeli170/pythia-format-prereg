"""Stage 0 item pool -> stage0/items.json. Each item: demos [[k, v] x3 or more], query, candidates (4 words), answer (index), split.

- Original tasks (capital, antonym, plural, successor, lookup): exploratory_curriculum.items() with the registered v3 word lists,
  untouched. Self-check: rendered with "fs|:" and "fs|" they reproduce layout_items.json v3 (lines_colon, lines) exactly.
- New tasks (past_tense, singular, num_successor): 200 items, each with a UNIQUE single-token query. The pool is shuffled and cut
  in two halves; items 0-99 ("train") take query, demos and distractors only from half A, items 100-199 ("test") only from half B,
  so the two Pilot B splits share no query (a word can still recur, e.g. find->found / found->founded). Distractors: 3 other answers from the same half; num_successor uses n-1, n+2, n+10.
  comparative was planned but has only 58 single-token pairs (< 200), so it is not built.
- Harder control candidates (pick rule in analyse.py): lookup8 (8 pairs), lookup_conj (2x2 two-word keys, so one matching
  token is not enough), lookup_case (context keys capitalised, query lower case). Candidates are in-context values.
- Liu et al. 2026 pilot tasks (Pilot A): their rows (github.com/KaiserWhoLearns/ElementalTask dataset/, commit 82a0d57) with a
  single-token answer; 200 items, unique queries when the task has >= 200 rows, else queries repeat; 3 demos and 3 distractor
  answers from the same task.

usage: .venv/bin/python -B stage0/make_items.py
"""
import ast, csv, hashlib, json, random, sys
sys.argv = ["x"]
sys.path[:0] = [".", "stage0"]
import exploratory_curriculum as ec
from common import render
from transformers import AutoTokenizer
import word_lists as W

N = 200
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
one = lambda w: len(tok.encode(" " + w)) == 1
items = {}

# original tasks, exactly as registered
old = ec.PAIRS
# the registered v3 word lists, read from source: importing make_layout_items would rewrite layout_items.json
node = next(n for n in ast.parse(open("make_layout_items.py").read()).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "V2")
ec.PAIRS = eval(compile(ast.Expression(node.value), "V2", "eval"))
orig = ec.items(tok)
ec.PAIRS = old
v3 = json.load(open("layout_items.json"))
for task, rows in orig.items():
    items[task] = [dict(demos=[list(p) for p in r[0]], query=r[1], candidates=r[2], answer=r[3], split="all") for r in rows]
    for it, ref in zip(items[task], v3[task]):
        assert render("fs|:", it["demos"], it["query"]) == ref["prompts"]["lines_colon"]
        assert render("fs|", it["demos"], it["query"]) == ref["prompts"]["lines"]
        assert it["candidates"] == ref["candidates"] and it["answer"] == ref["answer"]


def pool(text):
    out, qs, ans = [], set(), set()
    for q, a in (p.split() for p in text.replace("\n", " ").split(",")):
        if one(q) and one(a) and q != a and q not in qs and a not in ans:
            out.append((q, a)); qs.add(q); ans.add(a)
    return out


def split_items(task, pairs, distract=None):
    rng = random.Random(task)
    pairs = rng.sample(pairs, len(pairs))
    halves = (pairs[:len(pairs) // 2], pairs[len(pairs) // 2:])
    assert min(map(len, halves)) >= N // 2 + 3, (task, len(pairs))
    out = []
    for name, half in zip(("train", "test"), halves):
        for q, a in half[:N // 2]:
            rest = [p for p in half if p[0] != q]
            demos = rng.sample(rest, 3)
            wrong = distract(q) if distract else [p[1] for p in rng.sample(rest, 3)]
            cands = rng.sample(wrong + [a], 4)
            out.append(dict(demos=[list(p) for p in demos], query=q, candidates=cands, answer=cands.index(a), split=name))
    return out


items["past_tense"] = split_items("past_tense", pool(W.PAST))
items["singular"] = split_items("singular", pool(W.SINGULAR))
nums = [n for n in range(10, 1000) if all(one(str(m)) for m in (n - 1, n, n + 1, n + 2, n + 10))]
items["num_successor"] = split_items("num_successor", [(str(n), str(n + 1)) for n in nums],
                                     lambda q: [str(int(q) - 1), str(int(q) + 2), str(int(q) + 10)])

# harder control candidates
nouns = [w for w in ec.NOUNS if one(w)]
ADJ = [w for w in "red blue green black white old new big small hot cold dark".split() if one(w)]


def lookup(name, make):
    rng = random.Random(name)
    out = []
    for _ in range(N):
        demos, q = make(rng)
        vals = [v for _, v in demos]
        cands = rng.sample([v for v in vals if v != demos[q][1]], 3) + [demos[q][1]]
        cands = rng.sample(cands, 4)
        out.append(dict(demos=[list(p) for p in demos], query=demos[q][0], candidates=cands,
                        answer=cands.index(demos[q][1]), split="all"))
    return out


def l8(rng):
    w = rng.sample(nouns, 16)
    return list(zip(w[:8], w[8:])), rng.randrange(8)


def conj(rng):
    a, n, v = rng.sample(ADJ, 2), rng.sample(nouns, 6), None
    keys = [f"{x} {y}" for x in a for y in n[:2]]
    rng.shuffle(keys)
    return list(zip(keys, n[2:])), rng.randrange(4)


def case(rng):
    w = rng.sample(nouns, 8)
    return [(k.capitalize(), v) for k, v in zip(w[:4], w[4:])], rng.randrange(4)


items["lookup8"], items["lookup_conj"], items["lookup_case"] = lookup("lookup8", l8), lookup("lookup_conj", conj), lookup("lookup_case", case)
for it in items["lookup_case"]:
    it["query"] = it["query"].lower()

# Liu et al. pilot tasks
LIU = ["first_letter", "uppercase", "translate_sp_eng", "translate_fr_eng", "translate_sp_eng_first", "translate_fr_eng_first", "upper_first"]
D = "stage0/ext/ElementalTask/dataset/"
rows = [(r["category_name"], r["question"], r["answer"]) for r in csv.DictReader(open(D + "simple.csv"))]
rows += [(r["category_name"], r["input"], r["output"]) for r in csv.DictReader(open(D + "compositional.csv"))]
for task in LIU:
    rng = random.Random(task)
    rs = list(dict.fromkeys((q, a) for t, q, a in rows if t == task and one(a)))
    answers = sorted({a for _, a in rs})
    qs = rng.sample(rs, N) if len(rs) >= N else [rs[i % len(rs)] for i in rng.sample(range(N), N)]
    out = []
    for q, a in qs:
        demos = rng.sample([r for r in rs if r[0] != q], 3)
        cands = rng.sample(rng.sample([x for x in answers if x != a], 3) + [a], 4)
        out.append(dict(demos=[list(p) for p in demos], query=q, candidates=cands, answer=cands.index(a), split="all"))
    items["liu:" + task] = out

for t, v in items.items():
    assert len(v) == N and all(len(set(it["candidates"])) == 4 and all(one(c) for c in it["candidates"]) for it in v), t
    if t in ("past_tense", "singular", "num_successor"):
        tr, te = ({it["query"] for it in v if it["split"] == s} for s in ("train", "test"))
        assert len(tr | te) == N and not (tr & te), t
blob = json.dumps(items, separators=(",", ":"), ensure_ascii=False).encode()
open("stage0/items.json", "wb").write(blob)
print({t: len(v) for t, v in items.items()})
print("stage0/items.json sha256", hashlib.sha256(blob).hexdigest())
