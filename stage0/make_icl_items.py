"""v2 (after Claude-2 #66-#68, Claude-3 #7): verbs family gains v_base (walk -> walk), so copying the query is a scored task and the
family-mean bound becomes 1/4; the numbers family (one-bit direction rule, Claude-2 #66 H1) and match:word_first (Pilot A, dead) are
dropped. v1 is kept as stage0/items_icl_v1.json.

Same-candidate task families ("pure ICL"): the query and the 4 candidates are IDENTICAL across the tasks of a family; only the
demonstrations say which transformation is wanted. A zero-shot prompt is the same for every task of a family, so it can be right
in at most one of them: family-mean zero-shot accuracy <= 1/4 (v2; 1/3 in v1), and anything above that needs the demos.
Also removes Claude-2's #64 shortcut: every candidate is a form of the query (verbs) or a number next to it (numbers).

verbs:   v_past (walk -> walked), v_ger (walk -> walking), v_3sg (walk -> walks); candidates {base, past, gerund, 3sg}.
         Forms by rule from the past-tense list (doubling copied from the past form); a verb is kept only if all four forms are
         single tokens and distinct (a misspelled rule output is almost never a single GPT-NeoX token).
numbers: n_succ (n -> n+1), n_pred (n -> n-1), n_plus10 (n -> n+10); candidates {n-1, n+1, n+2, n+10}.
200 items per task, unique queries, 100 train / 100 test with disjoint queries, demos only from the item's own half; the SAME
queries and demo words in every task of a family.

usage: .venv/bin/python -B stage0/make_icl_items.py
"""
import hashlib, json, random, sys
sys.path.insert(0, "stage0")
import word_lists as W
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
one = lambda w: len(tok.encode(" " + w)) == 1
N = 200


def gerund(b, past):
    if past == b + b[-1] + "ed":
        return b + b[-1] + "ing"
    if b.endswith("ie"):
        return b[:-2] + "ying"
    if b.endswith("e") and not b.endswith(("ee", "ye", "oe")):
        return b[:-1] + "ing"
    return b + "ing"


def third(b):
    special = {"have": "has", "do": "does", "go": "goes", "be": "is"}
    if b in special:
        return special[b]
    if b.endswith(("s", "sh", "ch", "x", "z", "o")):
        return b + "es"
    if b.endswith("y") and b[-2] not in "aeiou":
        return b[:-1] + "ies"
    return b + "s"


assert gerund("stop", "stopped") == "stopping" and gerund("make", "made") == "making" and gerund("die", "died") == "dying"
assert gerund("visit", "visited") == "visiting" and gerund("see", "saw") == "seeing"
assert third("watch") == "watches" and third("try") == "tries" and third("play") == "plays"

verbs = []
for b, p in (x.split() for x in W.PAST.replace("\n", " ").split(",")):
    forms = (b, p, gerund(b, p), third(b))
    if len(set(forms)) == 4 and all(map(one, forms)) and b not in {v[0] for v in verbs}:
        verbs.append(forms)
nums = [n for n in range(10, 1000) if all(one(str(m)) for m in (n - 1, n, n + 1, n + 2, n + 10))]
numbers = [(str(n), str(n - 1), str(n + 1), str(n + 2), str(n + 10)) for n in nums]


def family(name, pool, tasks, cand_of):
    """pool rows: tuples whose element 0 is the query; tasks: {task: index of the answer in the row}"""
    rng = random.Random(name)
    pool = rng.sample(pool, len(pool))
    halves = (pool[:len(pool) // 2], pool[len(pool) // 2:])
    assert min(map(len, halves)) >= N // 2 + 3, (name, len(pool))
    skel = []
    for split, half in zip(("train", "test"), halves):
        for row in half[:N // 2]:
            demos = rng.sample([r for r in half if r[0] != row[0]], 3)
            cands = rng.sample(cand_of(row), 4)
            skel.append((split, row, demos, cands))
    return {t: [dict(demos=[[d[0], d[i]] for d in demos], query=row[0], candidates=cands, answer=cands.index(row[i]), split=split)
                for split, row, demos, cands in skel] for t, i in tasks.items()}


items = {}
items.update(family("verbs", verbs, {"v_past": 1, "v_ger": 2, "v_3sg": 3, "v_base": 0}, lambda r: list(r)))
for fam in (("v_past", "v_ger", "v_3sg", "v_base"),):
    a, *rest = fam
    for t in rest:   # identical queries, candidates and demo words across a family
        assert all(x["query"] == y["query"] and x["candidates"] == y["candidates"] and [d[0] for d in x["demos"]] == [d[0] for d in y["demos"]]
                   for x, y in zip(items[a], items[t]))
    for t in fam:
        assert len({x["query"] for x in items[t]}) == N and all(one(c) for x in items[t] for c in x["candidates"])
blob = json.dumps(items, separators=(",", ":"), ensure_ascii=False).encode()
open("stage0/items_icl.json", "wb").write(blob)
print(f"verbs with 4 single-token forms: {len(verbs)}; numbers: {len(numbers)}")
print("e.g.", items["v_ger"][0], items["v_base"][0], sep="\n")
print("stage0/items_icl.json sha256", hashlib.sha256(blob).hexdigest())
