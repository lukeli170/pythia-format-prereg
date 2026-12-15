"""Phase 1 Family B pilot items: Claude-3's B4 city family (familyB/FAMILY_B.md, familyB/candidates.json; read-only here).
Query = a city; tasks b_country / b_language / b_continent / b_capital; the four answers ARE the candidate set (Lyon -> France /
French / Europe / Paris). Same-candidate family, so family-mean zero-shot accuracy is <= 1/4.
Construction rules, from FAMILY_B.md:
  - drop the ambiguous names Nice, Valencia, Granada, Birmingham, Alexandria, Petersburg;
  - demos (3 per item) come from other countries, and NONE of the query's candidates appears anywhere in the demos, as key or
    as any task's value (the demo keys are shared across the 4 tasks, so the check covers all four value sets);
  - the 3 demos come from 3 different countries; rng = Random("familyB"); demos are drawn per item.
3 items per query (about 210 per task). Single-token checks were done in familyB/candidates.py; the boundary check is
maintrack/phase0/tokenizer_test.py.
usage: .venv/bin/python -B maintrack/phase1/make_familyB.py   -> maintrack/phase1/items_familyB.json"""
import hashlib, json, random

T = ("b_country", "b_language", "b_continent", "b_capital")
DROP = {"Nice", "Valencia", "Granada", "Birmingham", "Alexandria", "Petersburg"}
rows = [r for r in json.load(open("familyB/candidates.json"))["B4_city"]["kept"] if r[0] not in DROP]
rng = random.Random("familyB")
skel, short = [], []
for r in rows:
    q, cands = r[0], set(r[1:])
    pool = [d for d in rows if d[1] != r[1] and not (set(d) & (cands | {q}))]
    if len({d[1] for d in pool}) < 3:
        short.append(q); continue
    for _ in range(3):
        demos = rng.sample(pool, 3)
        while len({d[1] for d in demos}) < 3:   # three different countries
            demos = rng.sample(pool, 3)
        skel.append((r, demos, rng.sample(r[1:], 4)))
items = {t: [dict(demos=[[d[0], d[i + 1]] for d in demos], query=r[0], candidates=c, answer=c.index(r[i + 1]), split="all")
             for r, demos, c in skel] for i, t in enumerate(T)}
for it in items["b_country"]:
    assert len(set(it["candidates"])) == 4 and it["query"] not in it["candidates"]
for t in T:
    for it in items[t]:
        assert not ({w for d in it["demos"] for w in d} & (set(it["candidates"]) | {it["query"]}))
blob = json.dumps(items, separators=(",", ":"), ensure_ascii=False).encode()
open("maintrack/phase1/items_familyB.json", "wb").write(blob)
print({t: len(v) for t, v in items.items()}, "queries", len({x["query"] for x in items["b_country"]}), "dropped (too few demos):", short)
from collections import Counter
print("answer per task:", {t: Counter(x["candidates"][x["answer"]] for x in items[t]).most_common(3) for t in T})
print("e.g.", items["b_continent"][0])
print("maintrack/phase1/items_familyB.json sha256", hashlib.sha256(blob).hexdigest())
