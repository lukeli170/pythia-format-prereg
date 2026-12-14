"""Stage 0 tokenizer audit (GPT-NeoX BPE, the Pythia tokenizer) and the panel lock -> stage0/token_audit.json, stage0/panel.json.

For every candidate delimiter d (pile_count.DELIMS) in the few-shot format "fs|d", plus "qa|", and for every item of every task:
 (a) d is ONE token, with the same id in every item and position;
 (b) the prompt's tokens are exactly the concatenation of its pieces' tokens (no merge across key|delim|" value"|"\\n"),
     every in-context value is one token, and for every candidate c: tokens(prompt + " " + c) == tokens(prompt) + [id(" " + c)],
     so the answer token id is the same in every format;
 (c) position shift: " :" must keep the id of ":"; if not, the position-shifted arm is dropped.
Zero-shot "zs|d" is checked with (b) too.
Lock (rules fixed in pile_count.py's docstring before counting): realistic panel = top 3 by Pile count among delimiters passing (a)
and (b) for every non-Liu task, excluding " :", " ->", " =>", ",", ";", RARE, and "\\t" when tab+space is < 10% of tab lines.
Rare control = lowest-count member of RARE that passes.

usage: .venv/bin/python -B stage0/audit_tokens.py
"""
import hashlib, json, sys
sys.argv = ["x"]
sys.path.insert(0, "stage0")
from common import render, segments
from pile_count import DELIMS, RARE
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
enc = lambda s: tok.encode(s)
items = json.load(open("stage0/items.json"))
counts = json.load(open("stage0/pile_counts.json"))["counts"]


def check(fmt):
    fails, delim_ids = {}, set()
    for task, its in items.items():
        bad = 0
        for it in its:
            p = render(fmt, it["demos"], it["query"])
            seg = segments(fmt, it["demos"], it["query"])
            assert "".join(s for s, _ in seg) == p
            pieces = [(enc(s), r) for s, r in seg]
            ok = [t for ids, _ in pieces for t in ids] == enc(p)
            ok &= all(len(ids) == 1 for ids, r in pieces if r in ("delim", "value"))
            delim_ids |= {ids[0] for ids, r in pieces if r == "delim" and len(ids) == 1}
            base = enc(p)
            ok &= all(enc(p + " " + c) == base + enc(" " + c) and len(enc(" " + c)) == 1 for c in it["candidates"])
            bad += not ok
        fails[task] = bad
    return dict(fails=fails, delim_ids=sorted(delim_ids))


res = {}
for d in DELIMS:
    for kind in ("fs", "zs"):
        r = check(f"{kind}|{d}")
        r["one_token_delim"] = kind == "zs" or len(r["delim_ids"]) == 1 and all(len(enc(x + d)) == len(enc(x)) + 1 for x in ("France", "\ncat"))
        res[f"{kind}|{d}"] = r
for f in ("qa|", "fs|", "zs|"):
    res[f] = check(f)
core = [t for t in items if not t.startswith("liu:")]
passes = lambda f: res[f].get("one_token_delim") is not False and all(res[f]["fails"][t] == 0 for t in core)
shift_same = enc("France :")[-1] == enc("France:")[-1]
c = counts["\t"]
tab_natural = c["space"] >= 0.1 * (c["space"] + c["nospace"])
excluded = {" :", " ->", " =>", ",", ";"} | set(RARE) | (set() if tab_natural else {"\t"})
ranked = sorted((d for d in DELIMS if d not in excluded and passes(f"fs|{d}")), key=lambda d: -counts[d]["space"])
rare = min((d for d in RARE if passes(f"fs|{d}")), key=lambda d: (counts[d]["space"], RARE.index(d)))
panel = dict(realistic=ranked[:3], ranked_candidates=[(d, counts[d]["space"]) for d in ranked], no_delimiter="", rare=rare,
             qa="qa|", arrow=" ->", position_shift_kept=shift_same, tab_natural=tab_natural,
             tab_counts=c, items_sha256=hashlib.sha256(open("stage0/items.json", "rb").read()).hexdigest(),
             audit_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest())
json.dump(res, open("stage0/token_audit.json", "w"), indent=1, ensure_ascii=False)
json.dump(panel, open("stage0/panel.json", "w"), indent=1, ensure_ascii=False)
for f, r in res.items():
    nf = {t: n for t, n in r["fails"].items() if n}
    print(f"{f!r:10} delim ids {r['delim_ids'][:3]} one-token {r.get('one_token_delim', 'n/a')}  pass(core) {passes(f)}  fails {nf}")
print(f"position shift ' :' keeps ':' id: {shift_same} ({enc('France :')[-1]} vs {enc('France:')[-1]})")
print("PANEL", json.dumps(panel, ensure_ascii=False))
