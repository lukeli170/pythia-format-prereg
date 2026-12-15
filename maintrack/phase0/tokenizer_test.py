"""Phase 0 item 0.7: tokenizer test on Pythia (GPT-NeoX BPE) and OLMo-2 (dolma2/cl100k BPE). Same checks as stage0/audit_tokens.py (b):
the prompt's tokens are exactly its pieces' tokens (key | delim | " value" | "\\n" never merge), every delimiter and in-context value is one token,
and every answer choice c is one token with tokens(prompt + " " + c) == tokens(prompt) + [id(" " + c)].
Run over every task of stage0/items.json (Studies 4-5 + Liu tasks) and stage0/items_icl.json (Study 6), for every delimiter in
stage0/pile_count.DELIMS plus no delimiter, in few-shot, zero-shot, Q/A and the ':' <-> ' -' mismatch both ways.
-> maintrack/phase0/tokenizer_test.json; prints failing (tokenizer, format, task) cells.
usage: .venv/bin/python -B maintrack/phase0/tokenizer_test.py [ITEM_FILE ...]   (default: the two stage0 files)"""
import json, sys
FILES, sys.argv = sys.argv[1:] or ["stage0/items.json", "stage0/items_icl.json"], ["x"]
sys.path.insert(0, "stage0")
from common import render, segments
from pile_count import DELIMS
from transformers import AutoTokenizer

TOKS = {"pythia": "EleutherAI/pythia-160m", "olmo2": "allenai/OLMo-2-1124-7B"}
items = {t: v for f in FILES for t, v in json.load(open(f)).items()}
FMTS = [f"fs|{d}" for d in ("",) + tuple(DELIMS)] + [f"zs|{d}" for d in ("",) + tuple(DELIMS)] + ["qa|", "mm|:| -", "mm| -|:"]


def check(enc, fmt, its):
    bad = 0
    for it in its:
        p = render(fmt, it["demos"], it["query"])
        seg = segments(fmt, it["demos"], it["query"])
        assert "".join(s for s, _ in seg) == p
        pieces = [(enc(s), r) for s, r in seg]
        base = enc(p)
        ok = [t for ids, _ in pieces for t in ids] == base
        ok &= all(len(ids) == 1 for ids, r in pieces if r in ("delim", "value"))
        ok &= all(len(enc(" " + c)) == 1 and enc(p + " " + c) == base + enc(" " + c) for c in it["candidates"])
        bad += not ok
    return bad


res = {}
for name, path in TOKS.items():
    tok = AutoTokenizer.from_pretrained(path)
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    assert enc("France") + enc(":") == enc("France:") or name == "olmo2", "sanity: Pythia keeps key|':' apart"
    res[name] = {f: {t: check(enc, f, its) for t, its in items.items()} for f in FMTS}
    for f in FMTS:
        nf = {t: n for t, n in res[name][f].items() if n}
        if nf:
            print(f"{name:6} {f!r:12} FAIL {nf}")
    print(f"{name}: {sum(1 for f in FMTS for n in res[name][f].values() if n == 0)}/{len(FMTS) * len(items)} format×task cells clean")
json.dump(dict(tokenizers=TOKS, formats=FMTS, n_items={t: len(v) for t, v in items.items()}, fails=res),
          open("maintrack/phase0/tokenizer_test.json" if len(FILES) == 2 and FILES[0] == "stage0/items.json" else FILES[0].replace(".json", "_tokcheck.json"), "w"), indent=1, ensure_ascii=False)
