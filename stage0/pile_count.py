"""Stage 0: how often each candidate delimiter appears in line-level `<key><delim> <value>` patterns in a Pile shard.

Rules fixed BEFORE counting (do not edit after the first run; the output records this file's sha256):
- Text: the first 400 MB (compressed) of monology/pile-uncopyrighted train/00.jsonl.zst, every complete document in it.
- A line counts for delimiter d iff the WHOLE line is   KEY d SP VALUE
    KEY   = 1-3 words, each [A-Za-z][A-Za-z'.-]*, joined by single spaces, starting at column 0
    SP    = exactly one space (lines with no space after d are counted separately as "nospace", used only to judge \\t)
    VALUE = starts with [A-Za-z0-9], 1-40 characters
  Alternation tries longer delimiters first, so "key -> v" counts as " ->", not " -".
- A matched line is EXCLUDED if its key or value (the delimiter itself is not checked) contains a URL or path ("://", "www."), a timestamp (\\d{1,2}:\\d{2}), or code characters
  (any of {}[]()<>;"`\\ or "==", "!=", "+=", "&&", "||").
- Panel rule (applied in stage0_lock.py after the tokenizer audit): realistic panel = the top 3 delimiters by count among those that
  pass every token check, excluding the designated secondary arms (" :" position shift, arrows " ->" " =>", the rare control pool
  RARE, and "," ";" which are clause punctuation in prose). "\\t" is judged unnatural, and dropped, if "\\t " is < 10% of tab lines.
- Rare 1-token control = the member of RARE that passes every token check and has the lowest count (ties: list order).

usage: .venv/bin/python -B stage0/pile_count.py
"""
import hashlib, io, json, re, sys, time
import subprocess
from collections import Counter

DELIMS = [":", "=", " =", " -", " –", " —", " |", "|", ",", ";", "\t", " ->", " =>", " :",
          "~", "^", "@", "#", "%", "&", "*", "+", "/", "§", "¦"]
RARE = ["~", "^", "§", "¦", "@", "#", "%", "&", "*", "+", "/"]
SRC = "stage0/pile/shard00_first400MB.jsonl.zst"
KEY = r"[A-Za-z][A-Za-z'.\-]*(?: [A-Za-z][A-Za-z'.\-]*){0,2}"
alt = "|".join(re.escape(d) for d in sorted(DELIMS, key=len, reverse=True))
LINE = re.compile(rf"^({KEY})({alt})( ?)([A-Za-z0-9][^\n]{{0,39}})$", re.M)
BAD = re.compile(r"://|www\.|\d{1,2}:\d{2}|[{}\[\]()<>;\"`\\]|==|!=|\+=|&&|\|\|")


if __name__ == "__main__":
    t0, n_docs, n_bytes, n_lines = time.time(), 0, 0, 0
    hit, bad = Counter(), Counter()
    proc = subprocess.Popen(["zstd", "-dc", SRC], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for raw in io.TextIOWrapper(proc.stdout, encoding="utf-8"):
        try:
            text = json.loads(raw)["text"]
        except ValueError:          # the truncated last record of the 400 MB prefix
            continue
        n_docs += 1; n_bytes += len(raw); n_lines += text.count("\n") + 1
        for m in LINE.finditer(text):
            (bad if BAD.search(m.group(1) + " " + m.group(4)) else hit)[(m.group(2), "space" if m.group(3) else "nospace")] += 1
    proc.wait()
    out = dict(source=SRC, script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), documents=n_docs,
               json_bytes=n_bytes, lines=n_lines, seconds=round(time.time() - t0),
               counts={d: dict(space=hit[(d, "space")], nospace=hit[(d, "nospace")], excluded=bad[(d, "space")] + bad[(d, "nospace")])
                       for d in DELIMS})
    json.dump(out, open("stage0/pile_counts.json", "w"), indent=1, ensure_ascii=False)
    for d, c in sorted(out["counts"].items(), key=lambda x: -x[1]["space"]):
        print(f"{d!r:8} {c['space']:>9} (no space {c['nospace']:>8}, excluded {c['excluded']:>8})")
    print(f"{n_docs} docs, {n_lines} lines, {n_bytes/1e9:.2f} GB json, {out['seconds']} s")
