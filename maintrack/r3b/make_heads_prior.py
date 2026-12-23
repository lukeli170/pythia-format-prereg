"""Head scores of the R3 and R3T archives of the same runs (not effect values), for R3B's consistency check.
usage (from the skill-emergence root): python maintrack/r3b/make_heads_prior.py"""
import hashlib
import json

NAMES = ("alias-gpt2-small-x21", "battlestar-gpt2-small-x49", "caprica-gpt2-small-x81",
         "darkmatter-gpt2-small-x343", "expanse-gpt2-small-x777")
sources = {f"410m-s{i}": f"maintrack/r3/results/410m-s{i}-t4000.json" for i in range(1, 10)}
sources.update({n: f"maintrack/r3t/results/{n}-t16000.json" for n in NAMES})
sources.update({"410m-s0": "maintrack/r3/dev/410m-s0-t4000-full.json", "gpt2": "maintrack/r3t/dev/gpt2-tmain.json"})
out = {}
for run, path in sources.items():
    raw = open(path, "rb").read()
    record = json.loads(raw)
    out[run] = dict(source=path, sha256=hashlib.sha256(raw).hexdigest(), induction=record["induction"],
                    scores=record["scores"])
data = json.dumps(out, separators=(",", ":"))
open("maintrack/r3b/heads_prior.json", "w").write(data)
print(len(out), "runs; sha256", hashlib.sha256(data.encode()).hexdigest())
