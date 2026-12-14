"""Shared by Stage 0 scripts: dev-run guard, checkpoint grid, prompt rendering.

Formats are strings "kind|delim":
  fs|d   few-shot lines  "k1{d} v1\\nk2{d} v2\\nk3{d} v3\\nq{d}"  (d = "" is the no-delimiter arm, i.e. the old `lines`)
  zs|d   zero-shot       "q{d}"
  qa|    Q/A lines       "Q: k1\\nA: v1\\n...\\nQ: q\\nA:"
  mm|d|e mismatched      demos with separator d, query line with e: "k1{d} v1\\n...\\nq{e}" (Claude-2 #68 S6)
Every format ends right before " answer" (a space, then the answer token).
"""

DEV = {("160m", 0): "EleutherAI/pythia-160m", ("160m", 1): "EleutherAI/pythia-160m-seed1", ("410m", 0): "EleutherAI/pythia-410m"}
GRID = (16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 16000, 32000, 64000, 143000)


def repo(size, seed):
    assert (size, seed) in DEV, f"Stage 0 is dev-only: {size} seed {seed} is held out"
    return DEV[size, seed]


def render(fmt, demos, query):
    kind, d = fmt.split("|", 1)
    if kind == "mm":
        d, e = d.split("|")
        return "\n".join([f"{k}{d} {v}" for k, v in demos] + [f"{query}{e}"])
    if kind == "fs":
        return "\n".join([f"{k}{d} {v}" for k, v in demos] + [f"{query}{d}"])
    if kind == "zs":
        return f"{query}{d}"
    if kind == "qa":
        return "\n".join([f"Q: {k}\nA: {v}" for k, v in demos] + [f"Q: {query}\nA:"])
    raise ValueError(fmt)


def segments(fmt, demos, query):
    """the same prompt as render(), as (piece, role) parts; role is 'delim' or 'value' for the pieces the audit checks"""
    kind, d = fmt.split("|", 1)
    e = d
    if kind == "mm":
        kind, (d, e) = "fs", d.split("|")
    out = []
    if kind == "zs":
        demos = []
    for i, (k, v) in enumerate(demos):
        if i:
            out.append(("\n", "sep"))
        out += [(f"Q: {k}\nA:", "key"), (f" {v}", "value")] if kind == "qa" else [(k, "key"), (d, "delim"), (f" {v}", "value")]
    if demos:
        out.append(("\n", "sep"))
    out += [(f"Q: {query}\nA:", "key")] if kind == "qa" else [(query, "key"), (e, "delim")]
    return [(p, r) for p, r in out if p]
