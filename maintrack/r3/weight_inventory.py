"""R3 Git LFS metadata only. No checkout, weight download, model or archive access.

For each repo below, create a new bare <root>/pythia-<suffix>.git with git init --bare.
From that bare repo run
  git fetch --no-tags https://huggingface.co/EleutherAI/pythia-<suffix> \
    'refs/heads/main:refs/heads/main' 'refs/heads/step*:refs/heads/step*'
Then run weight_inventory.py --build <root> to create or reproduce weight_oids.json.
Use --check for offline validation. Coverage still requires independent review.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess

INVENTORY = Path(__file__).with_name("weight_oids.json")
PREFIX = "EleutherAI/pythia-"
REPOS = [PREFIX + suffix for suffix in ["410m", "1.4b"] +
         [f"{size}-seed{i}" for size in ("160m", "410m") for i in range(1, 10)]]
GRID = {"main", "step0", *(f"step{2**i}" for i in range(10)),
        *(f"step{i}000" for i in range(1, 144))}
SAFE, BIN = "model.safetensors", "pytorch_model.bin"
SHARDS = {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
TARGETS = (2000, 4000, 64000)
# These exact refs contain tokenizer files and .gitattributes only.
EMPTY = {
    (PREFIX + "160m-seed6", "step115400"): "75a0f73ab56598afc9c13246702f1ab462efcfab",
    (PREFIX + "410m-seed2", "step111000"): "7c49155f74224c42d66135df37b889b0d5343c27",
    (PREFIX + "410m-seed6", "step88000"): "d29ef2c5b35b30341c426181571b55d105fafcc2",
    (PREFIX + "410m-seed9", "step40000"): "db4323e5d96ae607d64df2a06154076cda03f5f7",
}


def scan_repo(path):
    def git(*args, data=None):
        return subprocess.check_output(["git", *args], cwd=path, input=data, text=True)

    if git("rev-parse", "--is-bare-repository").strip() != "true":
        raise ValueError(f"Expected a bare repository at {path}")
    refs = git("for-each-ref", "--format=%(refname:strip=2) %(objectname)", "refs/heads")
    branches, pointers = {}, set()
    for line in refs.splitlines():
        name, rev = line.split()
        if name != "main" and not name.startswith("step"):
            continue
        files = {}
        for item in git("ls-tree", "-rl", rev).splitlines():
            meta, filename = item.split("\t")
            mode, kind, blob, size = meta.split()
            if filename.endswith((".bin", ".safetensors")):
                if kind != "blob" or mode != "100644" or int(size) > 1024:
                    raise ValueError(f"Expected LFS pointer at {name}/{filename}")
                files[filename] = blob
                pointers.add(blob)
            elif not filename.endswith((".json", ".md", ".gitattributes")):
                raise ValueError(f"Inspect unexpected file {path.name}/{name}/{filename}")
        branches[name] = dict(revision=rev, weights=files)

    # Read only the small, raw Git pointer blobs. Never run LFS smudge filters.
    blobs = sorted(pointers)
    raw = git("cat-file", "--batch", data="".join(b + "\n" for b in blobs))
    lines = iter(raw.splitlines())
    oids = {}
    for blob in blobs:
        header, version, oid, size, blank = (next(lines) for _ in range(5))
        if (not header.startswith(blob + " blob ") or blank or
                version != "version https://git-lfs.github.com/spec/v1" or
                not re.fullmatch("oid sha256:[0-9a-f]{64}", oid) or
                not re.fullmatch("size [1-9][0-9]*", size)):
            raise ValueError(f"Bad pointer in {path.name} at {blob}")
        oids[blob] = oid.split(":")[1]
    if list(lines):
        raise ValueError("Unexpected trailing pointer data")
    for entry in branches.values():
        entry["weights"] = {name: oids[b] for name, b in entry["weights"].items()}
    return branches


def check_target(branches, step, revision, filename, oid):
    """Require the preferred single file at the requested commit, unique across branches."""
    branch = f"step{step}"
    if step not in TARGETS or not {"main", "step64000", branch} <= branches.keys():
        raise ValueError(f"Invalid target {branch}")
    entry = branches[branch]
    preferred = SAFE if SAFE in entry["weights"] else BIN
    if (filename != preferred or entry["revision"] != revision or
            not re.fullmatch("[a-f0-9]{40}", revision) or
            not re.fullmatch("[a-f0-9]{64}", oid) or entry["weights"].get(filename) != oid):
        raise ValueError(f"Wrong revision, file or digest for {branch}")
    for name, other in branches.items():
        if name != branch and oid in other["weights"].values():
            raise ValueError(f"{branch}/{filename} shared with {name}")


def expected_files(repo, name):
    # Freeze the actual layout too. Dropping both shards or a preferred single
    # file must not silently turn a branch into a bin-only branch.
    if repo == PREFIX + "1.4b":
        return {BIN, SAFE} if name == "main" else {BIN} | SHARDS
    if repo == PREFIX + "410m" or (name == "main" and repo in SAFE_MAIN):
        return {BIN, SAFE}
    return {BIN}


SAFE_MAIN = {PREFIX + f"160m-seed{i}" for i in (1, 2, 3)}


def validate_inventory(data):
    if set(data) != set(REPOS):
        raise ValueError("Wrong R3 repository set")
    for repo, branches in data.items():
        expected = GRID | {name for r, name in EMPTY if repo == r}
        if set(branches) != expected:
            raise ValueError(f"{repo} branch mismatch {set(branches) ^ expected}")
        for name, entry in branches.items():
            weights = entry["weights"]
            if (repo, name) in EMPTY:
                if weights != {} or entry["revision"] != EMPTY[repo, name]:
                    raise ValueError(f"Recheck exceptional ref {repo}/{name}")
                continue
            if (not re.fullmatch("[a-f0-9]{40}", entry["revision"]) or
                    set(weights) != expected_files(repo, name) or
                    not all(re.fullmatch("[a-f0-9]{64}", v) for v in weights.values())):
                raise ValueError(f"Incomplete metadata for {repo}/{name}")
        for step in TARGETS:
            target = branches[f"step{step}"]
            filename = SAFE if SAFE in target["weights"] else BIN
            check_target(branches, step, target["revision"], filename, target["weights"][filename])


def read_inventory(path=INVENTORY):
    data = json.loads(path.read_bytes())
    validate_inventory(data)
    return data


def report(data):
    total = 0
    for repo, branches in sorted(data.items()):
        seen = defaultdict(list)
        for name, entry in branches.items():
            for file, oid in entry["weights"].items():
                seen[oid].append((name, file))
                total += 1
        shared = [uses for uses in seen.values() if len({n for n, _ in uses}) > 1]
        print(repo, len(branches), "branches. Shared OIDs", shared, flush=True)
    print(len(data), "repos,", sum(map(len, data.values())), "branches,", total, "weight entries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--build", type=Path, metavar="ROOT")
    args = parser.parse_args()
    if args.build:
        data = {}
        for repo in REPOS:
            path = args.build / (repo.split("/")[1] + ".git")
            data[repo] = scan_repo(path)
            print("Scanned", repo, len(data[repo]), flush=True)
        validate_inventory(data)
        raw = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()
        if INVENTORY.exists():
            if INVENTORY.read_bytes() != raw:
                raise ValueError("Inventory changed. Review before replacing any file.")
        else:
            with INVENTORY.open("xb") as out:
                out.write(raw)
    else:
        raw = INVENTORY.read_bytes()
        data = json.loads(raw)
        validate_inventory(data)
    report(data)
    print("SHA-256", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
