"""Commit and pytorch_model.bin SHA-256 for every tag of the five CRFM repos, from Hub metadata only.
Writes weight_oids.json in R3's format. Safe to rerun: finished tags are kept in weight_oids.partial.json."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from huggingface_hub import HfApi

HERE = Path(__file__).resolve().parent
NAMES = ("alias-gpt2-small-x21", "battlestar-gpt2-small-x49", "caprica-gpt2-small-x81",
         "darkmatter-gpt2-small-x343", "expanse-gpt2-small-x777")
EXPECTED = {n: 604 if n.startswith("expanse") else 609 for n in NAMES}     # R3T_PLAN.md
api = HfApi()


def retry(call):
    for attempt in range(40):
        try:
            return call()
        except Exception as e:     # rate limits, server errors and dropped connections are retried
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status not in (None, 429, 500, 502, 503, 504):
                raise
            time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError("Hub kept refusing")


def main():
    partial = HERE / "weight_oids.partial.json"
    data = json.loads(partial.read_text()) if partial.is_file() else {}
    for name in NAMES:
        repo = "stanford-crfm/" + name
        tags = {t.name: t.target_commit for t in retry(lambda: api.list_repo_refs(repo)).tags
                if t.name.startswith("checkpoint-")}
        if len(tags) != EXPECTED[name]:
            raise ValueError(f"{name}: {len(tags)} tags, expected {EXPECTED[name]}")
        done = data.setdefault(repo, {})
        todo = sorted(set(tags) - set(done), key=lambda t: int(t.split("-")[1]))

        def one(tag):
            commit = tags[tag]
            info = retry(lambda: api.get_paths_info(repo, ["pytorch_model.bin"], revision=commit))
            weights = {f.path: f.lfs.sha256 for f in info if getattr(f, "lfs", None)}
            return tag, {"revision": commit, "weights": weights}

        with ThreadPoolExecutor(6) as pool:
            for i in range(0, len(todo), 60):
                done.update(pool.map(one, todo[i:i+60]))
                partial.write_text(json.dumps(data))
        empty = [t for t, e in done.items() if not e["weights"]]
        print(name, len(done), "tags; without pytorch_model.bin:", empty[:5], len(empty), flush=True)
    for repo, tags in data.items():
        for step in (16000, 20000, 30000, 40000):
            oid = tags[f"checkpoint-{step}"]["weights"]["pytorch_model.bin"]
            shared = [t for t, e in tags.items()
                      if t != f"checkpoint-{step}" and oid in e["weights"].values()]
            if shared:
                raise ValueError(f"{repo} checkpoint-{step} weights also under {shared}")
    out = HERE / "weight_oids.json"
    out.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    partial.unlink()
    print("WROTE", out.name, sum(len(t) for t in data.values()), "tags; all 20 targets unique")


if __name__ == "__main__":
    main()
