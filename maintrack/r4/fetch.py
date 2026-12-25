"""Download one step-4000 checkpoint, only a weight file unique to that step (log #113). Loads nothing."""
import sys
from huggingface_hub import HfApi, snapshot_download

OTHERS = ("main", "step3000", "step5000", "step143000")
WEIGHTS = ("model.safetensors", "pytorch_model.bin")


def files(repo, rev):
    return {f.path: f.lfs.sha256 if getattr(f, "lfs", None) else "" for f in HfApi().list_repo_tree(repo, revision=rev)}


repo = sys.argv[1]
here = files(repo, "step4000")
stale = {oid for rev in OTHERS for oid in files(repo, rev).values() if oid}
keep = [p for p in here if "-of-" in p and p.endswith(".safetensors")]
if keep:
    assert all(here[p] not in stale for p in keep), "stale shard"
    keep.append("model.safetensors.index.json")
else:
    keep = [p for p in WEIGHTS if p in here and here[p] not in stale][:1]
    assert keep, "no weight file unique to step4000"
pattern = keep + [p for p in here if p.endswith(".json") and "index" not in p]
folder = snapshot_download(repo, revision="step4000", allow_patterns=pattern)
print(repo, {p: here[p] for p in keep}, folder)
