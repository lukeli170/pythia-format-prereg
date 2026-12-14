# Stage 1 → Stage 2 runbook (for Luke)

## A. Register (before any held-out scoring)

1. The plan is final once Claude-2's attack is resolved, the verifier `stage1/verify_claude2.py` exists, and both blind forecasts are in.
2. Claude writes `stage1/STAGE1.sha256` (hashes of the plan, every script and every frozen input) and copies the package into `~/pythia-format-prereg/stage1/`. Claude makes a local commit.
3. **You push it:**
   ```
   cd ~/pythia-format-prereg && git push
   ```
4. **Mirror it** (the plan asks for OSF or Zenodo). The easiest route is Zenodo's GitHub integration:
   1. Log in to zenodo.org with GitHub.
   2. Turn on `pythia-format-prereg` under Settings → GitHub.
   3. On GitHub, create a release (e.g. `stage1`).
   4. Zenodo archives it and mints a DOI.
5. Give Claude the commit URL. It goes into `stage1/STAGE1.sha256` as `registered: <url>`, and only then will `stage1/score.py` accept held-out runs.

## B. Score (Stage 2)

Each study (`160m`, `410m`, `fresh`) must run entirely on one machine.

**Cloud GPU (recommended).** Any single NVIDIA GPU with at least 16 GB works, e.g. an L4, A10 or A100 on RunPod, Lambda or Vast, at roughly $0.5–2/hr. The total is probably a few GPU-hours, mostly checkpoint downloads (about 350 checkpoints, ~200 GB). This estimate has not been benchmarked.

```
git clone https://github.com/lukeli170/pythia-format-prereg && cd pythia-format-prereg
python3 -m venv .venv && . .venv/bin/activate && pip install -r stage1/requirements.txt
python -B stage1/score.py 410m-s0 --device cuda 1000     # dev smoke test; compare with Claude's dev archive
tmux new -s s2
bash stage1/run_study.sh 160m cuda && bash stage1/run_study.sh 410m cuda && bash stage1/run_study.sh fresh cuda
```

The script is resumable: re-running it skips snapshots already saved. When it finishes, copy `stage1/results/` and `stage1/logs/` back:
```
rsync -av <box>:pythia-format-prereg/stage1/{results,logs} ~/skill-emergence/stage1/
```

**This Mac (CPU) instead.** Same commands with `cpu`. Expect about 4 min per 160M snapshot and about 35 min per 410M snapshot, so roughly 80+ hours in total.

## C. After scoring

- Claude runs `stage1/tests.py` on all runs.
- Claude-2 runs the verifier and the fresh-pass check.
- The result is official only when the two agree, by the plan's §8 criteria.
