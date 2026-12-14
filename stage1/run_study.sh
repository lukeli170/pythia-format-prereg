#!/usr/bin/env bash
# Score one Stage 1 study end to end on THIS machine (runtime contract: never split a study across machines).
# usage: bash stage1/run_study.sh 160m|410m|fresh [cpu|cuda]
set -euo pipefail
study=$1; device=${2:-cuda}
GRID="16 32 64 128 256 512 1000 2000 3000 4000 6000 8000 16000 32000 64000 143000"
case $study in
  160m)  RUNS="160m-s2 160m-s3 160m-s4 160m-s5 160m-s6 160m-s7 160m-s8 160m-s9" ;;
  410m)  RUNS="410m-s1 410m-s2 410m-s3 410m-s4 410m-s5 410m-s6 410m-s7 410m-s8 410m-s9" ;;
  fresh) RUNS="160m-data-seed1 160m-data-seed2 160m-data-seed3 160m-weight-seed1 160m-weight-seed2" ;;
  *) echo "unknown study $study"; exit 1 ;;
esac
mkdir -p stage1/logs
for run in $RUNS; do
  todo=""
  for s in $GRID; do [ -f "stage1/results/$run-t$s.npz" ] || todo="$todo $s"; done   # resumable
  [ -z "$todo" ] && continue
  python -B stage1/score.py "$run" --device "$device" $todo 2>&1 | grep -v -E "Loading weights|Warning" | tee -a "stage1/logs/$study.log"
done
echo "study $study done: $(ls stage1/results | grep -c -E "^($(echo $RUNS | tr ' ' '|'))-t") of $(( $(echo $RUNS | wc -w) * 16 )) snapshots"
