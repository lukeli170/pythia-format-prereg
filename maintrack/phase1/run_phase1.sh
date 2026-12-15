#!/usr/bin/env bash
# Score one Phase 1 size end to end on THIS machine (runtime contract: never split a size across machines), then nothing else.
# usage: bash maintrack/phase1/run_phase1.sh 160m|410m [mps|cpu|cuda]
set -euo pipefail
size=$1; device=${2:-mps}
GRID="16 32 64 128 256 512 1000 2000 3000 4000 6000 8000 16000 32000 64000 143000"
case $size in
  160m) RUNS="160m-s2 160m-s3 160m-s4 160m-s5 160m-s6 160m-s7 160m-s8 160m-s9" ;;
  410m) RUNS="410m-s1 410m-s2 410m-s3 410m-s4 410m-s5 410m-s6 410m-s7 410m-s8 410m-s9" ;;
  *) echo "unknown size $size"; exit 1 ;;
esac
mkdir -p maintrack/phase1/logs
for run in $RUNS; do
  todo=""
  for s in $GRID; do [ -f "maintrack/phase1/results/$run-t$s.npz" ] || todo="$todo $s"; done   # resumable
  [ -z "$todo" ] && continue
  python -B maintrack/phase1/score.py "$run" --device "$device" $todo 2>&1 | grep -v -E "Loading weights|Warning" | tee -a "maintrack/phase1/logs/$size.log"
done
echo "size $size done: $(ls maintrack/phase1/results | grep -c -E "^($(echo $RUNS | tr ' ' '|'))-t") of $(( $(echo $RUNS | wc -w) * 16 )) snapshots"
