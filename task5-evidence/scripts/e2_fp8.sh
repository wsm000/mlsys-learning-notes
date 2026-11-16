#!/bin/bash
# E2: fp8 (e4m3) KV cache with an UNFUSED dequant read path, cuda graph OFF
set -u
source $HOME/minisgl-task5-work/t5_lib.sh
export MINISGL_KV_FP8=1
export MINISGL_KV_FP8_STAGING_TOKENS=204800
TAG=fp8_nograph
LOG=$EV/e2-fp8-server.log
start_server "$LOG" --dtype bfloat16 --cache-type naive --memory-ratio 0.5 --cuda-graph-max-bs 0 || {
  echo "### E2_START_FAILED"; exit 1; }
grep -E "Allocating|staging|FP8 KV|Free memory|Auto-selected" "$LOG" || true
gpu_snapshot after_load
$PY $WORK/t5_bench.py --mode single --tag $TAG --in-len 4096 --out-len 128 --reps 5 \
   --out-json $EV/e2-fp8-single.json
$PY $WORK/t5_bench.py --mode conc --tag $TAG --in-len 4096 --out-len 16 \
   --levels 1,2,4,8,16,24,32,40,48,56,64 --out-json $EV/e2-fp8-conc.json
gpu_snapshot after_bench
stop_server
