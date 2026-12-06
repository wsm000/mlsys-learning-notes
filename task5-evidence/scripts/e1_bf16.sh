#!/bin/bash
# E1: bf16 baseline, cuda graph OFF (apples-to-apples vs the fp8 unfused path)
set -u
source $HOME/minisgl-task5-work/t5_lib.sh
TAG=bf16_nograph
LOG=$EV/e1-bf16-server.log
start_server "$LOG" --dtype bfloat16 --cache-type naive --memory-ratio 0.5 --cuda-graph-max-bs 0 || exit 1
grep -E "Allocating|Free memory|attention backend|Page size" "$LOG" || true
gpu_snapshot after_load
$PY $WORK/t5_bench.py --mode single --tag $TAG --in-len 4096 --out-len 128 --reps 5 \
   --out-json $EV/e1-bf16-single.json
$PY $WORK/t5_bench.py --mode conc --tag $TAG --in-len 4096 --out-len 16 \
   --levels 1,2,4,8,12,16,20,24,32,48,64 --out-json $EV/e1-bf16-conc.json
gpu_snapshot after_bench
stop_server
