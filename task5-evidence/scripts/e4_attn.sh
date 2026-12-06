#!/bin/bash
# E4: backend x cuda-graph matrix. ATT / GRAPH come from the environment.
set -u
source $HOME/minisgl-task5-work/t5_lib.sh
ATT=$1
GRAPH=$2
LOG=$EV/e4-attn-$3-server.log
echo "### E4 config attn=$ATT cuda_graph_max_bs=$GRAPH"
start_server "$LOG" --dtype bfloat16 --cache-type naive --memory-ratio 0.5 \
   --attn "$ATT" --cuda-graph-max-bs "$GRAPH" || { echo "### E4_START_FAILED attn=$ATT graph=$GRAPH"; exit 0; }
grep -E "Capturing|Free GPU memory|Auto-selected|Page size|hybrid attention" "$LOG" || true
gpu_snapshot after_load
$PY $WORK/t5_bench.py --mode single --tag $3 --in-len 4096 --out-len 128 --reps 3 \
   --out-json $EV/e4-attn-$3-single.json
$PY $WORK/t5_bench.py --mode conc --tag $3 --in-len 128 --out-len 64 \
   --levels 1,8,32 --out-json $EV/e4-attn-$3-conc.json
gpu_snapshot after_bench
stop_server
