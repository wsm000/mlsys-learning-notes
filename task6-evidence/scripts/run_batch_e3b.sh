#!/bin/bash
# Extra E3 experiments in one lock window:
#   (a) graph-miss cliff: bs=48 with max-bs 32 (falls back to eager) vs max-bs 64
#   (b) eager reference at bs=48 and at bs=12/16 (padding baseline)
#   (c) overlap-scheduling x CUDA-graph cross check
set -u
W=$HOME/minisgl-task6-work
E=$HOME/minisgl-task6-evidence
PY=$HOME/mini-sglang/.venv/bin/python
M=/home/simin/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
BENCH="$PY $W/task6_bench.py --port 1920 --model $M --in-len 128 --out-len 128 --reps 3"

run () {  # tag graph concs [env...]
  local tag=$1 g=$2 concs=$3; shift 3
  echo "############ BATCH tag=$tag graph=$g concs=$concs env=$* ############"
  env "$@" bash $W/run_srv.sh "$tag" "$g" -- $BENCH --concs "$concs" --tag "$tag"
  echo "############ BATCH_END tag=$tag ############"
}

run e3-g32-b48  32 "32,48"
run e3-g0-b48    0 "48"
run e3-g64-b48  64 "48"
run e3-g0-pad    0 "12,16"
run e3-g32-noovl 32 "1,32" MINISGL_DISABLE_OVERLAP_SCHEDULING=1
run e3-g0-noovl   0 "1,32" MINISGL_DISABLE_OVERLAP_SCHEDULING=1
echo BATCH_ALL_DONE
