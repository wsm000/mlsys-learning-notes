#!/bin/bash
# E2b: fp8 + CUDA graph ON -> we expect the unfused dequant path to refuse capture
set -u
source $HOME/minisgl-task5-work/t5_lib.sh
export MINISGL_KV_FP8=1
export MINISGL_KV_FP8_STAGING_TOKENS=204800
LOG=$EV/e2-fp8-graph32-server.log
echo "### probing fp8 + --cuda-graph-max-bs 32"
$PY -m minisgl --model-path $MODEL --port $PORT --dtype bfloat16 --cache-type naive \
  --memory-ratio 0.5 --cuda-graph-max-bs 32 > "$LOG" 2>&1
echo "### exit_code=$?"
echo "### tail of server log:"
tail -25 "$LOG"
