#!/bin/bash
# Task5 E4-lite final: 3 cells (fa-g32, fa,fi-g0, fa,fi-g32) with robust process-group cleanup
set -u
export CUDA_HOME=$HOME/cuda-home/usr/local/cuda-12.8
export CXX=/usr/bin/g++-11
export TVM_FFI_CACHE_DIR=$HOME/.cache/tvm-ffi
export PATH=$HOME/mini-sglang/.venv/bin:$HOME/bin:$CUDA_HOME/bin:$HOME/.local/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
NV=$HOME/.local/lib/python3.10/site-packages/nvidia
if [ -d "$NV" ]; then export CPATH=$NV/cublas/include:$NV/cusparse/include:$NV/cusparselt/include:$NV/cusolver/include:$NV/curand/include:$NV/cufft/include:$NV/nvjitlink/include:$NV/cudnn/include:$NV/cuda_runtime/include; fi
PY=$HOME/mini-sglang/.venv/bin/python
MODEL=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
EV=$HOME/minisgl-task5-evidence
cleanup() {
  pkill -9 -f 'minisgl --model' 2>/dev/null
  for p in $(ss -tlnp 2>/dev/null | grep -oP 'pid=\K[0-9]+' | sort -u); do
    if grep -qa minisgl /proc/$p/cmdline 2>/dev/null; then kill -9 $p 2>/dev/null; fi
  done
  sleep 3
}
run_cell() {
  local ATTNS=$1 G=$2 PORT=$3
  local TAG=attn-$(echo $ATTNS | tr ',' '-')-g$G
  echo "########## $TAG (port $PORT) ##########"
  cleanup
  setsid $PY -m minisgl --model "$MODEL" --port $PORT --attn "$ATTNS" --cuda-graph-max-bs $G \
      --max-running-requests 256 --cache-type naive --memory-ratio 0.5 > $EV/server_$TAG.log 2>&1 &
  local SRV=$!
  local READY=0 i code
  for i in $(seq 1 150); do
    code=$(curl -s -m 2 -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/v1" 2>/dev/null)
    [ "$code" = "200" ] && { READY=1; break; }
    kill -0 $SRV 2>/dev/null || { echo "SERVER_DIED $TAG"; break; }
    sleep 1
  done
  grep -aE 'Auto-selected|hybrid|Allocating|CUDA graph|capturing CUDA graphs with sizes' $EV/server_$TAG.log | sed -e 's/\x1b\[[0-9;]*m//g' | tail -4
  if [ "$READY" = "1" ]; then
    local SMOKE=$(curl -s -m 120 -X POST "http://127.0.0.1:$PORT/generate" -H 'Content-Type: application/json' -d '{"prompt":"hello world","max_tokens":8,"ignore_eos":true}' | head -c 100)
    echo "smoke=[$SMOKE]"
    case "$SMOKE" in
      data:*) $PY $HOME/minisgl-task5-work/t5_bench.py --port $PORT --in-len 128 --out-len 64 --reps 2 --concs 1,8 --tag $TAG 2>&1 | grep -E '^(ROW|SUMMARY)' ;;
      *) echo "SMOKE_FAILED $TAG"; tail -15 $EV/server_$TAG.log | sed -e 's/\x1b\[[0-9;]*m//g' ;;
    esac
  else
    echo "NOT_READY $TAG"; tail -15 $EV/server_$TAG.log | sed -e 's/\x1b\[[0-9;]*m//g'
  fi
  cleanup
}
run_cell fa    32 2031
run_cell fa,fi 0  2032
run_cell fa,fi 32 2033
echo E4LITE_FINAL_DONE