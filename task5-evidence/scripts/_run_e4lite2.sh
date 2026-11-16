#!/bin/bash
# Task5 E4-lite retry: remaining backend x graph cells, with per-config ports
# (first attempt failed on EADDRINUSE: distributed_addr = port+1 collides between runs)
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
IDX=0
for ATTNS in 'fa' 'fa,fi'; do
  for G in 0 32; do
    IDX=$((IDX+1))
    PORT=$((2020+IDX))
    TAG=attn-$(echo $ATTNS | tr ',' '-')-g$G
    echo "########## $TAG (port $PORT) ##########"
    # wait for the port pair to be free
    for w in $(seq 1 20); do
      if ! (ss -tln 2>/dev/null | grep -q ":$PORT ") && ! (ss -tln 2>/dev/null | grep -q ":$((PORT+1)) "); then break; fi
      sleep 1
    done
    $PY -m minisgl --model "$MODEL" --port $PORT --attn "$ATTNS" --cuda-graph-max-bs $G \
        --max-running-requests 256 --cache-type naive --memory-ratio 0.5 > $EV/server_$TAG.log 2>&1 &
    SRV=$!
    READY=0
    for i in $(seq 1 150); do
      code=$(curl -s -m 2 -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/v1" 2>/dev/null)
      [ "$code" = "200" ] && { READY=1; break; }
      kill -0 $SRV 2>/dev/null || { echo "SERVER_DIED $TAG"; break; }
      sleep 1
    done
    grep -aE 'Auto-selected|hybrid|Allocating|CUDA graph|capturing CUDA graphs with sizes' $EV/server_$TAG.log | sed -e 's/\x1b\[[0-9;]*m//g' | tail -4
    if [ "$READY" = "1" ]; then
      SMOKE=$(curl -s -m 90 -X POST "http://127.0.0.1:$PORT/generate" -H 'Content-Type: application/json' -d '{"prompt":"hello world","max_tokens":8,"ignore_eos":true}' | head -c 120)
      echo "smoke=[$SMOKE]"
      case "$SMOKE" in data:*)
        $PY $HOME/minisgl-task5-work/t5_bench.py --port $PORT --in-len 128 --out-len 64 --reps 2 --concs 1,8 --tag $TAG 2>&1 | grep -E '^(ROW|SUMMARY)'
        ;; *) echo "SMOKE_FAILED $TAG"; tail -20 $EV/server_$TAG.log | sed -e 's/\x1b\[[0-9;]*m//g' ;;
      esac
    else
      echo "NOT_READY $TAG"; tail -20 $EV/server_$TAG.log | sed -e 's/\x1b\[[0-9;]*m//g'
    fi
    kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
    pkill -f "minisgl.*--port $PORT" 2>/dev/null
    sleep 3
  done
done
echo E4LITE_RETRY_DONE