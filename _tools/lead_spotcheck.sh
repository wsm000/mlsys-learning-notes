#!/bin/bash
# Lead 独立复核：CUDA Graph 0 vs 32，bs=1/8 的 TTFT/TPOT（不复用队友脚本，口径自建）
# 用法: bash lead_spotcheck.sh "0 32"
set -u
CONFIGS="$1"
PORT=2031
PY=$HOME/mini-sglang/.venv/bin/python
MODEL=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
OUT=$HOME/minisgl-lead-spotcheck
mkdir -p "$OUT"
cp $HOME/_lead_spotcheck_client.py "$OUT/client.py" 2>/dev/null || true
export CUDA_HOME=$HOME/cuda-home/usr/local/cuda-12.8
export CXX=/usr/bin/g++-11
export TVM_FFI_CACHE_DIR=$HOME/.cache/tvm-ffi
export PATH=$HOME/mini-sglang/.venv/bin:$HOME/bin:$CUDA_HOME/bin:$HOME/.local/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
NV=$HOME/.local/lib/python3.10/site-packages/nvidia
if [ -d "$NV" ]; then export CPATH=$NV/cublas/include:$NV/cusparse/include:$NV/cusparselt/include:$NV/cusolver/include:$NV/curand/include:$NV/cufft/include:$NV/nvjitlink/include:$NV/cudnn/include:$NV/cuda_runtime/include; fi
echo "=== HOST ==="; hostname; date -Is
nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv,noheader
for G in $CONFIGS; do
  TAG=lead-g$G
  SRVLOG=$OUT/server_$TAG.log
  echo "=== start graph=$G port=$PORT ==="
  $PY -m minisgl --model "$MODEL" --port $PORT --cuda-graph-max-bs "$G" --max-running-requests 256 --cache-type naive --memory-ratio 0.5 > "$SRVLOG" 2>&1 &
  SRV=$!
  for i in $(seq 1 240); do
    code=$(curl -s -m 2 -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/v1" 2>/dev/null)
    [ "$code" = "200" ] && break
    kill -0 $SRV 2>/dev/null || { echo SERVER_DIED; tail -30 "$SRVLOG"; exit 1; }
    sleep 1
  done
  grep -aE "Allocating|CUDA graph|Auto-selected" "$SRVLOG" | tail -4
  for BS in 1 8; do
    $PY "$OUT/client.py" --port $PORT --bs $BS --reps 3 --in-len 128 --out-len 64 --tag $TAG
  done
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
  pkill -f "minisgl.*--port $PORT" 2>/dev/null
  sleep 2
done
echo "=== LEAD_SPOTCHECK_DONE ==="