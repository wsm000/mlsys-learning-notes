#!/bin/bash
# shared helpers for Task5 vm-60 experiments
set +u
# --- toolchain env for minisgl JIT kernels (recipe from task3-verify.sh / task6) ---
if [ -z "$CUDA_HOME" ]; then export CUDA_HOME=$HOME/cuda-home/usr/local/cuda-12.8; fi
if [ -z "$CXX" ]; then export CXX=/usr/bin/g++-11; fi
if [ -z "$TVM_FFI_CACHE_DIR" ]; then export TVM_FFI_CACHE_DIR=$HOME/.cache/tvm-ffi; fi
export PATH=$HOME/mini-sglang/.venv/bin:$HOME/bin:$CUDA_HOME/bin:$HOME/.local/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
NV=$HOME/.local/lib/python3.10/site-packages/nvidia
if [ -d "$NV" ]; then
  export CPATH=$NV/cublas/include:$NV/cusparse/include:$NV/cusparselt/include:$NV/cusolver/include:$NV/curand/include:$NV/cufft/include:$NV/nvjitlink/include:$NV/cudnn/include:$NV/cuda_runtime/include
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

PY=$HOME/mini-sglang/.venv/bin/python
WORK=$HOME/minisgl-task5-work
EV=$HOME/minisgl-task5-evidence
MODEL=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
PORT=2019
export PYTHONPATH=$WORK/python
SRV=""

start_server() {
  local log=$1; shift
  echo "### start_server log=$log flags=$*"
  echo "### env CUDA_HOME=$CUDA_HOME MINISGL_KV_FP8=$MINISGL_KV_FP8 MINISGL_KV_FP8_NATIVE=$MINISGL_KV_FP8_NATIVE MINISGL_KV_FP8_STAGING_TOKENS=$MINISGL_KV_FP8_STAGING_TOKENS"
  $PY -m minisgl --model-path $MODEL --port $PORT "$@" > "$log" 2>&1 &
  SRV=$!
  local i
  for i in $(seq 1 300); do
    if curl -s -m 2 http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1; then
      echo "### SERVER_READY pid=$SRV after $i s"
      return 0
    fi
    if ! kill -0 $SRV 2>/dev/null; then
      echo "### SERVER_DIED after $i s"
      tail -40 "$log"
      return 1
    fi
    sleep 1
  done
  echo "### SERVER_TIMEOUT"
  tail -40 "$log"
  return 1
}

gpu_snapshot() {
  local when=$1
  echo "### GPU_SNAPSHOT when=$when"
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader || true
}

stop_server() {
  echo "### stop_server"
  if [ -n "$SRV" ] && kill -0 $SRV 2>/dev/null; then
    kill $SRV 2>/dev/null
  fi
  wait $SRV 2>/dev/null
  local i
  for i in $(seq 1 12); do
    if ! pgrep -f "minisgl.*--port $PORT" >/dev/null 2>&1; then break; fi
    pkill -f "minisgl.*--port $PORT" 2>/dev/null || true
    sleep 1
  done
  sleep 1
  echo "### leftover_on_port=$(ss -ltn 2>/dev/null | grep -c ":$PORT ") leftovers=$(pgrep -fc "minisgl.*--port $PORT" 2>/dev/null || echo 0)"
  SRV=""
}
