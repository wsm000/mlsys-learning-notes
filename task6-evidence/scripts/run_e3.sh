#!/bin/bash
# E3 CUDA-graph sweep: one server per --cuda-graph-max-bs setting, benchmark
# decode TTFT/TPOT at several concurrency levels, then shut the server down.
# usage: run_e3.sh <graph_max_bs> <in_len> <out_len> <concs> <tag> [EXTRA=1 ...]
GRAPH=$1; IN=$2; OUT=$3; CONCS=$4; TAG=$5
shift 5 2>/dev/null || true
WORK=$HOME/minisgl-task6-work
EVID=$HOME/minisgl-task6-evidence
PORT=1920
PY=$HOME/mini-sglang/.venv/bin/python
MODEL=/home/simin/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
SRVLOG=$EVID/server_$TAG.log
BENCHLOG=$EVID/bench_$TAG.log

# --- toolchain env (JIT kernels need CUDA_HOME; recipe from task3-verify.sh) ---
if [ -z "$CUDA_HOME" ]; then export CUDA_HOME=$HOME/cuda-home/usr/local/cuda-12.8; fi
if [ -z "$CXX" ]; then export CXX=/usr/bin/g++-11; fi
if [ -z "$TVM_FFI_CACHE_DIR" ]; then export TVM_FFI_CACHE_DIR=$HOME/.cache/tvm-ffi; fi
export PATH=$HOME/bin:$CUDA_HOME/bin:$HOME/.local/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
NV=$HOME/.local/lib/python3.10/site-packages/nvidia
if [ -d "$NV" ]; then
  export CPATH=$NV/cublas/include:$NV/cusparse/include:$NV/cusparselt/include:$NV/cusolver/include:$NV/curand/include:$NV/cufft/include:$NV/nvjitlink/include:$NV/cudnn/include:$NV/cuda_runtime/include
fi
export "$@"

mkdir -p "$EVID"

echo "=== HOST ==="
hostname; date -Is
nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv,noheader
echo "CUDA_HOME=$CUDA_HOME CXX=$CXX TVM_FFI_CACHE_DIR=$TVM_FFI_CACHE_DIR"
echo "EXTRA_ENV=$*"

T0=$(date +%s.%N)
setsid "$PY" -m minisgl \
  --model "$MODEL" \
  --port $PORT \
  --cuda-graph-max-bs "$GRAPH" \
  --max-running-requests 256 \
  --cache-type radix \
  > "$SRVLOG" 2>&1 &
SRV_PID=$!
trap 'kill -TERM -$SRV_PID 2>/dev/null; sleep 1' EXIT

READY=0
for i in $(seq 1 240); do
  CODE=$(curl -s -m 2 -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/v1" 2>/dev/null)
  if [ "$CODE" = "200" ]; then READY=1; break; fi
  if ! kill -0 $SRV_PID 2>/dev/null; then echo "SERVER DIED (pid gone)"; tail -30 "$SRVLOG"; exit 1; fi
  sleep 1
done
if [ "$READY" != "1" ]; then echo "SERVER NOT READY in 240s"; tail -40 "$SRVLOG"; exit 1; fi

echo "--- smoke generate ---"
SMOKE=$(curl -s -m 180 -X POST "http://127.0.0.1:$PORT/generate" -H 'Content-Type: application/json' -d '{"prompt":"hello","max_tokens":4,"ignore_eos":true}' | head -c 200)
echo "smoke_out=[$SMOKE]"
case "$SMOKE" in
  data:*) echo "SCHEDULER OK" ;;
  *) echo "SCHEDULER DEAD - server log tail:"; tail -25 "$SRVLOG"; exit 1 ;;
esac

T1=$(date +%s.%N)
echo "SERVER READY tag=$TAG graph_max_bs=$GRAPH startup_wall_s=$(echo "$T1 - $T0" | bc)"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader | sed 's/^/gpu_after_startup: /'

echo "--- capture log lines ---"
grep -E "CUDA graph|capturing|Free GPU memory|Allocating|Auto-selected|KV cache" "$SRVLOG" | head -40

"$PY" "$WORK/task6_bench.py" --port $PORT --model "$MODEL" --in-len "$IN" --out-len "$OUT" --concs "$CONCS" --reps 3 --tag "$TAG" 2>&1 | tee "$BENCHLOG"

echo "--- server log tail ---"
tail -5 "$SRVLOG"
echo "DONE tag=$TAG"
