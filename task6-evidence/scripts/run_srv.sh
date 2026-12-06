#!/bin/bash
# Generic mini-sglang server harness for Task 6: start server with a given
# --cuda-graph-max-bs, wait until it really generates tokens, run the command,
# then tear the server down. usage:
#   run_srv.sh <tag> <graph_max_bs|auto> -- <cmd...>
TAG=$1; GRAPH=$2; shift 2
if [ "$1" = "--" ]; then shift; fi
WORK=$HOME/minisgl-task6-work
EVID=$HOME/minisgl-task6-evidence
PORT=1920
PY=$HOME/mini-sglang/.venv/bin/python
MODEL=/home/simin/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
SRVLOG=$EVID/server_$TAG.log

if [ -z "$CUDA_HOME" ]; then export CUDA_HOME=$HOME/cuda-home/usr/local/cuda-12.8; fi
if [ -z "$CXX" ]; then export CXX=/usr/bin/g++-11; fi
if [ -z "$TVM_FFI_CACHE_DIR" ]; then export TVM_FFI_CACHE_DIR=$HOME/.cache/tvm-ffi; fi
export PATH=$HOME/mini-sglang/.venv/bin:$HOME/bin:$CUDA_HOME/bin:$HOME/.local/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
NV=$HOME/.local/lib/python3.10/site-packages/nvidia
if [ -d "$NV" ]; then
  export CPATH=$NV/cublas/include:$NV/cusparse/include:$NV/cusparselt/include:$NV/cusolver/include:$NV/curand/include:$NV/cufft/include:$NV/nvjitlink/include:$NV/cudnn/include:$NV/cuda_runtime/include
fi

mkdir -p "$EVID"
echo "=== HOST ==="
hostname; date -Is
nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv,noheader
echo "TAG=$TAG GRAPH=$GRAPH TRACE=$MINISGL_SCHEDULER_TRACE EXTRA_SRV_ARGS=$EXTRA_SRV_ARGS"

# free our own port if a previous run left a zombie listener behind
STALE=$(ss -ltnp 2>/dev/null | grep ":$PORT " | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1)
if [ -n "$STALE" ]; then echo "port $PORT held by pid $STALE -> killing"; kill -9 "$STALE" 2>/dev/null; sleep 3; fi

GRAPH_ARGS=""
if [ "$GRAPH" != "auto" ]; then GRAPH_ARGS="--cuda-graph-max-bs $GRAPH"; fi

T0=$(date +%s.%N)
setsid "$PY" -m minisgl \
  --model "$MODEL" \
  --port $PORT \
  $GRAPH_ARGS \
  --max-running-requests 256 \
  --cache-type radix \
  $EXTRA_SRV_ARGS \
  > "$SRVLOG" 2>&1 &
SRV_PID=$!
trap 'kill -TERM -$SRV_PID 2>/dev/null; sleep 2; kill -9 -$SRV_PID 2>/dev/null' EXIT

READY=0
for i in $(seq 1 240); do
  CODE=$(curl -s -m 2 -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/v1" 2>/dev/null)
  if [ "$CODE" = "200" ]; then READY=1; break; fi
  if ! kill -0 $SRV_PID 2>/dev/null; then echo "SERVER DIED (pid gone)"; tail -30 "$SRVLOG"; exit 1; fi
  sleep 1
done
if [ "$READY" != "1" ]; then echo "SERVER NOT READY"; tail -40 "$SRVLOG"; exit 1; fi

echo "--- smoke generate ---"
SMOKE=$(curl -s -m 240 -X POST "http://127.0.0.1:$PORT/generate" -H 'Content-Type: application/json' -d '{"prompt":"hello","max_tokens":4,"ignore_eos":true}' | head -c 200)
echo "smoke_out=[$SMOKE]"
case "$SMOKE" in
  data:*) echo "SCHEDULER OK" ;;
  *) echo "SCHEDULER DEAD - server log tail:"; tail -25 "$SRVLOG"; exit 1 ;;
esac
T1=$(date +%s.%N)
echo "SERVER READY tag=$TAG graph=$GRAPH startup_wall_s=$(echo "$T1 - $T0" | bc)"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader | sed 's/^/gpu_after_startup: /'

echo "--- capture log lines ---"
grep -E "CUDA graph|capturing|Free GPU memory|Allocating|Auto-selected" "$SRVLOG" | head -40

echo "--- run: $* ---"
"$@"
RC=$?
echo "CMD_EXIT=$RC"
echo "--- server log tail ---"
tail -8 "$SRVLOG"
echo "DONE tag=$TAG rc=$RC"
exit $RC