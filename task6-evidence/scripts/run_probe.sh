#!/bin/bash
# E1: offline forward-tape probe (no server): every forward emits exactly
# batch.size tokens, decode forward count == max_tokens. Two graph settings.
set +u  # tolerate unset optional env vars (CUDA_HOME etc.)
WORK=$HOME/minisgl-task6-work
EVID=$HOME/minisgl-task6-evidence
PY=$HOME/mini-sglang/.venv/bin/python

if [ -z "$CUDA_HOME" ]; then export CUDA_HOME=$HOME/cuda-home/usr/local/cuda-12.8; fi
if [ -z "$CXX" ]; then export CXX=/usr/bin/g++-11; fi
if [ -z "$TVM_FFI_CACHE_DIR" ]; then export TVM_FFI_CACHE_DIR=$HOME/.cache/tvm-ffi; fi
export PATH=$HOME/mini-sglang/.venv/bin:$HOME/bin:$CUDA_HOME/bin:$HOME/.local/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

cd "$HOME/mini-sglang" || exit 1
echo "=== md5 of the four files the probe relies on ==="
md5sum python/minisgl/engine/engine.py python/minisgl/engine/graph.py \
       python/minisgl/scheduler/decode.py python/minisgl/scheduler/scheduler.py
echo "=== E1 probe: static grep evidence (no speculative machinery) ==="
echo "-- grep draft|speculat|eagle|medusa|ngram|verify|accept (python only) --"
grep -rniE "draft|speculat|eagle|medusa|ngram" python/minisgl --include=*.py | grep -v "speculative reply" || echo "(no matches)"
echo "-- grep rollback|free_last|truncate in kvcache/ --"
grep -rniE "rollback|free_last|truncate" python/minisgl/kvcache --include=*.py || echo "(no matches)"
echo
echo "=== E1 probe run 1: cuda_graph_max_bs=32 ==="
$PY "$WORK/e1_probe_forward.py" 32 2>&1 | tee "$EVID/e1-probe-g32.log"
echo
echo "=== E1 probe run 2: cuda_graph_max_bs=0 ==="
$PY "$WORK/e1_probe_forward.py" 0 2>&1 | tee "$EVID/e1-probe-g0.log"
echo DONE_E1