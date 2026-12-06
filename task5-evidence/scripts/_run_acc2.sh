#!/bin/bash
# Task5 E3 (retry): BF16 vs FP8(e4m3) KV cache greedy 输出一致率
set -u
MODEL=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
cd $HOME/minisgl-task5-work
# fix: use local snapshot path (transformers _patch_mistral_regex 会联网查 repo id)
sed -i "s|model_path=\"Qwen/Qwen3-0.6B\"|model_path=\"$MODEL\"|" t5_acc.py
grep -n 'model_path=' t5_acc.py | head -2
export CUDA_HOME=$HOME/cuda-home/usr/local/cuda-12.8
export CXX=/usr/bin/g++-11
export TVM_FFI_CACHE_DIR=$HOME/.cache/tvm-ffi
export PATH=$HOME/mini-sglang/.venv/bin:$HOME/bin:$CUDA_HOME/bin:$HOME/.local/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
NV=$HOME/.local/lib/python3.10/site-packages/nvidia
if [ -d "$NV" ]; then export CPATH=$NV/cublas/include:$NV/cusparse/include:$NV/cusparselt/include:$NV/cusolver/include:$NV/curand/include:$NV/cufft/include:$NV/nvjitlink/include:$NV/cudnn/include:$NV/cuda_runtime/include; fi
PY=$HOME/mini-sglang/.venv/bin/python
EV=$HOME/minisgl-task5-evidence
export PYTHONPATH=$HOME/minisgl-task5-work/python
echo '=== bf16 ==='
MINISGL_KV_FP8=0 $PY $HOME/minisgl-task5-work/t5_acc.py --tag bf16 --out $EV/e3-acc-bf16.json > $EV/e3-acc-bf16.log 2>&1
echo "bf16_rc=$?"
echo '=== fp8 ==='
MINISGL_KV_FP8=1 MINISGL_KV_FP8_STAGING_TOKENS=204800 $PY $HOME/minisgl-task5-work/t5_acc.py --tag fp8 --out $EV/e3-acc-fp8.json > $EV/e3-acc-fp8.log 2>&1
echo "fp8_rc=$?"
echo '=== compare ==='
$PY $HOME/minisgl-task5-work/t5_acc_cmp.py $EV/e3-acc-bf16.json $EV/e3-acc-fp8.json > $EV/e3-acc-cmp.log 2>&1
echo "cmp_rc=$?"
tail -30 $EV/e3-acc-cmp.log
echo ACC_DONE