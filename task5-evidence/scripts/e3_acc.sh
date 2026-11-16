#!/bin/bash
# E3: greedy-token accuracy  bf16(copy, flag off) vs fp8(copy) vs bf16(original tree)
set -u
source $HOME/minisgl-task5-work/t5_lib.sh
cd $WORK
echo "### A: patched copy, MINISGL_KV_FP8=0 (must be bit-identical to the original tree)"
MINISGL_KV_FP8=0 $PY t5_acc.py --tag bf16copy --out $EV/e3-acc-bf16copy.json --memory-ratio 0.5
echo "### B: patched copy, MINISGL_KV_FP8=1 (unfused dequant)"
MINISGL_KV_FP8=1 MINISGL_KV_FP8_STAGING_TOKENS=204800 $PY t5_acc.py --tag fp8 --out $EV/e3-acc-fp8.json --memory-ratio 0.5
echo "### C: original untouched tree (PYTHONPATH=~/mini-sglang/python)"
PYTHONPATH=$HOME/mini-sglang/python $PY t5_acc.py --tag bf16orig --out $EV/e3-acc-bf16orig.json --memory-ratio 0.5
echo "### compare orig vs copy(flag off)"
$PY t5_acc_cmp.py $EV/e3-acc-bf16orig.json $EV/e3-acc-bf16copy.json --label-a bf16-orig --label-b bf16-copy | tail -30
echo "### compare bf16 vs fp8"
$PY t5_acc_cmp.py $EV/e3-acc-bf16copy.json $EV/e3-acc-fp8.json --label-a bf16 --label-b fp8 | tail -30
