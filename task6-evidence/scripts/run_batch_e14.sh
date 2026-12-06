#!/bin/bash
# One lock window: E1 probe (offline) + default-graph capture list + E4 four
# scenarios (with scheduler trace) + E4 naive control.
set -u
W=$HOME/minisgl-task6-work
E=$HOME/minisgl-task6-evidence
PY=$HOME/mini-sglang/.venv/bin/python
M=/home/simin/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca

echo "############ STEP 1: E1 offline forward-tape probe ############"
bash $W/run_probe.sh
echo "############ STEP 1 DONE ############"

echo "############ STEP 2: default graph (auto max-bs=160) ############"
bash $W/run_srv.sh e3-gauto auto -- $PY $W/task6_bench.py --port 1920 --model $M --in-len 128 --out-len 128 --concs 1,8,32 --reps 3 --tag e3-gauto
echo "############ STEP 2 DONE ############"

echo "############ STEP 3: E4 radix + scheduler trace ############"
MINISGL_SCHEDULER_TRACE=1 bash $W/run_srv.sh e4-radix auto -- $PY $W/task6_e4.py 1920 "$M" e4-radix all
echo "############ STEP 3 DONE ############"

echo "############ STEP 4: E4 naive control (multiturn) ############"
MINISGL_SCHEDULER_TRACE=1 EXTRA_SRV_ARGS="--cache-type naive" bash $W/run_srv.sh e4-naive auto -- $PY $W/task6_e4.py 1920 "$M" e4-naive s3_multiturn
echo "############ STEP 4 DONE ############"
echo ALL_STEPS_DONE
