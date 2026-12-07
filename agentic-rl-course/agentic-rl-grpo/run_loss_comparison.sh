#!/usr/bin/env bash
# These two runs use PyTRIO quota and upload SwanLab metrics. Run once per output directory.
set -euo pipefail
umask 077

output_arg="${1:?pass a new directory for the comparison logs}"
repo="$HOME/agentic-rl-task01-run/agentic-rl-lab"
data_dir="$HOME/agentic-rl-task01-data"
python="$repo/.venv/bin/python"
revision=ec51068085d647775915a91ce8441cb3441e4ccf
[[ $(git -C "$repo" rev-parse HEAD) == "$revision" ]]
git -C "$repo" diff --quiet HEAD -- experiments/grpo/01-demo-sync.py
"$python" -c 'from importlib.metadata import version; assert version("pytrio") == "0.2.10"; assert version("swanlab") == "0.10.4"'
[[ -f "$data_dir/run-grpo-local.py" ]]
mkdir -- "$output_arg"
output=$(realpath -- "$output_arg")
cd -- "$repo"
export PYTHONUNBUFFERED=1

for loss in ppo cispo; do
    mkdir -- "$output/$loss"
    {
        printf 'GRPO_RUN_START %s %s\n' "$loss" "$(date -Is)"
        if "$python" "$data_dir/run-grpo-local.py" \
            --base-model Qwen/Qwen3.5-4B --lora-rank 32 \
            --steps 10 --batch-size 4 --group-size 8 --max-tokens 512 \
            --temperature 1.0 --top-p 1.0 --seed 42 \
            --learning-rate 4e-5 --beta1 0.9 --beta2 0.95 \
            --loss-fn "$loss" --cispo-clip-low-threshold 0.0 --cispo-clip-high-threshold 4.0 \
            --swanlab-mode online --swanlab-project agentic-rl-lab-grpo; then
            printf 'GRPO_RUN_DONE %s %s exit=0\n' "$loss" "$(date -Is)"
        else
            rc=$?
            printf 'GRPO_RUN_FAILED %s %s exit=%s\n' "$loss" "$(date -Is)" "$rc"
            exit "$rc"
        fi
    } 2>&1 | tee "$output/$loss/train.log"
done
