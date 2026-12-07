"""Audit a complete course run, exporting only numeric metrics and run links."""

import argparse
import csv
from datetime import datetime
from decimal import Decimal
import json
from pathlib import Path
import re

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
ROW = re.compile(
    r"^Step\s+(?P<step>\d+) \| reward: (?P<reward>\d+\.\d+)"
    r" \| degenerate: (?P<degenerate_percent>\d+)% \| datums: (?P<datums>\d+)"
    r" \| train_tokens: (?P<train_tokens>\d+) \| avg_gen_len: (?P<avg_gen_len>\d+\.\d+)"
    r" \| loss_mean: (?P<loss_mean>-?\d+\.\d+|n/a) \| loss_fn: (?P<loss>\w+)$",
    re.MULTILINE,
)
RUN_URL = re.compile(r"https://swanlab\.cn/@[\w.-]+/[\w.-]+/runs/[\w.-]+")
SAMPLER = re.compile(r"^Saved weights name: [\w.-]+, path: (trio://[\w./-]+)$", re.MULTILINE)


def recover_count(value, denominator, unit):
    # Console metrics are rounded. Only accept a unique compatible integer count.
    choices = [i for i in range(denominator + 1)
               if abs(Decimal(i) / denominator - value) <= unit / 2]
    if len(choices) != 1:
        raise ValueError(f"Ambiguous logged value {value} for denominator {denominator}")
    return choices[0]


def summarize(log, steps, batch_size, group_size, max_tokens, require_clean_exit=False):
    if min(steps, batch_size, group_size, max_tokens) < 1:
        raise ValueError("Expected positive settings")
    text = ANSI.sub("", log.read_text(encoding="utf-8"))
    row_matches = list(ROW.finditer(text))
    rows = [match.groupdict() for match in row_matches]
    if [int(row["step"]) for row in rows] != list(range(steps)):
        raise ValueError(f"Expected consecutive steps 0 through {steps - 1}: {log}")
    urls = set(RUN_URL.findall(text))
    samplers = list(SAMPLER.finditer(text))
    losses = {row["loss"] for row in rows}
    upload_at = text.rfind("Upload complete:")
    if len(urls) != 1 or len(samplers) != 1 or len(losses) != 1 or not (
        row_matches[-1].end() <= samplers[0].start() < upload_at
    ):
        raise ValueError(f"Expected consecutive steps, then sampler save and completed SwanLab upload: {log}")

    loss = next(iter(losses))
    start = re.search(rf"^GRPO_RUN_START {loss} (\S+)$", text, re.MULTILINE)
    done = re.search(rf"^GRPO_RUN_DONE {loss} (\S+) exit=0$", text, re.MULTILINE)
    wall_seconds = None
    if require_clean_exit or start or done:
        if not start or not done or not (start.end() < row_matches[0].start() <= upload_at < done.start()):
            raise ValueError(f"Missing or out-of-order successful wrapper receipt: {log}")
        wall_seconds = int((datetime.fromisoformat(done[1]) - datetime.fromisoformat(start[1])).total_seconds())
        if wall_seconds < 0:
            raise ValueError(f"Invalid start/end timestamps: {log}")

    for row in rows:
        correct = recover_count(Decimal(row["reward"]), batch_size * group_size, Decimal("0.001"))
        deg = recover_count(Decimal(row["degenerate_percent"]) / 100, batch_size, Decimal("0.01"))
        mixed = batch_size - deg
        if not any(mixed <= correct - full * group_size <= mixed * (group_size - 1)
                   for full in range(deg + 1)):
            raise ValueError(f"Correct rollout count cannot coexist with these degenerate groups: {row}")
        datums, tokens = int(row["datums"]), int(row["train_tokens"])
        did_update = tokens > 0
        if datums != (batch_size - deg) * group_size or not 0 <= tokens <= datums * max_tokens:
            raise ValueError(f"Incorrect group accounting: {row}")
        if not (did_update == (deg < batch_size) == (row["loss_mean"] != "n/a")):
            raise ValueError(f"Inconsistent update markers: {row}")
        row.update(correct_rollouts=correct, degenerate_groups=deg,
                   effective_groups=batch_size - deg, updated=int(did_update))

    summary = {
        "loss": loss, "steps": steps, "batch_size": batch_size,
        "group_size": group_size, "max_tokens": max_tokens,
        "groups": steps * batch_size, "rollouts": steps * batch_size * group_size,
        "updated_steps": sum(row["updated"] for row in rows),
        "degenerate_groups": sum(row["degenerate_groups"] for row in rows),
        "effective_groups": sum(row["effective_groups"] for row in rows),
        "training_datums": sum(int(row["datums"]) for row in rows),
        "training_tokens": sum(int(row["train_tokens"]) for row in rows),
        "correct_training_rollouts": sum(row["correct_rollouts"] for row in rows),
        "avg_generation_length_approx": round(sum(float(row["avg_gen_len"]) for row in rows) / steps, 2),
        "swanlab_run": next(iter(urls)), "sampler_weights": samplers[0][1],
        "clean_exit_receipt": done is not None, "wall_time_seconds": wall_seconds,
    }
    summary["training_rollout_reward"] = round(summary["correct_training_rollouts"] / summary["rollouts"], 6)
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--group-size", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-clean-exit", action="store_true")
    args = parser.parse_args()
    rows, summary = summarize(args.log, args.steps, args.batch_size, args.group_size, args.max_tokens,
                              args.require_clean_exit)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "steps.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
