"""Read completed SwanLab 0.10.4 run files locally; export only training scalars."""

import argparse
import json
import math
from pathlib import Path

from swanlab.proto.swanlab.record.v1.record_pb2 import Record
from swanlab.proto.swanlab.run.v1.run_pb2 import RunState
from swanlab.sdk.internal.core_python.store import DataStoreReader
import yaml

CORE = {"reward", "frac_degenerate", "train_tokens", "datums", "rollout/avg_gen_len"}
CISPO = {"cispo/ratio_mean", "cispo/clipped_ratio_mean", "cispo/clip_fraction", "cispo/train_tokens"}
CONFIG = {
    "all_data", "base_model", "batch_size", "beta1", "beta2", "cispo_clip_high_threshold",
    "cispo_clip_low_threshold", "dataset_size", "effective_steps", "group_size", "learning_rate",
    "lora_rank", "loss_fn", "max_tokens", "run_name", "seed", "steps", "swanlab_mode",
    "temperature", "top_p", "weights_name",
}


def read_run(path):
    configs = yaml.safe_load((path.parent / "files/config.yaml").read_text(encoding="utf-8"))
    config = {key: configs[key]["value"] for key in sorted(CONFIG)}
    steps = {}
    starts = []
    finishes = []
    reader = DataStoreReader()
    reader.open(path)
    try:
        for raw in reader:
            rec = Record.FromString(raw)
            if rec.HasField("start"):
                starts.append(rec.timestamp.ToJsonString())
            elif rec.HasField("finish"):
                finishes.append((RunState.Name(rec.finish.state), rec.finish.finished_at.ToJsonString()))
            elif rec.HasField("scalar"):
                scalar = rec.scalar
                if scalar.key not in CORE | CISPO | {"loss_mean"}:
                    continue
                step = steps.setdefault(scalar.step, {})
                value = scalar.value.number
                if scalar.key in step or not math.isfinite(value) or any(
                    f.name != "number" for f, _ in scalar.value.ListFields()
                ):
                    raise ValueError(f"Unexpected scalar {scalar.key} at step {scalar.step}")
                step[scalar.key] = value
    finally:
        reader.close()

    if len(starts) != 1 or len(finishes) != 1 or finishes[0][0] != "RUN_STATE_FINISHED":
        raise ValueError(f"SwanLab run not completed: {path}")
    if sorted(steps) != list(range(config["effective_steps"])):
        raise ValueError(f"Missing step(s): {path}")
    for step in steps.values():
        if not CORE <= step.keys():
            raise ValueError(f"Missing core metric: {step}")
        if ("loss_mean" in step) != (step["train_tokens"] > 0):
            raise ValueError(f"Loss/updating token disagreement: {step}")
        if config["loss_fn"] == "cispo" and step["train_tokens"] > 0:
            if not CISPO <= step.keys() or step["cispo/train_tokens"] != step["train_tokens"]:
                raise ValueError(f"Missing/inconsistent CISPO metrics: {step}")

    return {
        "run_id": path.stem.removeprefix("run-"), "start_utc": starts[0],
        "finish_utc": finishes[0][1], "state": finishes[0][0], "config": config,
        "steps": [{"step": idx, **steps[idx]} for idx in sorted(steps)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("swanlab_runs", nargs="+", type=Path)
    args = parser.parse_args()
    runs = [read_run(path) for path in args.swanlab_runs]
    print(json.dumps(runs, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
