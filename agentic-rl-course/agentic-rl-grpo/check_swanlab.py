"""Compare terminal-derived tables to exact SwanLab scalar exports."""

import argparse
import csv
import json
import math
from pathlib import Path

IGNORE = {"loss_fn", "run_name", "weights_name"}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def audit(evidence, runs):
    shared = None
    results = {}
    for run in runs:
        cfg = run["config"]
        loss = cfg["loss_fn"]
        need(loss not in results, f"Duplicate run: {loss}")
        settings = {key: value for key, value in cfg.items() if key not in IGNORE}
        if shared is None:
            shared = settings
        need(settings == shared, f"Mismatched run config: {loss}")
        result_dir = evidence / loss
        summary = json.loads((result_dir / "summary.json").read_text(encoding="utf-8"))
        need(summary["swanlab_run"].endswith("/" + run["run_id"]), f"Mismatched run IDs: {loss}")
        need(run["state"] == "RUN_STATE_FINISHED", f"SwanLab run not completed: {loss}")
        for key in ("steps", "batch_size", "group_size", "max_tokens"):
            need(summary[key] == cfg[key], f"{loss}: mismatched {key}")
        with (result_dir / "steps.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))

        count_clipped = 0
        ratio_means = []
        for row, scalar in zip(rows, run["steps"], strict=True):
            step = int(row["step"])
            need(step == scalar["step"], f"{loss}: mismatched step")
            checks = {
                "reward": (int(row["correct_rollouts"]) / (cfg["batch_size"] * cfg["group_size"]), 1e-9),
                "frac_degenerate": (int(row["degenerate_groups"]) / cfg["batch_size"], 1e-9),
                "datums": (int(row["datums"]), 0),
                "train_tokens": (int(row["train_tokens"]), 0),
                "rollout/avg_gen_len": (float(row["avg_gen_len"]), 0.050000001),
            }
            if row["loss_mean"] != "n/a":
                checks["loss_mean"] = (float(row["loss_mean"]), 0.000050001)
            else:
                need("loss_mean" not in scalar, f"{loss}: unexpected loss at step {step}")
            for key, (expected, tolerance) in checks.items():
                need(math.isclose(scalar[key], expected, rel_tol=0, abs_tol=tolerance),
                     f"{loss}: inconsistent {key} at step {step}")
            if loss == "cispo" and int(row["updated"]):
                clipped = scalar["cispo/clip_fraction"] * scalar["cispo/train_tokens"]
                need(abs(clipped - round(clipped)) < 0.005, f"CISPO: inconsistent clip_fraction at step {step}")
                count_clipped += round(clipped)
                ratio_means.append(scalar["cispo/ratio_mean"])
        results[loss] = {"matched_steps": len(rows), "swanlab_run_id": run["run_id"]}
        if loss == "cispo" and ratio_means:
            results[loss].update(clipped_tokens=count_clipped,
                                 clipping_denominator_tokens=summary["training_tokens"],
                                 step_ratio_mean_min=min(ratio_means), step_ratio_mean_max=max(ratio_means))

    need(bool(results), "No runs to compare")
    return {"status": "passed", "shared_config": shared, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("swanlab_export", type=Path)
    args = parser.parse_args()
    runs = json.loads(args.swanlab_export.read_text(encoding="utf-8"))
    print(json.dumps(audit(args.evidence, runs), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
