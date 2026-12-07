"""Validate recorded training outputs without making any service requests."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("--run-dir",required=True,type=Path)
parser.add_argument("--require-complete",action="store_true")
parser.add_argument("--output",required=True,type=Path)
args=parser.parse_args()
manifest=json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
with (args.run_dir / "metrics.jsonl").open(encoding="utf-8") as f:
    metrics=[json.loads(line) for line in f if line.strip()]
assert [row["step"] for row in metrics]==list(range(len(metrics)))
if args.require_complete:
    assert manifest["completed"] is True
    assert len(metrics)==manifest["args"]["max_steps"]==20
    assert manifest["rollout_steps_saved"]==20
    assert any(c["name"].endswith("-final") for c in manifest["checkpoints"])
summary={"completed":manifest["completed"],"verified_steps":len(metrics),
         "total_trajectories":0,"total_groups":0,"degenerate_groups":0,"steps":[]}
for row in metrics:
    index=row["step"]
    with (args.run_dir / f"rollout-step-{index+1:02}.jsonl").open(encoding="utf-8") as f:
        trajectories=[json.loads(line) for line in f if line.strip()]
    groups=defaultdict(list)
    for trajectory in trajectories:
        groups[trajectory["question_index"]].append(trajectory)
        expected=float(trajectory["exact_match"]) if trajectory["valid_format"] else -0.1
        assert trajectory["reward"]==expected
    assert len(groups)==manifest["args"]["questions_per_batch"]
    assert len(trajectories)==len(groups)*manifest["args"]["group_size"]
    degenerate=0
    for group in groups.values():
        assert len(group)==manifest["args"]["group_size"]
        assert len({t["id"] for t in group})==1
        mean=sum(t["reward"] for t in group)/len(group)
        for t in group:
            assert math.isclose(t["advantage"],t["reward"]-mean,abs_tol=1e-12)
        degenerate+=all(t["advantage"]==0 for t in group)
    m=row["metrics"]
    assert math.isclose(m["reward/correct"],sum(t["exact_match"] for t in trajectories)/len(trajectories))
    assert math.isclose(m["reward/format"],sum(t["valid_format"] for t in trajectories)/len(trajectories))
    assert math.isclose(m["reward/mean"],sum(t["reward"] for t in trajectories)/len(trajectories),abs_tol=1e-12)
    assert math.isclose(m["rollout/degenerate_group_rate"],degenerate/len(groups))
    assert bool(m["train/update_skipped"])==all(t["advantage"]==0 for t in trajectories)
    summary["total_trajectories"]+=len(trajectories)
    summary["total_groups"]+=len(groups)
    summary["degenerate_groups"]+=degenerate
    summary["steps"].append({"step":index+1,"correct_rate":m["reward/correct"],
        "format_rate":m["reward/format"],"mean_search_calls":m["rollout/search_calls"],
        "degenerate_groups":degenerate,"search_success_rate":m["search/success_rate"],
        "update_skipped":bool(m["train/update_skipped"]),"step_seconds":m["time/step_seconds"]})
summary["optimizer_updates"]=sum(not row["metrics"]["train/update_skipped"] for row in metrics)
summary["warning"]="Training rollout rates on changing questions are not held-out evaluation scores."
with args.output.open("x",encoding="utf-8") as f:
    json.dump(summary,f,indent=2)
print(json.dumps(summary,indent=2))
