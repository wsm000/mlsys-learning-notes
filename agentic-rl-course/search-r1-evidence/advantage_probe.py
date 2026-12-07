"""Exercise actual upstream advantage and datum construction without model calls."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments" / "search-r1"))
from data import SearchExample
from rollout import Trajectory, AssistantTurn, assign_group_advantages
from train import build_datum, degenerate_group_count

example = SearchExample(id="diagnostic", question="diagnostic", answers=["France"], data_source="diagnostic")
results = []
for rewards in [[1, 0, -0.1], [1.0]*8, [0.0]*8, [-0.1]*8, [-0.1]]:
    group = [Trajectory(example=example, group_index=i, messages=[], reward=r) for i, r in enumerate(rewards)]
    degenerate = assign_group_advantages(group)
    results.append({"rewards": rewards, "advantages": [t.advantage for t in group],
                    "degenerate": degenerate, "training_degenerate": degenerate_group_count(group),
                    "would_skip_update": not any(t.advantage != 0.0 for t in group)})
trajectory = Trajectory(example=example, group_index=0, messages=[], advantage=0.75, turns=[
    AssistantTurn(prompt_tokens=[10,11], completion_tokens=[20,21], logprobs=[-0.2,-0.3], text="query"),
    AssistantTurn(prompt_tokens=[10,11,20,21,30,31], completion_tokens=[40,41], logprobs=[-0.4,-0.5], text="answer"),
])
datum = build_datum(trajectory)
actual = {k:v.to_numpy().tolist() for k,v in datum.loss_fn_inputs.items()}
assert actual["target_tokens"] == [11,20,21,30,31,40,41]
assert actual["advantages"] == [0,0.75,0.75,0,0,0.75,0.75]
expected = [0,-0.2,-0.3,0,0,-0.4,-0.5]
assert all(abs(a-b)<1e-6 for a,b in zip(actual["logprobs"],expected,strict=True))
result={"groups":results,"two_turn_datum":actual,"datum_alignment_passed":True}
(ROOT / "advantage-probe-result.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
