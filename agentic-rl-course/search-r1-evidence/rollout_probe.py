"""Inspect eight real base-model trajectories; this is a diagnostic, not an evaluation."""
import dataclasses
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "experiments" / "search-r1"
sys.path.insert(0, str(EXPERIMENT))
import pytrio
from data import shuffled_examples
from rollout import RolloutConfig, rollout_batch
from search import create_search_client
from train import build_datum, rollout_metrics

examples = shuffled_examples(EXPERIMENT / "datasets" / "train.jsonl", 42)[:2]
config = RolloutConfig(group_size=4, search_concurrency=2, seed=42)
client = pytrio.ServiceClient()
print("Creating base sampler", flush=True)
sampler = client.create_sampling_client(base_model="Qwen/Qwen3.5-4B")
tokenizer = sampler.get_tokenizer()
search = create_search_client("wikipedia", timeout=15.0)
print("Starting 2 questions x 4 trajectories", flush=True)
started = time.perf_counter()
trajectories = rollout_batch(sampler, tokenizer, search, examples, config,
    progress_callback=lambda n: print(f"Completed {n} more trajectories", flush=True))
datums = [build_datum(t) for t in trajectories]
summary = {"purpose":"diagnostic_only", "base_model":"Qwen/Qwen3.5-4B",
    "source_commit":"4f801ceba56a3e82b22384a949b4d2f7ae302f36",
    "config": dataclasses.asdict(config), "elapsed_seconds":time.perf_counter()-started,
    "metrics": {**rollout_metrics(trajectories,datums,len(examples)),**search.stats.metrics()},
    "search_requests":search.stats.requests}
result = {"summary":summary,"trajectories":[dataclasses.asdict(t) for t in trajectories]}
(ROOT / "rollout-probe-result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(summary,ensure_ascii=False,indent=2))
for t in trajectories:
    print(json.dumps({"id":t.example.id,"question":t.example.question,"answers":t.example.answers,
        "group_index":t.group_index,"reward":t.reward,"advantage":t.advantage,"search_calls":t.search_calls,
        "assistant_texts":[turn.text for turn in t.turns],"final_text":t.final_text},ensure_ascii=False))
