"""Run the upstream 70-question evaluator with full messages and a reproducibility manifest."""
import argparse
import dataclasses
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
EXPERIMENT=ROOT / "experiments" / "search-r1"
sys.path.insert(0,str(EXPERIMENT))
parser=argparse.ArgumentParser()
parser.add_argument("--label",required=True)
parser.add_argument("--checkpoint")
options=parser.parse_args()
if not options.label.replace("-","").replace("_","").isalnum():
    raise ValueError("label must contain only letters, digits, hyphens or underscores")
output=ROOT / f"eval-{options.label}.jsonl"
if output.exists():
    raise FileExistsError(f"Refusing to overwrite {output}")
evaluator=importlib.import_module("eval")
sys.argv=["eval.py","--batch-size","8","--base-model","Qwen/Qwen3.5-4B",
          "--search-backend","wikipedia","--search-concurrency","2","--search-timeout","15",
          "--max-search-calls","4","--max-assistant-turns","6",
          "--max-trajectory-tokens","8192","--max-assistant-tokens","1024",
          "--max-tool-response-tokens","1024","--temperature","0","--top-p","1",
          "--seed","42","--output",str(output)]
if options.checkpoint:
    sys.argv += ["--model-path",options.checkpoint]
args=evaluator.parse_args()
base_record=evaluator.trajectory_record
def recorded_trajectory(trajectory):
    result=base_record(trajectory)
    result["messages"]=trajectory.messages
    result["assistant_texts"]=[turn.text for turn in trajectory.turns]
    result["assistant_token_counts"]=[len(turn.completion_tokens) for turn in trajectory.turns]
    return result
evaluator.trajectory_record=recorded_trajectory
manifest={"label":options.label,"source_commit":"4f801ceba56a3e82b22384a949b4d2f7ae302f36",
          "args":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
          "data_sha256":hashlib.sha256((EXPERIMENT / "datasets" / "dev.jsonl").read_bytes()).hexdigest(),
          "source_sha256":{name:hashlib.sha256((EXPERIMENT/name).read_bytes()).hexdigest()
                            for name in ["eval.py","rollout.py","protocol.py","search.py","reward.py"]},
          "packages":{n:importlib.metadata.version(n) for n in ["pytrio","swanlab","transformers"]},
          "python":sys.version.split()[0],"started_unix":time.time(),
          "limitation":"Online evidence may vary; bottom model/tokenizer immutable revision not established."}
manifest_path=ROOT / f"eval-{options.label}-manifest.json"
manifest_path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
evaluator.main(args)
manifest["finished_unix"]=time.time()
manifest["elapsed_seconds"]=manifest["finished_unix"]-manifest["started_unix"]
manifest["output_sha256"]=hashlib.sha256(output.read_bytes()).hexdigest()
manifest["completed"]=True
manifest_path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
