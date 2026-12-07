"""Run the upstream 20-step experiment; observational hooks preserve metrics and messages."""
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
RUN=ROOT / "train20-wikipedia"
RUN.mkdir(exist_ok=False)
sys.path.insert(0,str(EXPERIMENT))
trainer=importlib.import_module("train")
sys.argv=["train.py","--max-steps","20","--questions-per-batch","8","--group-size","8",
          "--save-every","5","--base-model","Qwen/Qwen3.5-4B","--lora-rank","32",
          "--search-backend","wikipedia","--search-concurrency","2","--search-timeout","15",
          "--max-search-calls","4","--max-assistant-turns","6","--max-trajectory-tokens","8192",
          "--max-assistant-tokens","1024","--max-tool-response-tokens","1024",
          "--temperature","1","--top-p","1","--seed","42",
          "--run-name","search-r1-study-wikipedia20-20261207","--swanlab-mode","online"]
args=trainer.parse_args()
manifest={"source_commit":"4f801ceba56a3e82b22384a949b4d2f7ae302f36",
          "args":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
          "data_sha256":hashlib.sha256(args.data.read_bytes()).hexdigest(),
          "source_sha256":{name:hashlib.sha256((EXPERIMENT/name).read_bytes()).hexdigest()
                             for name in ["train.py","rollout.py","search.py","protocol.py","reward.py"]},
          "packages":{n:importlib.metadata.version(n) for n in ["pytrio","swanlab","transformers"]},
          "started_unix":time.time(),"checkpoints":[],"completed":False}
def save_manifest():
    (RUN / "manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
save_manifest()
original_rollout=trainer.rollout_batch
step=[0]
def recorded_rollout(*a,**kw):
    trajectories=original_rollout(*a,**kw)
    step[0]+=1
    path=RUN / f"rollout-step-{step[0]:02}.jsonl"
    with path.open("x",encoding="utf-8") as f:
        for t in trajectories:
            record={"step":step[0],"id":t.example.id,"question":t.example.question,
                    "answers":t.example.answers,"data_source":t.example.data_source,
                    "group_index":t.group_index,"question_index":t.question_index,
                    "reward":t.reward,"advantage":t.advantage,"valid_format":t.valid_format,
                    "exact_match":t.exact_match,"search_calls":t.search_calls,
                    "final_text":t.final_text,"messages":t.messages,
                    "assistant_texts":[turn.text for turn in t.turns]}
            f.write(json.dumps(record,ensure_ascii=True)+"\n")
    return trajectories
trainer.rollout_batch=recorded_rollout
original_log=trainer.swanlab.log
def recorded_log(metrics,*a,**kw):
    with (RUN / "metrics.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps({"step":kw.get("step"),"metrics":metrics})+"\n")
    return original_log(metrics,*a,**kw)
trainer.swanlab.log=recorded_log
def recorded_checkpoint(client,name):
    state=client.save_state(name=f"{name}-state").result()
    weights=client.save_weights_for_sampler(name=f"{name}-weights").result()
    record={"name":name,"state":state.path,"weights":weights.path,"time_unix":time.time()}
    manifest["checkpoints"].append(record)
    save_manifest()
    print(f"Saved state: {state.path}",flush=True)
    print(f"Saved sampler weights: {weights.path}",flush=True)
trainer.save_checkpoint=recorded_checkpoint

class Tee:
    def __init__(self,original,log): self.original,self.log=original,log
    def write(self,text):
        self.log.write(text)
        return self.original.write(text)
    def flush(self): self.log.flush(); self.original.flush()
    def __getattr__(self,name): return getattr(self.original,name)

with (RUN / "console.log").open("x",encoding="utf-8") as log:
    original_stdout,original_stderr=sys.stdout,sys.stderr
    sys.stdout,sys.stderr=Tee(sys.stdout,log),Tee(sys.stderr,log)
    try:
        trainer.main(args)
        manifest["completed"]=True
    except BaseException as exc:
        manifest["failure_type"]=type(exc).__name__
        raise
    finally:
        manifest["finished_unix"]=time.time()
        manifest["rollout_steps_saved"]=step[0]
        save_manifest()
        sys.stdout,sys.stderr=original_stdout,original_stderr
