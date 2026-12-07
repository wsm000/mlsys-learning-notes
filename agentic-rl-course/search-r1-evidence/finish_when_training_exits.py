"""Wait for the existing Linux process, then validate and evaluate only a complete run."""
import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
RUN=ROOT / "train20-wikipedia"
parser=argparse.ArgumentParser()
parser.add_argument("--pid",required=True,type=int)
args=parser.parse_args()
print(f"Waiting for existing training PID {args.pid}; no new training is started",flush=True)
if hasattr(os,"pidfd_open"):
    try:
        fd=os.pidfd_open(args.pid)
    except ProcessLookupError:
        fd=None
    if fd is not None:
        try:
            select.select([fd],[],[])
        finally:
            os.close(fd)
else:
    # Coreutils waits for process exit; /dev/null is not an inspected text file.
    subprocess.run(["tail","--pid",str(args.pid),"-f","/dev/null"],check=True)
manifest=json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))
if manifest.get("completed") is not True:
    print(json.dumps({"status":"training_process_exited_without_completion",
        "failure_type":manifest.get("failure_type"),"saved_rollout_steps":manifest.get("rollout_steps_saved"),
        "last_checkpoint":manifest.get("checkpoints",[])[-1:]},indent=2),flush=True)
    raise SystemExit(2)
final=[c for c in manifest["checkpoints"] if c["name"].endswith("-final")]
assert len(final)==1
validation=ROOT / "training-validation-final.json"
if not validation.exists():
    subprocess.run([sys.executable,str(ROOT/"verify_training.py"),"--run-dir",str(RUN),
        "--require-complete","--output",str(validation)],check=True)
label="step20-wikipedia-70"
evaluation=ROOT / f"eval-{label}.jsonl"
if evaluation.exists():
    print("Evaluation output already exists; refusing to repeat it",flush=True)
else:
    subprocess.run([sys.executable,"-u",str(ROOT/"evaluate_recorded.py"),"--label",label,
        "--checkpoint",final[0]["weights"]],check=True)
print("Training completed, validation recorded and final evaluation is available",flush=True)
