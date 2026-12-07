"""Run the pinned course demo with a verified local GSM8K train.jsonl."""

import hashlib
import importlib.util
import os
from pathlib import Path
import sys

PINNED_DATA_SHA256 = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"


def load_local_train():
    from datasets import load_dataset

    path = Path(os.environ.get("GRPO_GSM8K_TRAIN", Path.home() / "agentic-rl-task01-data/train.jsonl"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != PINNED_DATA_SHA256:
        raise ValueError("GSM8K file does not match the pinned original OpenAI snapshot")
    dataset = load_dataset("json", data_files={"train": str(path)}, split="train")
    if len(dataset) != 7473 or set(dataset.column_names) != {"question", "answer"}:
        raise ValueError(f"Unexpected GSM8K training schema: {len(dataset)} rows, {dataset.column_names}")
    return dataset


def main():
    if sys.argv[1:] == ["--check-data"]:
        dataset = load_local_train()
        print(f"Verified {len(dataset)} GSM8K training examples")
        return
    path = Path(os.environ.get("GRPO_DEMO", "experiments/grpo/01-demo-sync.py")).resolve()
    spec = importlib.util.spec_from_file_location("pinned_grpo_sync", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load upstream demo from {path}")
    demo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = demo
    spec.loader.exec_module(demo)
    demo.load_gsm8k_train = load_local_train
    demo.main(demo.parse_args())


if __name__ == "__main__":
    main()
