"""Run the pinned upstream GRPO demo with the official OpenAI GSM8K JSONL."""
import hashlib
import importlib.util
from pathlib import Path
import sys

from datasets import load_dataset

DATA = Path(__file__).resolve().with_name('train.jsonl')
DEMO = Path.home() / 'agentic-rl-task01-run/agentic-rl-lab/experiments/grpo/01-demo-sync.py'
DATA_SHA256 = '17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'


def local_train():
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError('GSM8K file does not match the recorded OpenAI snapshot')
    train = load_dataset('json', data_files={'train': str(DATA)}, split='train')
    if len(train) != 7473 or set(train.column_names) != {'question', 'answer'}:
        raise ValueError(f'Unexpected GSM8K schema: {len(train)} rows, {train.column_names}')
    return train


def main():
    if sys.argv[1:] == ['--check-data']:
        train = local_train()
        print(f'Offline GSM8K: {len(train)} rows; columns={train.column_names}')
        return
    spec = importlib.util.spec_from_file_location('task01_grpo_upstream', DEMO)
    if spec is None or spec.loader is None:
        raise RuntimeError('Upstream GRPO script cannot be loaded')
    demo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = demo
    spec.loader.exec_module(demo)
    config = demo.parse_args()
    demo.load_gsm8k_train = local_train
    demo.main(config)


if __name__ == '__main__':
    main()
