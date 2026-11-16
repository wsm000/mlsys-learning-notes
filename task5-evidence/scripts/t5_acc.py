"""Task5 accuracy probe: greedy token ids from the offline LLM API (bf16 vs fp8 KV).

Usage: MINISGL_KV_FP8=0|1 python t5_acc.py --tag bf16 --out acc_bf16.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t5_bench import make_prompt  # noqa: E402

from minisgl.core import SamplingParams  # noqa: E402
from minisgl.llm import LLM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="bf16")
    ap.add_argument("--out", default="acc.json")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--memory-ratio", type=float, default=0.5)
    args = ap.parse_args()

    lengths = [128] * 8 + [1024] * 6 + [3072] * 6
    prompts = [make_prompt(n, seed=70000 + i) for i, n in enumerate(lengths)]
    print("T5ACC tag=%s cases=%d lens=%s" % (args.tag, len(prompts), lengths), flush=True)

    llm = LLM(
        model_path="Qwen/Qwen3-0.6B",
        dtype=torch.bfloat16,
        cache_type="naive",
        memory_ratio=args.memory_ratio,
        cuda_graph_max_bs=0,
        attention_backend="fi",
    )
    sp = SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=args.max_tokens)
    results = llm.generate(prompts, sp)
    out = []
    for i, r in enumerate(results):
        ids = r["token_ids"]
        out.append({"case": i, "in_len": lengths[i], "token_ids": ids})
        print(
            "T5ACC_CASE tag=%s case=%d in_len=%d n_out=%d head=%s text=%r"
            % (args.tag, i, lengths[i], len(ids), ids[:8], r["text"][:60]),
            flush=True,
        )
    with open(args.out, "w") as fh:
        json.dump({"tag": args.tag, "max_tokens": args.max_tokens, "cases": out}, fh, indent=1)
    print("T5ACC_DONE tag=%s wrote=%s" % (args.tag, args.out), flush=True)


if __name__ == "__main__":
    main()
