#!/usr/bin/env python
"""E1 runtime probe: does mini-sglang ever emit more than 1 token per forward?

Monkey-patches Engine.forward_batch (no source edits) and records, for every
forward: phase, batch size, sum(extend_len), which path was used (CUDA-graph
replay vs eager), and how many next-tokens came back. If mini-sglang had
speculative decoding there would be a draft+verify phase and/or forwards that
return k>1 tokens per request. Here every forward must return exactly
batch.size tokens and every decode request must contribute exactly 1 token.
"""
from __future__ import annotations

import json
import sys

import torch

import minisgl.engine.engine as engine_mod
from minisgl.core import SamplingParams
from minisgl.llm import LLM

MODEL = (
    "/home/simin/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/"
    "snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
)

records = []
_orig = engine_mod.Engine.forward_batch


def patched(self, batch, args):
    out = _orig(self, batch, args)
    records.append(
        dict(
            phase=batch.phase,
            bs=int(batch.size),
            padded=int(batch.padded_size),
            extend_sum=int(sum(r.extend_len for r in batch.reqs)),
            extend_list=[int(r.extend_len) for r in batch.reqs],
            graph_used=bool(self.graph_runner.can_use_cuda_graph(batch)),
            tokens_out=int(out.next_tokens_gpu.shape[0]),
        )
    )
    return out


engine_mod.Engine.forward_batch = patched

N_PROMPTS = 4
OUT_LEN = 8
IN_LEN = 32
GRAPH_MAX_BS = int(sys.argv[1]) if len(sys.argv) > 1 else 32

prompts = [
    "The quick brown fox " + "jumps over the lazy dog. " * (IN_LEN // 8) + str(i)
    for i in range(N_PROMPTS)
]

llm = LLM(
    model_path=MODEL,
    cuda_graph_max_bs=GRAPH_MAX_BS,
    max_running_req=N_PROMPTS,
    page_size=1,
)
print(f"PROBE graph_max_bs={GRAPH_MAX_BS} graph_bs_list={llm.engine.graph_runner.graph_bs_list}")
print(f"PROBE n_prompts={N_PROMPTS} out_len={OUT_LEN}")

res = llm.generate(
    prompts,
    SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=OUT_LEN),
)

for i, r in enumerate(res):
    print(f"PROBE req={i} out_ids_len={len(r['token_ids'])}")

print(f"PROBE total_forwards={len(records)}")
for i, rec in enumerate(records):
    print("PROBE fwd=%02d %s" % (i, json.dumps(rec, sort_keys=True)))

prefill = [r for r in records if r["phase"] == "prefill"]
decode = [r for r in records if r["phase"] == "decode"]
bad_tokens = [r for r in records if r["tokens_out"] != r["bs"]]
bad_extend = [r for r in decode if r["extend_sum"] != r["bs"]]
print(
    "PROBE summary tape=%s prefill_forwards=%d decode_forwards=%d "
    "forwards_returning_bs_tokens=%d forwards_with_tokens_out_ne_bs=%d "
    "decode_forwards_with_extend_sum_ne_bs=%d tokens_per_req=%s"
    % (
        "SPECULATIVE" if (bad_tokens or bad_extend) else "ONE-TOKEN-PER-FORWARD",
        len(prefill),
        len(decode),
        sum(1 for r in records if r["tokens_out"] == r["bs"]),
        len(bad_tokens),
        len(bad_extend),
        [len(r["token_ids"]) for r in res],
    )
)
print(
    "PROBE assertion: each decode forward emits exactly 1 token per running req, "
    "decode_forwards == out_len (%d) == %d, no draft/verify phase in tape"
    % (OUT_LEN, len(decode) == OUT_LEN)
)