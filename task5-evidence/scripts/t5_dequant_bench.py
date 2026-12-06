"""Task5 micro-benchmark: cost of the unfused KV dequantization step.

Measures FP8MHAKVCache.dequant_to() for one layer at several context sizes, then
extrapolates to a full decode step (num_layers sequential dequants) and to the
achievable bandwidth, so the report can compare "unfused" against "what a fused
kernel would cost" (i.e. only what the attention kernel itself must read).
"""
from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minisgl.distributed import DistributedInfo, set_tp_info  # noqa: E402

set_tp_info(0, 1)

from minisgl.kvcache.mha_pool import FP8MHAKVCache  # noqa: E402
from minisgl.attention.fp8kv import StagingKVCachePool  # noqa: E402

NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM = 28, 8, 128


def main():
    dev = torch.device("cuda:0")
    sizes = [1024, 4096, 16384, 65536]
    print("T5DQ start layers=%d kv_heads=%d head_dim=%d" % (NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM))
    results = []
    for n in sizes:
        pool = FP8MHAKVCache(
            num_kv_heads=NUM_KV_HEADS,
            num_layers=1,
            head_dim=HEAD_DIM,
            num_pages=n,
            page_size=1,
            dtype=torch.bfloat16,
            device=dev,
        )
        stage = StagingKVCachePool(NUM_KV_HEADS, HEAD_DIM, n, dev)
        x = torch.randn(n, NUM_KV_HEADS, HEAD_DIM, device=dev, dtype=torch.bfloat16)
        idx = torch.arange(n, dtype=torch.int32, device=dev)
        pool.store_kv(x, x, idx, 0)
        torch.cuda.synchronize()
        for _ in range(3):
            pool.dequant_to(0, idx, idx, stage.k_slots(), stage.v_slots())
        torch.cuda.synchronize()

        reps = 20
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        for _ in range(reps):
            pool.dequant_to(0, idx, idx, stage.k_slots(), stage.v_slots())
        ev1.record()
        torch.cuda.synchronize()
        per_layer_ms = ev0.elapsed_time(ev1) / reps
        read_b = n * NUM_KV_HEADS * (HEAD_DIM * 1 + 4) * 2
        write_b = n * NUM_KV_HEADS * HEAD_DIM * 2 * 2
        gbps = (read_b + write_b) / (per_layer_ms * 1e-3) / 1e9
        entry = {
            "slots": n,
            "per_layer_ms": round(per_layer_ms, 4),
            "full_step_ms": round(per_layer_ms * NUM_LAYERS, 3),
            "effective_gbps": round(gbps, 1),
            "read_bytes": read_b,
            "write_bytes": write_b,
        }
        results.append(entry)
        print(
            "T5DQ slots=%d per_layer_ms=%.4f full_step_ms=%.3f effective_gbps=%.1f read_MB=%.1f write_MB=%.1f"
            % (n, per_layer_ms, per_layer_ms * NUM_LAYERS, gbps, read_b / 1e6, write_b / 1e6),
            flush=True,
        )
        del pool, stage, x, idx
        torch.cuda.empty_cache()
    print("T5DQ_SUMMARY " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
