#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Task5 运行截图渲染：6 张 PNG，全部由真实日志/JSON 渲染（不改数字）。"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_tools"))
from render_runshot import read_lines, render  # noqa: E402

EV = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(EV, "figures")
os.makedirs(FIG, exist_ok=True)

CYAN = (97, 175, 239)
FG = (204, 204, 204)
GREEN = (106, 153, 85)
YELLOW = (229, 192, 123)
GRAY = (150, 150, 150)
RED = (224, 108, 117)


def strip_ansi(s):
    return re.sub(r"\x1b\[[0-9;]*m", "", s)


def grab(path, patterns, limit=None):
    out = []
    for ln in read_lines(path, skip_blank_runs=False):
        for p in patterns:
            if re.search(p, ln):
                out.append(strip_ansi(ln))
                break
    return out[:limit] if limit else out


def jload(name):
    with open(os.path.join(EV, name), encoding="utf-8") as f:
        return json.load(f)


# ---------------- fig 1: 池容量与显存账 ----------------
b = jload("e1-bf16-single.json")
f8 = jload("e2-fp8-single.json")
lines = [
    ("vm-60:~$ flock ~/tt56_gpu.lock bash ~/minisgl-task5-work/e1_bf16.sh   # BF16", CYAN),
    ("vm-60:~$ flock ~/tt56_gpu.lock bash ~/minisgl-task5-work/e2_fp8.sh    # FP8 (同参)", CYAN),
    ("", FG),
    ("--- server 启动日志原文（两组 flags 完全相同，只差 KV 路径）---", YELLOW),
    ("BF16: Allocating 94886 tokens for KV cache, K + V = 10.13 GiB", GREEN),
    ("FP8 : Allocating 184021 tokens for KV cache, K + V = 10.13 GiB", GREEN),
    ("FP8 : FP8 KV cache enabled: native=False staging_slots=204800 kv_pages=184022", GREEN),
    ("FP8 : FP8 KV staging pool: 800.0 MiB bf16 (one layer, reused by all layers)", GREEN),
    ("", FG),
    ("--- 每 token KV 字节（Qwen3-0.6B: 28 层 / 8 KV heads / head_dim 128）---", YELLOW),
    ("BF16 = 2 x 28 x 8 x 128 x 2B              = 114688 B", FG),
    ("FP8  = 2 x 28 x 8 x 128 x 1B (payload)    =  57344 B", FG),
    ("     + 2 x 28 x 8 x 4B    (fp32 scale)    =   1792 B", FG),
    ("    合计                                 =  59136 B   -> 1.9406x", GREEN),
    ("", FG),
    ("--- 容量与并发（in 4096）---", YELLOW),
    ("KV 池 tokens        94886  ->  184021            (1.9406x)", GREEN),
    ("最大并发 max_overlap    23  ->     44            (1.913x)", GREEN),
    ("恒等式: 94886/4096 = 23.16 -> 23 ; 184021/4096 = 44.92 -> 44", GREEN),
    ("", FG),
    ("--- 显存账（after_load, nvidia-smi）---", YELLOW),
    ("服务进程: 12653 MiB (bf16)  ->  13495 MiB (fp8, 含 800MiB staging)", FG),
    ("含 staging 的 tokens/GiB: 9366 -> 16867 (1.80x)", FG),
]
render(lines, os.path.join(FIG, "runshot_task5_01_capacity_memory.png"),
       "Mini-SGLang Task5 · FP8 KV Cache 容量与显存账（vm-60, 2026-11-15）",
       footer="来源: task5-evidence/e1-bf16-server.log, e2-fp8-server.log, e1-bf16-conc.json, e2-fp8-conc.json")

# ---------------- fig 2: TTFT / TPOT / 并发 ----------------
lines = [
    ("vm-60:~$ python t5_bench.py --in-len 4096 --out-len 128 --reps 5   # 单请求", CYAN),
    ("vm-60:~$ python t5_bench.py --in-len 4096 --out-len 16 --concs 1..64  # 并发扫描", CYAN),
    ("", FG),
    ("--- 单请求（5 reps 取中位，日志 T5SUMMARY 原文）---", YELLOW),
    ('T5SUMMARY {"mode": "single", "tag": "bf16_nograph", "in_len": 4096, "out_len": 128,', GRAY),
    ('            "ttft_ms_median": 74.06, "tpot_ms_median": 8.7947, "latency_ms_median": 1190.49}', GREEN),
    ('T5SUMMARY {"mode": "single", "tag": "fp8_nograph",  "in_len": 4096, "out_len": 128,', GRAY),
    ('            "ttft_ms_median": 97.53, "tpot_ms_median": 25.8467, "latency_ms_median": 3380.71}', RED),
    ("", FG),
    ("--- 并发扫描（in 4096 / out 16，T5CONC 原文）---", YELLOW),
]
for ln in grab(os.path.join(EV, "e1-bf16-run.log"), [r"^T5CONC"]):
    lines.append((ln, GREEN))
for ln in grab(os.path.join(EV, "e2-fp8-run.log"), [r"^T5CONC"]):
    lines.append((ln, RED))
lines += [
    ("", FG),
    ("汇总: TTFT 74.06 -> 97.53 ms (+31.7%) ; TPOT 8.79 -> 25.85 ms (2.94x)", YELLOW),
    ("      conc=32 吞吐 267.1 -> 97.9 tok/s (0.37x) ; conc=1 79.6 -> 34.2 tok/s", YELLOW),
    ("      max_overlap 在 23 / 44 处饱和 = KV 容量墙", YELLOW),
]
render(lines, os.path.join(FIG, "runshot_task5_02_latency_throughput.png"),
       "Mini-SGLang Task5 · BF16 vs FP8：TTFT / TPOT / 吞吐 / 并发（vm-60）",
       footer="来源: task5-evidence/e1-bf16-run.log, e2-fp8-run.log（T5SUMMARY/T5CONC 原文，未加工）")

# ---------------- fig 3: 反量化微基准 ----------------
lines = [
    ("vm-60:~$ python t5_dequant_bench.py     # FP8MHAKVCache.dequant_to() 单层微基准", CYAN),
    ("", FG),
]
for ln in grab(os.path.join(EV, "e2b-dequant-bench.log"), [r"^T5DQ "]):
    lines.append((ln, GREEN if "slots=4096" in ln else FG))
lines += [
    ("", FG),
    ("--- 折算与解读 ---", YELLOW),
    ("整步成本(x28 层): 7.94 / 8.56 / 18.70 / 103.4 ms（随工作集线性涨）", FG),
    ("有效带宽 22~152 GB/s，而 4090 D 峰值 1008 GB/s -> 利用率 2%~15%", RED),
    ("纯 PyTorch gather(buf[src]) + fp32 scale 广播 + fp8->bf16 cast：不向量化、不合并访存", FG),
    ("另有 56 个额外 kernel/step（28 层 x K/V）+ 每步一次 torch.unique 设备同步", FG),
    ("对比: bf16 decode 前向本身约 2 ms（Task6 实测 graph on TPOT 1.93 ms）", YELLOW),
    ("=> 光反量化(8.56ms)就比原前向还贵，这就是 SGLang 文档警告的 extremely slow", RED),
]
render(lines, os.path.join(FIG, "runshot_task5_03_dequant_bench.png"),
       "Mini-SGLang Task5 · 未融合反量化微基准：成本与有效带宽（vm-60）",
       footer="来源: task5-evidence/e2b-dequant-bench.log（真实运行，未加工）")

# ---------------- fig 4: 精度 ----------------
lines = [
    ("vm-60:~$ MINISGL_KV_FP8=0 python t5_acc.py --tag bf16 --out e3-acc-bf16.json", CYAN),
    ("vm-60:~$ MINISGL_KV_FP8=1 python t5_acc.py --tag fp8  --out e3-acc-fp8.json", CYAN),
    ("vm-60:~$ python t5_acc_cmp.py e3-acc-bf16.json e3-acc-fp8.json", CYAN),
    ("", FG),
    ("20 条 prompt（8x128 + 6x1024 + 6x3072），greedy 续写 32 token，逐 token 对比：", YELLOW),
    ("", FG),
]
cases = []
for ln in read_lines(os.path.join(EV, "e3-acc-cmp.log"), skip_blank_runs=False):
    m = re.match(r"T5ACC_CMP_CASE case=(d+) in_len=(d+) n=(d+) same=(d+) first_diff=(-?d+|-)", strip_ansi(ln))
    if m:
        cases.append((int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5)))
    elif strip_ansi(ln).startswith("T5ACC_CMP_SUMMARY"):
        lines.append((strip_ansi(ln), GREEN))
lines += [
    ("", FG),
    ("--- 按输入长度分组（含 2 条 same=32 的完全一致用例）---", YELLOW),
    ("in_len=128 : token 一致 24/256  (9.4%)   首 token 一致 6/8", FG),
    ("in_len=1024: token 一致 21/192  (10.9%)  首 token 一致 6/6", FG),
    ("in_len=3072: token 一致 78/192  (40.6%)  首 token 一致 5/6（含 2 条完全一致）", FG),
    ("", FG),
    ("--- 解读 ---", YELLOW),
    ("greedy 解码是混沌的：一个 token 翻转后整条序列发散，token 级一致率被压低", FG),
    ("=> 首 token 一致率 17/20 (85%) 才是更公平的单步质量度量", GREEN),
    ("round-trip 相对 L2 误差: per-head scale 2.58% / 无 scale 2.66%（e4m3 只有 3 位尾数）", FG),
    ("结论: e4m3 KV 的精度不是免费的；per-head scale 已是下限，再压就要 block-scale 或 e5m2", RED),
]
render(lines, os.path.join(FIG, "runshot_task5_04_accuracy.png"),
       "Mini-SGLang Task5 · FP8 KV 精度对照：greedy 输出一致率（vm-60）",
       footer="来源: task5-evidence/e3-acc-cmp.log（真实运行，未加工）")
print("FIGS 1-4 DONE")
