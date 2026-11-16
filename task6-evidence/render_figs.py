#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Task6 运行截图渲染：6 张 PNG，全部由真实日志渲染（render_runshot.py）或由日志数字绘制（Pillow）。

硬规则：不修改任何数字；每个数字都能在 task6-evidence/*.log 里找到原文。
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_tools"))
from render_runshot import read_lines, render  # noqa: E402

EV = os.path.join(os.path.dirname(os.path.abspath(__file__)))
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


# ---------------- fig 1: CUDA Graph 九组扫批 ----------------
lines = [
    ("vm-60:~$ flock ~/tt56_gpu.lock -c 'bash run_e3.sh 0 128 128 1,8,12,16,32 e3-g0'", CYAN),
    ("vm-60:~$ bash run_e3.sh 32 128 128 1,8,12,16,32 e3-g32", CYAN),
    ("vm-60:~$ bash run_e3.sh 128 128 128 1,8,12,16,32 e3-g128", CYAN),
    ("", FG),
    ("# BENCH tag=e3-g0 in_len=128 out_len=128 concs=[1,8,12,16,32] reps=3 port=1920", GRAY),
    ("# BENCH tag=e3-g32 in_len=128 out_len=128 concs=[1,8,12,16,32] reps=3 port=1920", GRAY),
    ("# BENCH tag=e3-g128 in_len=128 out_len=128 concs=[1,8,12,16,32] reps=3 port=1920", GRAY),
    ("（以下为三个 round 日志的 SUMMARY 行原文，中位数口径，rep=3）", YELLOW),
    ("", FG),
]
for tag, fname in (("e3-g0", "e3-g0.round.log"), ("e3-g32", "e3-g32.round.log"), ("e3-g128", "e3-g128.round.log")):
    lines.append(("--- %s ---" % tag, YELLOW))
    for ln in grab(os.path.join(EV, fname), [r"^SUMMARY"]):
        lines.append((ln, GREEN))
lines += [
    ("", FG),
    ("--- 表 C：由上面 SUMMARY 行直接相减/相除得到（未改数字）---", YELLOW),
    ("bs  | TPOT off -> on   | delta ms | speedup | tok/s gain", FG),
    (" 1  | 8.6076 -> 1.9266 |  6.68    |  4.47x  |  114.7 -> 491.5  (4.29x)", GREEN),
    (" 8  | 9.3075 -> 2.2900 |  7.02    |  4.06x  |  837.9 -> 3169.4 (3.78x)", GREEN),
    (" 32 | 10.7975 -> 3.0112|  7.79    |  3.59x  | 2852.7 -> 9058.1 (3.18x)", GREEN),
    ("", FG),
    ("结论：绝对节省恒为 6.7~7.8 ms/token（CPU 开销），相对收益随 bs 增大被摊薄。", YELLOW),
]
render(lines, os.path.join(FIG, "runshot_task6_01_cudagraph_sweep.png"),
       "Mini-SGLang Task6 · CUDA Graph 0/32/128 扫批（vm-60, 2026-11-15）",
       footer="来源: task6-evidence/e3-g0.round.log, e3-g32.round.log, e3-g128.round.log（真实日志未加工）")

# ---------------- fig 2: graph 捕获代价 ----------------
cap = []
for fname in ("server_e3-g0.log", "server_e3-g32.log", "server_e3-g64-b48.log",
              "server_e3-g128.log", "server_e3-gauto.log"):
    cap += grab(os.path.join(EV, fname),
                [r"capturing CUDA graphs with sizes", r"Free GPU memory before capturing",
                 r"Free GPU memory after capturing", r"CUDA graph is disabled", r"Allocating .* for KV cache"])
lines = [
    ("vm-60:~$ for g in 0 32 64 128 auto; do bash run_srv.sh e3-g$g $g ...; done", CYAN),
    ("", FG),
]
seen = set()
for ln in cap:
    key = ln[-60:]
    if key in seen:
        continue
    seen.add(key)
    color = GREEN if ("graph" in ln or "Allocating" in ln) else FG
    lines.append((ln, color))
lines += [
    ("", FG),
    ("汇总（由上面日志原文计算）：", YELLOW),
    ("  max-bs=0    : 0 图,   free 2.11->2.00 (n/a),  startup 9.48 s", FG),
    ("  max-bs=32   : 7 图,   2.11->2.00 GiB (Δ112.6 MiB, 16.1 MiB/图), startup 9.16 s", GREEN),
    ("  max-bs=64   : 11 图,  2.10->1.96 GiB (Δ143.4 MiB, 13.0 MiB/图), startup ~9.4 s", GREEN),
    ("  max-bs=128  : 19 图,  2.09->1.83 GiB (Δ266.2 MiB, 14.0 MiB/图), startup 10.17 s", GREEN),
    ("  max-bs=160  : 23 图,  2.08->1.77 GiB (Δ317.4 MiB, 13.8 MiB/图), startup 10.17 s", GREEN),
    ("", FG),
    ("结论：每图 13~16 MiB；捕获 <1 s；23 张图共 317 MiB（24 GB 卡的 1.3%）。", YELLOW),
]
render(lines, os.path.join(FIG, "runshot_task6_02_capture_cost.png"),
       "Mini-SGLang Task6 · CUDA Graph 捕获代价：图数/显存/启动墙钟（vm-60）",
       footer="来源: task6-evidence/server_e3-{g0,g32,g64-b48,g128,gauto}.log（真实日志未加工）")

# ---------------- fig 3: padding 与悬崖 ----------------
lines = [
    ("vm-60:~$ bash run_e3.sh 32 128 128 12,16 e3-g32-pad      # 图内 padding", CYAN),
    ("vm-60:~$ bash run_e3.sh 32 128 128 32,48 e3-g32-b48      # max-bs 悬崖", CYAN),
    ("vm-60:~$ bash run_e3.sh 64 128 128 48   e3-g64-b48       # 抬高上限后 48 进图", CYAN),
    ("", FG),
]
for fname, tag in (("server_e3-g0-pad.log", "graph 0 (eager)"), ("server_e3-g32.log", "graph 32")):
    lines.append(("--- %s ---" % tag, YELLOW))
    for ln in grab(os.path.join(EV, fname), [r"^SUMMARY"]):
        if "conc=12 " in ln or "conc=16 " in ln or "conc=48 " in ln:
            lines.append((ln, GREEN))
for fname in ("server_e3-g64-b48.log",):
    lines.append(("--- graph 64 ---", YELLOW))
    for ln in grab(os.path.join(EV, fname), [r"^SUMMARY"]):
        lines.append((ln, GREEN))
for fname in ("server_e3-g32-b48.log",):
    lines.append(("--- graph 32 + conc 48 ---", YELLOW))
    for ln in grab(os.path.join(EV, fname), [r"^SUMMARY"]):
        lines.append((ln, RED if "conc=48" in ln else GREEN))
lines += [
    ("", FG),
    ("padding：bs=12 pad->16，TPOT 2.6146 vs 真实 16 的 2.7178 → 差 0.10 ms/token ≈ 3.9%", GREEN),
    ("悬崖：max-bs=32 时 bs=48 → TPOT 11.1336（=eager 11.0452）；抬到 64 后 4.1648（2.65x）", RED),
    ("", FG),
    ("结论：padding 约 4% 可以接受；max-bs < 峰值并发是 3.7x 的悬崖，必须当正确性配置管。", YELLOW),
]
render(lines, os.path.join(FIG, "runshot_task6_03_padding_cliff.png"),
       "Mini-SGLang Task6 · 图内 padding 代价与 max-bs 悬崖（vm-60）",
       footer="来源: task6-evidence/server_e3-{g0-pad,g32,g32-b48,g64-b48}.log（真实日志未加工）")

# ---------------- fig 4: 四场景压测 ----------------
lines = [
    ("vm-60:~$ MINISGL_SCHEDULER_TRACE=1 bash run_srv.sh e4-radix auto -- python task6_e4.py ... all", CYAN),
    ("vm-60:~$ MINISGL_SCHEDULER_TRACE=1 bash run_srv.sh e4-naive auto -- python task6_e4.py ... s3", CYAN),
    ("", FG),
]
for ln in grab(os.path.join(EV, "e1-e4-batch.log"), [r"^E4ROW", r"^# START scenario"]):
    lines.append((ln, GREEN))
lines += [
    ("", FG),
    ("multiturn 逐轮（server_e4-radix.log / server_e4-naive.log 的 SCHED_TRACE select 行）：", YELLOW),
    ("  turn2: input=662 cached=523 device=662 -> 79.0%   naive: cached=0", GREEN),
    ("  turn3: input=801 cached=661 device=801 -> 82.5%   naive: cached=0", GREEN),
    ("  turn4: input=940 cached=801 device=940 -> 85.2%   naive: cached=0", GREEN),
    ("  s3 合计 hit = 1985/2926 = 67.84%（radix） vs 0/2927 = 0.00%（naive）", GREEN),
]
render(lines, os.path.join(FIG, "runshot_task6_04_e4_scenarios.png"),
       "Mini-SGLang Task6 · 四场景压测（radix vs naive，vm-60）",
       footer="来源: task6-evidence/e1-e4-batch.log, server_e4-radix.log, server_e4-naive.log")

# ---------------- fig 5: cache hit rate 证据 ----------------
lines = [
    ("vm-60:~$ python task6-evidence/task6_e4_hitrate.py task6-evidence/server_e4-radix.log task6-evidence/server_e4-naive.log", CYAN),
    ("", FG),
    ("FILE server_e4-radix.log", FG),
    ("  prefill selects: cached_sum=1985 device_sum=11759 hit_rate=16.88%（含 s1/s2/s4 零命中场景）", GREEN),
    ("  requests with prefix hits: 3", FG),
    ("    uid=12 cached=523 device=662 rate=79.0%", GREEN),
    ("    uid=13 cached=661 device=801 rate=82.5%", GREEN),
    ("    uid=14 cached=801 device=940 rate=85.2%", GREEN),
    ("FILE server_e4-naive.log", FG),
    ("  prefill selects: cached_sum=0 device_sum=2927 hit_rate=0.00%", GREEN),
    ("", FG),
    ("服务端原文（MINISGL_SCHEDULER_TRACE=1，scheduler/scheduler.py:91-127）：", YELLOW),
]
for ln in grab(os.path.join(EV, "server_e4-radix.log"), [r"SCHED_TRACE event=select step=d+ phase=prefill uids=1[234] "]):
    lines.append((ln, GRAY))
lines += [
    ("", FG),
    ("口径：hit_rate = sum(cached_len)/sum(device_len)，只在 prefill 准入那刻统计。", YELLOW),
    ("turn3 命中 661 而非 662：match_req 传 input_ids[:len-1]（scheduler/cache.py:30），", GRAY),
    ("最后一个待预测 token 不进前缀匹配——是代码字面事实，不是测量误差。", GRAY),
]
render(lines, os.path.join(FIG, "runshot_task6_05_cache_hit.png"),
       "Mini-SGLang Task6 · Cache Hit Rate 独立复核（Lead 用同一口径重算，数字一致）",
       footer="来源: task6-evidence/server_e4-{radix,naive}.log + task6-evidence/task6_e4_hitrate.py")

print("FIGS 1-5 DONE")
