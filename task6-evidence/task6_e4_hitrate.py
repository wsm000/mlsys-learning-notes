#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Lead 独立复核：从 mini-sglang 服务端 SCHED_TRACE 日志重算 Cache Hit Rate。

口径与笔记一致：hit_rate = sum(cached_len) / sum(device_len)，
只在 phase=prefill 的 select 行统计（cached 与 device 字段即 match_req 的返回值）。

用法: python task6_e4_hitrate.py <server_e4-radix.log> [server_e4-naive.log ...]
输出: 每个文件的合计与按 uid 的明细（可与笔记表 D/表 E 交叉核对）。
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict

SEL = re.compile(
    r"SCHED_TRACE event=select step=(\d+) phase=prefill uids=([\d,]+) kinds=\S+ "
    r"cached=(-?\d+) device=(\d+) extend=(-?\d+)"
)
ENQ = re.compile(r"SCHED_TRACE event=enqueue uid=(\d+) input=(\d+) max_output=(\d+)")


def parse(path):
    cached, device, enq = 0, 0, {}
    per_req = defaultdict(lambda: [0, 0])  # uid -> [cached, device]
    for line in open(path, encoding="utf-8", errors="replace"):
        m = ENQ.search(line)
        if m:
            enq[int(m.group(1))] = int(m.group(2))
            continue
        m = SEL.search(line)
        if m:
            uids = [int(x) for x in m.group(2).split(",") if x != ""]
            c, d = int(m.group(3)), int(m.group(4))
            cached += c
            device += d
            for u in uids:
                per_req[u][0] += c // max(1, len(uids))
                per_req[u][1] += d // max(1, len(uids))
    return cached, device, enq, per_req


def main():
    for path in sys.argv[1:]:
        cached, device, enq, per_req = parse(path)
        name = path.replace("\\", "/").split("/")[-1]
        rate = (cached / device * 100) if device else float("nan")
        print("FILE %s" % name)
        print("  prefill selects: cached_sum=%d device_sum=%d hit_rate=%.2f%%" % (cached, device, rate))
        if enq:
            # 按 enqueue 顺序分轮（multiturn 场景每轮重新 enqueue 同一会话）
            turns = defaultdict(int)
            for uid, n in enq.items():
                turns[n] += 1
            print("  enqueued reqs=%d (distinct input lengths: %s)"
                  % (len(enq), sorted(set(enq.values()))[:12]))
        # 明细：把 cached>0 的请求列出来
        hits = {u: v for u, v in sorted(per_req.items()) if v[0] > 0}
        if hits:
            print("  requests with prefix hits: %d" % len(hits))
            for u, (c, d) in list(hits.items())[:12]:
                print("    uid=%d cached=%d device=%d rate=%.1f%%" % (u, c, d, (c / d * 100) if d else 0))
        print("")


if __name__ == "__main__":
    main()
