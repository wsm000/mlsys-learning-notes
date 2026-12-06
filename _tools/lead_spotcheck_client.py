#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Lead 独立复核客户端（不复用队友脚本）：/generate SSE 测 TTFT 与 TPOT。

用法: python lead_spotcheck_client.py --port 2031 --bs 1 --reps 3 --in-len 128 --out-len 64 --tag X
输出: 每个 rep 一行 ROW，最后 SUMMARY（中位数），口径自建，便于与队友数字交叉核对。
"""
from __future__ import annotations

import argparse
import glob
import os
import statistics
import threading
import time

import requests


def get_tokenizer():
    snap = sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*")))[0]
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(snap, local_files_only=True)


def build_prompt(tok, target_len):
    base = "the quick brown fox jumps over the lazy dog while counting tokens carefully "
    lo, hi = 1, 400
    best = base
    while lo <= hi:
        mid = (lo + hi) // 2
        text = base * mid
        n = len(tok.encode(text, add_special_tokens=False))
        if n <= target_len:
            best, lo = text, mid + 1
        else:
            hi = mid - 1
    return best


def one_request(url, prompt, out_len):
    t0 = time.perf_counter()
    ttft = None
    stamps = []
    with requests.post(url, json={"prompt": prompt, "max_tokens": out_len, "ignore_eos": True},
                       stream=True, timeout=900) as r:
        r.raise_for_status()
        for raw in r.iter_lines(decode_unicode=True):
            if not raw:
                continue
            line = raw.decode() if isinstance(raw, bytes) else raw
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            now = time.perf_counter()
            if ttft is None:
                ttft = (now - t0) * 1e3
            stamps.append(now)
    tpot = None
    if len(stamps) > 1:
        tpot = statistics.median([(b - a) * 1e3 for a, b in zip(stamps, stamps[1:])])
    return ttft, tpot, (time.perf_counter() - t0) * 1e3, len(stamps)


def run_batch(url, prompt, out_len, bs):
    results = [None] * bs

    def work(i):
        results[i] = one_request(url, prompt, out_len)

    ths = [threading.Thread(target=work, args=(i,)) for i in range(bs)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = (time.perf_counter() - t0) * 1e3
    ok = [r for r in results if r and r[0] is not None]
    return ok, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--in-len", type=int, default=128)
    ap.add_argument("--out-len", type=int, default=64)
    ap.add_argument("--tag", default="lead")
    args = ap.parse_args()

    tok = get_tokenizer()
    prompt = build_prompt(tok, args.in_len)
    real_in = len(tok.encode(prompt, add_special_tokens=False))
    url = "http://127.0.0.1:%d/generate" % args.port

    one_request(url, build_prompt(tok, 32), 8)  # warmup

    ttfts, tpots, outs = [], [], []
    for rep in range(1, args.reps + 1):
        ok, wall = run_batch(url, prompt, args.out_len, args.bs)
        ttft = statistics.median([r[0] for r in ok])
        tpot = statistics.median([r[1] for r in ok if r[1]])
        ntok = statistics.median([r[3] for r in ok])
        ttfts.append(ttft); tpots.append(tpot); outs.append(ntok)
        print("ROW tag=%s bs=%d rep=%d in_tok=%d ok=%d/%d ttft_ms=%.2f tpot_ms=%.4f out_tok=%d wall_ms=%.1f"
              % (args.tag, args.bs, rep, real_in, len(ok), args.bs, ttft, tpot, ntok, wall))
    print("SUMMARY tag=%s bs=%d in_tok=%d ttft_med_ms=%.2f tpot_med_ms=%.4f out_tok_med=%d"
          % (args.tag, args.bs, real_in, statistics.median(ttfts), statistics.median(tpots),
             statistics.median(outs)))


if __name__ == "__main__":
    main()
