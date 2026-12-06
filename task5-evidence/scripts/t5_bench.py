"""Task5 HTTP benchmark client for mini-sglang (TTFT / TPOT / concurrency).

Uses the /generate SSE endpoint with plain requests + one thread per concurrent
request (the venv has no httpx), so TTFT reflects the server's real prefill + first
decode instead of an in-process shortcut.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import List

import requests
from transformers import AutoTokenizer

SNAP_GLOB = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots")
_cached_tok = None


def tokenizer():
    global _cached_tok
    if _cached_tok is None:
        import glob

        snap = sorted(glob.glob(SNAP_GLOB + "/*"))[0]
        _cached_tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    return _cached_tok


_safe_ids_cache = None


def safe_ids():
    """Token ids whose decode() is ascii and whose encode() round-trips to exactly [id]."""
    global _safe_ids_cache
    if _safe_ids_cache is None:
        tok = tokenizer()
        out = []
        for i in range(1000, 20000):
            try:
                t = tok.decode([i])
                if t.isascii() and t.strip() and tok.encode(t) == [i]:
                    out.append(i)
            except Exception:  # noqa: BLE001
                pass
        _safe_ids_cache = out
    return _safe_ids_cache


def make_prompt(n_tokens: int, seed: int) -> str:
    """Return text whose tokenizer.encode() is exactly n_tokens long."""
    tok = tokenizer()
    ids_pool = safe_ids()
    rng = random.Random(seed)
    ids = [ids_pool[rng.randrange(len(ids_pool))] for _ in range(n_tokens)]
    for _ in range(64):
        text = tok.decode(ids)
        enc = tok.encode(text)
        if len(enc) == n_tokens:
            assert len(tok.encode(text)) == n_tokens
            return text
        if len(enc) < n_tokens:
            ids = enc + [ids_pool[rng.randrange(len(ids_pool))] for _ in range(n_tokens - len(enc))]
        else:
            ids = enc[:n_tokens]
    raise RuntimeError("could not build a prompt of exactly %d tokens" % n_tokens)


@dataclass
class OneResult:
    ok: bool
    n_chunks: int = 0
    t_start: float = 0.0
    t_first: float = 0.0
    t_end: float = 0.0
    error: str = ""

    @property
    def ttft_ms(self) -> float:
        return (self.t_first - self.t_start) * 1e3

    @property
    def tpot_ms(self) -> float:
        if self.n_chunks < 2:
            return float("nan")
        return (self.t_end - self.t_first) * 1e3 / (self.n_chunks - 1)

    @property
    def latency_ms(self) -> float:
        return (self.t_end - self.t_start) * 1e3


def one_request(url: str, prompt: str, out_len: int) -> OneResult:
    payload = {"prompt": prompt, "max_tokens": out_len, "ignore_eos": True}
    res = OneResult(ok=False)
    res.t_start = time.perf_counter()
    try:
        with requests.post(url + "/generate", json=payload, stream=True, timeout=600) as r:
            if r.status_code != 200:
                res.error = "HTTP %d %s" % (r.status_code, r.text[:300])
                res.t_end = time.perf_counter()
                return res
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                now = time.perf_counter()
                if res.n_chunks == 0:
                    res.t_first = now
                res.n_chunks += 1
                res.t_end = now
            res.ok = res.n_chunks > 0
    except Exception as exc:  # noqa: BLE001
        res.error = "%s: %s" % (type(exc).__name__, str(exc)[:300])
        res.t_end = time.perf_counter()
    return res


def max_overlap(intervals: List[tuple]) -> int:
    events = []
    for a, b in intervals:
        events.append((a, 1))
        events.append((b, -1))
    events.sort()
    cur = best = 0
    for _, delta in events:
        cur += delta
        best = max(best, cur)
    return best


def run_single(args) -> dict:
    prompts = [make_prompt(args.in_len, seed=1000 + i) for i in range(max(args.reps, 1))]
    out = []
    for i in range(args.reps):
        r = one_request(args.url, prompts[i], args.out_len)
        out.append(r)
        print(
            "T5SINGLE tag=%s rep=%d in_len=%d out_len=%d ok=%s chunks=%d ttft_ms=%.1f "
            "tpot_ms=%.2f latency_ms=%.1f err=%s"
            % (
                args.tag,
                i,
                args.in_len,
                args.out_len,
                r.ok,
                r.n_chunks,
                r.ttft_ms if r.ok else -1,
                r.tpot_ms if r.ok else -1,
                r.latency_ms,
                r.error or "-",
            ),
            flush=True,
        )
    oks = [r for r in out if r.ok]
    summary = {
        "mode": "single",
        "tag": args.tag,
        "in_len": args.in_len,
        "out_len": args.out_len,
        "reps": args.reps,
        "ok": len(oks),
        "ttft_ms_median": round(statistics.median([r.ttft_ms for r in oks]), 2) if oks else None,
        "ttft_ms_min": round(min([r.ttft_ms for r in oks]), 2) if oks else None,
        "ttft_ms_max": round(max([r.ttft_ms for r in oks]), 2) if oks else None,
        "tpot_ms_median": round(statistics.median([r.tpot_ms for r in oks]), 4) if oks else None,
        "latency_ms_median": round(statistics.median([r.latency_ms for r in oks]), 2) if oks else None,
        "errors": [r.error for r in out if not r.ok][:3],
    }
    print("T5SUMMARY " + json.dumps(summary), flush=True)
    return summary


def run_conc(args) -> dict:
    levels = [int(x) for x in args.levels.split(",") if x]
    results = []
    for n in levels:
        prompts = [make_prompt(args.in_len, seed=5000 + n * 100 + i) for i in range(n)]
        gate = threading.Event()
        barrier = threading.Barrier(n + 1)

        def worker(p):
            barrier.wait()
            gate.wait()
            return one_request(args.url, p, args.out_len)

        with ThreadPoolExecutor(max_workers=n) as pool:
            futs = [pool.submit(worker, p) for p in prompts]
            barrier.wait()  # all threads are parked on the gate
            time.sleep(0.05)
            t0 = time.perf_counter()
            gate.set()
            out = [f.result() for f in futs]
            wall = time.perf_counter() - t0
        oks = [r for r in out if r.ok]
        intervals = [(r.t_first, r.t_end) for r in oks]
        entry = {
            "level": n,
            "ok": len(oks),
            "fail": len(out) - len(oks),
            "wall_s": round(wall, 3),
            "max_overlap": max_overlap(intervals) if intervals else 0,
            "ttft_ms_median": round(statistics.median([r.ttft_ms for r in oks]), 1) if oks else None,
            "ttft_ms_max": round(max([r.ttft_ms for r in oks]), 1) if oks else None,
            "tpot_ms_median": round(statistics.median([r.tpot_ms for r in oks]), 3) if oks else None,
            "tokens_per_s": round(sum(r.n_chunks for r in oks) / wall, 1) if oks else None,
            "errors": [r.error for r in out if not r.ok][:3],
        }
        results.append(entry)
        print("T5CONC " + json.dumps(entry), flush=True)
        if len(oks) < n:
            print("T5CONC_STOP level=%d reason=requests-failed" % n, flush=True)
            break
    summary = {
        "mode": "conc",
        "tag": args.tag,
        "in_len": args.in_len,
        "out_len": args.out_len,
        "levels": results,
    }
    print("T5SUMMARY " + json.dumps(summary), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="single", choices=["single", "conc"])
    ap.add_argument("--url", default="http://127.0.0.1:2019")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--in-len", type=int, default=4096)
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--levels", default="1,2,4,8,16,24,32,40,48,64")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    summary = run_single(args) if args.mode == "single" else run_conc(args)
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(summary, fh, indent=1)


if __name__ == "__main__":
    main()
