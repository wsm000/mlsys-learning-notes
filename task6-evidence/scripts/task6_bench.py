#!/usr/bin/env python
"""Task 6 benchmark client (E3/E4): TTFT / TPOT / throughput for mini-sglang's
streaming /generate endpoint. Uses requests + a thread pool (the venv has no
httpx/aiohttp; requests 2.34 is present).

Metric definitions used everywhere in this task:
  TTFT = t(first SSE data chunk) - t(request group sent)   [ms]
  TPOT = (t(last chunk) - t(first chunk)) / (max_tokens-1) [ms/token]
  thr  = total output tokens / wall time of the concurrency round [tok/s]

The server emits one SSE chunk per generated token (one DetokenizeMsg per token,
python/minisgl/tokenizer/detokenize.py:70-111); chunk counts are logged for
cross-checking, while TPOT uses the known max_tokens.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from transformers import AutoTokenizer

_thread_local = threading.local()


def _session():
    s = getattr(_thread_local, "s", None)
    if s is None:
        s = requests.Session()
        _thread_local.s = s
    return s


def build_prompts(tok, n_prompts: int, in_len: int, seed: int):
    """Build prompts whose tokenization is exactly in_len tokens (verified)."""
    rng = random.Random(seed)
    vocab = tok.vocab_size // 2
    out = []
    for _ in range(n_prompts):
        ids = [rng.randint(0, vocab) for _ in range(in_len)]
        text = tok.decode(ids)
        for _ in range(64):
            got = len(tok.encode(text, add_special_tokens=False))
            if got == in_len:
                break
            if got < in_len:
                ids = tok.encode(text, add_special_tokens=False) + [
                    rng.randint(0, vocab) for _ in range(in_len - got)
                ]
            else:
                ids = tok.encode(text, add_special_tokens=False)[:in_len]
            text = tok.decode(ids)
        out.append((text, len(tok.encode(text, add_special_tokens=False))))
    return out


def one_req(url, prompt, out_len, t_send):
    first = last = None
    n_chunks = 0
    buf = b""
    try:
        with _session().post(
            url,
            json={"prompt": prompt, "max_tokens": out_len, "ignore_eos": True},
            stream=True,
            timeout=600,
        ) as resp:
            resp.raise_for_status()
            # chunk_size=1 keeps per-token arrival timestamps honest (tiny payloads)
            for piece in resp.iter_content(chunk_size=1):
                if not piece:
                    continue
                now = time.perf_counter()
                buf += piece
                if b"\n" not in buf:
                    continue
                parts = buf.split(b"\n")
                buf = parts.pop()
                for line in parts:
                    if line.startswith(b"data:"):
                        if first is None:
                            first = now
                        last = now
                        n_chunks += 1
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "err": repr(exc)[:200]}
    if first is None:
        return {"ok": False, "err": "no chunk"}
    tpot = (last - first) / (out_len - 1) * 1000.0 if out_len > 1 else float("nan")
    return {
        "ok": True,
        "ttft_ms": (first - t_send) * 1000.0,
        "tpot_ms": tpot,
        "e2e_ms": (last - t_send) * 1000.0,
        "n_chunks": n_chunks,
    }


def run_one_round(url, prompts, out_len, workers):
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(lambda p: one_req(url, p, out_len, t_start), [p for p, _ in prompts]))
    wall = time.perf_counter() - t_start
    ok = [r for r in res if r.get("ok")]
    if not ok:
        return None, wall, res
    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok]
    e2es = [r["e2e_ms"] for r in ok]
    n_tok = len(ok) * out_len
    return {
        "n_ok": len(ok),
        "n_total": len(res),
        "ttft_ms": statistics.median(ttfts),
        "ttft_all": [round(x, 3) for x in ttfts],
        "tpot_ms": statistics.median(tpots),
        "tpot_all": [round(x, 4) for x in tpots],
        "e2e_med_ms": statistics.median(e2es),
        "e2e_max_ms": max(e2es),
        "out_tok_s": n_tok / wall,
        "wall_s": wall,
        "n_chunks": [r["n_chunks"] for r in ok][:8],
    }, wall, res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=1920)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--in-len", type=int, default=128)
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--concs", default="1,8,32")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tag", default="e3")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--warmup", type=int, default=1)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    url = "http://127.0.0.1:%d/generate" % args.port
    concs = [int(x) for x in args.concs.split(",") if x]
    print(
        "# BENCH tag=%s in_len=%d out_len=%d concs=%s reps=%d port=%d"
        % (args.tag, args.in_len, args.out_len, concs, args.reps, args.port),
        flush=True,
    )

    if args.warmup:
        warm = build_prompts(tok, 2, args.in_len, args.seed - 7)
        run_one_round(url, warm, 8, 2)
        print("# warmup done (2 reqs x 8 tok)", flush=True)

    summary = {}
    for conc in concs:
        rows = []
        for rep in range(1, args.reps + 1):
            prompts = build_prompts(tok, conc, args.in_len, args.seed + 1000 * rep + conc)
            m, wall, raw = run_one_round(url, prompts, args.out_len, conc)
            if m is None:
                print("FAIL conc=%d rep=%d %s" % (conc, rep, str(raw[:2])[:300]), flush=True)
                continue
            rows.append(m)
            print(
                "ROW tag=%s conc=%d rep=%d ok=%d/%d ttft_ms=%.2f tpot_ms=%.4f "
                "e2e_med_ms=%.1f out_tok_s=%.2f wall_s=%.3f chunks_head=%s"
                % (
                    args.tag,
                    conc,
                    rep,
                    m["n_ok"],
                    m["n_total"],
                    m["ttft_ms"],
                    m["tpot_ms"],
                    m["e2e_med_ms"],
                    m["out_tok_s"],
                    m["wall_s"],
                    m["n_chunks"],
                ),
                flush=True,
            )
        if not rows:
            continue
        agg = {
            "ttft_ms": statistics.median([r["ttft_ms"] for r in rows]),
            "tpot_ms": statistics.median([r["tpot_ms"] for r in rows]),
            "out_tok_s": statistics.median([r["out_tok_s"] for r in rows]),
            "ttft_min": min(r["ttft_ms"] for r in rows),
            "ttft_max": max(r["ttft_ms"] for r in rows),
            "tpot_min": min(r["tpot_ms"] for r in rows),
            "tpot_max": max(r["tpot_ms"] for r in rows),
            "tpot_all": [round(r["tpot_ms"], 4) for r in rows],
            "ttft_all": [round(r["ttft_ms"], 2) for r in rows],
        }
        summary[str(conc)] = agg
        print(
            "SUMMARY tag=%s conc=%d ttft_med_ms=%.2f tpot_med_ms=%.4f out_tok_s_med=%.2f "
            "tpot_all=%s ttft_all=%s"
            % (
                args.tag,
                conc,
                agg["ttft_ms"],
                agg["tpot_ms"],
                agg["out_tok_s"],
                agg["tpot_all"],
                agg["ttft_all"],
            ),
            flush=True,
        )
    print("JSON " + json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
