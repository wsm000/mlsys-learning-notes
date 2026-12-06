#!/usr/bin/env python
"""Task 6 E4: 4-scenario end-to-end pressure test against mini-sglang /generate.

Scenarios (all ignore_eos=True, greedy):
  s1_short     : in=128  out=128 conc=8   (short chat)
  s2_long      : in=4096 out=128 conc=2   (long context)
  s3_multiturn : in~512 growing 4 turns conc=1 (prefix sharing / radix hits)
  s4_highconc  : in=512  out=128 conc=32  (high concurrency)

Reported per scenario: TTFT median/p90, TPOT median, output tok/s,
total (in+out) tok/s. Cache-hit-rate is computed separately from the server's
MINISGL_SCHEDULER_TRACE log (see task6_e4_hitrate.py) so that the definitions
stay explicit: hit = task-level matched prefix tokens / input tokens.
"""
from __future__ import annotations

import json
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from transformers import AutoTokenizer
from task6_bench import build_prompts, one_req, _session  # reuse the E3 client

MODEL_DEFAULT = (
    "/home/simin/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/"
    "snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
)


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = min(len(xs) - 1, int(q * len(xs)))
    return xs[i]


def round_metrics(rows, out_len, in_len_total, wall):
    ok = [r for r in rows if r.get("ok")]
    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok]
    return {
        "n_ok": len(ok),
        "n_total": len(rows),
        "ttft_med": statistics.median(ttfts),
        "ttft_p90": pct(ttfts, 0.9),
        "tpot_med": statistics.median(tpots),
        "out_tok_s": len(ok) * out_len / wall,
        "tot_tok_s": (len(ok) * out_len + in_len_total) / wall,
        "wall_s": wall,
    }


def run_scenario(url, prompts, out_len, workers, in_len_total):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        rows = list(ex.map(lambda p: one_req(url, p, out_len, t0), [p for p, _ in prompts]))
    wall = time.perf_counter() - t0
    return round_metrics(rows, out_len, in_len_total, wall)


def main() -> int:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 1920
    model = sys.argv[2] if len(sys.argv) > 2 else MODEL_DEFAULT
    tag = sys.argv[3] if len(sys.argv) > 3 else "e4"
    sub = sys.argv[4] if len(sys.argv) > 4 else "all"
    url = "http://127.0.0.1:%d/generate" % port
    tok = AutoTokenizer.from_pretrained(model)
    results = {}

    def scen_short():
        pr = build_prompts(tok, 8, 128, 4242)
        return run_scenario(url, pr, 128, 8, 8 * 128)

    def scen_long():
        pr = build_prompts(tok, 2, 4096, 4343)
        return run_scenario(url, pr, 128, 2, 2 * 4096)

    def scen_multiturn():
        # one conversation, 4 turns; each turn re-sends the whole history so the
        # radix cache can serve the shared prefix (hit rate matters here)
        base, nbase = build_prompts(tok, 1, 512, 4444)[0]
        history = base
        per_turn = []
        for turn in range(1, 5):
            prompt = history + "\nTurn %d question: what happens next? " % turn
            t0 = time.perf_counter()
            r = one_req(url, prompt, 128, t0)
            wall = time.perf_counter() - t0
            n_in = len(tok.encode(prompt, add_special_tokens=False))
            m = round_metrics([r], 128, n_in, wall)
            m["turn"] = turn
            m["in_len"] = n_in
            per_turn.append(m)
            print(
                "TURN tag=%s turn=%d in_len=%d ttft_ms=%.2f tpot_ms=%.4f out_tok_s=%.2f"
                % (tag, turn, n_in, m["ttft_med"], m["tpot_med"], m["out_tok_s"]),
                flush=True,
            )
            # append this turn's generated text to the history (query the server
            # again would cost time; instead approximate with a filler of the
            # same token length, which keeps the prefix-sharing structure)
            filler, _ = build_prompts(tok, 1, 128, 4444 + turn)[0]
            history = prompt + filler
        agg = {
            "n_ok": 4,
            "ttft_med": statistics.median([m["ttft_med"] for m in per_turn]),
            "ttft_p90": max(m["ttft_med"] for m in per_turn),
            "tpot_med": statistics.median([m["tpot_med"] for m in per_turn]),
            "out_tok_s": 4 * 128 / sum(m["wall_s"] for m in per_turn),
            "tot_tok_s": (4 * 128 + sum(m["in_len"] for m in per_turn))
            / sum(m["wall_s"] for m in per_turn),
            "wall_s": sum(m["wall_s"] for m in per_turn),
            "turns": per_turn,
        }
        return agg

    def scen_sharedprefix():
        # 32 concurrent requests that share a 512-token prefix (few-shot /
        # system-prompt style). Task 3 showed mini has no in-batch prefix cache,
        # so a single round of 32 should still hit ~0%.
        base, _ = build_prompts(tok, 1, 512, 5555)[0]
        tails = build_prompts(tok, 32, 32, 5656)
        pr = [(base + "\n" + t, 512 + 32) for t, _ in tails]
        return run_scenario(url, pr, 128, 32, 32 * (512 + 32))

    def scen_highconc():
        pr = build_prompts(tok, 32, 512, 4545)
        return run_scenario(url, pr, 128, 32, 32 * 512)

    scen = {
        "s1_short": scen_short,
        "s2_long": scen_long,
        "s3_multiturn": scen_multiturn,
        "s4_highconc": scen_highconc,
        "s5_sharedprefix": scen_sharedprefix,
    }
    todo = list(scen) if sub == "all" else [x for x in sub.split(",") if x]
    for name in todo:
        print("# START scenario=%s tag=%s" % (name, tag), flush=True)
        m = scen[name]()
        results[name] = m
        print(
            "E4ROW tag=%s scen=%s n_ok=%d ttft_med_ms=%.2f ttft_p90_ms=%.2f "
            "tpot_med_ms=%.4f out_tok_s=%.2f tot_tok_s=%.2f wall_s=%.2f"
            % (
                tag,
                name,
                m["n_ok"],
                m["ttft_med"],
                m["ttft_p90"],
                m["tpot_med"],
                m["out_tok_s"],
                m["tot_tok_s"],
                m["wall_s"],
            ),
            flush=True,
        )
    print("E4JSON " + json.dumps(results, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())