"""Compare two t5_acc.py outputs token-by-token."""
from __future__ import annotations

import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--label-a", default="bf16")
    ap.add_argument("--label-b", default="fp8")
    args = ap.parse_args()
    A = json.load(open(args.a))
    B = json.load(open(args.b))
    ca, cb = A["cases"], B["cases"]
    assert len(ca) == len(cb), (len(ca), len(cb))
    tot_tok = same_tok = 0
    exact_cases = 0
    print("T5ACC_CMP label_a=%s label_b=%s cases=%d" % (args.label_a, args.label_b, len(ca)))
    for x, y in zip(ca, cb):
        ia, ib = x["token_ids"], y["token_ids"]
        n = min(len(ia), len(ib))
        first_diff = next((k for k in range(n) if ia[k] != ib[k]), None)
        same = sum(1 for k in range(n) if ia[k] == ib[k])
        tot_tok += n
        same_tok += same
        if first_diff is None and len(ia) == len(ib):
            exact_cases += 1
        print(
            "T5ACC_CMP_CASE case=%d in_len=%d n=%d same=%d first_diff=%s a=%s b=%s"
            % (
                x["case"],
                x["in_len"],
                n,
                same,
                "-" if first_diff is None else str(first_diff),
                ia[:6],
                ib[:6],
            )
        )
    print(
        "T5ACC_CMP_SUMMARY cases=%d exact_cases=%d exact_rate=%.3f tokens=%d same_tokens=%d "
        "token_match_rate=%.4f"
        % (
            len(ca),
            exact_cases,
            exact_cases / len(ca),
            tot_tok,
            same_tok,
            same_tok / tot_tok,
        )
    )


if __name__ == "__main__":
    main()
