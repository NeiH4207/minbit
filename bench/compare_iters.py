#!/usr/bin/env python3
"""Compare two MinBit benchmark JSON snapshots (e.g., Iteration 1 vs Iteration 2)."""

import json
import sys


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <before.json> <after.json>")
        sys.exit(1)

    with open(sys.argv[1]) as f:
        b = json.load(f)
    with open(sys.argv[2]) as f:
        a = json.load(f)

    print(f"\n{'File':26s} {'Before(L3)':>11s} {'After(L3)':>11s} {'Delta(B)':>10s} {'Delta(%)':>9s} | {'bpb_bef':>8s} {'bpb_aft':>8s}")
    print("-" * 92)

    tot_b = 0
    tot_a = 0
    tot_orig = 0
    for fname in sorted(b["files"].keys()):
        orig = b["files"][fname]["orig_bytes"]
        sb = b["files"][fname]["minbit-3"]["comp_bytes"]
        sa = a["files"][fname]["minbit-3"]["comp_bytes"]
        tot_b += sb
        tot_a += sa
        tot_orig += orig
        diff = sa - sb
        pct = 100.0 * diff / sb
        print(
            f"{fname:26s} {sb:>11,d} {sa:>11,d} {diff:>+10,d} {pct:>+8.2f}% | "
            f"{8*sb/orig:>8.4f} {8*sa/orig:>8.4f}"
        )

    diff = tot_a - tot_b
    pct = 100.0 * diff / tot_b
    print("-" * 92)
    print(
        f"{'TOTAL':26s} {tot_b:>11,d} {tot_a:>11,d} {diff:>+10,d} {pct:>+8.2f}% | "
        f"{8*tot_b/tot_orig:>8.4f} {8*tot_a/tot_orig:>8.4f}"
    )

    mbps_b = (tot_orig / (1024 * 1024)) / (b["totals"]["minbit-3"]["enc_ms"] / 1000.0)
    mbps_a = (tot_orig / (1024 * 1024)) / (a["totals"]["minbit-3"]["enc_ms"] / 1000.0)
    print(f"Speed (L3 encode): {mbps_b:.2f} MB/s -> {mbps_a:.2f} MB/s ({100*(mbps_a-mbps_b)/mbps_b:+.1f}%)\n")


if __name__ == "__main__":
    main()
