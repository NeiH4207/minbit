#!/usr/bin/env python3
"""
Information-Theoretic Entropy & Model Attribution Analyzer for MinBit.

Computes for every file in bench/corpus/:
  - Order-0 Shannon Entropy H0(X)  [bits/byte]
  - Order-1 Conditional Entropy H1(X | X_-1)  [bits/byte] (empirical plugin estimate)
  - Order-2 Conditional Entropy H2(X | X_-2, X_-1) [bits/byte]
  - Actual achieved bits/byte of MinBit vs gzip/bzip2/zstd/brotli/xz
  - Learned Stage-1 mixer feature importance via `minbit analyze`
"""

import collections
import json
import math
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_DIR = os.path.join(ROOT, "bench", "corpus")
MINBIT_BIN = os.path.join(ROOT, "build", "minbit")
RESULTS_JSON = os.path.join(ROOT, "bench", "latest_results.json")


def shannon_entropies(data: bytes):
    n = len(data)
    if n == 0:
        return 0.0, 0.0, 0.0

    # H0
    c0 = collections.Counter(data)
    h0 = -sum((v / n) * math.log2(v / n) for v in c0.values())

    # H1 = H(X_t | X_{t-1}) = H(X_{t-1}, X_t) - H(X_{t-1})
    if n < 2:
        return h0, h0, h0
    c1 = collections.Counter(zip(data[:-1], data[1:]))
    n1 = n - 1
    h_joint1 = -sum((v / n1) * math.log2(v / n1) for v in c1.values())
    h1 = max(0.0, h_joint1 - h0)

    # H2 = H(X_t | X_{t-2}, X_{t-1}) = H(X_{t-2}, X_{t-1}, X_t) - H(X_{t-2}, X_{t-1})
    if n < 3:
        return h0, h1, h1
    c2 = collections.Counter(zip(data[:-2], data[1:-1], data[2:]))
    n2 = n - 2
    h_joint2 = -sum((v / n2) * math.log2(v / n2) for v in c2.values())
    h2 = max(0.0, h_joint2 - h_joint1)

    return h0, h1, h2


def main():
    files = sorted(
        os.path.join(CORPUS_DIR, f)
        for f in os.listdir(CORPUS_DIR)
        if not f.startswith(".")
    )

    bench = None
    if os.path.isfile(RESULTS_JSON):
        with open(RESULTS_JSON) as f:
            bench = json.load(f)

    print("\n" + "=" * 110)
    print("SHANNON ENTROPY vs ACHIEVED BITS/BYTE")
    print("=" * 110)
    print(f"{'File':26s} {'H0(bpb)':>8s} {'H1(bpb)':>8s} {'H2(bpb)':>8s} | {'xz-9e':>8s} {'br-11':>8s} {'zstd-22':>8s} {'minbit-3':>9s} {'vs Best':>9s}")
    print("-" * 110)

    for path in files:
        fname = os.path.basename(path)
        with open(path, "rb") as f:
            raw = f.read()
        h0, h1, h2 = shannon_entropies(raw)
        if bench and fname in bench["files"]:
            entry = bench["files"][fname]
            xz_b = entry["xz-9e"]["bpb"]
            br_b = entry["brotli-11"]["bpb"]
            zs_b = entry["zstd-22"]["bpb"]
            mb_b = entry["minbit-3"]["bpb"]
            best_ext = min(entry[k]["bpb"] for k in ("gzip-9", "bzip2-9", "zstd-22", "brotli-11", "xz-9e"))
            delta_pct = 100.0 * (mb_b - best_ext) / best_ext
            print(f"{fname:26s} {h0:>8.3f} {h1:>8.3f} {h2:>8.3f} | {xz_b:>8.4f} {br_b:>8.4f} {zs_b:>8.4f} {mb_b:>9.4f} {delta_pct:>+8.2f}%")
        else:
            print(f"{fname:26s} {h0:>8.3f} {h1:>8.3f} {h2:>8.3f}")

    print("=" * 110)

    if "--weights" in sys.argv:
        print("\nLEARNED STAGE-1 MIXER FEATURE ATTRIBUTION (top 8 per file):")
        for path in files:
            proc = subprocess.run(
                [MINBIT_BIN, "analyze", "-2", path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
            )
            lines = proc.stdout.strip().splitlines()
            print("\n" + lines[0])
            for ln in lines[2:10]:
                print(ln)


if __name__ == "__main__":
    main()
