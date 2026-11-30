#!/usr/bin/env python3
"""
Cross-platform speed & scaling benchmark for MinBit:
  - Compares levels -0 (Fast-CM), -2 (High), -3 (Max)
  - Compares single-threaded (-T1) vs multi-threaded (-T4, -T0 auto)
  - Benchmarks both per-file corpus and a combined 3.42 MiB archive vs zstd/brotli/xz
"""

import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "bench", "corpus")
MINBIT = os.path.join(ROOT, "build", "minbit")


def run_mb(path, level, threads):
    cmd = [MINBIT, "bench", f"-{level}", f"-T{threads}", "--json", path]
    return json.loads(subprocess.check_output(cmd, text=True).strip())


def main():
    if not os.path.isdir(CORPUS) or not os.listdir(CORPUS):
        subprocess.run([sys.executable, os.path.join(ROOT, "bench", "generate_corpus.py")], check=True)

    files = sorted(
        os.path.join(CORPUS, f) for f in os.listdir(CORPUS) if not f.startswith(".")
    )

    print("=== 1. CORPUS (8 FILES, TOTAL 3.42 MiB): SINGLE-CORE vs MULTI-CORE ===")
    for label, lvl, thr in [
        ("minbit -0 -T1", 0, 1),
        ("minbit -0 -T0", 0, 0),
        ("minbit -2 -T1", 2, 1),
        ("minbit -2 -T0", 2, 0),
        ("minbit -3 -T1", 3, 1),
        ("minbit -3 -T0", 3, 0),
    ]:
        orig = comp = 0
        enc_ms = dec_ms = 0.0
        for p in files:
            r = run_mb(p, lvl, thr)
            orig += r["orig_bytes"]
            comp += r["comp_bytes"]
            enc_ms += r["enc_ms"]
            dec_ms += r["dec_ms"]
        mb = orig / (1024 * 1024)
        print(
            f"{label:15s} | {comp:>9,d} B ({100 * comp / orig:5.2f}%, {8 * comp / orig:.4f} bpb) | "
            f"enc {enc_ms:>7.1f} ms ({mb / (enc_ms / 1000):5.2f} MB/s) | "
            f"dec {dec_ms:>7.1f} ms ({mb / (dec_ms / 1000):5.2f} MB/s)"
        )

    print("\n=== 2. SINGLE 3.42 MiB COMBINED ARCHIVE: TRUE MULTI-CORE SCALING ===")
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        all_bytes = b"".join(open(p, "rb").read() for p in files)
        tf.write(all_bytes)
        all_path = tf.name

    try:
        mb = len(all_bytes) / (1024 * 1024)
        for label, lvl, thr in [
            ("minbit -0 -T1", 0, 1),
            ("minbit -0 -T4", 0, 4),
            ("minbit -0 -T0", 0, 0),
            ("minbit -2 -T1", 2, 1),
            ("minbit -2 -T4", 2, 4),
            ("minbit -2 -T0", 2, 0),
            ("minbit -3 -T0", 3, 0),
        ]:
            r = run_mb(all_path, lvl, thr)
            print(
                f"{label:17s} | {r['comp_bytes']:>9,d} B ({100 * r['comp_bytes'] / len(all_bytes):5.2f}%) | "
                f"enc {r['enc_ms']:>7.1f} ms ({mb / (r['enc_ms'] / 1000):5.2f} MB/s) | "
                f"dec {r['dec_ms']:>7.1f} ms ({mb / (r['dec_ms'] / 1000):6.2f} MB/s) | "
                f"B={r['blocks']} T={r['threads']} SIMD={r['simd']}"
            )
    finally:
        os.unlink(all_path)


if __name__ == "__main__":
    main()
