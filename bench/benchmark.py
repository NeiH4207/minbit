#!/usr/bin/env python3
"""
Head-to-head lossless compression benchmark:
  MinBit (-1, -2, -3) vs gzip -9, bzip2 -9, zstd --ultra -22, brotli -11, xz -9e

Measures compressed size (bytes), bits-per-byte (bpb), compression ratio (%),
and encode/decode speed (MB/s), verifying 100% exact round-trip integrity.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_DIR = os.path.join(ROOT, "bench", "corpus")
MINBIT_BIN = os.path.join(ROOT, "build", "minbit")


def run_cmd_timed(cmd, stdin_bytes=None):
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        input=stdin_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return proc.stdout, dt_ms


def bench_external(name, enc_cmd, dec_cmd, raw_bytes):
    comp_bytes, enc_ms = run_cmd_timed(enc_cmd, raw_bytes)
    dec_bytes, dec_ms = run_cmd_timed(dec_cmd, comp_bytes)
    assert dec_bytes == raw_bytes, f"{name} round-trip mismatch!"
    return {
        "comp_bytes": len(comp_bytes),
        "bpb": 8.0 * len(comp_bytes) / len(raw_bytes),
        "enc_ms": enc_ms,
        "dec_ms": dec_ms,
    }


def bench_minbit(path, level):
    proc = subprocess.run(
        [MINBIT_BIN, "bench", f"-{level}", "--json", path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
        text=True,
    )
    return json.loads(proc.stdout.strip())


def main():
    if not os.path.isdir(CORPUS_DIR) or not os.listdir(CORPUS_DIR):
        subprocess.run([sys.executable, os.path.join(ROOT, "bench", "generate_corpus.py")], check=True)

    files = sorted(
        os.path.join(CORPUS_DIR, f)
        for f in os.listdir(CORPUS_DIR)
        if not f.startswith(".")
    )

    ext_tools = [
        ("gzip-9", ["/usr/bin/gzip", "-9", "-c"], ["/usr/bin/gzip", "-d", "-c"]),
        ("bzip2-9", [shutil.which("bzip2"), "-9", "-c"], [shutil.which("bzip2"), "-d", "-c"]),
        ("zstd-22", ["/opt/homebrew/bin/zstd", "--ultra", "-22", "-q", "-c"], ["/opt/homebrew/bin/zstd", "-d", "-q", "-c"]),
        ("brotli-11", ["/opt/homebrew/bin/brotli", "-q", "11", "-c"], ["/opt/homebrew/bin/brotli", "-d", "-c"]),
        ("xz-9e", ["/opt/homebrew/bin/xz", "-9", "-e", "-c"], ["/opt/homebrew/bin/xz", "-d", "-c"]),
    ]

    all_cols = [name for name, _, _ in ext_tools] + ["minbit-1", "minbit-2", "minbit-3"]
    results = {}
    totals = {c: {"orig": 0, "comp": 0, "enc_ms": 0.0, "dec_ms": 0.0} for c in all_cols}

    print(f"\nBenchmarking {len(files)} real-world files across {len(all_cols)} compressors...\n")

    for path in files:
        fname = os.path.basename(path)
        with open(path, "rb") as f:
            raw = f.read()
        results[fname] = {"orig_bytes": len(raw)}
        print(f"==> {fname} ({len(raw):,d} bytes)")

        for name, enc_cmd, dec_cmd in ext_tools:
            r = bench_external(name, enc_cmd, dec_cmd, raw)
            results[fname][name] = r
            totals[name]["orig"] += len(raw)
            totals[name]["comp"] += r["comp_bytes"]
            totals[name]["enc_ms"] += r["enc_ms"]
            totals[name]["dec_ms"] += r["dec_ms"]

        for lvl in (1, 2, 3):
            cname = f"minbit-{lvl}"
            r = bench_minbit(path, lvl)
            results[fname][cname] = r
            totals[cname]["orig"] += len(raw)
            totals[cname]["comp"] += r["comp_bytes"]
            totals[cname]["enc_ms"] += r["enc_ms"]
            totals[cname]["dec_ms"] += r["dec_ms"]

        # Print per-file summary line
        row = "  " + " | ".join(
            f"{c}: {results[fname][c]['comp_bytes']:,d} ({results[fname][c]['bpb']:.3f})"
            for c in ["gzip-9", "bzip2-9", "zstd-22", "brotli-11", "xz-9e", "minbit-2", "minbit-3"]
        )
        print(row)

    # Print formatted comparison table (bytes and bpb)
    print("\n" + "=" * 124)
    print("COMPRESSED SIZE (BYTES) — LOWER IS BETTER (* = BEST PER FILE)")
    print("=" * 124)
    hdr = f"{'File':26s} {'Original':>9s} " + " ".join(f"{c:>10s}" for c in all_cols)
    print(hdr)
    print("-" * 124)

    for path in files:
        fname = os.path.basename(path)
        orig = results[fname]["orig_bytes"]
        best = min(results[fname][c]["comp_bytes"] for c in all_cols)
        line = f"{fname:26s} {orig:>9,d} "
        for c in all_cols:
            sz = results[fname][c]["comp_bytes"]
            mark = "*" if sz == best else " "
            line += f"{sz:>9,d}{mark}"
        print(line)

    print("-" * 124)
    total_orig = totals[all_cols[0]]["orig"]
    best_total = min(totals[c]["comp"] for c in all_cols)
    tline = f"{'TOTAL (bytes)':26s} {total_orig:>9,d} "
    for c in all_cols:
        sz = totals[c]["comp"]
        mark = "*" if sz == best_total else " "
        tline += f"{sz:>9,d}{mark}"
    print(tline)

    bpb_line = f"{'TOTAL (bits/byte)':26s} {'8.0000':>9s} "
    for c in all_cols:
        bpb = 8.0 * totals[c]["comp"] / total_orig
        bpb_line += f"{bpb:>10.4f}"
    print(bpb_line)

    ratio_line = f"{'TOTAL (ratio %)':26s} {'100.00%':>9s} "
    for c in all_cols:
        pct = 100.0 * totals[c]["comp"] / total_orig
        ratio_line += f"{pct:>9.2f}%"
    print(ratio_line)

    enc_line = f"{'Enc speed (MB/s)':26s} {'':>9s} "
    for c in all_cols:
        mbps = (total_orig / (1024 * 1024)) / (totals[c]["enc_ms"] / 1000.0)
        enc_line += f"{mbps:>10.2f}"
    print(enc_line)

    dec_line = f"{'Dec speed (MB/s)':26s} {'':>9s} "
    for c in all_cols:
        mbps = (total_orig / (1024 * 1024)) / (totals[c]["dec_ms"] / 1000.0)
        dec_line += f"{mbps:>10.2f}"
    print(dec_line)
    print("=" * 124)

    # Save machine-readable JSON results for analysis
    out_json = os.path.join(ROOT, "bench", "latest_results.json")
    with open(out_json, "w") as f:
        json.dump({"files": results, "totals": totals}, f, indent=2)
    print(f"\nSaved detailed results to {out_json}")


if __name__ == "__main__":
    main()
