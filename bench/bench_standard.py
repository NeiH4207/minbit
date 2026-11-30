#!/usr/bin/env python3
"""
International Standard Corpus Benchmark Suite for MinBit.

Evaluates MinBit against industry & SOTA compression baselines:
  gzip -9 | bzip2 -9 | zstd -22 | brotli -11 | xz -9e | 7z-PPMd | zpaq -m5
across standard public corpora:
  - canterbury  (11 files, 2.81 MB)
  - calgary     (18 files, 3.25 MB)
  - enwik8_10m  (first 10 MB of Wikipedia XML enwik8)
  - enwik8      (full 100 MB Wikipedia XML — Large Text Compression Benchmark)
  - silesia     (12 files, 211.9 MB — general-purpose gold standard)
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STD_DIR = os.path.join(ROOT, "bench", "std_corpora")
MINBIT_BIN = os.path.join(ROOT, "build", "minbit")


def run_pipe_tool(enc_cmd, dec_cmd, raw_bytes):
    t0 = time.perf_counter()
    comp = subprocess.run(enc_cmd, input=raw_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    dec = subprocess.run(dec_cmd, input=comp, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
    dec_ms = (time.perf_counter() - t0) * 1000.0
    assert dec == raw_bytes, f"Round-trip mismatch for {enc_cmd[0]}!"
    return {"comp_bytes": len(comp), "enc_ms": enc_ms, "dec_ms": dec_ms}


def run_7z_ppmd(path, raw_bytes):
    with tempfile.TemporaryDirectory() as td:
        arc = os.path.join(td, "a.7z")
        t0 = time.perf_counter()
        subprocess.run(
            ["/opt/homebrew/bin/7z", "a", "-t7z", "-m0=PPMd:o=16:mem=128m", "-mx=9", "-bd", arc, path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        enc_ms = (time.perf_counter() - t0) * 1000.0
        comp_sz = os.path.getsize(arc)
        out_dir = os.path.join(td, "out")
        os.makedirs(out_dir)
        t0 = time.perf_counter()
        subprocess.run(
            ["/opt/homebrew/bin/7z", "x", "-bd", f"-o{out_dir}", arc],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        dec_ms = (time.perf_counter() - t0) * 1000.0
        restored = open(os.path.join(out_dir, os.path.basename(path)), "rb").read()
        assert restored == raw_bytes, "7z-PPMd round-trip mismatch!"
        return {"comp_bytes": comp_sz, "enc_ms": enc_ms, "dec_ms": dec_ms}


def run_zpaq(path, raw_bytes, method=5, threads=1):
    with tempfile.TemporaryDirectory() as td:
        # Copy single file with short name 'f' so zpaq filename metadata overhead is minimal/uniform
        src = os.path.join(td, "f")
        shutil.copyfile(path, src)
        arc = os.path.join(td, "a.zpaq")
        t0 = time.perf_counter()
        subprocess.run(
            ["/opt/homebrew/bin/zpaq", "a", arc, "f", f"-m{method}", "-noattributes", f"-t{threads}"],
            cwd=td,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        enc_ms = (time.perf_counter() - t0) * 1000.0
        comp_sz = os.path.getsize(arc)
        out_f = os.path.join(td, "out_f")
        t0 = time.perf_counter()
        subprocess.run(
            ["/opt/homebrew/bin/zpaq", "x", arc, "f", "-to", out_f, "-f", f"-t{threads}"],
            cwd=td,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        dec_ms = (time.perf_counter() - t0) * 1000.0
        assert open(out_f, "rb").read() == raw_bytes, "zpaq round-trip mismatch!"
        return {"comp_bytes": comp_sz, "enc_ms": enc_ms, "dec_ms": dec_ms}


def run_minbit(path, level, threads=1, block_kb=None):
    cmd = [MINBIT_BIN, "bench", f"-{level}", f"-T{threads}", "--json"]
    if block_kb is not None:
        cmd.extend(["--block-kb", str(block_kb)])
    cmd.append(path)
    out = subprocess.check_output(cmd, text=True).strip()
    return json.loads(out)


def collect_files(corpus_name):
    if corpus_name == "canterbury":
        d = os.path.join(STD_DIR, "canterbury")
        return sorted(os.path.join(d, f) for f in os.listdir(d) if not f.startswith("."))
    if corpus_name == "calgary":
        d = os.path.join(STD_DIR, "calgary")
        return sorted(os.path.join(d, f) for f in os.listdir(d) if not f.startswith("."))
    if corpus_name == "silesia":
        d = os.path.join(STD_DIR, "silesia")
        return sorted(os.path.join(d, f) for f in os.listdir(d) if not f.startswith("."))
    if corpus_name == "enwik8":
        return [os.path.join(STD_DIR, "enwik8", "enwik8")]
    if corpus_name == "enwik8_10m":
        src = os.path.join(STD_DIR, "enwik8", "enwik8")
        dst = os.path.join(STD_DIR, "enwik8", "enwik8_10m")
        if not os.path.isfile(dst):
            with open(src, "rb") as fin, open(dst, "wb") as fout:
                fout.write(fin.read(10_000_000))
        return [dst]
    raise ValueError(f"Unknown corpus: {corpus_name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, choices=["canterbury", "calgary", "silesia", "enwik8_10m", "enwik8"])
    ap.add_argument("--threads", type=int, default=1, help="Threads for minbit (-2/-3) & zpaq (default 1)")
    ap.add_argument("--fast-mt", action="store_true", help="Use auto multi-threading (-T0) for large corpora")
    ap.add_argument("--levels", default="0,2,3", help="Comma-separated minbit levels (default 0,2,3)")
    ap.add_argument("--block-kb", type=int, default=None, help="Override minbit --block-kb")
    ap.add_argument("--skip-brotli", action="store_true")
    ap.add_argument("--skip-zpaq", action="store_true")
    args = ap.parse_args()

    files = collect_files(args.corpus)
    mb_thr = 0 if args.fast_mt else args.threads
    zp_thr = os.cpu_count() if args.fast_mt else args.threads
    mb_levels = [int(x) for x in args.levels.split(",") if x.strip()]

    pipe_tools = [
        ("gzip-9", ["/usr/bin/gzip", "-9", "-c"], ["/usr/bin/gzip", "-d", "-c"]),
        ("bzip2-9", [shutil.which("bzip2"), "-9", "-c"], [shutil.which("bzip2"), "-d", "-c"]),
        ("zstd-22", ["/opt/homebrew/bin/zstd", "--ultra", "-22", "-q", "-c"], ["/opt/homebrew/bin/zstd", "-d", "-q", "-c"]),
    ]
    if not args.skip_brotli:
        pipe_tools.append(("brotli-11", ["/opt/homebrew/bin/brotli", "-q", "11", "-c"], ["/opt/homebrew/bin/brotli", "-d", "-c"]))
    pipe_tools.append(("xz-9e", ["/opt/homebrew/bin/xz", "-9", "-e", "-c"], ["/opt/homebrew/bin/xz", "-d", "-c"]))

    cols = [n for n, _, _ in pipe_tools] + ["7z-PPMd"]
    if not args.skip_zpaq:
        cols.append("zpaq-m5")
    cols.extend([f"minbit-{l}" for l in mb_levels])

    totals = {c: {"orig": 0, "comp": 0, "enc_ms": 0.0, "dec_ms": 0.0} for c in cols}
    results = {}

    print(f"\n=== INTERNATIONAL BENCHMARK: {args.corpus.upper()} ({len(files)} files, threads={'auto' if args.fast_mt else args.threads}) ===\n")

    for path in files:
        fname = os.path.basename(path)
        raw = open(path, "rb").read()
        orig = len(raw)
        results[fname] = {"orig_bytes": orig}
        print(f"==> {fname} ({orig:,d} B)", flush=True)

        for name, ecmd, dcmd in pipe_tools:
            r = run_pipe_tool(ecmd, dcmd, raw)
            results[fname][name] = r
            totals[name]["orig"] += orig
            totals[name]["comp"] += r["comp_bytes"]
            totals[name]["enc_ms"] += r["enc_ms"]
            totals[name]["dec_ms"] += r["dec_ms"]

        r_ppmd = run_7z_ppmd(path, raw)
        results[fname]["7z-PPMd"] = r_ppmd
        totals["7z-PPMd"]["orig"] += orig
        totals["7z-PPMd"]["comp"] += r_ppmd["comp_bytes"]
        totals["7z-PPMd"]["enc_ms"] += r_ppmd["enc_ms"]
        totals["7z-PPMd"]["dec_ms"] += r_ppmd["dec_ms"]

        if not args.skip_zpaq:
            r_zp = run_zpaq(path, raw, method=5, threads=zp_thr)
            results[fname]["zpaq-m5"] = r_zp
            totals["zpaq-m5"]["orig"] += orig
            totals["zpaq-m5"]["comp"] += r_zp["comp_bytes"]
            totals["zpaq-m5"]["enc_ms"] += r_zp["enc_ms"]
            totals["zpaq-m5"]["dec_ms"] += r_zp["dec_ms"]

        for lvl in mb_levels:
            cname = f"minbit-{lvl}"
            thr = 0 if (lvl == 0 and args.fast_mt) else mb_thr
            r_mb = run_minbit(path, lvl, threads=thr, block_kb=args.block_kb)
            results[fname][cname] = r_mb
            totals[cname]["orig"] += orig
            totals[cname]["comp"] += r_mb["comp_bytes"]
            totals[cname]["enc_ms"] += r_mb["enc_ms"]
            totals[cname]["dec_ms"] += r_mb["dec_ms"]
            if orig >= 2_000_000:
                print(
                    f"    {cname:10s}: {r_mb['comp_bytes']:>10,d} B ({8*r_mb['comp_bytes']/orig:.4f} bpb) | "
                    f"enc {r_mb['enc_ms']/1000:.1f}s ({(orig/1048576)/(r_mb['enc_ms']/1000):.2f} MB/s) | "
                    f"dec {r_mb['dec_ms']/1000:.1f}s",
                    flush=True,
                )

        summary_keys = ["xz-9e", "7z-PPMd"] + (["zpaq-m5"] if not args.skip_zpaq else []) + [f"minbit-{l}" for l in mb_levels]
        print("  " + " | ".join(
            f"{k}: {results[fname][k]['comp_bytes']:,d} ({8*results[fname][k]['comp_bytes']/orig:.3f})"
            for k in summary_keys
        ), flush=True)

    # Full formatted summary table
    W = 22 + 12 + 12 * len(cols)
    print("\n" + "=" * W)
    print(f"RESULTS: {args.corpus.upper()} — COMPRESSED SIZE IN BYTES (* = BEST)")
    print("=" * W)
    print(f"{'File':20s} {'Original':>11s} " + " ".join(f"{c:>11s}" for c in cols))
    print("-" * W)
    for path in files:
        fname = os.path.basename(path)
        orig = results[fname]["orig_bytes"]
        best = min(results[fname][c]["comp_bytes"] for c in cols)
        row = f"{fname:20s} {orig:>11,d} "
        for c in cols:
            sz = results[fname][c]["comp_bytes"]
            mark = "*" if sz == best else " "
            row += f"{sz:>11,d}{mark}"
        print(row)

    print("-" * W)
    tot_orig = totals[cols[0]]["orig"]
    best_tot = min(totals[c]["comp"] for c in cols)
    trow = f"{'TOTAL (bytes)':20s} {tot_orig:>11,d} "
    for c in cols:
        sz = totals[c]["comp"]
        mark = "*" if sz == best_tot else " "
        trow += f"{sz:>11,d}{mark}"
    print(trow)

    brow = f"{'TOTAL (bpb)':20s} {'8.0000':>11s} "
    for c in cols:
        brow += f"{8.0 * totals[c]['comp'] / tot_orig:>12.4f}"
    print(brow)

    rrow = f"{'TOTAL (ratio %)':20s} {'100.00%':>11s} "
    for c in cols:
        rrow += f"{100.0 * totals[c]['comp'] / tot_orig:>11.2f}%"
    print(rrow)

    erow = f"{'Enc MB/s':20s} {'':>11s} "
    for c in cols:
        mbps = (tot_orig / 1048576.0) / (totals[c]["enc_ms"] / 1000.0)
        erow += f"{mbps:>12.2f}"
    print(erow)

    drow = f"{'Dec MB/s':20s} {'':>11s} "
    for c in cols:
        mbps = (tot_orig / 1048576.0) / (totals[c]["dec_ms"] / 1000.0)
        drow += f"{mbps:>12.2f}"
    print(drow)
    print("=" * W)

    out_path = os.path.join(ROOT, "bench", f"std_{args.corpus}_results.json")
    with open(out_path, "w") as f:
        json.dump({"corpus": args.corpus, "files": results, "totals": totals}, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
