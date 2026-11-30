#!/usr/bin/env python3
"""
Ablation study helper for MinBit:
  - Compares auto-BCJ vs --no-transform on executable & mixed binaries
  - Compares levels 1, 2, 3 (memory vs compression vs speed)
"""

import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_DIR = os.path.join(ROOT, "bench", "corpus")
MINBIT_BIN = os.path.join(ROOT, "build", "minbit")


def run_bench(path, level=2, no_transform=False):
    cmd = [MINBIT_BIN, "bench", f"-{level}", "--json"]
    if no_transform:
        cmd.append("--no-transform")
    cmd.append(path)
    out = subprocess.check_output(cmd, text=True).strip()
    return json.loads(out)


def main():
    print("MinBit BCJ Transform Ablation (Level 2):")
    for fname in ["05_arm64_binary.bin", "08_mixed_archive.bin"]:
        path = os.path.join(CORPUS_DIR, fname)
        if not os.path.isfile(path):
            continue
        r_off = run_bench(path, level=2, no_transform=True)
        r_on = run_bench(path, level=2, no_transform=False)
        diff = r_on["comp_bytes"] - r_off["comp_bytes"]
        pct = 100.0 * diff / r_off["comp_bytes"]
        print(
            f"  {fname:24s}: no-BCJ={r_off['comp_bytes']:,d} B ({r_off['bpb']:.4f} bpb) -> "
            f"with-BCJ({r_on['transform']})={r_on['comp_bytes']:,d} B ({r_on['bpb']:.4f} bpb) | "
            f"delta={diff:+,d} B ({pct:+.2f}%)"
        )


if __name__ == "__main__":
    main()
