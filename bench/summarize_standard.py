#!/usr/bin/env python3
"""Render saved international benchmark JSON files into clean Markdown tables."""

import json
import os
import sys


def render(json_path: str) -> None:
    d = json.load(open(json_path))
    corpus = d["corpus"].upper()
    files = d["files"]
    totals = d["totals"]
    cols = list(totals.keys())

    print(f"\n### {corpus} Corpus\n")
    print("| File | Original | " + " | ".join(cols) + " |")
    print("|---|---:|" + "|".join(["---:"] * len(cols)) + "|")

    for fname in sorted(files.keys()):
        orig = files[fname]["orig_bytes"]
        best = min(files[fname][c]["comp_bytes"] for c in cols)
        cells = []
        for c in cols:
            sz = files[fname][c]["comp_bytes"]
            s = f"{sz:,d}"
            cells.append(f"**{s}**" if sz == best else s)
        print(f"| `{fname}` | {orig:,d} | " + " | ".join(cells) + " |")

    tot_orig = totals[cols[0]]["orig"]
    best_tot = min(totals[c]["comp"] for c in cols)
    tcells = []
    for c in cols:
        sz = totals[c]["comp"]
        s = f"{sz:,d}"
        tcells.append(f"**{s}**" if sz == best_tot else s)
    print(f"| **TOTAL (bytes)** | **{tot_orig:,d}** | " + " | ".join(tcells) + " |")

    bcells = [f"{8.0 * totals[c]['comp'] / tot_orig:.4f}" for c in cols]
    print(f"| **Bits / Byte** | `8.0000` | " + " | ".join(bcells) + " |")

    ecells = [f"{(tot_orig / 1048576.0) / (totals[c]['enc_ms'] / 1000.0):.2f} MB/s" for c in cols]
    print(f"| **Encode Speed** | — | " + " | ".join(ecells) + " |")

    dcells = [f"{(tot_orig / 1048576.0) / (totals[c]['dec_ms'] / 1000.0):.2f} MB/s" for c in cols]
    print(f"| **Decode Speed** | — | " + " | ".join(dcells) + " |")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        if os.path.isfile(p):
            render(p)
