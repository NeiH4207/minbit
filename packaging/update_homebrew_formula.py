#!/usr/bin/env python3
"""Fetch a GitHub release tag tarball, compute its SHA-256, and update Formula/minbit.rb."""

from __future__ import annotations

import argparse
import hashlib
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMULA = ROOT / "Formula" / "minbit.rb"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="Release tag, e.g. v3.1.0")
    ap.add_argument("--repo", default="NeiH4207/minbit")
    args = ap.parse_args()

    url = f"https://github.com/{args.repo}/archive/refs/tags/{args.tag}.tar.gz"
    print(f"Downloading {url} ...")
    data = urllib.request.urlopen(url, timeout=30).read()
    digest = hashlib.sha256(data).hexdigest()
    print(f"SHA-256 ({len(data):,d} B): {digest}")

    text = FORMULA.read_text(encoding="utf-8")
    text = re.sub(r'url "https://github\.com/[^"]+/archive/refs/tags/[^"]+\.tar\.gz"', f'url "{url}"', text)
    text = re.sub(r'sha256 "[^"]+"', f'sha256 "{digest}"', text)
    FORMULA.write_text(text, encoding="utf-8")
    print(f"Updated {FORMULA}")


if __name__ == "__main__":
    main()
