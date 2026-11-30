#!/usr/bin/env python3
"""Cross-OS Bit-Exactness Verification Harness for MinBit CI.

Subcommands:
  generate --bin <minbit> --out-dir <dir> --label <os_label>
      Generates a deterministic multi-modal test suite (UTF-8 XML/code, 16-bit LE
      synthetic medical image, ARM64 + x86 synthetic binaries, telemetry records,
      incompressible random, and empty input), compresses every case with levels
      -0, -2, and -3 (fixed --block-kb 64 -T2), and writes manifest.json with
      exact SHA-256 digests.

  compare --bin <minbit> --artifacts-root <dir>
      Loads manifest.json from every OS subdirectory under <dir>, asserts that
      ALL OSes produced 100% BIT-FOR-BIT IDENTICAL .mbit archives (identical
      SHA-256 and byte length for every file & preset), AND cross-decompresses
      every archive from every OS to verify SHA-256 matches the original payload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import struct
import subprocess
import sys
from pathlib import Path


def build_deterministic_corpus() -> dict[str, bytes]:
    """Build 100% OS-independent deterministic test payloads (no OS RNG)."""
    rng = random.Random(20261130)

    # 1. UTF-8 XML + Vietnamese + English text (~95 KB)
    xml_parts = []
    for i in range(600):
        xml_parts.append(
            f'<page id="{i}"><title>Article {i % 37}: Thuật toán nén MinBit</title>'
            f'<text>[[Category:Compression]] The quick brown fox jumps over the lazy dog ({i * 3}).</text></page>\n'
        )
    xml_utf8 = "".join(xml_parts).encode("utf-8")

    # 2. Synthetic 16-bit LE 2D medical image (256 x 128 x 2 = 65,536 B) with 255->0 carry crossings
    img16 = bytearray(256 * 128 * 2)
    for y in range(128):
        for x in range(256):
            val = (200 + x * 5 + y * 7 + ((x ^ y) & 15) + rng.randint(-2, 2)) & 0xFFFF
            struct.pack_into("<H", img16, (y * 256 + x) * 2, val)

    # 3. Synthetic x86 PE/ELF binary with dense CALL/JMP rel32 (~48 KB)
    x86_bin = bytearray(b"\x7fELF" + b"\x00" * 14 + b"\x3e\x00")
    for i in range(6000):
        if i % 3 == 0:
            x86_bin.extend(b"\xe8" + struct.pack("<I", (0x10000 - i * 4) & 0x00FFFFFF))
        elif i % 3 == 1:
            x86_bin.extend(b"\xe9" + struct.pack("<I", (0xFF000000 | ((i * 7) & 0xFFFFFF))))
        else:
            x86_bin.extend(bytes([0x55, 0x89, 0xE5, 0x8B, 0x45, 0x08, 0xC9, 0xC3]))

    # 4. Synthetic ARM64 Mach-O binary with BL/ADRP/RET (~48 KB)
    arm64_bin = bytearray(struct.pack("<IIII", 0xFEEDFACF, 0x0100000C, 0, 2))
    for i in range(12000):
        kind = i % 4
        if kind == 0:
            inst = 0x94000000 | ((0x0010000 - i) & 0x03FFFFFF)
        elif kind == 1:
            inst = 0x90000000 | ((i & 0x1FFFF) << 5)
        elif kind == 2:
            inst = 0xD65F03C0
        else:
            inst = 0x91000000 | ((i * 13) & 0x00FFFFFF)
        arm64_bin.extend(struct.pack("<I", inst))

    # 5. Incompressible deterministic pseudo-random bytes (RAW fallback test)
    incomp = bytes(rng.getrandbits(8) for _ in range(16384))

    return {
        "empty": b"",
        "xml_utf8": xml_utf8,
        "img16_le": bytes(img16),
        "x86_elf": bytes(x86_bin),
        "arm64_macho": bytes(arm64_bin),
        "random_raw": incomp,
    }


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def cmd_generate(minbit_bin: str, out_dir: Path, label: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = build_deterministic_corpus()
    manifest: dict[str, object] = {
        "label": label,
        "raw_hashes": {k: {"size": len(v), "sha256": sha256_bytes(v)} for k, v in corpus.items()},
        "archives": {},
    }
    archives: dict[str, dict[str, object]] = {}

    for name, payload in corpus.items():
        raw_path = out_dir / f"{name}.raw"
        raw_path.write_bytes(payload)
        for lvl in (0, 2, 3):
            key = f"{name}__L{lvl}"
            arc_path = out_dir / f"{key}.mbit"
            dec_path = out_dir / f"{key}.dec"
            subprocess.run(
                [minbit_bin, "c", f"-{lvl}", "-T2", "--block-kb", "64", "-q", str(raw_path), str(arc_path)],
                check=True,
            )
            # Local sanity round-trip
            subprocess.run([minbit_bin, "d", "-T2", "-q", str(arc_path), str(dec_path)], check=True)
            assert dec_path.read_bytes() == payload, f"Local round-trip mismatch on {key}!"
            dec_path.unlink()

            arc_bytes = arc_path.read_bytes()
            archives[key] = {
                "file": arc_path.name,
                "size": len(arc_bytes),
                "sha256": sha256_bytes(arc_bytes),
            }
            print(f"  [{label}] {key:18s}: {len(payload):>7,d} -> {len(arc_bytes):>7,d} B | sha256={archives[key]['sha256'][:16]}...")
        raw_path.unlink()

    manifest["archives"] = archives
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] Generated {len(archives)} bit-exact test archives for {label} in {out_dir}")


def cmd_compare(minbit_bin: str, artifacts_root: Path) -> None:
    manifests = sorted(artifacts_root.glob("*/manifest.json"))
    if len(manifests) < 2:
        raise RuntimeError(f"Expected >= 2 OS manifests under {artifacts_root}, found {len(manifests)}")

    loaded = []
    for mp in manifests:
        loaded.append((mp.parent, json.loads(mp.read_text(encoding="utf-8"))))

    labels = [m["label"] for _, m in loaded]
    print(f"=== Cross-OS Bit-Exactness Verification across {len(loaded)} platforms: {labels} ===")

    ref_dir, ref = loaded[0]
    ref_archives = ref["archives"]
    corpus = build_deterministic_corpus()

    for os_dir, man in loaded[1:]:
        lbl = man["label"]
        for key, ref_entry in ref_archives.items():
            other = man["archives"].get(key)
            if other is None:
                raise AssertionError(f"Missing archive {key} in {lbl}!")
            if other["size"] != ref_entry["size"] or other["sha256"] != ref_entry["sha256"]:
                raise AssertionError(
                    f"BIT-EXACT MISMATCH on {key} between {ref['label']} and {lbl}!\n"
                    f"  {ref['label']}: size={ref_entry['size']} sha256={ref_entry['sha256']}\n"
                    f"  {lbl}: size={other['size']} sha256={other['sha256']}"
                )
        print(f"  [PASS] {lbl:20s} == {ref['label']} (100% bit-for-bit identical across all {len(ref_archives)} archives!)")

    # Cross-decode every archive from EVERY OS using the local runner's binary!
    for os_dir, man in loaded:
        lbl = man["label"]
        for key, entry in man["archives"].items():
            name = key.split("__L")[0]
            arc_path = os_dir / entry["file"]
            dec_path = os_dir / f"{key}.xdec"
            subprocess.run([minbit_bin, "d", "-T2", "-q", str(arc_path), str(dec_path)], check=True)
            restored = dec_path.read_bytes()
            dec_path.unlink()
            assert restored == corpus[name], f"Cross-OS decode mismatch on {lbl}/{key}!"
        print(f"  [PASS] Cross-decoded & verified all {len(man['archives'])} archives generated on {lbl}!")

    print("ALL CROSS-OS BIT-EXACTNESS & INTEROPERABILITY CHECKS PASSED 100%!")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--bin", required=True)
    g.add_argument("--out-dir", required=True)
    g.add_argument("--label", required=True)

    c = sub.add_parser("compare")
    c.add_argument("--bin", required=True)
    c.add_argument("--artifacts-root", required=True)

    args = ap.parse_args()
    if args.cmd == "generate":
        cmd_generate(args.bin, Path(args.out_dir), args.label)
    else:
        cmd_compare(args.bin, Path(args.artifacts_root))


if __name__ == "__main__":
    main()
