#!/usr/bin/env python3
"""Inspect a .mbit archive (v1, v2, or v3 streaming) and verify format metadata."""

import struct
import sys

TRANSFORM_NAMES = {
    0: "none",
    1: "bcj-arm64",
    2: "bcj-x86",
}


def inspect(path: str) -> None:
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 12:
        raise ValueError("File too small to be a valid .mbit stream")
    magic, version = struct.unpack("<4sB", data[:5])
    if magic != b"MBIT":
        raise ValueError(f"Invalid magic: {magic!r}")

    if version == 1:
        flags, orig_size, crc = struct.unpack("<BQI", data[5:18])
        is_raw = bool(flags & 0x01)
        level = (flags >> 1) & 0x07
        tid = (flags >> 4) & 0x03
        ratio = (100.0 * len(data) / orig_size) if orig_size else 0.0
        bpb = (8.0 * len(data) / orig_size) if orig_size else 0.0
        print(f"File       : {path}")
        print(f"Format     : MBIT v1 (single stream)")
        print(f"Mode       : {'RAW' if is_raw else f'Level {level}'}")
        print(f"Transform  : {TRANSFORM_NAMES.get(tid, f'unknown({tid})')}")
        print(f"Original   : {orig_size:,d} bytes -> Archive: {len(data):,d} bytes ({ratio:.2f}%, {bpb:.4f} bpb)")
        print(f"CRC-32     : 0x{crc:08X}")
        return

    if version == 2:
        level, orig_size, crc, num_blocks = struct.unpack("<BQIH", data[5:20])
        ratio = (100.0 * len(data) / orig_size) if orig_size else 0.0
        bpb = (8.0 * len(data) / orig_size) if orig_size else 0.0
        print(f"File       : {path}")
        print(f"Format     : MBIT v2 ({num_blocks} block{'s' if num_blocks != 1 else ''}, level={level})")
        print(f"Original   : {orig_size:,d} bytes -> Archive: {len(data):,d} bytes ({ratio:.2f}%, {bpb:.4f} bpb)")
        print(f"CRC-32     : 0x{crc:08X}")
        off = 20
        for bi in range(num_blocks):
            bflags, rsz, csz = struct.unpack("<BII", data[off:off + 9])
            off += 9
            is_raw = bool(bflags & 0x01)
            tid = (bflags >> 1) & 0x03
            bratio = (100.0 * csz / rsz) if rsz else 0.0
            print(f"  Block {bi:2d} : {rsz:>9,d} -> {csz:>9,d} B ({bratio:5.2f}%) | "
                  f"{'RAW' if is_raw else 'CM '} | transform={TRANSFORM_NAMES.get(tid, '?')}")
        return

    if version != 3:
        raise ValueError(f"Unsupported version {version}")

    flags, max_blk, hcrc = struct.unpack("<BIH", data[5:12])
    level = flags & 0x07
    print(f"File       : {path}")
    print(f"Format     : MBIT v3 Streaming (level={level}, max_block={max_blk:,d} B, header_crc16=0x{hcrc:04X})")
    off = 12
    bi = 0
    while off < len(data):
        bflag = data[off]
        if bflag == 0x08:
            if off + 21 > len(data):
                raise ValueError("Truncated v3 footer")
            total_raw, xxh64, total_blocks = struct.unpack("<QQI", data[off + 1:off + 21])
            off += 21
            ratio = (100.0 * len(data) / total_raw) if total_raw else 0.0
            bpb = (8.0 * len(data) / total_raw) if total_raw else 0.0
            print(f"Footer     : total_raw={total_raw:,d} B, blocks={total_blocks}, XXH64=0x{xxh64:016X}")
            print(f"Archive    : {len(data):,d} B ({ratio:.2f}%, {bpb:.4f} bpb)")
            if off != len(data):
                print(f"WARNING    : {len(data) - off} trailing bytes after footer!")
            break
        if off + 13 > len(data):
            raise ValueError("Truncated v3 block header")
        rsz, csz, bcrc = struct.unpack("<III", data[off + 1:off + 13])
        is_raw = bool(bflag & 0x01)
        tid = (bflag >> 1) & 0x03
        bratio = (100.0 * csz / rsz) if rsz else 0.0
        print(f"  Block {bi:2d} : {rsz:>9,d} -> {csz:>9,d} B ({bratio:5.2f}%) | "
              f"{'RAW' if is_raw else 'CM '} | transform={TRANSFORM_NAMES.get(tid, '?'):9s} | crc32=0x{bcrc:08X}")
        off += 13 + csz
        bi += 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <file.mbit> [...]")
        sys.exit(1)
    for p in sys.argv[1:]:
        inspect(p)
        print()
