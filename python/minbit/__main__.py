"""Command-line interface via `python -m minbit`."""

from __future__ import annotations

import argparse
import sys

import minbit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m minbit",
        description="MinBit v3 lossless compressor (Python native-library CLI)",
    )
    ap.add_argument("-V", "--version", action="store_true", help="Print version and SIMD backend")
    sub = ap.add_subparsers(dest="cmd")

    pc = sub.add_parser("c", help="Compress file")
    pc.add_argument("src", help="Input file path")
    pc.add_argument("dst", help="Output .mbit path")
    pc.add_argument("-l", "--level", type=int, default=2, choices=range(0, 5))
    pc.add_argument("-T", "--threads", type=int, default=0)
    pc.add_argument("--block-kb", type=int, default=0)

    pd = sub.add_parser("d", help="Decompress .mbit file")
    pd.add_argument("src", help="Input .mbit path")
    pd.add_argument("dst", help="Output restored file path")
    pd.add_argument("-T", "--threads", type=int, default=0)
    pd.add_argument("--max-out-mb", type=int, default=0)

    pt = sub.add_parser("t", help="Verify .mbit archive integrity")
    pt.add_argument("src", help="Input .mbit path")
    pt.add_argument("-T", "--threads", type=int, default=0)
    pt.add_argument("--max-out-mb", type=int, default=0)

    args = ap.parse_args(argv)
    if args.version:
        print(f"minbit {minbit.version()} (format v{minbit.format_version()}, simd={minbit.simd_backend()})")
        return 0

    try:
        if args.cmd == "c":
            st = minbit.compress_file(
                args.src,
                args.dst,
                level=args.level,
                threads=args.threads,
                block_size=args.block_kb * 1024 if args.block_kb else 0,
            )
            print(
                f"Compressed {st.original_size:,d} -> {st.compressed_size:,d} B "
                f"({100.0 * st.ratio:.2f}%, {st.bits_per_byte:.4f} bpb, L{args.level}, "
                f"blocks={st.num_blocks}, T={st.threads_used})"
            )
            return 0
        if args.cmd == "d":
            st = minbit.decompress_file(
                args.src,
                args.dst,
                threads=args.threads,
                max_output_bytes=args.max_out_mb * 1024 * 1024 if args.max_out_mb else 0,
            )
            print(
                f"Decompressed {st.compressed_size:,d} -> {st.original_size:,d} B "
                f"(XXH64=0x{st.stream_xxh64:016X} OK)"
            )
            return 0
        if args.cmd == "t":
            st = minbit.verify_file(
                args.src,
                threads=args.threads,
                max_output_bytes=args.max_out_mb * 1024 * 1024 if args.max_out_mb else 0,
            )
            print(
                f"OK: {args.src} ({st.compressed_size:,d} -> {st.original_size:,d} B, "
                f"{st.num_blocks} blocks, XXH64=0x{st.stream_xxh64:016X})"
            )
            return 0
    except minbit.MinBitError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
