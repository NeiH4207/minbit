"""Command-line interface via `minbit` console script or `python -m minbit`."""

from __future__ import annotations

import argparse
import builtins
import sys
from contextlib import ExitStack

import minbit


class _NullWriter:
    def write(self, b: bytes) -> int:
        return len(b)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="minbit",
        description="MinBit v3 lossless compressor (Python native-library CLI)",
    )
    ap.add_argument("-V", "--version", action="store_true", help="Print version and SIMD backend")
    sub = ap.add_subparsers(dest="cmd")

    pc = sub.add_parser("c", help="Compress file or stdin/stdout pipe ('-')")
    pc.add_argument("src", nargs="?", default="-", help="Input file path (default '-' = stdin)")
    pc.add_argument("dst", nargs="?", default="-", help="Output .mbit path (default '-' = stdout)")
    pc.add_argument("-l", "--level", type=int, default=2, choices=range(0, 5), help="Preset 0..4 (default 2)")
    pc.add_argument("-0", dest="level", action="store_const", const=0, help="Fast-CM preset (~16 MB/thread)")
    pc.add_argument("-1", dest="level", action="store_const", const=1, help="Balanced preset (~24 MB/thread)")
    pc.add_argument("-2", dest="level", action="store_const", const=2, help="Default High preset (~68 MB/thread)")
    pc.add_argument("-3", dest="level", action="store_const", const=3, help="Maximum preset (~224 MB/thread)")
    pc.add_argument("-4", dest="level", action="store_const", const=4, help="Ultra 64 MiB preset (~740 MB/thread)")
    pc.add_argument("-T", "--threads", type=int, default=0, help="Threads (0 = auto RAM-safe cores, 1 = single stream)")
    pc.add_argument("--block-kb", type=int, default=0, help="Explicit streaming block size in KiB (32..65536)")
    pc.add_argument("-q", "--quiet", action="store_true", help="Suppress summary status output")

    pd = sub.add_parser("d", help="Decompress .mbit file or stdin/stdout pipe ('-')")
    pd.add_argument("src", nargs="?", default="-", help="Input .mbit path (default '-' = stdin)")
    pd.add_argument("dst", nargs="?", default="-", help="Output restored file path (default '-' = stdout)")
    pd.add_argument("-T", "--threads", type=int, default=0, help="Worker threads (0 = auto)")
    pd.add_argument("--max-out-mb", type=int, default=0, help="Anti-zip-bomb output cap in MiB")
    pd.add_argument("-q", "--quiet", action="store_true", help="Suppress summary status output")

    pt = sub.add_parser("t", help="Verify .mbit archive integrity (file or stdin '-')")
    pt.add_argument("src", nargs="?", default="-", help="Input .mbit path (default '-' = stdin)")
    pt.add_argument("-T", "--threads", type=int, default=0, help="Worker threads (0 = auto)")
    pt.add_argument("--max-out-mb", type=int, default=0, help="Anti-zip-bomb output cap in MiB")
    pt.add_argument("-q", "--quiet", action="store_true", help="Suppress summary status output")

    args = ap.parse_args(argv)
    if args.version:
        print(f"minbit {minbit.version()} (format v{minbit.format_version()}, simd={minbit.simd_backend()})")
        return 0

    try:
        if args.cmd == "c":
            use_stdin = args.src == "-"
            use_stdout = args.dst == "-"
            bsz = args.block_kb * 1024 if args.block_kb else 0
            if not use_stdin and not use_stdout:
                st = minbit.compress_file(
                    args.src,
                    args.dst,
                    level=args.level,
                    threads=args.threads,
                    block_size=bsz,
                )
            else:
                with ExitStack() as stack:
                    in_f = sys.stdin.buffer if use_stdin else stack.enter_context(builtins.open(args.src, "rb"))
                    out_f = sys.stdout.buffer if use_stdout else stack.enter_context(builtins.open(args.dst, "wb"))
                    st = minbit.compress_stream(
                        in_f,
                        out_f,
                        level=args.level,
                        threads=args.threads,
                        block_size=bsz,
                    )
                    out_f.flush()
            if not args.quiet:
                log = sys.stderr if use_stdout else sys.stdout
                print(
                    f"Compressed {st.original_size:,d} -> {st.compressed_size:,d} B "
                    f"({100.0 * st.ratio:.2f}%, {st.bits_per_byte:.4f} bpb, L{args.level}, "
                    f"blocks={st.num_blocks}, T={st.threads_used})",
                    file=log,
                )
            return 0

        if args.cmd == "d":
            use_stdin = args.src == "-"
            use_stdout = args.dst == "-"
            max_out = args.max_out_mb * 1024 * 1024 if args.max_out_mb else 0
            if not use_stdin and not use_stdout:
                st = minbit.decompress_file(
                    args.src,
                    args.dst,
                    threads=args.threads,
                    max_output_bytes=max_out,
                )
            else:
                with ExitStack() as stack:
                    in_f = sys.stdin.buffer if use_stdin else stack.enter_context(builtins.open(args.src, "rb"))
                    out_f = sys.stdout.buffer if use_stdout else stack.enter_context(builtins.open(args.dst, "wb"))
                    st = minbit.decompress_stream(
                        in_f,
                        out_f,
                        threads=args.threads,
                        max_output_bytes=max_out,
                    )
                    out_f.flush()
            if not args.quiet:
                log = sys.stderr if use_stdout else sys.stdout
                print(
                    f"Decompressed {st.compressed_size:,d} -> {st.original_size:,d} B "
                    f"(XXH64=0x{st.stream_xxh64:016X} OK)",
                    file=log,
                )
            return 0

        if args.cmd == "t":
            max_out = args.max_out_mb * 1024 * 1024 if args.max_out_mb else 0
            if args.src == "-":
                st = minbit.decompress_stream(
                    sys.stdin.buffer,
                    _NullWriter(),  # type: ignore[arg-type]
                    threads=args.threads,
                    max_output_bytes=max_out,
                )
            else:
                st = minbit.verify_file(
                    args.src,
                    threads=args.threads,
                    max_output_bytes=max_out,
                )
            if not args.quiet:
                print(
                    f"OK: {args.src} ({st.compressed_size:,d} -> {st.original_size:,d} B, "
                    f"{st.num_blocks} blocks, XXH64=0x{st.stream_xxh64:016X})"
                )
            return 0
    except (minbit.MinBitError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
