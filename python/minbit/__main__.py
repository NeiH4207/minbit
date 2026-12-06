"""Command-line interface via `minbit` console script or `python -m minbit`.

Maintains strict behavioral & flag parity with the native C++ `minbit` CLI:
  - Same default thread counts (`c`: `-T 1` single stream for best ratio; `d`/`t`: `-T 0` auto)
  - Same presets (`-0`..`-4`), `--block-kb`, `--mem-mb`, `--max-out-mb`, `--no-transform`, `--no-raw`
  - Same live TTY progress/ETA on stderr (`--progress` / `--no-progress` / `-q`)
  - Same `c`, `d`, `t`, and `bench [--json]` subcommands + `-` binary pipe support
"""

from __future__ import annotations

import argparse
import builtins
import io
import json
import sys
import time
from contextlib import ExitStack
from typing import Optional

import minbit


class _NullWriter:
    def write(self, b: bytes) -> int:
        return len(b)


def _format_eta(sec: float) -> str:
    if sec < 0.0:
        sec = 0.0
    total = int(sec + 0.5)
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


class _CliProgress:
    """Throttled live progress reporter on stderr matching the C++ CLI."""

    def __init__(self, verb: str, enabled: bool) -> None:
        self._verb = verb
        self._enabled = enabled
        self._t0 = time.monotonic()
        self._last = self._t0
        self._max_done = 0
        self._last_len = 0
        self._printed = False

    def __call__(self, done_bytes: int, total_hint: int) -> None:
        if not self._enabled:
            return
        if done_bytes > self._max_done:
            self._max_done = done_bytes
        now = time.monotonic()
        if (now - self._last) < 0.2:
            return
        self._last = now

        elapsed = now - self._t0
        done_mib = self._max_done / 1048576.0
        mbps = (done_mib / elapsed) if elapsed > 0.001 else 0.0

        if total_hint > 0:
            tot_mib = total_hint / 1048576.0
            pct = min(100.0, 100.0 * self._max_done / total_hint)
            line = f"[{self._verb}] {pct:.1f}% ({done_mib:.1f}/{tot_mib:.1f} MiB) | {mbps:.2f} MB/s"
            if 0 < self._max_done < total_hint and elapsed > 0.25:
                rem = elapsed * (total_hint - self._max_done) / self._max_done
                line += f" | ETA {_format_eta(rem)}"
        else:
            line = f"[{self._verb}] {done_mib:.1f} MiB | {mbps:.2f} MB/s | {_format_eta(elapsed)}"

        pad = " " * max(0, self._last_len - len(line))
        sys.stderr.write(f"\r{line}{pad}")
        sys.stderr.flush()
        self._last_len = max(self._last_len, len(line))
        self._printed = True

    def finish(self) -> None:
        if self._printed:
            sys.stderr.write("\r" + (" " * self._last_len) + "\r")
            sys.stderr.flush()
            self._printed = False
            self._last_len = 0


def _stderr_is_tty() -> bool:
    try:
        return bool(sys.stderr.isatty())
    except Exception:  # noqa: BLE001
        return False


def _add_level_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-l", "--level", type=int, default=2, choices=range(0, 5), help="Preset 0..4 (default 2)")
    parser.add_argument("-0", dest="level", action="store_const", const=0, help="Fast-CM preset (~16 MB/thread)")
    parser.add_argument("-1", dest="level", action="store_const", const=1, help="Balanced preset (~24 MB/thread)")
    parser.add_argument("-2", dest="level", action="store_const", const=2, help="Default High preset (~68 MB/thread)")
    parser.add_argument("-3", dest="level", action="store_const", const=3, help="Maximum preset (~224 MB/thread)")
    parser.add_argument("-4", dest="level", action="store_const", const=4, help="Ultra 64 MiB preset (~740 MB/thread)")


def _add_progress_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--progress", action="store_true", help="Force live progress/ETA on stderr")
    parser.add_argument("--no-progress", action="store_true", help="Disable live progress output")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress summary and progress output")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="minbit",
        description="MinBit v3 lossless compressor (native libminbit CLI)",
    )
    ap.add_argument("-V", "--version", action="store_true", help="Print version and SIMD backend")
    sub = ap.add_subparsers(dest="cmd")

    pc = sub.add_parser("c", aliases=["compress"], help="Compress file or stdin/stdout pipe ('-')")
    pc.add_argument("src", nargs="?", default="-", help="Input file path (default '-' = stdin)")
    pc.add_argument("dst", nargs="?", default="-", help="Output .mbit path (default '-' = stdout)")
    _add_level_flags(pc)
    pc.add_argument("-T", "--threads", type=int, default=1, help="Threads (1 = single stream default; 0 = auto RAM-safe)")
    pc.add_argument("--block-kb", type=int, default=0, help="Explicit streaming block size in KiB (32..65536)")
    pc.add_argument("--mem-mb", type=int, default=0, help="Cap total worker RAM budget in MiB")
    pc.add_argument("--no-transform", action="store_true", help="Disable automatic BCJ ARM64/x86 filter")
    pc.add_argument("--no-raw", action="store_true", help="Disable incompressible RAW block fallback")
    _add_progress_flags(pc)

    pd = sub.add_parser("d", aliases=["decompress"], help="Decompress .mbit file or stdin/stdout pipe ('-')")
    pd.add_argument("src", nargs="?", default="-", help="Input .mbit path (default '-' = stdin)")
    pd.add_argument("dst", nargs="?", default="-", help="Output restored file path (default '-' = stdout)")
    pd.add_argument("-T", "--threads", type=int, default=0, help="Worker threads (0 = auto RAM-safe)")
    pd.add_argument("--max-out-mb", type=int, default=0, help="Anti-zip-bomb output cap in MiB")
    pd.add_argument("--mem-mb", type=int, default=0, help="Cap total worker RAM budget in MiB")
    _add_progress_flags(pd)

    pt = sub.add_parser("t", aliases=["test"], help="Verify .mbit archive integrity (file or stdin '-')")
    pt.add_argument("src", nargs="?", default="-", help="Input .mbit path (default '-' = stdin)")
    pt.add_argument("-T", "--threads", type=int, default=0, help="Worker threads (0 = auto RAM-safe)")
    pt.add_argument("--max-out-mb", type=int, default=0, help="Anti-zip-bomb output cap in MiB")
    pt.add_argument("--mem-mb", type=int, default=0, help="Cap total worker RAM budget in MiB")
    _add_progress_flags(pt)

    pb = sub.add_parser("bench", help="Benchmark round-trip compress + verify on a file")
    pb.add_argument("src", help="Input file path")
    _add_level_flags(pb)
    pb.add_argument("-T", "--threads", type=int, default=1, help="Threads (1 = single stream default; 0 = auto)")
    pb.add_argument("--block-kb", type=int, default=0, help="Explicit streaming block size in KiB (32..65536)")
    pb.add_argument("--mem-mb", type=int, default=0, help="Cap total worker RAM budget in MiB")
    pb.add_argument("--no-transform", action="store_true", help="Disable automatic BCJ ARM64/x86 filter")
    pb.add_argument("--no-raw", action="store_true", help="Disable incompressible RAW block fallback")
    pb.add_argument("--json", action="store_true", dest="json_out", help="Output machine-readable JSON")

    args = ap.parse_args(argv)
    if args.version:
        print(f"minbit {minbit.version()} (format v{minbit.format_version()}, simd={minbit.simd_backend()})")
        return 0

    try:
        if args.cmd in ("c", "compress"):
            use_stdin = args.src == "-"
            use_stdout = args.dst == "-"
            bsz = args.block_kb * 1024 if args.block_kb >= 32 else 0
            mem_bytes = args.mem_mb * 1024 * 1024 if args.mem_mb > 0 else 0
            show_prog = not args.quiet and (args.progress or (not args.no_progress and _stderr_is_tty()))
            prog = _CliProgress("compress", show_prog)
            try:
                if not use_stdin and not use_stdout:
                    st = minbit.compress_file(
                        args.src,
                        args.dst,
                        level=args.level,
                        threads=args.threads,
                        block_size=bsz,
                        auto_transform=not args.no_transform,
                        allow_raw_fallback=not args.no_raw,
                        max_memory_bytes=mem_bytes,
                        on_progress=prog if show_prog else None,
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
                            auto_transform=not args.no_transform,
                            allow_raw_fallback=not args.no_raw,
                            max_memory_bytes=mem_bytes,
                            on_progress=prog if show_prog else None,
                        )
                        out_f.flush()
            finally:
                prog.finish()
            if not args.quiet:
                log = sys.stderr if use_stdout else sys.stdout
                mbps = (st.original_size / 1048576.0) / (st.elapsed_ms / 1000.0) if st.elapsed_ms > 0.0 else 0.0
                raw_tag = ", RAW" if st.raw_fallback else ""
                print(
                    f"Compressed {st.original_size} -> {st.compressed_size} bytes "
                    f"({100.0 * st.ratio:.2f}%, {st.bits_per_byte:.4f} bpb) in {st.elapsed_ms:.1f} ms "
                    f"({mbps:.2f} MB/s, L{args.level}, blocks={st.num_blocks}, T={st.threads_used}, "
                    f"simd={minbit.simd_backend()}, transform={st.transform}{raw_tag})",
                    file=log,
                )
            return 0

        if args.cmd in ("d", "decompress"):
            use_stdin = args.src == "-"
            use_stdout = args.dst == "-"
            max_out = args.max_out_mb * 1024 * 1024 if args.max_out_mb > 0 else 0
            mem_bytes = args.mem_mb * 1024 * 1024 if args.mem_mb > 0 else 0
            show_prog = not args.quiet and (args.progress or (not args.no_progress and _stderr_is_tty()))
            prog = _CliProgress("decompress", show_prog)
            try:
                if not use_stdin and not use_stdout:
                    st = minbit.decompress_file(
                        args.src,
                        args.dst,
                        threads=args.threads,
                        max_output_bytes=max_out,
                        max_memory_bytes=mem_bytes,
                        on_progress=prog if show_prog else None,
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
                            max_memory_bytes=mem_bytes,
                            on_progress=prog if show_prog else None,
                        )
                        out_f.flush()
            finally:
                prog.finish()
            if not args.quiet:
                log = sys.stderr if use_stdout else sys.stdout
                mbps = (st.original_size / 1048576.0) / (st.elapsed_ms / 1000.0) if st.elapsed_ms > 0.0 else 0.0
                print(
                    f"Decompressed {st.compressed_size} -> {st.original_size} bytes in {st.elapsed_ms:.1f} ms "
                    f"({mbps:.2f} MB/s, blocks={st.num_blocks}, T={st.threads_used}, "
                    f"XXH64=0x{st.stream_xxh64:016X} OK)",
                    file=log,
                )
            return 0

        if args.cmd in ("t", "test"):
            max_out = args.max_out_mb * 1024 * 1024 if args.max_out_mb > 0 else 0
            mem_bytes = args.mem_mb * 1024 * 1024 if args.mem_mb > 0 else 0
            show_prog = not args.quiet and (args.progress or (not args.no_progress and _stderr_is_tty()))
            prog = _CliProgress("verify", show_prog)
            try:
                if args.src == "-":
                    st = minbit.decompress_stream(
                        sys.stdin.buffer,
                        _NullWriter(),  # type: ignore[arg-type]
                        threads=args.threads,
                        max_output_bytes=max_out,
                        max_memory_bytes=mem_bytes,
                        on_progress=prog if show_prog else None,
                    )
                else:
                    st = minbit.verify_file(
                        args.src,
                        threads=args.threads,
                        max_output_bytes=max_out,
                        max_memory_bytes=mem_bytes,
                        on_progress=prog if show_prog else None,
                    )
            finally:
                prog.finish()
            if not args.quiet:
                print(
                    f"OK: {args.src} ({st.compressed_size} -> {st.original_size} bytes, "
                    f"{st.num_blocks} blocks, {st.elapsed_ms:.1f} ms, XXH64=0x{st.stream_xxh64:016X})"
                )
            return 0

        if args.cmd == "bench":
            bsz = args.block_kb * 1024 if args.block_kb >= 32 else 0
            mem_bytes = args.mem_mb * 1024 * 1024 if args.mem_mb > 0 else 0
            comp_buf = io.BytesIO()
            with builtins.open(args.src, "rb") as fin:
                cst = minbit.compress_stream(
                    fin,
                    comp_buf,
                    level=args.level,
                    threads=args.threads,
                    block_size=bsz,
                    auto_transform=not args.no_transform,
                    allow_raw_fallback=not args.no_raw,
                    max_memory_bytes=mem_bytes,
                )
            comp_buf.seek(0)
            dst = minbit.decompress_stream(
                comp_buf,
                _NullWriter(),  # type: ignore[arg-type]
                threads=args.threads,
                max_memory_bytes=mem_bytes,
            )
            if dst.original_size != cst.original_size or dst.stream_xxh64 != cst.stream_xxh64:
                raise minbit.MinBitCorruptError(-3, "FATAL: Round-trip XXH64 verification FAILED!")

            if args.json_out:
                print(
                    json.dumps(
                        {
                            "file": args.src,
                            "level": args.level,
                            "threads": cst.threads_used,
                            "blocks": cst.num_blocks,
                            "simd": minbit.simd_backend(),
                            "orig_bytes": cst.original_size,
                            "comp_bytes": cst.compressed_size,
                            "bpb": round(cst.bits_per_byte, 4),
                            "enc_ms": round(cst.elapsed_ms, 2),
                            "dec_ms": round(dst.elapsed_ms, 2),
                            "transform": cst.transform,
                            "raw_fallback": cst.raw_fallback,
                            "verified": True,
                        },
                        separators=(",", ":"),
                    )
                )
            else:
                enc_mbps = (cst.original_size / 1048576.0) / (cst.elapsed_ms / 1000.0) if cst.elapsed_ms > 0.0 else 0.0
                dec_mbps = (cst.original_size / 1048576.0) / (dst.elapsed_ms / 1000.0) if dst.elapsed_ms > 0.0 else 0.0
                print(
                    f"{args.src}: {cst.original_size} -> {cst.compressed_size} B "
                    f"({100.0 * cst.ratio:.2f}%, {cst.bits_per_byte:.4f} bpb) | "
                    f"enc {cst.elapsed_ms:.1f} ms ({enc_mbps:.2f} MB/s) | "
                    f"dec {dst.elapsed_ms:.1f} ms ({dec_mbps:.2f} MB/s) | "
                    f"B={cst.num_blocks} T={cst.threads_used} | {cst.transform} | OK"
                )
            return 0
    except (minbit.MinBitError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
