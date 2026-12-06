"""Command-line interface via `minbit` console script or `python -m minbit`.

Maintains 100% behavioral & flag parity with the native C++ `minbit` CLI:
  - Shorthand mode: `minbit file.ext` -> `file.ext.mbit`, `minbit dir/` -> `dir.tar.mbit`,
    `minbit file.mbit` -> `file`, `minbit dir.tar.mbit [-C out/]` -> safely extracts directory
  - Explicit subcommands: `c`/`compress`, `d`/`decompress`, `t`/`test`, `bench [--json]`
  - Safe overwrite protection (`-f`/`--force`) on auto-derived outputs & TAR extraction
  - Preserves 100% pipe backward compatibility (`minbit c file > out.mbit`, `minbit d a | tar xf -`)
"""

from __future__ import annotations

import builtins
import io
import json
import os
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Iterator, Optional

import minbit
from minbit._tar import DEFAULT_MAX_ENTRIES, TarDirStream


@contextmanager
def _atomic_output_path(final_path: str) -> Iterator[str]:
    """Write to a sibling temporary path and atomically replace `final_path` only on success."""
    is_special = (final_path in ("/dev/null", "NUL")) or (
        os.path.exists(final_path) and not os.path.isfile(final_path)
    )
    if is_special:
        yield final_path
        return
    tmp_path = f"{final_path}.minbit.tmp.{os.getpid()}"
    try:
        yield tmp_path
        os.replace(tmp_path, final_path)
    except BaseException:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass
        raise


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


def _stdout_is_tty() -> bool:
    try:
        return bool(sys.stdout.isatty())
    except Exception:  # noqa: BLE001
        return False


def _stderr_is_tty() -> bool:
    try:
        return bool(sys.stderr.isatty())
    except Exception:  # noqa: BLE001
        return False


def _ends_with_ci(s: str, suffix: str) -> bool:
    return s.lower().endswith(suffix.lower())


def _strip_trailing_slashes(p: str) -> str:
    while len(p) > 1 and p[-1] in ("/", "\\"):
        p = p[:-1]
    return p


def _default_compress_out(in_path: str, is_dir: bool) -> str:
    if not is_dir:
        return f"{in_path}.mbit"
    base = _strip_trailing_slashes(in_path)
    if not base or base in (".", ".."):
        nm = Path(in_path).resolve().name or "archive"
        return f"{nm}.tar.mbit"
    return f"{base}.tar.mbit"


def _default_decompress_out(in_path: str) -> str:
    if _ends_with_ci(in_path, ".mbit") and len(in_path) > 5:
        return in_path[:-5]
    raise minbit.MinBitInvalidArgError(
        -1,
        f"Cannot infer output filename for '{in_path}' (does not end with .mbit); "
        "specify explicit output path or '-'",
    )


def _check_no_overwrite(path: str, force: bool) -> None:
    if force or path == "-":
        return
    if os.path.exists(path):
        raise FileExistsError(
            f"Refusing to overwrite existing file '{path}' (pass -f/--force to overwrite)"
        )


def _print_usage() -> None:
    print(
        f"MinBit v{minbit.version()} — Cross-Platform Streaming Minimum-Bit Lossless Compressor "
        f"[{minbit.simd_backend()}]\n"
        "Usage:\n"
        "  minbit [options] <file|dir>              Auto-compress to <file>.mbit or <dir>.tar.mbit\n"
        "  minbit [options] <file.mbit|.tar.mbit>   Auto-decompress file or safely extract .tar.mbit\n"
        "  minbit c [-0..-4] [-T <N>] [--mem-mb <N>] [-f] [input|dir|-] [output|-]\n"
        "  minbit d [-T <N>] [--max-out-mb <N>] [-C <dir>] [--untar] [-f] [input|-] [output|-]\n"
        "  minbit ls [--json] <archive.tar.mbit>    Instant <1 ms listing of seekable v4 index\n"
        "  minbit x <archive.tar.mbit> <member> [-o <dst>|-] [-C <dir>] [-f]  Random-access extract\n"
        "  minbit t [-T <N>] [--max-out-mb <N>] [--mem-mb <N>] <input.mbit|->\n"
        "  minbit bench [-0..-4] [-T <N>] [--block-kb <N>] [--mem-mb <N>] [--json] <input>\n"
        "  minbit --version\n"
        "\n"
        "Options:\n"
        "  -0..-4 / -l <N>  Preset level (default -2)\n"
        "  -T 1 / -T 0 / N  Threads (1 = single stream default for c; 0 = auto RAM-safe)\n"
        "  -f / --force     Allow overwriting existing files on auto-output or TAR extraction\n"
        "  -o / --output P  Explicit output path (shorthand mode)\n"
        "  -C / --out-dir D Destination directory for .tar.mbit extraction (default '.')\n"
        "  -d / --decompress Force decompression in shorthand mode\n"
        "  -x / --untar     Extract decompressed TAR stream into -C <dir>\n"
        "  --mem-mb <N>     Cap total worker RAM budget in MiB\n"
        "  --block-kb <N>   Explicit streaming block size in KiB (32..65536)\n"
        "  --max-out-mb <N> Anti-zip-bomb maximum decoded output limit in MiB\n"
        "  --max-entries N  Anti-inode-bomb max TAR entries on extract (default 100000)\n"
        "  --progress / --no-progress / -q",
        file=sys.stderr,
    )


_SUBCOMMANDS = {"c", "compress", "d", "decompress", "ls", "list", "x", "extract", "t", "test", "bench"}


def main(argv: Optional[list[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if not raw_args:
        _print_usage()
        return 1

    first = raw_args[0]
    if first in ("-V", "--version", "version"):
        print(f"minbit {minbit.version()} (format v{minbit.format_version()}, simd={minbit.simd_backend()})")
        return 0
    if first in ("-h", "--help"):
        _print_usage()
        return 0

    if first in _SUBCOMMANDS:
        shorthand = False
        cmd = first
        idx = 1
    else:
        shorthand = True
        cmd = ""
        idx = 0

    level = 2
    threads_c = 1
    threads_d = 0
    block_kb = 0
    mem_mb = 0
    max_out_mb = 0
    auto_transform = True
    allow_raw_fallback = True
    json_out = False
    quiet = False
    force_progress = False
    no_progress = False
    force = False
    want_decompress = False
    want_untar = False
    max_entries = DEFAULT_MAX_ENTRIES
    out_dir = ""
    explicit_out = ""
    pos: list[str] = []

    try:
        while idx < len(raw_args):
            a = raw_args[idx]
            if a in ("-0", "-1", "-2", "-3", "-4"):
                level = int(a[1])
            elif a in ("-l", "--level") and idx + 1 < len(raw_args):
                idx += 1
                level = int(raw_args[idx])
            elif a in ("-T", "--threads") and idx + 1 < len(raw_args):
                idx += 1
                t = int(raw_args[idx])
                threads_c = t
                threads_d = t
            elif a.startswith("-T") and len(a) > 2:
                t = int(a[2:])
                threads_c = t
                threads_d = t
            elif a == "--block-kb" and idx + 1 < len(raw_args):
                idx += 1
                block_kb = int(raw_args[idx])
            elif a == "--mem-mb" and idx + 1 < len(raw_args):
                idx += 1
                mem_mb = int(raw_args[idx])
            elif a == "--max-out-mb" and idx + 1 < len(raw_args):
                idx += 1
                max_out_mb = int(raw_args[idx])
            elif a == "--max-entries" and idx + 1 < len(raw_args):
                idx += 1
                max_entries = max(0, int(raw_args[idx]))
            elif a in ("-C", "--out-dir") and idx + 1 < len(raw_args):
                idx += 1
                out_dir = raw_args[idx]
            elif a in ("-o", "--output") and idx + 1 < len(raw_args):
                idx += 1
                explicit_out = raw_args[idx]
            elif a in ("-f", "--force"):
                force = True
            elif a in ("-d", "--decompress"):
                want_decompress = True
            elif a in ("-x", "--untar"):
                want_untar = True
            elif a == "--no-transform":
                auto_transform = False
            elif a == "--no-raw":
                allow_raw_fallback = False
            elif a == "--json":
                json_out = True
            elif a == "--progress":
                force_progress = True
                no_progress = False
            elif a == "--no-progress":
                no_progress = True
                force_progress = False
            elif a in ("-q", "--quiet"):
                quiet = True
            elif a in ("-V", "--version"):
                print(f"minbit {minbit.version()} (format v{minbit.format_version()}, simd={minbit.simd_backend()})")
                return 0
            elif a in ("-h", "--help"):
                _print_usage()
                return 0
            else:
                pos.append(a)
            idx += 1
    except ValueError as exc:
        print(f"Error: invalid numeric flag argument ({exc})", file=sys.stderr)
        return 1

    if shorthand:
        if not pos:
            _print_usage()
            return 1
        if want_decompress or want_untar or out_dir or _ends_with_ci(pos[0], ".mbit"):
            cmd = "d"
        else:
            cmd = "c"

    if explicit_out and cmd not in ("x", "extract"):
        if len(pos) == 1:
            pos.append(explicit_out)
        else:
            print("Error: -o/--output requires exactly one input path", file=sys.stderr)
            return 1

    show_prog = not quiet and not json_out and (force_progress or (not no_progress and _stderr_is_tty()))
    bsz = block_kb * 1024 if block_kb >= 32 else 0
    mem_bytes = mem_mb * 1024 * 1024 if mem_mb > 0 else 0
    max_out = max_out_mb * 1024 * 1024 if max_out_mb > 0 else 0

    try:
        if cmd in ("c", "compress"):
            if len(pos) > 2:
                _print_usage()
                return 1
            in_path = pos[0] if len(pos) >= 1 else "-"
            use_stdin = in_path == "-"
            is_dir = (not use_stdin) and os.path.isdir(in_path)

            auto_derived = False
            if len(pos) == 2:
                out_path = pos[1]
            elif use_stdin:
                out_path = "-"
            elif shorthand or _stdout_is_tty():
                out_path = _default_compress_out(in_path, is_dir)
                auto_derived = True
            else:
                out_path = "-"

            use_stdout = out_path == "-"
            if auto_derived:
                _check_no_overwrite(out_path, force)

            prog = _CliProgress("compress", show_prog)
            tar_entries = 0
            try:
                if is_dir and not use_stdout:
                    with _atomic_output_path(out_path) as tmp_out:
                        st = minbit.compress_dir(
                            in_path,
                            tmp_out,
                            level=level,
                            threads=threads_c,
                            block_size=bsz,
                            auto_transform=auto_transform,
                            allow_raw_fallback=allow_raw_fallback,
                            max_memory_bytes=mem_bytes,
                            on_progress=prog if show_prog else None,
                        )
                    tar_entries = len(minbit.list_dir(out_path))
                elif is_dir:
                    tar_stream = TarDirStream(in_path)
                    tar_entries = tar_stream.entry_count
                    tot_hint = tar_stream.total_bytes
                    cb = (lambda d, _t: prog(d, tot_hint)) if show_prog else None
                    try:
                        st = minbit.compress_stream(
                            tar_stream,  # type: ignore[arg-type]
                            sys.stdout.buffer,
                            level=level,
                            threads=threads_c,
                            block_size=bsz,
                            auto_transform=auto_transform,
                            allow_raw_fallback=allow_raw_fallback,
                            max_memory_bytes=mem_bytes,
                            on_progress=cb,
                        )
                        sys.stdout.buffer.flush()
                    finally:
                        tar_stream.close()
                elif not use_stdin and not use_stdout:
                    with _atomic_output_path(out_path) as tmp_out:
                        st = minbit.compress_file(
                            in_path,
                            tmp_out,
                            level=level,
                            threads=threads_c,
                            block_size=bsz,
                            auto_transform=auto_transform,
                            allow_raw_fallback=allow_raw_fallback,
                            max_memory_bytes=mem_bytes,
                            on_progress=prog if show_prog else None,
                        )
                else:
                    with ExitStack() as stack:
                        in_f = sys.stdin.buffer if use_stdin else stack.enter_context(builtins.open(in_path, "rb"))
                        if use_stdout:
                            out_f = sys.stdout.buffer
                        else:
                            tmp_out = stack.enter_context(_atomic_output_path(out_path))
                            out_f = stack.enter_context(builtins.open(tmp_out, "wb"))
                        st = minbit.compress_stream(
                            in_f,
                            out_f,
                            level=level,
                            threads=threads_c,
                            block_size=bsz,
                            auto_transform=auto_transform,
                            allow_raw_fallback=allow_raw_fallback,
                            max_memory_bytes=mem_bytes,
                            on_progress=prog if show_prog else None,
                        )
                        out_f.flush()
            finally:
                prog.finish()

            if not quiet:
                log = sys.stderr if use_stdout else sys.stdout
                mbps = (st.original_size / 1048576.0) / (st.elapsed_ms / 1000.0) if st.elapsed_ms > 0.0 else 0.0
                extra = f", tar_entries={tar_entries}" if is_dir else ""
                if st.raw_fallback:
                    extra += ", RAW"
                tail = f" -> {out_path}" if auto_derived else ""
                print(
                    f"Compressed {st.original_size} -> {st.compressed_size} bytes "
                    f"({100.0 * st.ratio:.2f}%, {st.bits_per_byte:.4f} bpb) in {st.elapsed_ms:.1f} ms "
                    f"({mbps:.2f} MB/s, L{level}, blocks={st.num_blocks}, T={st.threads_used}, "
                    f"simd={minbit.simd_backend()}, transform={st.transform}{extra}){tail}",
                    file=log,
                )
            return 0

        if cmd in ("d", "decompress"):
            if len(pos) > 2:
                _print_usage()
                return 1
            in_path = pos[0] if len(pos) >= 1 else "-"
            use_stdin = in_path == "-"

            extract_tar = False
            out_path = ""
            auto_derived = False

            if len(pos) == 2:
                if want_untar or out_dir:
                    raise minbit.MinBitInvalidArgError(
                        -1, "Cannot combine explicit output file with --untar/-C (use -C <dir>)"
                    )
                out_path = pos[1]
            elif want_untar or out_dir:
                extract_tar = True
            elif use_stdin:
                out_path = "-"
            elif shorthand or _stdout_is_tty():
                if _ends_with_ci(in_path, ".tar.mbit"):
                    extract_tar = True
                else:
                    out_path = _default_decompress_out(in_path)
                    auto_derived = True
            else:
                out_path = "-"

            if auto_derived:
                _check_no_overwrite(out_path, force)

            if extract_tar:
                dest = out_dir or "."
                prog = _CliProgress("extract", show_prog)
                try:
                    src_arg = sys.stdin.buffer if use_stdin else in_path
                    est = minbit.extract_dir(
                        src_arg,
                        dest,
                        force=force,
                        max_entries=max_entries,
                        threads=threads_d,
                        max_output_bytes=max_out,
                        max_memory_bytes=mem_bytes,
                        on_progress=prog if show_prog else None,
                    )
                finally:
                    prog.finish()
                if not quiet:
                    st = est.stats
                    if st is not None:
                        mbps = (st.original_size / 1048576.0) / (st.elapsed_ms / 1000.0) if st.elapsed_ms > 0.0 else 0.0
                        print(
                            f"Extracted {est.files} files, {est.dirs} dirs into {dest} "
                            f"({st.compressed_size} -> {st.original_size} bytes in {st.elapsed_ms:.1f} ms, "
                            f"{mbps:.2f} MB/s, T={st.threads_used}, XXH64=0x{st.stream_xxh64:016X} OK)"
                        )
                    else:
                        print(f"Extracted {est.files} files, {est.dirs} dirs into {dest}")
                return 0

            use_stdout = out_path == "-"
            prog = _CliProgress("decompress", show_prog)
            try:
                if not use_stdin and not use_stdout:
                    with _atomic_output_path(out_path) as tmp_out:
                        st = minbit.decompress_file(
                            in_path,
                            tmp_out,
                            threads=threads_d,
                            max_output_bytes=max_out,
                            max_memory_bytes=mem_bytes,
                            on_progress=prog if show_prog else None,
                        )
                else:
                    with ExitStack() as stack:
                        in_f = sys.stdin.buffer if use_stdin else stack.enter_context(builtins.open(in_path, "rb"))
                        if use_stdout:
                            out_f = sys.stdout.buffer
                        else:
                            tmp_out = stack.enter_context(_atomic_output_path(out_path))
                            out_f = stack.enter_context(builtins.open(tmp_out, "wb"))
                        st = minbit.decompress_stream(
                            in_f,
                            out_f,
                            threads=threads_d,
                            max_output_bytes=max_out,
                            max_memory_bytes=mem_bytes,
                            on_progress=prog if show_prog else None,
                        )
                        out_f.flush()
            finally:
                prog.finish()
            if not quiet:
                log = sys.stderr if use_stdout else sys.stdout
                mbps = (st.original_size / 1048576.0) / (st.elapsed_ms / 1000.0) if st.elapsed_ms > 0.0 else 0.0
                tail = f" -> {out_path}" if auto_derived else ""
                print(
                    f"Decompressed {st.compressed_size} -> {st.original_size} bytes in {st.elapsed_ms:.1f} ms "
                    f"({mbps:.2f} MB/s, blocks={st.num_blocks}, T={st.threads_used}, "
                    f"XXH64=0x{st.stream_xxh64:016X} OK){tail}",
                    file=log,
                )
            return 0

        if cmd in ("ls", "list"):
            if len(pos) != 1:
                _print_usage()
                return 1
            idx_info = minbit.read_seek_index(pos[0])
            if json_out:
                entries_json = []
                for e in idx_info.entries:
                    item: dict[str, object] = {
                        "path": e.path,
                        "type": e.type,
                        "size": e.size,
                        "mode": e.mode,
                        "offset": e.offset,
                    }
                    if e.link_target:
                        item["link_target"] = e.link_target
                    entries_json.append(item)
                print(
                    json.dumps(
                        {
                            "archive": pos[0],
                            "format_version": idx_info.format_version,
                            "level": idx_info.level,
                            "blocks": idx_info.num_blocks,
                            "total_raw_bytes": idx_info.total_raw_bytes,
                            "stream_xxh64": f"0x{idx_info.stream_xxh64:016X}",
                            "has_tar_index": idx_info.has_tar_index,
                            "entries": entries_json,
                        },
                        separators=(",", ":"),
                    )
                )
            elif idx_info.has_tar_index:
                n_files = n_dirs = n_links = 0
                for e in idx_info.entries:
                    tc = "d" if e.type == "dir" else ("l" if e.type == "symlink" else "-")
                    if tc == "d":
                        n_dirs += 1
                    elif tc == "l":
                        n_links += 1
                    else:
                        n_files += 1
                    suffix = f" -> {e.link_target}" if e.type == "symlink" and e.link_target else ""
                    print(f"{tc}{e.mode & 0o7777:04o} {e.size:12d}  {e.path}{suffix}")
                if not quiet:
                    print(
                        f"{len(idx_info.entries)} entries ({n_files} files, {n_dirs} dirs, {n_links} symlinks), "
                        f"{idx_info.total_raw_bytes} bytes across {idx_info.num_blocks} blocks (L{idx_info.level})"
                    )
            else:
                print(
                    f"{pos[0]}: seekable .mbit v{idx_info.format_version} (L{idx_info.level}, "
                    f"{idx_info.num_blocks} blocks, {idx_info.total_raw_bytes} raw bytes, "
                    f"XXH64=0x{idx_info.stream_xxh64:016X})"
                )
            return 0

        if cmd in ("x", "extract"):
            if len(pos) != 2:
                _print_usage()
                return 1
            arc_path, member_req = pos[0], pos[1]
            t0 = time.monotonic()
            if explicit_out == "-":
                data = minbit.extract_member(
                    arc_path,
                    member_req,
                    threads=threads_d,
                    max_output_bytes=max_out,
                    max_memory_bytes=mem_bytes,
                )
                assert isinstance(data, bytes)
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
                if not quiet:
                    ms = (time.monotonic() - t0) * 1000.0
                    print(f"Extracted {member_req} ({len(data)} bytes in {ms:.1f} ms)", file=sys.stderr)
            else:
                if explicit_out:
                    _check_no_overwrite(explicit_out, force)
                    with _atomic_output_path(explicit_out) as tmp_out:
                        minbit.extract_member(
                            arc_path,
                            member_req,
                            dst_path=tmp_out,
                            force=True,
                            threads=threads_d,
                            max_output_bytes=max_out,
                            max_memory_bytes=mem_bytes,
                        )
                    dst_final = explicit_out
                else:
                    dest = out_dir or "."
                    res_path = minbit.extract_member(
                        arc_path,
                        member_req,
                        out_dir=dest,
                        force=force,
                        threads=threads_d,
                        max_output_bytes=max_out,
                        max_memory_bytes=mem_bytes,
                    )
                    dst_final = str(res_path)
                if not quiet:
                    ms = (time.monotonic() - t0) * 1000.0
                    sz = os.path.getsize(dst_final)
                    print(f"Extracted {member_req} ({sz} bytes in {ms:.1f} ms) -> {dst_final}")
            return 0

        if cmd in ("t", "test"):
            if len(pos) > 1:
                _print_usage()
                return 1
            in_path = pos[0] if len(pos) == 1 else "-"
            prog = _CliProgress("verify", show_prog)
            try:
                if in_path == "-":
                    st = minbit.decompress_stream(
                        sys.stdin.buffer,
                        _NullWriter(),  # type: ignore[arg-type]
                        threads=threads_d,
                        max_output_bytes=max_out,
                        max_memory_bytes=mem_bytes,
                        on_progress=prog if show_prog else None,
                    )
                else:
                    st = minbit.verify_file(
                        in_path,
                        threads=threads_d,
                        max_output_bytes=max_out,
                        max_memory_bytes=mem_bytes,
                        on_progress=prog if show_prog else None,
                    )
            finally:
                prog.finish()
            if not quiet:
                print(
                    f"OK: {in_path} ({st.compressed_size} -> {st.original_size} bytes, "
                    f"{st.num_blocks} blocks, {st.elapsed_ms:.1f} ms, XXH64=0x{st.stream_xxh64:016X})"
                )
            return 0

        if cmd == "bench":
            if len(pos) != 1:
                _print_usage()
                return 1
            comp_buf = io.BytesIO()
            with builtins.open(pos[0], "rb") as fin:
                cst = minbit.compress_stream(
                    fin,
                    comp_buf,
                    level=level,
                    threads=threads_c,
                    block_size=bsz,
                    auto_transform=auto_transform,
                    allow_raw_fallback=allow_raw_fallback,
                    max_memory_bytes=mem_bytes,
                )
            comp_buf.seek(0)
            dst = minbit.decompress_stream(
                comp_buf,
                _NullWriter(),  # type: ignore[arg-type]
                threads=threads_c,
                max_memory_bytes=mem_bytes,
            )
            if dst.original_size != cst.original_size or dst.stream_xxh64 != cst.stream_xxh64:
                raise minbit.MinBitCorruptError(-3, "FATAL: Round-trip XXH64 verification FAILED!")

            if json_out:
                print(
                    json.dumps(
                        {
                            "file": pos[0],
                            "level": level,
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
                    f"{pos[0]}: {cst.original_size} -> {cst.compressed_size} B "
                    f"({100.0 * cst.ratio:.2f}%, {cst.bits_per_byte:.4f} bpb) | "
                    f"enc {cst.elapsed_ms:.1f} ms ({enc_mbps:.2f} MB/s) | "
                    f"dec {dst.elapsed_ms:.1f} ms ({dec_mbps:.2f} MB/s) | "
                    f"B={cst.num_blocks} T={cst.threads_used} | {cst.transform} | OK"
                )
            return 0
    except (minbit.MinBitError, OSError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    _print_usage()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
