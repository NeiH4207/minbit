"""Comprehensive test suite for the MinBit Python bindings."""

from __future__ import annotations

import concurrent.futures
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import minbit

ROOT = Path(__file__).resolve().parents[2]


def _find_cli_bin() -> Path:
    env_bin = os.environ.get("MINBIT_BIN")
    if env_bin:
        return Path(env_bin)
    for rel in ("build/minbit", "build/minbit.exe", "build/Release/minbit.exe", "build/Debug/minbit.exe"):
        cand = ROOT / rel
        if cand.is_file():
            return cand
    return ROOT / "build" / "minbit"


CLI_BIN = _find_cli_bin()


class _ChunkedReader:
    """Simulates a fragmented network/pipe stream returning small arbitrary chunks."""

    def __init__(self, data: bytes, chunk_size: int = 97, fail_at: int | None = None) -> None:
        self._data = data
        self._pos = 0
        self._chunk = chunk_size
        self._fail_at = fail_at

    def read(self, n: int = -1) -> bytes:
        if self._fail_at is not None and self._pos >= self._fail_at:
            raise BrokenPipeError("simulated stream read failure")
        if self._pos >= len(self._data):
            return b""
        take = self._chunk if n < 0 else min(n, self._chunk)
        out = self._data[self._pos : self._pos + take]
        self._pos += len(out)
        return out


class _FailingWriter:
    def __init__(self, fail_after: int) -> None:
        self._written = 0
        self._fail_after = fail_after

    def write(self, b: bytes) -> int:
        if self._written >= self._fail_after:
            raise OSError("simulated disk full")
        self._written += len(b)
        return len(b)


class TestMinBitPythonAPI(unittest.TestCase):
    def test_metadata(self) -> None:
        self.assertEqual(minbit.version(), "4.0.1")
        self.assertEqual(minbit.format_version(), 4)
        self.assertTrue(len(minbit.simd_backend()) > 0)
        self.assertTrue(os.path.isfile(minbit.library_path()))
        self.assertGreater(minbit.compress_bound(1024), 1024)
        self.assertGreaterEqual(minbit.system_ram_bytes(), 64 * 1024 * 1024)
        self.assertEqual(minbit.safe_threads(8, level=4, max_memory_bytes=1500 * 1024 * 1024), 1)
        self.assertEqual(minbit.safe_threads(8, level=4, max_memory_bytes=2000 * 1024 * 1024), 2)

    def test_buffer_edge_cases_and_types(self) -> None:
        samples = [
            b"",
            b"\x00",
            b"\xff",
            b"Xin chao the gioi! \x00 embedded nulls \x00\x00 UTF-8 Tieng Viet",
            bytes(range(256)) * 20,
            os.urandom(32768),  # Incompressible -> RAW fallback
        ]
        for raw in samples:
            for lvl in (0, 2):
                comp = minbit.compress(raw, level=lvl, threads=1)
                hdr = minbit.inspect_header(comp)
                self.assertEqual(hdr.format_version, 4)
                self.assertEqual(hdr.level, lvl)
                self.assertEqual(minbit.decompress(comp), raw)

        # bytearray and non-contiguous memoryview slice support
        ba = bytearray(b"MinBit bytearray test! " * 500)
        c_ba = minbit.compress(ba, level=0)
        self.assertEqual(minbit.decompress(bytearray(c_ba)), bytes(ba))

        mv_slice = memoryview(ba)[::2]
        c_mv = minbit.compress(mv_slice, level=0)
        self.assertEqual(minbit.decompress(c_mv), mv_slice.tobytes())

    def test_levels_and_thread_determinism(self) -> None:
        raw = ("MinBit Python determinism check: line #%05d\n" * 4000).encode("utf-8")
        # All 5 levels (0..4) round-trip cleanly (L4 uses compact slice for fast CI)
        for lvl in (0, 1, 2, 3, 4):
            sub = raw[:4096] if lvl == 4 else raw[:25000]
            comp = minbit.compress(sub, level=lvl, threads=1)
            self.assertEqual(minbit.inspect_header(comp).level, lvl)
            self.assertLess(len(comp), len(sub) // 6)
            self.assertEqual(minbit.decompress(comp, threads=1), sub)

        # T=1 vs T=4 bit-exact identical archive for fixed block_size
        c1 = minbit.compress(raw, level=0, threads=1, block_size=32768)
        c4 = minbit.compress(raw, level=0, threads=4, block_size=32768)
        self.assertEqual(c1, c4)
        self.assertEqual(minbit.decompress(c4, threads=1), raw)
        self.assertEqual(minbit.decompress(c1, threads=4), raw)

    def test_security_guards_and_errors(self) -> None:
        raw = b"A" * 200_000
        comp = minbit.compress(raw, level=0, threads=2, block_size=32768)

        # Anti-zip-bomb limit
        with self.assertRaises(minbit.MinBitLimitError):
            minbit.decompress(comp, max_output_bytes=1024)

        # Header corruption
        bad_hdr = bytearray(comp)
        bad_hdr[5] ^= 0x01
        with self.assertRaises(minbit.MinBitCorruptError):
            minbit.inspect_header(bad_hdr)
        with self.assertRaises(minbit.MinBitCorruptError):
            minbit.decompress(bad_hdr)

        # Payload bit-flip
        bad_body = bytearray(comp)
        bad_body[len(bad_body) // 2] ^= 0x80
        with self.assertRaises(minbit.MinBitCorruptError):
            minbit.decompress(bad_body)

        # Trailing garbage rejection vs allowance
        with_trail = comp + b"\x99"
        with self.assertRaises(minbit.MinBitCorruptError):
            minbit.decompress(with_trail, reject_trailing_bytes=True)
        self.assertEqual(minbit.decompress(with_trail, reject_trailing_bytes=False), raw)

        # Invalid option arguments
        with self.assertRaises(minbit.MinBitInvalidArgError):
            minbit.compress(b"abc", level=9)
        with self.assertRaises(minbit.MinBitInvalidArgError):
            minbit.decompress(comp, max_output_bytes=-1)

    def test_file_api_and_cli_cross_compat(self) -> None:
        raw = (b"Cross-compatibility between CLI, C11 lib, and Python!\n" * 3000)
        with tempfile.TemporaryDirectory() as td:
            p_raw = Path(td) / "in.bin"
            p_py_arc = Path(td) / "py.mbit"
            p_cli_arc = Path(td) / "cli.mbit"
            p_out = Path(td) / "out.bin"
            p_raw.write_bytes(raw)

            cst = minbit.compress_file(p_raw, p_py_arc, level=0, threads=2, block_size=32768)
            self.assertEqual(cst.original_size, len(raw))
            self.assertLess(cst.ratio, 0.05)

            vst = minbit.verify_file(p_py_arc)
            self.assertEqual(vst.stream_xxh64, cst.stream_xxh64)

            dst = minbit.decompress_file(p_py_arc, p_out)
            self.assertEqual(dst.original_size, len(raw))
            self.assertEqual(p_out.read_bytes(), raw)

            # Missing file -> MinBitIOError
            with self.assertRaises(minbit.MinBitIOError):
                minbit.verify_file(Path(td) / "does_not_exist.mbit")

            # Bit-for-bit exact compatibility with CLI binary!
            if CLI_BIN.is_file():
                subprocess.run(
                    [str(CLI_BIN), "c", "-0", "-T2", "--block-kb", "32", "-q", str(p_raw), str(p_cli_arc)],
                    check=True,
                )
                self.assertEqual(p_py_arc.read_bytes(), p_cli_arc.read_bytes())
                self.assertEqual(minbit.decompress(p_cli_arc.read_bytes()), raw)

    def test_callback_stream_api_and_exception_propagation(self) -> None:
        raw = bytes(((i * 13) ^ (i >> 4)) & 0x7F for i in range(150_000))
        arc_io = io.BytesIO()
        cst = minbit.compress_stream(
            _ChunkedReader(raw, chunk_size=97),
            arc_io,
            level=0,
            threads=2,
            block_size=32768,
        )
        self.assertEqual(cst.original_size, len(raw))
        self.assertEqual(cst.num_blocks, 5)

        out_io = io.BytesIO()
        dst = minbit.decompress_stream(
            _ChunkedReader(arc_io.getvalue(), chunk_size=131),
            out_io,
            threads=2,
        )
        self.assertEqual(dst.stream_xxh64, cst.stream_xxh64)
        self.assertEqual(out_io.getvalue(), raw)

        # Verify Python callback exceptions propagate faithfully!
        with self.assertRaises(BrokenPipeError):
            minbit.compress_stream(
                _ChunkedReader(raw, chunk_size=1024, fail_at=8192),
                io.BytesIO(),
                level=0,
                threads=1,
            )
        with self.assertRaises(OSError):
            minbit.decompress_stream(
                io.BytesIO(arc_io.getvalue()),
                _FailingWriter(fail_after=1024),
                threads=1,
            )

    def test_python_concurrent_thread_safety(self) -> None:
        # Exercise GIL release + thread-local error isolation across 8 Python threads
        def worker(idx: int) -> bool:
            payload = (f"Thread-{idx} payload data! " * 800).encode("utf-8")
            comp = minbit.compress(payload, level=0, threads=1)
            # Trigger an isolated error on odd threads to confirm thread-local error safety
            if idx % 2 == 1:
                try:
                    minbit.decompress(comp, max_output_bytes=16)
                    return False
                except minbit.MinBitLimitError:
                    pass
            return minbit.decompress(comp, threads=1) == payload

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(worker, range(16)))
        self.assertTrue(all(results))

    def test_minbit_open_binary_text_and_edge_cases(self) -> None:
        payload = (b"MinBit streaming file open() test line!\n" * 4500)  # ~180 KB -> multi-block
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "stream.mbit"

            # 1. Binary write & chunked binary read
            with minbit.open(p, "wb", level=0, threads=2, block_size=32768) as wf:
                for off in range(0, len(payload), 1333):
                    wf.write(payload[off : off + 1333])
            self.assertEqual(minbit.verify_file(p).original_size, len(payload))

            chunks = []
            with minbit.open(p, "rb", threads=2) as rf:
                while True:
                    c = rf.read(4099)
                    if not c:
                        break
                    chunks.append(c)
            self.assertEqual(b"".join(chunks), payload)

            # 2. Early close must exit promptly without deadlock or error
            with minbit.open(p, "rb", threads=2) as rf:
                head = rf.read(32)
            self.assertEqual(head, payload[:32])

            # 3. Exclusive creation ("xb") fails on existing file
            with self.assertRaises(FileExistsError):
                minbit.open(p, "xb")

            # 4. UTF-8 text mode ("wt" / "rt") with Vietnamese Unicode & line iteration
            lines = [f"Dòng #{i}: Nén không mất dữ liệu MinBit v3.2.0 🚀\n" for i in range(600)]
            tp = Path(td) / "vi.txt.mbit"
            with minbit.open(tp, "wt", level=0, threads=2, encoding="utf-8") as tf:
                tf.writelines(lines)
            with minbit.open(tp, "rt", threads=2, encoding="utf-8") as tf:
                read_lines = list(tf)
            self.assertEqual(read_lines, lines)

            # 5. Wrapping an existing in-memory file object leaves it open on close()
            mem = io.BytesIO()
            with minbit.open(mem, "wb", level=0, threads=1) as wf:
                wf.write(b"in-memory fileobj test!" * 200)
            self.assertFalse(mem.closed)
            mem.seek(0)
            with minbit.open(mem, "rb", threads=1) as rf:
                self.assertEqual(rf.read(), b"in-memory fileobj test!" * 200)
            self.assertFalse(mem.closed)

            # 6. Anti-zip-bomb limit & corrupt archive error propagation
            with self.assertRaises(minbit.MinBitLimitError):
                with minbit.open(p, "rb", max_output_bytes=1024) as rf:
                    rf.read()

            bad_p = Path(td) / "corrupt.mbit"
            raw_arc = bytearray(p.read_bytes())
            raw_arc[len(raw_arc) // 2] ^= 0xFF
            bad_p.write_bytes(raw_arc)
            with self.assertRaises(minbit.MinBitCorruptError):
                with minbit.open(bad_p, "rb") as rf:
                    rf.read()

            # 7. Invalid arguments validated before touching disk
            untouched = Path(td) / "should_not_exist.mbit"
            with self.assertRaises(minbit.MinBitInvalidArgError):
                minbit.open(untouched, "wb", level=9)
            self.assertFalse(untouched.exists())
            with self.assertRaises(ValueError):
                minbit.open(p, "rb", encoding="utf-8")
            with self.assertRaises(ValueError):
                minbit.open(p, "ab")

    def test_python_cli_module_and_pipes(self) -> None:
        env = os.environ.copy()
        py_src = str(ROOT / "python")
        env["PYTHONPATH"] = py_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["MINBIT_LIB_PATH"] = minbit.library_path()

        ver = subprocess.run(
            [sys.executable, "-m", "minbit", "--version"],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        self.assertIn("4.0.1", ver.stdout)

        # Full binary stdin -> stdout pipe round-trip using -0 shorthand flag
        raw = (b"Python CLI pipe streaming test payload 0123456789\n" * 2000)
        enc = subprocess.run(
            [sys.executable, "-m", "minbit", "c", "-0", "-T2", "--block-kb", "32", "--mem-mb", "512", "-", "-"],
            input=raw,
            capture_output=True,
            check=True,
            env=env,
        )
        # Summary goes to stderr, stdout is pure binary .mbit stream
        self.assertIn(b"Compressed", enc.stderr)
        self.assertEqual(enc.stdout[:4], b"MBIT")

        ver_pipe = subprocess.run(
            [sys.executable, "-m", "minbit", "t", "-"],
            input=enc.stdout,
            capture_output=True,
            check=True,
            env=env,
        )
        self.assertIn(b"OK: -", ver_pipe.stdout)

        dec = subprocess.run(
            [sys.executable, "-m", "minbit", "d", "-q", "-", "-"],
            input=enc.stdout,
            capture_output=True,
            check=True,
            env=env,
        )
        self.assertEqual(dec.stderr, b"")
        self.assertEqual(dec.stdout, raw)

        # Strict CLI parity: default `minbit c src dst` (no flags) MUST match C++ CLI bit-for-bit,
        # and `minbit bench --json` works cleanly!
        with tempfile.TemporaryDirectory() as td:
            p_in = Path(td) / "sample.txt"
            p_py = Path(td) / "py_default.mbit"
            p_cpp = Path(td) / "cpp_default.mbit"
            p_in.write_bytes(raw[:40_000])

            subprocess.run(
                [sys.executable, "-m", "minbit", "c", "-q", str(p_in), str(p_py)],
                check=True,
                env=env,
            )
            if CLI_BIN.is_file():
                subprocess.run(
                    [str(CLI_BIN), "c", "-q", str(p_in), str(p_cpp)],
                    check=True,
                )
                self.assertEqual(p_py.read_bytes(), p_cpp.read_bytes())

            bench = subprocess.run(
                [sys.executable, "-m", "minbit", "bench", "-0", "--json", str(p_in)],
                capture_output=True,
                text=True,
                check=True,
                env=env,
            )
            j = json.loads(bench.stdout)
            self.assertTrue(j["verified"])
            self.assertEqual(j["orig_bytes"], 40_000)
            self.assertLess(j["comp_bytes"], 40_000)

    def test_v33_progress_callbacks_and_memory_caps(self) -> None:
        raw = (b"MinBit v3.3.0 progress callback & RAM cap verification!\n" * 3500)
        with tempfile.TemporaryDirectory() as td:
            p_raw = Path(td) / "in.bin"
            p_arc = Path(td) / "out.mbit"
            p_dec = Path(td) / "dec.bin"
            p_raw.write_bytes(raw)

            enc_events: list[tuple[int, int]] = []
            minbit.compress_file(
                p_raw,
                p_arc,
                level=0,
                threads=4,
                block_size=32768,
                max_memory_bytes=512 * 1024 * 1024,
                on_progress=lambda done, tot: enc_events.append((done, tot)),
            )
            self.assertGreaterEqual(len(enc_events), 1)
            self.assertEqual(enc_events[-1][0], len(raw))
            self.assertEqual(enc_events[-1][1], len(raw))
            for i in range(1, len(enc_events)):
                self.assertGreaterEqual(enc_events[i][0], enc_events[i - 1][0])

            dec_events: list[tuple[int, int]] = []
            minbit.decompress_file(
                p_arc,
                p_dec,
                threads=4,
                max_memory_bytes=512 * 1024 * 1024,
                on_progress=lambda done, tot: dec_events.append((done, tot)),
            )
            self.assertGreaterEqual(len(dec_events), 1)
            self.assertEqual(dec_events[-1][0], len(raw))
            self.assertEqual(p_dec.read_bytes(), raw)

            # Progress callback works through minbit.open() too
            open_events: list[int] = []
            p_open = Path(td) / "open.mbit"
            with minbit.open(
                p_open,
                "wb",
                level=0,
                threads=2,
                block_size=32768,
                max_memory_bytes=256 * 1024 * 1024,
                on_progress=lambda d, _t: open_events.append(d),
            ) as wf:
                wf.write(raw)
            self.assertGreaterEqual(len(open_events), 1)
            self.assertEqual(open_events[-1], len(raw))

    def test_v34_shorthand_and_tar_dir_archives(self) -> None:
        env = os.environ.copy()
        py_src = str(ROOT / "python")
        env["PYTHONPATH"] = py_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["MINBIT_LIB_PATH"] = minbit.library_path()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Single-file shorthand + overwrite guard
            note = root / "report.txt"
            note_body = b"MinBit v3.4.0 single-file shorthand payload!\n" * 200
            note.write_bytes(note_body)

            subprocess.run([sys.executable, "-m", "minbit", "-0", "-q", str(note)], check=True, env=env)
            note_arc = root / "report.txt.mbit"
            self.assertTrue(note_arc.is_file())
            self.assertTrue(note.is_file())  # original kept!

            # Second run without -f MUST refuse overwrite
            r_dup = subprocess.run([sys.executable, "-m", "minbit", "-0", str(note)], capture_output=True, env=env)
            self.assertNotEqual(r_dup.returncode, 0)
            subprocess.run([sys.executable, "-m", "minbit", "-0", "-f", "-q", str(note)], check=True, env=env)

            # Decompress shorthand strips .mbit back to report.txt
            note.unlink()
            subprocess.run([sys.executable, "-m", "minbit", "-q", str(note_arc)], check=True, env=env)
            self.assertEqual(note.read_bytes(), note_body)

            # 2. Directory -> .tar.mbit streaming API & CLI (incl. PAX long >100B & UTF-8 names)
            ds = root / "my_dataset"
            (ds / "empty_dir").mkdir(parents=True)
            (ds / "sub").mkdir(parents=True)
            long_name = "long_" + ("x" * 105) + ".txt"
            utf8_name = "tài_liệu_tiếng_việt.txt"
            (ds / "a.txt").write_bytes(b"Alpha text " * 400)
            (ds / "empty.bin").write_bytes(b"")
            (ds / "sub" / long_name).write_bytes(b"PAX long path data!\n" * 200)
            (ds / "sub" / utf8_name).write_text("Xin chào MinBit v3.4.0!\n", encoding="utf-8")

            py_tar_arc = root / "py_ds.tar.mbit"
            cst = minbit.compress_dir(ds, py_tar_arc, level=0, threads=1)
            self.assertGreater(cst.original_size, 4096)

            out_py = root / "out_py"
            est = minbit.extract_dir(py_tar_arc, out_py)
            self.assertEqual(est.files, 4)
            self.assertTrue((out_py / "my_dataset" / "empty_dir").is_dir())
            self.assertEqual((out_py / "my_dataset" / "sub" / long_name).read_bytes(), b"PAX long path data!\n" * 200)
            self.assertEqual(
                (out_py / "my_dataset" / "sub" / utf8_name).read_text(encoding="utf-8"),
                "Xin chào MinBit v3.4.0!\n",
            )

            # Overwrite guard without force=True
            with self.assertRaises(FileExistsError):
                minbit.extract_dir(py_tar_arc, out_py, force=False)
            minbit.extract_dir(py_tar_arc, out_py, force=True)

            # 3. CLI shorthand directory round-trip + C++ <-> Python cross-compatibility!
            subprocess.run([sys.executable, "-m", "minbit", "-0", "-q", str(ds)], check=True, env=env)
            auto_tar = root / "my_dataset.tar.mbit"
            self.assertTrue(auto_tar.is_file())
            self.assertEqual(auto_tar.read_bytes(), py_tar_arc.read_bytes())

            out_cli = root / "out_cli"
            subprocess.run(
                [sys.executable, "-m", "minbit", "-q", str(auto_tar), "-C", str(out_cli)],
                check=True,
                env=env,
            )
            self.assertEqual((out_cli / "my_dataset" / "a.txt").read_bytes(), b"Alpha text " * 400)

            if CLI_BIN.is_file():
                cpp_tar = root / "cpp_ds.tar.mbit"
                subprocess.run([str(CLI_BIN), "c", "-0", "-q", str(ds), str(cpp_tar)], check=True)
                # Python extracts C++-created .tar.mbit AND C++ extracts Python-created .tar.mbit!
                out_from_cpp = root / "out_from_cpp"
                minbit.extract_dir(cpp_tar, out_from_cpp)
                self.assertEqual((out_from_cpp / "my_dataset" / "a.txt").read_bytes(), b"Alpha text " * 400)
                self.assertEqual(
                    (out_from_cpp / "my_dataset" / "sub" / long_name).read_bytes(),
                    b"PAX long path data!\n" * 200,
                )

                out_from_py = root / "out_from_py"
                subprocess.run([str(CLI_BIN), "-q", str(py_tar_arc), "-C", str(out_from_py)], check=True)
                self.assertEqual((out_from_py / "my_dataset" / "a.txt").read_bytes(), b"Alpha text " * 400)
                self.assertEqual(
                    (out_from_py / "my_dataset" / "sub" / utf8_name).read_text(encoding="utf-8"),
                    "Xin chào MinBit v3.4.0!\n",
                )

            # 4. Adversarial Zip-Slip TAR inside .tar.mbit MUST be rejected!
            from minbit._tar import _make_ustar_header

            evil_hdr = _make_ustar_header("../escaped.txt", 0o644, 4, 0, b"0")
            evil_tar = evil_hdr + b"evil" + (b"\x00" * (508 + 1024))
            evil_arc = root / "evil.tar.mbit"
            evil_arc.write_bytes(minbit.compress(evil_tar, level=0))
            with self.assertRaises(ValueError):
                minbit.extract_dir(evil_arc, root / "jail", force=True)
            self.assertFalse((root / "escaped.txt").exists())

    def test_v35_security_and_atomic_output(self) -> None:
        import struct
        import time

        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "python")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Atomic output write: corrupt .mbit MUST NOT leave partial dst or .minbit.tmp.* behind!
            bad_arc = root / "corrupt.mbit"
            bad_arc.write_bytes(minbit.compress(b"hello atomic test " * 200, level=0)[:-8])

            py_dst = root / "py_out.bin"
            r_py = subprocess.run(
                [sys.executable, "-m", "minbit", "d", "-q", str(bad_arc), str(py_dst)],
                env=env,
                capture_output=True,
            )
            self.assertNotEqual(r_py.returncode, 0)
            self.assertFalse(py_dst.exists())
            self.assertEqual(list(root.glob("*.minbit.tmp.*")), [])

            if CLI_BIN.is_file():
                cpp_dst = root / "cpp_out.bin"
                r_cpp = subprocess.run(
                    [str(CLI_BIN), "d", "-q", str(bad_arc), str(cpp_dst)],
                    capture_output=True,
                )
                self.assertNotEqual(r_cpp.returncode, 0)
                self.assertFalse(cpp_dst.exists())
                self.assertEqual(list(root.glob("*.minbit.tmp.*")), [])

            # 2. TAR max_entries (anti-inode-bomb) and max_depth (anti-depth-bomb)
            ds = root / "many_files"
            (ds / "a" / "b" / "c" / "d" / "e").mkdir(parents=True)
            for i in range(6):
                (ds / f"f{i}.txt").write_bytes(f"file {i}\n".encode())
            (ds / "a" / "b" / "c" / "d" / "e" / "deep.txt").write_bytes(b"deep")
            arc = root / "many.tar.mbit"
            minbit.compress_dir(ds, arc, level=0, threads=1)

            with self.assertRaises(ValueError):
                minbit.extract_dir(arc, root / "lim_entries", max_entries=3)
            with self.assertRaises(ValueError):
                minbit.extract_dir(arc, root / "lim_depth", max_depth=3)

            # 3. Anti-CPU-bomb through Python API (forged 4-byte -> 64 MiB block aborts in <1s)
            hdr10 = b"MBIT" + bytes([3, 2]) + struct.pack("<I", 64 * 1024 * 1024)
            # CRC-16/CCITT
            crc = 0xFFFF
            for b in hdr10:
                crc ^= b << 8
                for _ in range(8):
                    crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
            bomb = hdr10 + struct.pack("<H", crc) + bytes([0]) + struct.pack("<III", 64 * 1024 * 1024, 4, 0xDEADBEEF) + b"\xde\xad\xbe\xef"
            t0 = time.monotonic()
            with self.assertRaises(minbit.MinBitCorruptError):
                minbit.decompress(bomb, threads=1)
            self.assertLess(time.monotonic() - t0, 1.0)

    def test_v4_seekable_ls_and_partial_extract(self) -> None:
        env = os.environ.copy()
        py_src = str(ROOT / "python")
        env["PYTHONPATH"] = py_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["MINBIT_LIB_PATH"] = minbit.library_path()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proj = root / "myproj"
            (proj / "docs").mkdir(parents=True)
            (proj / "code").mkdir(parents=True)
            a_bytes = (b"Alpha prose paragraph for MinBit v4 seekable TAR index!\n" * 1200)
            b_bytes = (b"int main() { return 42; }\n" * 2000)
            c_bytes = b"Single quick readme extracted via random access!\n"
            (proj / "docs" / "alpha.txt").write_bytes(a_bytes)
            (proj / "code" / "main.c").write_bytes(b_bytes)
            (proj / "README.md").write_bytes(c_bytes)
            (proj / "zero.bin").write_bytes(b"")

            arc_py = root / "myproj_py.tar.mbit"
            st = minbit.compress_dir(proj, arc_py, level=0, threads=2, block_size=32768)
            self.assertGreaterEqual(st.num_blocks, 3)

            # Bit-for-bit parity with C++ CLI directory compression!
            if CLI_BIN.is_file():
                arc_cpp = root / "myproj_cpp.tar.mbit"
                subprocess.run(
                    [str(CLI_BIN), "c", "-0", "-T2", "--block-kb", "32", "-q", str(proj), str(arc_cpp)],
                    check=True,
                )
                self.assertEqual(arc_py.read_bytes(), arc_cpp.read_bytes())

            # Instant < 1 ms Python list_dir() & read_seek_index()
            idx = minbit.read_seek_index(arc_py)
            self.assertTrue(idx.has_tar_index)
            self.assertEqual(idx.num_blocks, st.num_blocks)
            members = minbit.list_dir(arc_py)
            paths = {m.path for m in members}
            self.assertIn("myproj/README.md", paths)
            self.assertIn("myproj/docs/alpha.txt", paths)
            self.assertIn("myproj/code/main.c", paths)
            self.assertIn("myproj/zero.bin", paths)

            # Random-access in-memory extract_member() (both full path and unique relative path)
            self.assertEqual(minbit.extract_member(arc_py, "myproj/README.md"), c_bytes)
            self.assertEqual(minbit.extract_member(arc_py, "docs/alpha.txt"), a_bytes)
            self.assertEqual(minbit.extract_member(arc_py, "myproj/code/main.c"), b_bytes)
            self.assertEqual(minbit.extract_member(arc_py, "myproj/zero.bin"), b"")

            # Random-access extract_member() to file + overwrite guard
            out_readme = root / "extracted_readme.md"
            p_res = minbit.extract_member(arc_py, "myproj/README.md", dst_path=out_readme)
            self.assertEqual(p_res, out_readme)
            self.assertEqual(out_readme.read_bytes(), c_bytes)
            with self.assertRaises(FileExistsError):
                minbit.extract_member(arc_py, "myproj/README.md", dst_path=out_readme)

            # CLI `ls --json` and `x` parity between Python CLI and C++ CLI
            ls_py = subprocess.run(
                [sys.executable, "-m", "minbit", "ls", "--json", str(arc_py)],
                capture_output=True, text=True, check=True, env=env,
            )
            j_py = json.loads(ls_py.stdout)
            self.assertTrue(j_py["has_tar_index"])
            self.assertEqual(j_py["blocks"], st.num_blocks)

            x_py_out = root / "x_py.txt"
            subprocess.run(
                [sys.executable, "-m", "minbit", "x", "-q", str(arc_py), "docs/alpha.txt", "-o", str(x_py_out)],
                check=True, env=env,
            )
            self.assertEqual(x_py_out.read_bytes(), a_bytes)

            if CLI_BIN.is_file():
                ls_cpp = subprocess.run(
                    [str(CLI_BIN), "ls", "--json", str(arc_py)],
                    capture_output=True, text=True, check=True,
                )
                j_cpp = json.loads(ls_cpp.stdout)
                self.assertEqual(j_cpp["entries"], j_py["entries"])

                x_cpp_out = root / "x_cpp.txt"
                subprocess.run(
                    [str(CLI_BIN), "x", "-q", str(arc_py), "code/main.c", "-o", str(x_cpp_out)],
                    check=True,
                )
                self.assertEqual(x_cpp_out.read_bytes(), b_bytes)


if __name__ == "__main__":
    unittest.main()
