"""Comprehensive test suite for the MinBit Python bindings."""

from __future__ import annotations

import concurrent.futures
import io
import os
import subprocess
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
        self.assertEqual(minbit.version(), "3.1.0")
        self.assertEqual(minbit.format_version(), 3)
        self.assertTrue(len(minbit.simd_backend()) > 0)
        self.assertTrue(os.path.isfile(minbit.library_path()))
        self.assertGreater(minbit.compress_bound(1024), 1024)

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
                self.assertEqual(hdr.format_version, 3)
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


if __name__ == "__main__":
    unittest.main()
