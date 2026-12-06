"""MinBit — Cross-Platform Minimum-Bit Lossless Compression Library (Format v3).

Zero-dependency Python wrapper around the native C11 ``libminbit`` shared library.
Archives compressed via Python are 100% bit-for-bit identical to archives produced
by the ``minbit`` CLI and C library across macOS (ARM64/x86-64), Linux, and Windows.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional, Union

__all__ = [
    "__version__",
    "MINBIT_FORMAT_VERSION",
    "MINBIT_MAX_LEVEL",
    "MINBIT_MIN_BLOCK_SIZE",
    "MINBIT_MAX_BLOCK_SIZE",
    "MinBitError",
    "MinBitInvalidArgError",
    "MinBitCorruptError",
    "MinBitLimitError",
    "MinBitIOError",
    "Stats",
    "HeaderInfo",
    "version",
    "format_version",
    "simd_backend",
    "library_path",
    "compress_bound",
    "inspect_header",
    "compress",
    "decompress",
    "compress_file",
    "decompress_file",
    "verify_file",
    "compress_stream",
    "decompress_stream",
]

__version__ = "3.1.0"
MINBIT_FORMAT_VERSION = 3
MINBIT_MAX_LEVEL = 4
MINBIT_MIN_BLOCK_SIZE = 32 * 1024
MINBIT_MAX_BLOCK_SIZE = 64 * 1024 * 1024

BufferLike = Union[bytes, bytearray, memoryview]
PathLike = Union[str, os.PathLike]

# C status codes (must match include/minbit.h)
_MINBIT_OK = 0
_MINBIT_ERR_INVALID_ARG = -1
_MINBIT_ERR_BUFFER_TOO_SMALL = -2
_MINBIT_ERR_CORRUPT_DATA = -3
_MINBIT_ERR_OUTPUT_LIMIT = -4
_MINBIT_ERR_IO = -5
_MINBIT_ERR_OUT_OF_MEMORY = -6
_MINBIT_ERR_INTERNAL = -7

_TRANSFORM_NAMES = {
    0: "none",
    1: "bcj-arm64",
    2: "bcj-x86",
}


class MinBitError(RuntimeError):
    """Base exception for MinBit compression/decompression errors."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.detail = message


class MinBitInvalidArgError(MinBitError, ValueError):
    """Invalid argument supplied to MinBit."""


class MinBitCorruptError(MinBitError):
    """Archive failed magic, CRC-16, CRC-32, XXH64, or framing integrity checks."""


class MinBitLimitError(MinBitError):
    """Decompressed output exceeded the configured max_output_bytes anti-zip-bomb limit."""


class MinBitIOError(MinBitError, OSError):
    """File or stream callback I/O error."""


@dataclass(frozen=True)
class Stats:
    """Statistics returned by streaming file and callback operations."""

    original_size: int
    compressed_size: int
    elapsed_ms: float
    bits_per_byte: float
    stream_xxh64: int
    num_blocks: int
    threads_used: int
    block_size_used: int
    transform: str
    raw_fallback: bool

    @property
    def ratio(self) -> float:
        """Compressed-to-original ratio (e.g. 0.18 means 18% of original size)."""
        return (self.compressed_size / self.original_size) if self.original_size > 0 else 0.0


@dataclass(frozen=True)
class HeaderInfo:
    """Validated header metadata parsed without decompressing any payload."""

    format_version: int
    level: int
    max_block_size: int
    original_size_hint: int


# ---------------------------------------------------------------------------
# C ABI Structs & Callback Signatures (exact match to include/minbit.h)
# ---------------------------------------------------------------------------


class _CCompressOptions(ctypes.Structure):
    _fields_ = [
        ("level", ctypes.c_int),
        ("threads", ctypes.c_int),
        ("block_size", ctypes.c_uint32),
        ("auto_transform", ctypes.c_int),
        ("allow_raw_fallback", ctypes.c_int),
    ]


class _CDecompressOptions(ctypes.Structure):
    _fields_ = [
        ("threads", ctypes.c_int),
        ("max_output_bytes", ctypes.c_uint64),
        ("reject_trailing_bytes", ctypes.c_int),
    ]


class _CStats(ctypes.Structure):
    _fields_ = [
        ("original_size", ctypes.c_uint64),
        ("compressed_size", ctypes.c_uint64),
        ("elapsed_ms", ctypes.c_double),
        ("bits_per_byte", ctypes.c_double),
        ("stream_xxh64", ctypes.c_uint64),
        ("num_blocks", ctypes.c_uint32),
        ("threads_used", ctypes.c_uint32),
        ("block_size_used", ctypes.c_uint32),
        ("transform", ctypes.c_int),
        ("raw_fallback", ctypes.c_int),
    ]


class _CHeaderInfo(ctypes.Structure):
    _fields_ = [
        ("format_version", ctypes.c_uint32),
        ("level", ctypes.c_int),
        ("max_block_size", ctypes.c_uint32),
        ("original_size_hint", ctypes.c_uint64),
    ]


_READ_CB = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
_WRITE_CB = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)


def _candidate_lib_names() -> list[str]:
    sysname = platform.system()
    if sysname == "Darwin":
        return ["libminbit.dylib", "libminbit.3.dylib"]
    if sysname == "Windows":
        return ["minbit.dll", "libminbit.dll"]
    return ["libminbit.so", "libminbit.so.3"]


def _locate_library() -> str:
    env_path = os.environ.get("MINBIT_LIB_PATH")
    if env_path:
        if os.path.isfile(env_path):
            return env_path
        raise OSError(f"MINBIT_LIB_PATH points to non-existent file: {env_path}")

    names = _candidate_lib_names()
    pkg_dir = Path(__file__).resolve().parent
    search_dirs = [
        pkg_dir / "_lib",
        pkg_dir,
        pkg_dir.parent.parent / "build",
        pkg_dir.parent.parent / "build" / "Release",
        pkg_dir.parent.parent / "build" / "Debug",
        Path.cwd() / "build",
        Path.cwd() / "build" / "Release",
    ]
    for d in search_dirs:
        for name in names:
            cand = d / name
            if cand.is_file():
                return str(cand)

    found = ctypes.util.find_library("minbit")
    if found:
        return found

    raise OSError(
        "Could not locate native libminbit shared library. "
        "Build it with `make lib` or `cmake --build build`, or set MINBIT_LIB_PATH."
    )


_LIB_PATH: Optional[str] = None
_LIB: Optional[ctypes.CDLL] = None


def _get_lib() -> ctypes.CDLL:
    global _LIB, _LIB_PATH
    if _LIB is not None:
        return _LIB

    path = _locate_library()
    lib = ctypes.CDLL(path)

    lib.minbit_version_string.argtypes = []
    lib.minbit_version_string.restype = ctypes.c_char_p

    lib.minbit_format_version.argtypes = []
    lib.minbit_format_version.restype = ctypes.c_uint32

    lib.minbit_simd_backend.argtypes = []
    lib.minbit_simd_backend.restype = ctypes.c_char_p

    lib.minbit_status_string.argtypes = [ctypes.c_int]
    lib.minbit_status_string.restype = ctypes.c_char_p

    lib.minbit_last_error.argtypes = []
    lib.minbit_last_error.restype = ctypes.c_char_p

    lib.minbit_compress_bound.argtypes = [ctypes.c_size_t, ctypes.c_uint32]
    lib.minbit_compress_bound.restype = ctypes.c_size_t

    lib.minbit_inspect_header.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_CHeaderInfo),
    ]
    lib.minbit_inspect_header.restype = ctypes.c_int

    lib.minbit_compress_alloc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(_CCompressOptions),
    ]
    lib.minbit_compress_alloc.restype = ctypes.c_int

    lib.minbit_decompress_alloc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(_CDecompressOptions),
    ]
    lib.minbit_decompress_alloc.restype = ctypes.c_int

    lib.minbit_free.argtypes = [ctypes.c_void_p]
    lib.minbit_free.restype = None

    lib.minbit_compress_file.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(_CCompressOptions),
        ctypes.POINTER(_CStats),
    ]
    lib.minbit_compress_file.restype = ctypes.c_int

    lib.minbit_decompress_file.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(_CDecompressOptions),
        ctypes.POINTER(_CStats),
    ]
    lib.minbit_decompress_file.restype = ctypes.c_int

    lib.minbit_verify_file.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(_CDecompressOptions),
        ctypes.POINTER(_CStats),
    ]
    lib.minbit_verify_file.restype = ctypes.c_int

    lib.minbit_compress_stream_cb.argtypes = [
        _READ_CB,
        ctypes.c_void_p,
        _WRITE_CB,
        ctypes.c_void_p,
        ctypes.POINTER(_CCompressOptions),
        ctypes.POINTER(_CStats),
    ]
    lib.minbit_compress_stream_cb.restype = ctypes.c_int

    lib.minbit_decompress_stream_cb.argtypes = [
        _READ_CB,
        ctypes.c_void_p,
        _WRITE_CB,
        ctypes.c_void_p,
        ctypes.POINTER(_CDecompressOptions),
        ctypes.POINTER(_CStats),
    ]
    lib.minbit_decompress_stream_cb.restype = ctypes.c_int

    _LIB = lib
    _LIB_PATH = path
    return lib


def _raise_for_status(lib: ctypes.CDLL, status: int) -> None:
    if status == _MINBIT_OK:
        return
    detail_b = lib.minbit_last_error()
    detail = detail_b.decode("utf-8", errors="replace") if detail_b else ""
    if not detail:
        st_b = lib.minbit_status_string(status)
        detail = st_b.decode("utf-8", errors="replace") if st_b else f"MinBit error {status}"
    if status == _MINBIT_ERR_INVALID_ARG:
        raise MinBitInvalidArgError(status, detail)
    if status == _MINBIT_ERR_CORRUPT_DATA:
        raise MinBitCorruptError(status, detail)
    if status == _MINBIT_ERR_OUTPUT_LIMIT:
        raise MinBitLimitError(status, detail)
    if status == _MINBIT_ERR_IO:
        raise MinBitIOError(status, detail)
    if status == _MINBIT_ERR_OUT_OF_MEMORY:
        raise MemoryError(detail)
    raise MinBitError(status, detail)


def _as_c_buffer(data: BufferLike) -> tuple[ctypes.c_void_p, int, object]:
    """Return (void_ptr, byte_len, keepalive_owner) for any bytes-like buffer."""
    if isinstance(data, bytes):
        if len(data) == 0:
            return ctypes.c_void_p(0), 0, data
        c_ptr = ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p)
        return c_ptr, len(data), data
    mv = memoryview(data)
    if mv.nbytes == 0:
        return ctypes.c_void_p(0), 0, mv
    if not mv.c_contiguous or mv.readonly:
        raw = mv.tobytes()
        c_ptr = ctypes.cast(ctypes.c_char_p(raw), ctypes.c_void_p)
        return c_ptr, len(raw), raw
    arr = (ctypes.c_uint8 * mv.nbytes).from_buffer(mv)
    return ctypes.c_void_p(ctypes.addressof(arr)), mv.nbytes, (mv, arr)


def _make_compress_opt(
    level: int,
    threads: int,
    block_size: int,
    auto_transform: bool,
    allow_raw_fallback: bool,
) -> _CCompressOptions:
    if not (0 <= level <= MINBIT_MAX_LEVEL):
        raise MinBitInvalidArgError(_MINBIT_ERR_INVALID_ARG, f"level must be 0..{MINBIT_MAX_LEVEL}, got {level}")
    if threads < 0:
        raise MinBitInvalidArgError(_MINBIT_ERR_INVALID_ARG, f"threads must be >= 0, got {threads}")
    if block_size < 0 or block_size > MINBIT_MAX_BLOCK_SIZE:
        raise MinBitInvalidArgError(
            _MINBIT_ERR_INVALID_ARG,
            f"block_size must be 0 or <= {MINBIT_MAX_BLOCK_SIZE}, got {block_size}",
        )
    return _CCompressOptions(
        level=level,
        threads=threads,
        block_size=block_size,
        auto_transform=1 if auto_transform else 0,
        allow_raw_fallback=1 if allow_raw_fallback else 0,
    )


def _make_decompress_opt(
    threads: int,
    max_output_bytes: int,
    reject_trailing_bytes: bool,
) -> _CDecompressOptions:
    if threads < 0:
        raise MinBitInvalidArgError(_MINBIT_ERR_INVALID_ARG, f"threads must be >= 0, got {threads}")
    if max_output_bytes < 0:
        raise MinBitInvalidArgError(
            _MINBIT_ERR_INVALID_ARG, f"max_output_bytes must be >= 0, got {max_output_bytes}"
        )
    return _CDecompressOptions(
        threads=threads,
        max_output_bytes=max_output_bytes,
        reject_trailing_bytes=1 if reject_trailing_bytes else 0,
    )


def _to_stats(st: _CStats) -> Stats:
    return Stats(
        original_size=int(st.original_size),
        compressed_size=int(st.compressed_size),
        elapsed_ms=float(st.elapsed_ms),
        bits_per_byte=float(st.bits_per_byte),
        stream_xxh64=int(st.stream_xxh64),
        num_blocks=int(st.num_blocks),
        threads_used=int(st.threads_used),
        block_size_used=int(st.block_size_used),
        transform=_TRANSFORM_NAMES.get(int(st.transform), "none"),
        raw_fallback=bool(st.raw_fallback),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def version() -> str:
    """Return the native libminbit version string (e.g. '3.0.0')."""
    return _get_lib().minbit_version_string().decode("ascii")


def format_version() -> int:
    """Return the native .mbit format version (3)."""
    return int(_get_lib().minbit_format_version())


def simd_backend() -> str:
    """Return the active SIMD backend name compiled into libminbit."""
    return _get_lib().minbit_simd_backend().decode("ascii")


def library_path() -> str:
    """Return the resolved path to the loaded native shared library."""
    _get_lib()
    assert _LIB_PATH is not None
    return _LIB_PATH


def compress_bound(src_size: int, block_size: int = 0) -> int:
    """Return the conservative upper bound on compressed size for src_size bytes."""
    if src_size < 0:
        raise MinBitInvalidArgError(_MINBIT_ERR_INVALID_ARG, "src_size must be >= 0")
    return int(_get_lib().minbit_compress_bound(src_size, block_size))


def inspect_header(data: BufferLike) -> HeaderInfo:
    """Validate and parse the leading .mbit header without decompressing payload."""
    lib = _get_lib()
    ptr, size, _keep = _as_c_buffer(data)
    info = _CHeaderInfo()
    st = lib.minbit_inspect_header(ptr, size, ctypes.byref(info))
    _raise_for_status(lib, st)
    return HeaderInfo(
        format_version=int(info.format_version),
        level=int(info.level),
        max_block_size=int(info.max_block_size),
        original_size_hint=int(info.original_size_hint),
    )


def compress(
    data: BufferLike,
    *,
    level: int = 2,
    threads: int = 1,
    block_size: int = 0,
    auto_transform: bool = True,
    allow_raw_fallback: bool = True,
) -> bytes:
    """Compress a bytes-like object into a .mbit v3 byte string."""
    lib = _get_lib()
    copt = _make_compress_opt(level, threads, block_size, auto_transform, allow_raw_fallback)
    ptr, size, _keep = _as_c_buffer(data)
    out_ptr = ctypes.c_void_p(0)
    out_sz = ctypes.c_size_t(0)
    st = lib.minbit_compress_alloc(
        ptr, size, ctypes.byref(out_ptr), ctypes.byref(out_sz), ctypes.byref(copt)
    )
    if st != _MINBIT_OK:
        _raise_for_status(lib, st)
    try:
        return ctypes.string_at(out_ptr.value, out_sz.value) if out_sz.value > 0 else b""
    finally:
        lib.minbit_free(out_ptr)


def decompress(
    data: BufferLike,
    *,
    threads: int = 0,
    max_output_bytes: int = 0,
    reject_trailing_bytes: bool = True,
) -> bytes:
    """Decompress a .mbit archive (v1, v2, or v3) back into original bytes."""
    lib = _get_lib()
    dopt = _make_decompress_opt(threads, max_output_bytes, reject_trailing_bytes)
    ptr, size, _keep = _as_c_buffer(data)
    out_ptr = ctypes.c_void_p(0)
    out_sz = ctypes.c_size_t(0)
    st = lib.minbit_decompress_alloc(
        ptr, size, ctypes.byref(out_ptr), ctypes.byref(out_sz), ctypes.byref(dopt)
    )
    if st != _MINBIT_OK:
        _raise_for_status(lib, st)
    try:
        return ctypes.string_at(out_ptr.value, out_sz.value) if out_sz.value > 0 else b""
    finally:
        lib.minbit_free(out_ptr)


def compress_file(
    src_path: PathLike,
    dst_path: PathLike,
    *,
    level: int = 2,
    threads: int = 0,
    block_size: int = 0,
    auto_transform: bool = True,
    allow_raw_fallback: bool = True,
) -> Stats:
    """Stream-compress a file on disk using bounded RAM."""
    lib = _get_lib()
    copt = _make_compress_opt(level, threads, block_size, auto_transform, allow_raw_fallback)
    st_out = _CStats()
    rc = lib.minbit_compress_file(
        os.fsencode(os.fspath(src_path)),
        os.fsencode(os.fspath(dst_path)),
        ctypes.byref(copt),
        ctypes.byref(st_out),
    )
    _raise_for_status(lib, rc)
    return _to_stats(st_out)


def decompress_file(
    src_path: PathLike,
    dst_path: PathLike,
    *,
    threads: int = 0,
    max_output_bytes: int = 0,
    reject_trailing_bytes: bool = True,
) -> Stats:
    """Stream-decompress a .mbit file on disk using bounded RAM."""
    lib = _get_lib()
    dopt = _make_decompress_opt(threads, max_output_bytes, reject_trailing_bytes)
    st_out = _CStats()
    rc = lib.minbit_decompress_file(
        os.fsencode(os.fspath(src_path)),
        os.fsencode(os.fspath(dst_path)),
        ctypes.byref(dopt),
        ctypes.byref(st_out),
    )
    _raise_for_status(lib, rc)
    return _to_stats(st_out)


def verify_file(
    src_path: PathLike,
    *,
    threads: int = 0,
    max_output_bytes: int = 0,
    reject_trailing_bytes: bool = True,
) -> Stats:
    """Verify full integrity (CRC-16, per-block CRC-32, XXH64) of a .mbit archive."""
    lib = _get_lib()
    dopt = _make_decompress_opt(threads, max_output_bytes, reject_trailing_bytes)
    st_out = _CStats()
    rc = lib.minbit_verify_file(
        os.fsencode(os.fspath(src_path)),
        ctypes.byref(dopt),
        ctypes.byref(st_out),
    )
    _raise_for_status(lib, rc)
    return _to_stats(st_out)


def _make_stream_callbacks(src: BinaryIO, dst: BinaryIO):
    cb_exc: list[Optional[BaseException]] = [None]

    @_READ_CB
    def _read(_ctx: int, buf_ptr: int, max_bytes: int) -> int:
        try:
            chunk = src.read(max_bytes)
            if not chunk:
                return 0
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise TypeError(f"stream read() must return bytes-like object, got {type(chunk).__name__}")
            n = len(chunk)
            if n > max_bytes:
                raise ValueError(f"stream read({max_bytes}) returned {n} bytes (> max_bytes)")
            if isinstance(chunk, bytes):
                ctypes.memmove(buf_ptr, chunk, n)
            else:
                ctypes.memmove(buf_ptr, bytes(chunk), n)
            return n
        except BaseException as exc:  # noqa: BLE001
            cb_exc[0] = exc
            return -1

    @_WRITE_CB
    def _write(_ctx: int, buf_ptr: int, num_bytes: int) -> int:
        try:
            data = ctypes.string_at(buf_ptr, num_bytes)
            written = dst.write(data)
            if written is None:
                return num_bytes
            return int(written)
        except BaseException as exc:  # noqa: BLE001
            cb_exc[0] = exc
            return -1

    return _read, _write, cb_exc


def compress_stream(
    src: BinaryIO,
    dst: BinaryIO,
    *,
    level: int = 2,
    threads: int = 0,
    block_size: int = 0,
    auto_transform: bool = True,
    allow_raw_fallback: bool = True,
) -> Stats:
    """Stream-compress from any readable binary file-like object to a writable one."""
    lib = _get_lib()
    copt = _make_compress_opt(level, threads, block_size, auto_transform, allow_raw_fallback)
    read_cb, write_cb, cb_exc = _make_stream_callbacks(src, dst)
    st_out = _CStats()
    rc = lib.minbit_compress_stream_cb(
        read_cb, None, write_cb, None, ctypes.byref(copt), ctypes.byref(st_out)
    )
    if cb_exc[0] is not None:
        raise cb_exc[0]
    _raise_for_status(lib, rc)
    return _to_stats(st_out)


def decompress_stream(
    src: BinaryIO,
    dst: BinaryIO,
    *,
    threads: int = 0,
    max_output_bytes: int = 0,
    reject_trailing_bytes: bool = True,
) -> Stats:
    """Stream-decompress from any readable binary file-like object to a writable one."""
    lib = _get_lib()
    dopt = _make_decompress_opt(threads, max_output_bytes, reject_trailing_bytes)
    read_cb, write_cb, cb_exc = _make_stream_callbacks(src, dst)
    st_out = _CStats()
    rc = lib.minbit_decompress_stream_cb(
        read_cb, None, write_cb, None, ctypes.byref(dopt), ctypes.byref(st_out)
    )
    if cb_exc[0] is not None:
        raise cb_exc[0]
    _raise_for_status(lib, rc)
    return _to_stats(st_out)
