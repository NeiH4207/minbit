"""MinBit — Cross-Platform Minimum-Bit Lossless Compression Library (Format v3).

Zero-dependency Python wrapper around the native C11 ``libminbit`` shared library.
Archives compressed via Python are 100% bit-for-bit identical to archives produced
by the ``minbit`` CLI and C library across macOS (ARM64/x86-64), Linux, and Windows.
"""

from __future__ import annotations

import builtins
import ctypes
import ctypes.util
import io
import os
import platform
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Callable, Optional, Union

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
    "ExtractStats",
    "version",
    "format_version",
    "simd_backend",
    "library_path",
    "system_ram_bytes",
    "safe_threads",
    "compress_bound",
    "inspect_header",
    "compress",
    "decompress",
    "compress_file",
    "decompress_file",
    "verify_file",
    "compress_stream",
    "decompress_stream",
    "compress_dir",
    "extract_dir",
    "open",
]

__version__ = "3.5.0"
MINBIT_FORMAT_VERSION = 3
MINBIT_MAX_LEVEL = 4
MINBIT_MIN_BLOCK_SIZE = 32 * 1024
MINBIT_MAX_BLOCK_SIZE = 64 * 1024 * 1024

BufferLike = Union[bytes, bytearray, memoryview]
PathLike = Union[str, os.PathLike]
ProgressCallback = Callable[[int, int], None]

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


@dataclass(frozen=True)
class ExtractStats:
    """Result summary returned by `minbit.extract_dir()`."""

    files: int
    dirs: int
    links: int
    stats: Optional[Stats] = None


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
_PROGRESS_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64)


class _CCompressOptionsEx(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("level", ctypes.c_int),
        ("threads", ctypes.c_int),
        ("block_size", ctypes.c_uint32),
        ("auto_transform", ctypes.c_int),
        ("allow_raw_fallback", ctypes.c_int),
        ("max_memory_bytes", ctypes.c_uint64),
        ("progress_fn", _PROGRESS_CB),
        ("progress_ctx", ctypes.c_void_p),
    ]


class _CDecompressOptionsEx(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("threads", ctypes.c_int),
        ("max_output_bytes", ctypes.c_uint64),
        ("reject_trailing_bytes", ctypes.c_int),
        ("max_memory_bytes", ctypes.c_uint64),
        ("progress_fn", _PROGRESS_CB),
        ("progress_ctx", ctypes.c_void_p),
    ]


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

    lib.minbit_system_ram_bytes.argtypes = []
    lib.minbit_system_ram_bytes.restype = ctypes.c_uint64

    lib.minbit_safe_threads.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint32]
    lib.minbit_safe_threads.restype = ctypes.c_uint32

    lib.minbit_compress_file_ex.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(_CCompressOptionsEx),
        ctypes.POINTER(_CStats),
    ]
    lib.minbit_compress_file_ex.restype = ctypes.c_int

    lib.minbit_decompress_file_ex.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(_CDecompressOptionsEx),
        ctypes.POINTER(_CStats),
    ]
    lib.minbit_decompress_file_ex.restype = ctypes.c_int

    lib.minbit_verify_file_ex.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(_CDecompressOptionsEx),
        ctypes.POINTER(_CStats),
    ]
    lib.minbit_verify_file_ex.restype = ctypes.c_int

    lib.minbit_compress_stream_cb_ex.argtypes = [
        _READ_CB,
        ctypes.c_void_p,
        _WRITE_CB,
        ctypes.c_void_p,
        ctypes.POINTER(_CCompressOptionsEx),
        ctypes.POINTER(_CStats),
    ]
    lib.minbit_compress_stream_cb_ex.restype = ctypes.c_int

    lib.minbit_decompress_stream_cb_ex.argtypes = [
        _READ_CB,
        ctypes.c_void_p,
        _WRITE_CB,
        ctypes.c_void_p,
        ctypes.POINTER(_CDecompressOptionsEx),
        ctypes.POINTER(_CStats),
    ]
    lib.minbit_decompress_stream_cb_ex.restype = ctypes.c_int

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


def _make_progress_cb(
    on_progress: Optional[ProgressCallback],
) -> tuple[Any, list[Optional[BaseException]]]:
    prog_exc: list[Optional[BaseException]] = [None]
    if on_progress is None:
        return _PROGRESS_CB(0), prog_exc

    @_PROGRESS_CB
    def _cb(_ctx: int, done_bytes: int, total_hint: int) -> None:
        if prog_exc[0] is not None:
            return
        try:
            on_progress(int(done_bytes), int(total_hint))
        except BaseException as exc:  # noqa: BLE001
            prog_exc[0] = exc

    return _cb, prog_exc


def _make_compress_opt_ex(
    level: int,
    threads: int,
    block_size: int,
    auto_transform: bool,
    allow_raw_fallback: bool,
    max_memory_bytes: int,
    on_progress: Optional[ProgressCallback],
) -> tuple[_CCompressOptionsEx, Any, list[Optional[BaseException]]]:
    _make_compress_opt(level, threads, block_size, auto_transform, allow_raw_fallback)
    if max_memory_bytes < 0:
        raise MinBitInvalidArgError(
            _MINBIT_ERR_INVALID_ARG, f"max_memory_bytes must be >= 0, got {max_memory_bytes}"
        )
    prog_cb, prog_exc = _make_progress_cb(on_progress)
    opt = _CCompressOptionsEx(
        struct_size=ctypes.sizeof(_CCompressOptionsEx),
        level=level,
        threads=threads,
        block_size=block_size,
        auto_transform=1 if auto_transform else 0,
        allow_raw_fallback=1 if allow_raw_fallback else 0,
        max_memory_bytes=max_memory_bytes,
        progress_fn=prog_cb,
        progress_ctx=None,
    )
    return opt, prog_cb, prog_exc


def _make_decompress_opt_ex(
    threads: int,
    max_output_bytes: int,
    reject_trailing_bytes: bool,
    max_memory_bytes: int,
    on_progress: Optional[ProgressCallback],
) -> tuple[_CDecompressOptionsEx, Any, list[Optional[BaseException]]]:
    _make_decompress_opt(threads, max_output_bytes, reject_trailing_bytes)
    if max_memory_bytes < 0:
        raise MinBitInvalidArgError(
            _MINBIT_ERR_INVALID_ARG, f"max_memory_bytes must be >= 0, got {max_memory_bytes}"
        )
    prog_cb, prog_exc = _make_progress_cb(on_progress)
    opt = _CDecompressOptionsEx(
        struct_size=ctypes.sizeof(_CDecompressOptionsEx),
        threads=threads,
        max_output_bytes=max_output_bytes,
        reject_trailing_bytes=1 if reject_trailing_bytes else 0,
        max_memory_bytes=max_memory_bytes,
        progress_fn=prog_cb,
        progress_ctx=None,
    )
    return opt, prog_cb, prog_exc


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
    """Return the native libminbit version string (e.g. '3.5.0')."""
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


def system_ram_bytes() -> int:
    """Return effective system RAM in bytes (cgroup-aware inside Linux containers)."""
    return int(_get_lib().minbit_system_ram_bytes())


def safe_threads(
    threads: int = 0,
    *,
    level: int = 2,
    max_memory_bytes: int = 0,
    block_size: int = 0,
) -> int:
    """Return RAM-safe worker thread count accounting for predictors + in-flight buffers."""
    _make_compress_opt(level, threads, block_size, True, True)
    if max_memory_bytes < 0:
        raise MinBitInvalidArgError(
            _MINBIT_ERR_INVALID_ARG, f"max_memory_bytes must be >= 0, got {max_memory_bytes}"
        )
    return int(_get_lib().minbit_safe_threads(threads, level, max_memory_bytes, block_size))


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
    max_memory_bytes: int = 0,
    on_progress: Optional[ProgressCallback] = None,
) -> Stats:
    """Stream-compress a file on disk using bounded RAM."""
    lib = _get_lib()
    copt, _prog_keep, prog_exc = _make_compress_opt_ex(
        level, threads, block_size, auto_transform, allow_raw_fallback, max_memory_bytes, on_progress
    )
    st_out = _CStats()
    rc = lib.minbit_compress_file_ex(
        os.fsencode(os.fspath(src_path)),
        os.fsencode(os.fspath(dst_path)),
        ctypes.byref(copt),
        ctypes.byref(st_out),
    )
    if prog_exc[0] is not None:
        raise prog_exc[0]
    _raise_for_status(lib, rc)
    return _to_stats(st_out)


def decompress_file(
    src_path: PathLike,
    dst_path: PathLike,
    *,
    threads: int = 0,
    max_output_bytes: int = 0,
    reject_trailing_bytes: bool = True,
    max_memory_bytes: int = 0,
    on_progress: Optional[ProgressCallback] = None,
) -> Stats:
    """Stream-decompress a .mbit file on disk using bounded RAM."""
    lib = _get_lib()
    dopt, _prog_keep, prog_exc = _make_decompress_opt_ex(
        threads, max_output_bytes, reject_trailing_bytes, max_memory_bytes, on_progress
    )
    st_out = _CStats()
    rc = lib.minbit_decompress_file_ex(
        os.fsencode(os.fspath(src_path)),
        os.fsencode(os.fspath(dst_path)),
        ctypes.byref(dopt),
        ctypes.byref(st_out),
    )
    if prog_exc[0] is not None:
        raise prog_exc[0]
    _raise_for_status(lib, rc)
    return _to_stats(st_out)


def verify_file(
    src_path: PathLike,
    *,
    threads: int = 0,
    max_output_bytes: int = 0,
    reject_trailing_bytes: bool = True,
    max_memory_bytes: int = 0,
    on_progress: Optional[ProgressCallback] = None,
) -> Stats:
    """Verify full integrity (CRC-16, per-block CRC-32, XXH64) of a .mbit archive."""
    lib = _get_lib()
    dopt, _prog_keep, prog_exc = _make_decompress_opt_ex(
        threads, max_output_bytes, reject_trailing_bytes, max_memory_bytes, on_progress
    )
    st_out = _CStats()
    rc = lib.minbit_verify_file_ex(
        os.fsencode(os.fspath(src_path)),
        ctypes.byref(dopt),
        ctypes.byref(st_out),
    )
    if prog_exc[0] is not None:
        raise prog_exc[0]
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
    max_memory_bytes: int = 0,
    on_progress: Optional[ProgressCallback] = None,
) -> Stats:
    """Stream-compress from any readable binary file-like object to a writable one."""
    lib = _get_lib()
    copt, _prog_keep, prog_exc = _make_compress_opt_ex(
        level, threads, block_size, auto_transform, allow_raw_fallback, max_memory_bytes, on_progress
    )
    read_cb, write_cb, cb_exc = _make_stream_callbacks(src, dst)
    st_out = _CStats()
    rc = lib.minbit_compress_stream_cb_ex(
        read_cb, None, write_cb, None, ctypes.byref(copt), ctypes.byref(st_out)
    )
    if cb_exc[0] is not None:
        raise cb_exc[0]
    if prog_exc[0] is not None:
        raise prog_exc[0]
    _raise_for_status(lib, rc)
    return _to_stats(st_out)


def decompress_stream(
    src: BinaryIO,
    dst: BinaryIO,
    *,
    threads: int = 0,
    max_output_bytes: int = 0,
    reject_trailing_bytes: bool = True,
    max_memory_bytes: int = 0,
    on_progress: Optional[ProgressCallback] = None,
) -> Stats:
    """Stream-decompress from any readable binary file-like object to a writable one."""
    lib = _get_lib()
    dopt, _prog_keep, prog_exc = _make_decompress_opt_ex(
        threads, max_output_bytes, reject_trailing_bytes, max_memory_bytes, on_progress
    )
    read_cb, write_cb, cb_exc = _make_stream_callbacks(src, dst)
    st_out = _CStats()
    rc = lib.minbit_decompress_stream_cb_ex(
        read_cb, None, write_cb, None, ctypes.byref(dopt), ctypes.byref(st_out)
    )
    if cb_exc[0] is not None:
        raise cb_exc[0]
    if prog_exc[0] is not None:
        raise prog_exc[0]
    _raise_for_status(lib, rc)
    return _to_stats(st_out)


# ---------------------------------------------------------------------------
# Pythonic Streaming File Interface (`minbit.open`, stdlib gzip/lzma style)
# ---------------------------------------------------------------------------

_STREAM_CHUNK_BYTES = 256 * 1024  # 256 KiB bounded queue chunks
_STREAM_QUEUE_DEPTH = 4


class _StreamClosedEarly(Exception):
    """Internal signal to stop background decoder cleanly when reader closes early."""


class _MinBitWriteStream(io.RawIOBase):
    """Bounded-RAM writable raw stream backed by native `compress_stream`."""

    def __init__(
        self,
        fileobj: BinaryIO,
        *,
        close_file: bool,
        level: int,
        threads: int,
        block_size: int,
        auto_transform: bool,
        allow_raw_fallback: bool,
        max_memory_bytes: int = 0,
        on_progress: Optional[ProgressCallback] = None,
    ) -> None:
        super().__init__()
        self._fileobj = fileobj
        self._close_file = close_file
        self._q: queue.Queue[Optional[bytes]] = queue.Queue(maxsize=_STREAM_QUEUE_DEPTH)
        self._error: Optional[BaseException] = None
        self._stats: Optional[Stats] = None
        self._finished = False

        outer = self

        class _QueueReader:
            def __init__(self) -> None:
                self._buf = b""
                self._pos = 0
                self._eof = False

            def read(self, max_bytes: int = -1) -> bytes:
                if self._eof:
                    return b""
                if self._pos < len(self._buf):
                    end = len(self._buf) if max_bytes < 0 else min(len(self._buf), self._pos + max_bytes)
                    out = self._buf[self._pos : end]
                    self._pos = end
                    return out
                while True:
                    item = outer._q.get()
                    if item is None:
                        self._eof = True
                        return b""
                    if len(item) == 0:
                        continue
                    if max_bytes < 0 or len(item) <= max_bytes:
                        return item
                    self._buf = item
                    self._pos = max_bytes
                    return item[:max_bytes]

        def _worker() -> None:
            try:
                self._stats = compress_stream(
                    _QueueReader(),  # type: ignore[arg-type]
                    self._fileobj,
                    level=level,
                    threads=threads,
                    block_size=block_size,
                    auto_transform=auto_transform,
                    allow_raw_fallback=allow_raw_fallback,
                    max_memory_bytes=max_memory_bytes,
                    on_progress=on_progress,
                )
            except BaseException as exc:  # noqa: BLE001
                self._error = exc
                # Unblock any main-thread writer waiting on a full queue
                while True:
                    try:
                        self._q.get_nowait()
                    except queue.Empty:
                        break

        self._thread = threading.Thread(target=_worker, name="minbit-writer", daemon=True)
        self._thread.start()

    @property
    def stats(self) -> Optional[Stats]:
        """Return compression `Stats` once the stream has been closed."""
        return self._stats

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    def write(self, b: Any) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        if self._error is not None:
            raise self._error
        mv = memoryview(b).cast("B")
        total = len(mv)
        if total == 0:
            return 0
        raw = mv.tobytes()
        for off in range(0, total, _STREAM_CHUNK_BYTES):
            chunk = raw[off : off + _STREAM_CHUNK_BYTES]
            while True:
                if self._error is not None:
                    raise self._error
                try:
                    self._q.put(chunk, timeout=0.05)
                    break
                except queue.Full:
                    if not self._thread.is_alive():
                        if self._error is not None:
                            raise self._error
                        raise MinBitIOError(_MINBIT_ERR_IO, "compression worker terminated unexpectedly")
        return total

    def close(self) -> None:
        if self._finished:
            return
        self._finished = True
        try:
            while self._thread.is_alive():
                try:
                    self._q.put(None, timeout=0.05)
                    break
                except queue.Full:
                    if self._error is not None:
                        break
            self._thread.join()
        finally:
            try:
                if self._close_file:
                    self._fileobj.close()
            finally:
                super().close()
        if self._error is not None:
            err = self._error
            self._error = None
            raise err


class _MinBitReadStream(io.RawIOBase):
    """Bounded-RAM readable raw stream backed by native `decompress_stream`."""

    def __init__(
        self,
        fileobj: BinaryIO,
        *,
        close_file: bool,
        threads: int,
        max_output_bytes: int,
        reject_trailing_bytes: bool,
        max_memory_bytes: int = 0,
        on_progress: Optional[ProgressCallback] = None,
    ) -> None:
        super().__init__()
        self._fileobj = fileobj
        self._close_file = close_file
        self._q: queue.Queue[Optional[bytes]] = queue.Queue(maxsize=_STREAM_QUEUE_DEPTH)
        self._closed_evt = threading.Event()
        self._error: Optional[BaseException] = None
        self._stats: Optional[Stats] = None
        self._buf = b""
        self._buf_pos = 0
        self._eof = False
        self._finished = False

        outer = self

        class _QueueWriter:
            def write(self, data: bytes) -> int:
                n = len(data)
                for off in range(0, n, _STREAM_CHUNK_BYTES):
                    chunk = data[off : off + _STREAM_CHUNK_BYTES]
                    while not outer._closed_evt.is_set():
                        try:
                            outer._q.put(chunk, timeout=0.05)
                            break
                        except queue.Full:
                            continue
                    if outer._closed_evt.is_set():
                        raise _StreamClosedEarly()
                return n

        def _worker() -> None:
            try:
                self._stats = decompress_stream(
                    self._fileobj,
                    _QueueWriter(),  # type: ignore[arg-type]
                    threads=threads,
                    max_output_bytes=max_output_bytes,
                    reject_trailing_bytes=reject_trailing_bytes,
                    max_memory_bytes=max_memory_bytes,
                    on_progress=on_progress,
                )
            except _StreamClosedEarly:
                return
            except BaseException as exc:  # noqa: BLE001
                if not self._closed_evt.is_set():
                    self._error = exc
            finally:
                while not self._closed_evt.is_set():
                    try:
                        self._q.put(None, timeout=0.05)
                        break
                    except queue.Full:
                        continue

        self._thread = threading.Thread(target=_worker, name="minbit-reader", daemon=True)
        self._thread.start()

    @property
    def stats(self) -> Optional[Stats]:
        """Return decompression `Stats` once EOF has been reached."""
        return self._stats

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    def readinto(self, b: Any) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        mv = memoryview(b).cast("B")
        cap = len(mv)
        if cap == 0:
            return 0

        if self._buf_pos < len(self._buf):
            take = min(cap, len(self._buf) - self._buf_pos)
            mv[:take] = self._buf[self._buf_pos : self._buf_pos + take]
            self._buf_pos += take
            return take

        if self._eof:
            if self._error is not None:
                err = self._error
                self._error = None
                raise err
            return 0

        while True:
            item = self._q.get()
            if item is None:
                self._eof = True
                self._thread.join()
                if self._error is not None:
                    err = self._error
                    self._error = None
                    raise err
                return 0
            if len(item) == 0:
                continue
            take = min(cap, len(item))
            mv[:take] = item[:take]
            if take < len(item):
                self._buf = item
                self._buf_pos = take
            else:
                self._buf = b""
                self._buf_pos = 0
            return take

    def close(self) -> None:
        if self._finished:
            return
        self._finished = True
        self._closed_evt.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread.join()
        try:
            if self._close_file:
                self._fileobj.close()
        finally:
            super().close()


def open(  # noqa: A001
    filename: Union[PathLike, BinaryIO],
    mode: str = "rb",
    *,
    level: int = 2,
    threads: int = 0,
    block_size: int = 0,
    auto_transform: bool = True,
    allow_raw_fallback: bool = True,
    max_output_bytes: int = 0,
    reject_trailing_bytes: bool = True,
    max_memory_bytes: int = 0,
    on_progress: Optional[ProgressCallback] = None,
    encoding: Optional[str] = None,
    errors: Optional[str] = None,
    newline: Optional[str] = None,
) -> Union[io.BufferedReader, io.BufferedWriter, io.TextIOWrapper]:
    """Open a `.mbit` compressed file in binary or text mode with bounded streaming RAM.

    Matches Python stdlib ``gzip.open`` / ``lzma.open`` semantics:
      - ``mode``: ``"r"``/``"rb"`` (binary read), ``"w"``/``"wb"`` (binary write),
        ``"x"``/``"xb"`` (exclusive binary write), ``"rt"`` (text read),
        ``"wt"`` (text write), ``"xt"`` (exclusive text write).
      - ``filename`` may be a path (``str`` / ``os.PathLike``) or an already-open
        binary file-like object (which is left open when the returned stream closes).
    """
    if "t" in mode:
        if "b" in mode:
            raise ValueError(f"Invalid mode: {mode!r}")
    else:
        if encoding is not None:
            raise ValueError("Argument 'encoding' not supported in binary mode")
        if errors is not None:
            raise ValueError("Argument 'errors' not supported in binary mode")
        if newline is not None:
            raise ValueError("Argument 'newline' not supported in binary mode")

    if mode in ("r", "rb", "rt"):
        is_write = False
        disk_mode = "rb"
        _make_decompress_opt_ex(threads, max_output_bytes, reject_trailing_bytes, max_memory_bytes, on_progress)
    elif mode in ("w", "wb", "wt"):
        is_write = True
        disk_mode = "wb"
        _make_compress_opt_ex(
            level, threads, block_size, auto_transform, allow_raw_fallback, max_memory_bytes, on_progress
        )
    elif mode in ("x", "xb", "xt"):
        is_write = True
        disk_mode = "xb"
        _make_compress_opt_ex(
            level, threads, block_size, auto_transform, allow_raw_fallback, max_memory_bytes, on_progress
        )
    else:
        raise ValueError(f"Invalid mode: {mode!r} (expected r/rb/rt, w/wb/wt, or x/xb/xt)")

    if isinstance(filename, (str, bytes, os.PathLike)):
        fileobj: BinaryIO = builtins.open(filename, disk_mode)  # type: ignore[assignment]
        close_file = True
    elif hasattr(filename, "read") or hasattr(filename, "write"):
        fileobj = filename
        close_file = False
    else:
        raise TypeError("filename must be a str, bytes, os.PathLike, or binary file-like object")

    try:
        if is_write:
            raw_stream: io.RawIOBase = _MinBitWriteStream(
                fileobj,
                close_file=close_file,
                level=level,
                threads=threads,
                block_size=block_size,
                auto_transform=auto_transform,
                allow_raw_fallback=allow_raw_fallback,
                max_memory_bytes=max_memory_bytes,
                on_progress=on_progress,
            )
            buffered: Union[io.BufferedReader, io.BufferedWriter] = io.BufferedWriter(raw_stream)
        else:
            raw_stream = _MinBitReadStream(
                fileobj,
                close_file=close_file,
                threads=threads,
                max_output_bytes=max_output_bytes,
                reject_trailing_bytes=reject_trailing_bytes,
                max_memory_bytes=max_memory_bytes,
                on_progress=on_progress,
            )
            buffered = io.BufferedReader(raw_stream)
    except BaseException:
        if close_file:
            fileobj.close()
        raise

    if "t" in mode:
        return io.TextIOWrapper(buffered, encoding=encoding, errors=errors, newline=newline)
    return buffered


def compress_dir(
    src_dir: PathLike,
    dst_path: PathLike,
    *,
    level: int = 2,
    threads: int = 1,
    block_size: int = 0,
    auto_transform: bool = True,
    allow_raw_fallback: bool = True,
    max_memory_bytes: int = 0,
    on_progress: Optional[ProgressCallback] = None,
) -> Stats:
    """Stream-archive a directory as deterministic POSIX USTAR/PAX TAR into a `.tar.mbit` file.

    Never writes a temporary `.tar` file to disk; RAM remains strictly bounded.
    The resulting `.tar.mbit` archive is 100% compatible with the C++ `minbit` CLI and standard `tar`.
    """
    from ._tar import TarDirStream

    tar_in = TarDirStream(src_dir)
    total_hint = tar_in.total_bytes
    wrapped_prog: Optional[ProgressCallback] = None
    if on_progress is not None:
        wrapped_prog = lambda done, _tot: on_progress(done, total_hint)
    try:
        with builtins.open(dst_path, "wb") as fout:
            return compress_stream(
                tar_in,  # type: ignore[arg-type]
                fout,
                level=level,
                threads=threads,
                block_size=block_size,
                auto_transform=auto_transform,
                allow_raw_fallback=allow_raw_fallback,
                max_memory_bytes=max_memory_bytes,
                on_progress=wrapped_prog,
            )
    finally:
        tar_in.close()


def extract_dir(
    src_path: Union[PathLike, BinaryIO],
    dst_dir: PathLike = ".",
    *,
    force: bool = False,
    max_entries: int = 100_000,
    max_depth: int = 64,
    threads: int = 0,
    max_output_bytes: int = 0,
    reject_trailing_bytes: bool = True,
    max_memory_bytes: int = 0,
    on_progress: Optional[ProgressCallback] = None,
) -> ExtractStats:
    """Safely stream-extract a `.tar.mbit` archive into `dst_dir` with bounded RAM.

    Blocks Zip-Slip ('..'), absolute/drive paths, symlink escapes, symlink-component
    traversal, inode/depth bombs, unsafe device nodes, and overwrites unless `force=True`.
    """
    from ._tar import extract_tar_stream

    with open(
        src_path,
        "rb",
        threads=threads,
        max_output_bytes=max_output_bytes,
        reject_trailing_bytes=reject_trailing_bytes,
        max_memory_bytes=max_memory_bytes,
        on_progress=on_progress,
    ) as stream:
        files_n, dirs_n, links_n = extract_tar_stream(
            stream, dst_dir, force=force, max_entries=max_entries, max_depth=max_depth
        )
        # Drain any trailing TAR EOF blocks so MinBit footer XXH64 verification completes!
        while stream.read(65536):
            pass
        raw = getattr(stream, "raw", None)
        st = getattr(raw, "stats", None)
    return ExtractStats(files=files_n, dirs=dirs_n, links=links_n, stats=st)
