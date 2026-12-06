"""Zero-dependency streaming POSIX USTAR/PAX TAR helpers for MinBit `.tar.mbit` archives.

Matches `src/core/tar_stream.hpp` deterministically:
  - Directories sorted lexicographically first, regular files grouped by
    (lowercase extension, archive path) for solid-archive Context Mixing gains,
    symlinks last.
  - POSIX USTAR headers + PAX ('x') extended headers for paths > 100 bytes,
    non-ASCII UTF-8 paths, or files >= 8 GiB, with deterministic uid/gid=0.
  - Security-hardened streaming extraction blocking Zip-Slip ('..'), absolute paths,
    Windows drive prefixes, symlink escapes, symlink-component traversal, device nodes,
    and unintended overwrites unless `force=True`.
"""

from __future__ import annotations

import os
import stat
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional, Union

PathLike = Union[str, os.PathLike]

_CHUNK_SIZE = 65536


def _has_windows_drive_prefix(p: str) -> bool:
    return len(p) >= 2 and p[0].isalpha() and p[1] == ":"


def _lower_ext(archive_path: str) -> str:
    slash = archive_path.rfind("/")
    dot = archive_path.rfind(".")
    if dot < 0 or (slash >= 0 and dot < slash):
        return ""
    return archive_path[dot:].lower()


DEFAULT_MAX_ENTRIES = 100_000
DEFAULT_MAX_DEPTH = 64
DEFAULT_MAX_PATH_BYTES = 4096


def validate_tar_relpath(
    raw: str,
    *,
    allow_empty: bool = False,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_path_bytes: int = DEFAULT_MAX_PATH_BYTES,
) -> str:
    """Strictly sanitize a TAR member path against Zip-Slip, depth & absolute/drive paths."""
    if len(raw.encode("utf-8", errors="surrogateescape")) > max_path_bytes:
        raise ValueError("minbit tar: entry path exceeds maximum allowed byte length")
    if "\x00" in raw:
        raise ValueError("minbit tar: rejected entry path containing NUL byte")
    if not raw:
        if allow_empty:
            return ""
        raise ValueError("minbit tar: empty archive entry path")
    if raw[0] in ("/", "\\") or _has_windows_drive_prefix(raw):
        raise ValueError(f"minbit tar: rejected absolute or drive-prefixed path: {raw}")

    parts: list[str] = []
    for seg in raw.replace("\\", "/").split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            raise ValueError(f"minbit tar: rejected path traversal ('..') entry: {raw}")
        if _has_windows_drive_prefix(seg):
            raise ValueError(f"minbit tar: rejected Windows drive component in path: {raw}")
        parts.append(seg)
        if max_depth > 0 and len(parts) > max_depth:
            raise ValueError(f"minbit tar: entry path exceeds maximum directory depth ({max_depth})")

    if not parts:
        if allow_empty:
            return ""
        raise ValueError(f"minbit tar: entry path resolves to empty root: {raw}")
    return "/".join(parts)


def validate_tar_symlink_target(entry_relpath: str, link_target: str) -> None:
    """Ensure symlink target resolved from entry's parent never escapes extraction root."""
    if not link_target or "\x00" in link_target:
        raise ValueError("minbit tar: invalid empty/NUL symlink target")
    if link_target[0] in ("/", "\\") or _has_windows_drive_prefix(link_target):
        raise ValueError(f"minbit tar: rejected absolute symlink target: {link_target}")

    parent_parts = entry_relpath.split("/")[:-1]
    stack = list(parent_parts)
    for seg in link_target.replace("\\", "/").split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            if not stack:
                raise ValueError(f"minbit tar: rejected escaping symlink target: {link_target}")
            stack.pop()
        else:
            stack.append(seg)


def _needs_pax_bytes(raw_utf8: bytes, max_ustar: int) -> bool:
    if len(raw_utf8) > max_ustar:
        return True
    return any(b >= 0x80 or b < 0x20 for b in raw_utf8)


def _pax_record(key: str, val: str) -> bytes:
    body = f" {key}={val}\n".encode("utf-8")
    total = len(body) + 1
    while True:
        num = str(total).encode("ascii")
        if len(num) + len(body) == total:
            return num + body
        total = len(num) + len(body)


def _write_octal(buf: bytearray, off: int, width: int, val: int) -> None:
    s = f"{val:0{width - 1}o}".encode("ascii")
    if len(s) > width - 1:
        s = b"0" * (width - 1)
    buf[off : off + width - 1] = s
    buf[off + width - 1] = 0


def _make_ustar_header(
    name: str,
    mode: int,
    size: int,
    mtime: int,
    typeflag: bytes,
    linkname: str = "",
) -> bytes:
    h = bytearray(512)
    nb = name.encode("utf-8")[:100]
    h[0 : len(nb)] = nb
    _write_octal(h, 100, 8, mode & 0o7777)
    _write_octal(h, 108, 8, 0)  # deterministic uid=0
    _write_octal(h, 116, 8, 0)  # deterministic gid=0
    _write_octal(h, 124, 12, size if size <= 0o77777777777 else 0)
    _write_octal(h, 136, 12, max(0, int(mtime)))
    h[148:156] = b"        "
    h[156:157] = typeflag
    if linkname:
        lb = linkname.encode("utf-8")[:100]
        h[157 : 157 + len(lb)] = lb
    h[257:263] = b"ustar\x00"
    h[263:265] = b"00"
    chksum = sum(h)
    _write_octal(h, 148, 7, chksum)
    h[155] = ord(" ")
    return bytes(h)


@dataclass
class _TarEntry:
    disk_path: Path
    archive_path: str
    link_target: str
    size: int
    mtime: int
    mode: int
    typeflag: bytes


class TarDirStream:
    """Bounded-RAM streaming POSIX USTAR/PAX TAR reader over a local directory."""

    def __init__(self, root_dir: PathLike) -> None:
        root = Path(os.fspath(root_dir))
        if not root.is_dir():
            raise OSError(f"minbit tar: input is not a directory: {root}")

        root_name = root.name
        if not root_name or root_name in (".", ".."):
            resolved = root.resolve()
            root_name = resolved.name or "archive"

        dirs: list[_TarEntry] = []
        files: list[_TarEntry] = []
        links: list[_TarEntry] = []

        rst = os.lstat(root)
        dirs.append(
            _TarEntry(
                disk_path=root,
                archive_path=f"{root_name}/",
                link_target="",
                size=0,
                mtime=max(0, int(rst.st_mtime)),
                mode=(stat.S_IMODE(rst.st_mode) & 0o777) or 0o755,
                typeflag=b"5",
            )
        )

        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dp = Path(dirpath)
            rel_base = dp.relative_to(root)
            for name in list(dirnames) + list(filenames):
                full = dp / name
                rel = (rel_base / name).as_posix()
                try:
                    st = os.lstat(full)
                except OSError:
                    continue
                mtime = max(0, int(st.st_mtime))
                if stat.S_ISLNK(st.st_mode):
                    try:
                        target = Path(os.readlink(full)).as_posix()
                    except OSError:
                        continue
                    links.append(
                        _TarEntry(
                            disk_path=full,
                            archive_path=f"{root_name}/{rel}",
                            link_target=target,
                            size=0,
                            mtime=mtime,
                            mode=0o777,
                            typeflag=b"2",
                        )
                    )
                elif stat.S_ISDIR(st.st_mode):
                    dirs.append(
                        _TarEntry(
                            disk_path=full,
                            archive_path=f"{root_name}/{rel}/",
                            link_target="",
                            size=0,
                            mtime=mtime,
                            mode=(stat.S_IMODE(st.st_mode) & 0o777) or 0o755,
                            typeflag=b"5",
                        )
                    )
                elif stat.S_ISREG(st.st_mode):
                    files.append(
                        _TarEntry(
                            disk_path=full,
                            archive_path=f"{root_name}/{rel}",
                            link_target="",
                            size=int(st.st_size),
                            mtime=mtime,
                            mode=(stat.S_IMODE(st.st_mode) & 0o777) or 0o644,
                            typeflag=b"0",
                        )
                    )

        dirs.sort(key=lambda e: e.archive_path)
        files.sort(key=lambda e: (_lower_ext(e.archive_path), e.archive_path))
        links.sort(key=lambda e: e.archive_path)

        self._entries = dirs + files + links
        self._idx = 0
        self._hdr = b""
        self._hdr_pos = 0
        self._fp: Optional[BinaryIO] = None
        self._file_rem = 0
        self._zero_rem = 0
        self._eof_emitted = False

        self.entry_count = len(self._entries)
        self.total_bytes = 1024 + sum(self._entry_tar_bytes(e) for e in self._entries)

    @staticmethod
    def _pax_payload(e: _TarEntry) -> bytes:
        out = bytearray()
        if _needs_pax_bytes(e.archive_path.encode("utf-8"), 100):
            out.extend(_pax_record("path", e.archive_path))
        if e.typeflag == b"2" and _needs_pax_bytes(e.link_target.encode("utf-8"), 100):
            out.extend(_pax_record("linkpath", e.link_target))
        if e.size > 0o77777777777:
            out.extend(_pax_record("size", str(e.size)))
        return bytes(out)

    @classmethod
    def _entry_tar_bytes(cls, e: _TarEntry) -> int:
        total = 512
        pax = cls._pax_payload(e)
        if pax:
            total += 512 + ((len(pax) + 511) & ~511)
        if e.typeflag == b"0" and e.size > 0:
            total += (e.size + 511) & ~511
        return total

    def _stage_headers(self, e: _TarEntry, idx: int) -> bytes:
        buf = bytearray()
        pax = self._pax_payload(e)
        if pax:
            buf.extend(_make_ustar_header(f"PaxHeader/{idx}", 0o644, len(pax), e.mtime, b"x"))
            buf.extend(pax)
            pad = (512 - (len(pax) & 511)) & 511
            if pad:
                buf.extend(b"\x00" * pad)
        buf.extend(_make_ustar_header(e.archive_path, e.mode, e.size, e.mtime, e.typeflag, e.link_target))
        return bytes(buf)

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def read(self, max_bytes: int = -1) -> bytes:
        if max_bytes == 0:
            return b""
        want = _CHUNK_SIZE if max_bytes < 0 else min(max_bytes, _CHUNK_SIZE)
        out = bytearray()

        while len(out) < want:
            rem_cap = want - len(out)
            if self._hdr_pos < len(self._hdr):
                take = min(rem_cap, len(self._hdr) - self._hdr_pos)
                out.extend(self._hdr[self._hdr_pos : self._hdr_pos + take])
                self._hdr_pos += take
                continue

            if self._file_rem > 0 and self._fp is not None:
                chunk = self._fp.read(min(rem_cap, self._file_rem))
                if not chunk:
                    self.close()
                    raise OSError("minbit tar: unexpected EOF while reading file during archive creation")
                out.extend(chunk)
                self._file_rem -= len(chunk)
                if self._file_rem == 0:
                    self.close()
                continue

            if self._zero_rem > 0:
                take = min(rem_cap, self._zero_rem)
                out.extend(b"\x00" * take)
                self._zero_rem -= take
                continue

            if self._idx < len(self._entries):
                e = self._entries[self._idx]
                self._hdr = self._stage_headers(e, self._idx)
                self._hdr_pos = 0
                if e.typeflag == b"0" and e.size > 0:
                    self._fp = open(e.disk_path, "rb")
                    self._file_rem = e.size
                    self._zero_rem = (512 - (e.size & 511)) & 511
                self._idx += 1
                continue

            if not self._eof_emitted:
                self._eof_emitted = True
                self._zero_rem = 1024
                continue
            break

        return bytes(out)


def _ensure_no_symlink_components(dest_root: Path, rel_parts: list[str]) -> None:
    cur = dest_root
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"minbit tar: refused to traverse or overwrite symlink component: {cur}")


def _open_nofollow_write(full_p: Path, mode: int, force: bool) -> BinaryIO:
    """Open file for writing using kernel O_NOFOLLOW + O_EXCL on POSIX (eliminates TOCTOU)."""
    if os.name != "nt":
        flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        flags |= os.O_TRUNC if force else os.O_EXCL
        perms = (mode & 0o777) or 0o644
        try:
            fd = os.open(full_p, flags, perms)
        except FileExistsError:
            raise FileExistsError(
                f"Refusing to overwrite existing file '{full_p}' (pass -f/--force to overwrite)"
            ) from None
        except OSError as exc:
            if getattr(exc, "errno", None) == getattr(os, "ELOOP", 62):
                raise ValueError(f"minbit tar: refused to overwrite existing symlink (O_NOFOLLOW): {full_p}") from None
            raise
        if mode & 0o777:
            try:
                os.fchmod(fd, mode & 0o777)
            except (AttributeError, OSError):
                pass
        return os.fdopen(fd, "wb")
    if full_p.is_symlink():
        raise ValueError(f"minbit tar: refused to overwrite existing symlink: {full_p}")
    if full_p.exists() and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing file '{full_p}' (pass -f/--force to overwrite)"
        )
    return open(full_p, "wb")


def extract_tar_stream(
    src_stream: BinaryIO,
    dest_dir: PathLike,
    *,
    force: bool = False,
    max_entries: int = DEFAULT_MAX_ENTRIES,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> tuple[int, int, int]:
    """Safely stream-extract a POSIX/GNU TAR stream from `src_stream` into `dest_dir`."""
    dest_root = Path(os.fspath(dest_dir) or ".")
    dest_root.mkdir(parents=True, exist_ok=True)

    files_n = 0
    dirs_n = 0
    links_n = 0
    total_entries = 0

    with tarfile.open(fileobj=src_stream, mode="r|") as tf:
        for member in tf:
            is_dir = member.isdir() or member.name.endswith("/")
            clean_rel = validate_tar_relpath(
                member.name,
                allow_empty=is_dir,
                max_depth=max_depth,
                max_path_bytes=DEFAULT_MAX_PATH_BYTES,
            )
            if not clean_rel and is_dir:
                continue

            if max_entries > 0 and total_entries >= max_entries:
                raise ValueError(
                    f"minbit tar: archive exceeds max_entries limit ({max_entries}, anti-inode-bomb guard)"
                )
            total_entries += 1

            parts = clean_rel.split("/")
            full_p = dest_root.joinpath(*parts)

            if member.isdir():
                _ensure_no_symlink_components(dest_root, parts)
                full_p.mkdir(parents=True, exist_ok=True)
                dirs_n += 1
            elif member.isreg():
                _ensure_no_symlink_components(dest_root, parts[:-1])
                full_p.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(member)
                with _open_nofollow_write(full_p, member.mode, force) as dst_f:
                    if src_f is not None:
                        while True:
                            chunk = src_f.read(_CHUNK_SIZE)
                            if not chunk:
                                break
                            dst_f.write(chunk)
                files_n += 1
            elif member.issym():
                validate_tar_symlink_target(clean_rel, member.linkname)
                _ensure_no_symlink_components(dest_root, parts[:-1])
                full_p.parent.mkdir(parents=True, exist_ok=True)
                if full_p.exists() or full_p.is_symlink():
                    if not force:
                        raise FileExistsError(
                            f"Refusing to overwrite existing path '{full_p}' (pass -f/--force to overwrite)"
                        )
                    full_p.unlink()
                os.symlink(member.linkname, full_p)
                links_n += 1
            else:
                raise ValueError(
                    f"minbit tar: unsupported or unsafe TAR entry type '{member.type!r}' for '{clean_rel}'"
                )

    return files_n, dirs_n, links_n
