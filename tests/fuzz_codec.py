#!/usr/bin/env python3
"""End-to-end randomized CLI, pipe streaming, and security fuzz test for MinBit v3."""

import os
import random
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _find_minbit_bin() -> str:
    env_bin = os.environ.get("MINBIT_BIN")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    for rel in ("build/minbit", "build/minbit.exe", "build/Release/minbit.exe", "build/Debug/minbit.exe"):
        cand = os.path.join(ROOT, rel)
        if os.path.isfile(cand):
            return cand
    return os.path.join(ROOT, "build", "minbit")


MINBIT = _find_minbit_bin()


def run_roundtrip(name: str, payload: bytes, level: int, threads: int, tmpdir: str) -> None:
    src = os.path.join(tmpdir, f"{name}.in")
    arc = os.path.join(tmpdir, f"{name}.mbit")
    dst = os.path.join(tmpdir, f"{name}.out")
    with open(src, "wb") as f:
        f.write(payload)

    subprocess.run([MINBIT, "c", f"-{level}", f"-T{threads}", "-q", src, arc], check=True)
    subprocess.run([MINBIT, "t", f"-T{threads}", "-q", arc], check=True)
    subprocess.run([MINBIT, "d", f"-T{threads}", "-q", arc, dst], check=True)
    with open(dst, "rb") as f:
        restored = f.read()
    assert restored == payload, f"Round-trip mismatch on {name} (L{level} T{threads})!"
    arc_sz = os.path.getsize(arc)
    ratio = (100.0 * arc_sz / len(payload)) if payload else 0.0
    print(f"  [OK] {name:24s} L{level} T{threads}: {len(payload):>7,d} -> {arc_sz:>7,d} B ({ratio:6.2f}%)")


def test_pipe_streaming() -> None:
    # Test true stdin -> stdout compression & decompression pipe (multi-block streaming)
    rng = random.Random(98765)
    chunk = ("MinBit streaming pipe test: dữ liệu tiếng Việt UTF-8 & binary!\n").encode("utf-8") * 500
    payload = chunk + rng.randbytes(4096) + chunk

    p_enc = subprocess.run(
        [MINBIT, "c", "-0", "-T4", "--block-kb", "32", "-q"],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    assert len(p_enc.stderr) == 0, f"Unexpected stderr in quiet pipe mode: {p_enc.stderr!r}"
    comp = p_enc.stdout

    p_dec = subprocess.run(
        [MINBIT, "d", "-T4", "-q"],
        input=comp,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    assert p_dec.stdout == payload, "Pipe streaming round-trip mismatch!"
    print(f"  [OK] {'stdin->stdout pipe':24s} L0 T4: {len(payload):>7,d} -> {len(comp):>7,d} B (verified)")

    # Test CLI --max-out-mb rejection on 2 MiB zeros archive
    zeros_2mb = b"\x00" * (2 * 1024 * 1024)
    zcomp = subprocess.run(
        [MINBIT, "c", "-0", "-T1", "-q"], input=zeros_2mb, stdout=subprocess.PIPE, check=True
    ).stdout
    bad_bomb = subprocess.run(
        [MINBIT, "d", "--max-out-mb", "1", "-q"],
        input=zcomp,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert bad_bomb.returncode != 0, "Anti-zip-bomb --max-out-mb 1 failed to reject 2 MiB stream!"
    print(f"  [OK] {'anti-zip-bomb CLI':24s} rejected 2 MiB stream under --max-out-mb 1 (exit={bad_bomb.returncode})")

    # Test corrupt input rejection via CLI (must exit non-zero, never segfault/abort!)
    rng2 = random.Random(1337)
    for i in range(25):
        mut = bytearray(comp)
        pos = rng2.randrange(len(mut))
        mut[pos] ^= rng2.randrange(1, 256)
        res = subprocess.run(
            [MINBIT, "t", "-T4", "-q", "-"],
            input=bytes(mut),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert res.returncode == 2, f"Corrupt mutation #{i} returned unexpected code {res.returncode}!"
    print("  [OK] corrupt CLI fuzz        : 25/25 random bit-flip mutations rejected cleanly (exit=2)")


def main() -> None:
    rng = random.Random(2026)
    cases = [
        ("empty", b"", 1, 1),
        ("single_zero", b"\x00", 1, 1),
        ("single_ff", b"\xff", 2, 1),
        ("tiny_utf8", "Xin chào thế giới nén dữ liệu!".encode("utf-8"), 2, 1),
        ("all_zeros_64k", b"\x00" * 65536, 0, 4),
        ("periodic_17", (bytes(range(17)) * 3000), 1, 1),
        ("skewed_bits", bytes(0 if rng.random() < 0.96 else rng.randint(1, 255) for _ in range(32768)), 2, 1),
        ("incompressible_32k", rng.randbytes(32768), 1, 1),
        ("arm64_fake_elf", b"\x7fELF" + b"\x00" * 14 + b"\xb7\x00" + bytes(rng.randint(0, 255) for _ in range(16384)), 1, 1),
        ("x86_fake_elf", b"\x7fELF" + b"\x00" * 14 + b"\x3e\x00" + (b"\xe8\x12\x34\x56\x00\x90" * 2000), 1, 1),
        ("multi_blk_300k", (b"MinBit v3 streaming test line 0123456789\n" * 8000), 0, 4),
    ]

    print("Running MinBit v3 CLI end-to-end, pipe streaming & security fuzz suite...")
    with tempfile.TemporaryDirectory() as tmpdir:
        for name, data, lvl, thr in cases:
            run_roundtrip(name, data, lvl, thr, tmpdir)

        # Verify v3.4.0 shorthand single-file (.mbit) and streaming directory (.tar.mbit) CLI
        note = os.path.join(tmpdir, "quick.txt")
        with open(note, "wb") as f:
            f.write(b"Shorthand single-file round-trip!\n" * 100)
        subprocess.run([MINBIT, "-0", "-q", note], check=True)
        assert os.path.isfile(note + ".mbit")
        assert subprocess.run([MINBIT, "-0", "-q", note], stderr=subprocess.DEVNULL).returncode != 0
        os.remove(note)
        subprocess.run([MINBIT, "-q", note + ".mbit"], check=True)
        assert os.path.isfile(note)

        ds = os.path.join(tmpdir, "sample_dir")
        os.makedirs(os.path.join(ds, "sub"), exist_ok=True)
        with open(os.path.join(ds, "a.txt"), "wb") as f:
            f.write(b"Directory TAR streaming A!\n" * 100)
        with open(os.path.join(ds, "sub", "b.json"), "wb") as f:
            f.write(b'{"minbit": "3.4.0"}\n' * 100)
        subprocess.run([MINBIT, "-0", "-T2", "-q", ds], check=True)
        assert os.path.isfile(ds + ".tar.mbit")
        out_dir = os.path.join(tmpdir, "extracted")
        subprocess.run([MINBIT, "-q", ds + ".tar.mbit", "-C", out_dir], check=True)
        with open(os.path.join(out_dir, "sample_dir", "sub", "b.json"), "rb") as f:
            assert f.read() == b'{"minbit": "3.4.0"}\n' * 100

        # Verify v3.5.0 --max-entries guard & atomic output cleanup on failure
        r_ent = subprocess.run(
            [MINBIT, "-q", ds + ".tar.mbit", "-C", os.path.join(tmpdir, "ent_jail"), "--max-entries", "1"],
            stderr=subprocess.DEVNULL,
        )
        assert r_ent.returncode != 0
        corrupt_path = os.path.join(tmpdir, "corrupt.mbit")
        with open(ds + ".tar.mbit", "rb") as f:
            raw_arc = f.read()
        with open(corrupt_path, "wb") as f:
            f.write(raw_arc[:-10])
        atomic_dst = os.path.join(tmpdir, "should_not_exist.out")
        r_corrupt = subprocess.run(
            [MINBIT, "d", "-q", corrupt_path, atomic_dst], stderr=subprocess.DEVNULL
        )
        assert r_corrupt.returncode != 0
        assert not os.path.exists(atomic_dst)
        assert not any(".minbit.tmp." in fn for fn in os.listdir(tmpdir))
        print("  [OK] shorthand .mbit, .tar.mbit, --max-entries & atomic cleanup CLI (verified)")
    test_pipe_streaming()
    print("ALL CLI STREAMING & SECURITY FUZZ TESTS PASSED!")


if __name__ == "__main__":
    main()
