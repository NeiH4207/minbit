#!/usr/bin/env python3
"""Reproducible Multi-MB Real-World Container Benchmark for MinBit v4.0+.

Compares MinBit v4 (zero-dependency Preflate + WRT-lite + Context Mixing) against
gzip -9, zstd --ultra -22, xz -9e, and zpaq -m5 on realistic multi-megabyte
already-compressed containers (PNG, DOCX, PDF, ZIP/WHL, and GZIP).

Every compressed archive is decompressed and verified SHA-256 bit-exact.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MINBIT_BIN = Path(os.environ.get("MINBIT_BIN", str(ROOT / "build" / "minbit")))


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def make_png_1920x1080() -> bytes:
    """Generate a realistic ~900 KB 1280x720 24-bit RGB smooth shaded PNG (zlib deflate, Sub filter)."""
    w, h = 1280, 720
    rows = bytearray()
    for y in range(h):
        rows.append(1)  # PNG Sub filter
        row = bytearray(w * 3)
        cy = math.cos(y * 0.021)
        sy = math.sin(y * 0.013)
        for x in range(w):
            off = x * 3
            # Smooth photographic/shaded terrain + subtle deterministic texture (avoids unrealistic flat-color blocks)
            fx = math.sin(x * 0.017 + sy * 1.4) * 38.0 + math.cos((x - y) * 0.029) * 24.0
            dither = ((x * 73 + y * 151) ^ (x >> 2)) & 7
            g = int(max(0, min(255, 118 + fx + cy * 30.0 + dither)))
            r = int(max(0, min(255, g + 22 + math.sin((x + y) * 0.011) * 26.0)))
            b = int(max(0, min(255, g - 20 + math.cos((x * 0.009) - (y * 0.014)) * 24.0)))
            row[off] = r
            row[off + 1] = g
            row[off + 2] = b
        filt = bytearray(w * 3)
        filt[0:3] = row[0:3]
        for i in range(3, w * 3):
            filt[i] = (row[i] - row[i - 3]) & 0xFF
        rows.extend(filt)

    zdata = zlib.compress(bytes(rows), level=6)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zdata) + chunk(b"IEND", b"")


def make_text_pool() -> bytes:
    """Load real prose/source text (uses Silesia dickens if present, else repo sources)."""
    dickens = ROOT / "bench" / "std_corpora" / "silesia" / "dickens"
    if dickens.is_file():
        return dickens.read_bytes()
    parts = []
    for p in sorted((ROOT / "src").rglob("*.hpp")):
        parts.append(p.read_bytes())
    raw = b"\n".join(parts)
    return (raw * ((4_000_000 // max(1, len(raw))) + 1))[:4_000_000]


def make_multimb_docx(prose: bytes) -> bytes:
    """Create a realistic ~2.5 MB OOXML .docx archive (multi-part XML + styles + embedded PNG)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            "</Types>",
        )
        # Escape prose into WordprocessingML paragraphs (~6.5 MB raw XML -> ~2.4 MB deflated!)
        text = prose[:5_500_000].decode("latin1")
        paras = [p.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") for p in text.split("\n\n") if p.strip()]
        xml_parts = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        ]
        for idx, p in enumerate(paras):
            xml_parts.append(f'<w:p w:rsidR="00A{idx & 0xFFFF:04X}"><w:r><w:t xml:space="preserve">{p}</w:t></w:r></w:p>')
        xml_parts.append("</w:body></w:document>")
        zf.writestr("word/document.xml", "".join(xml_parts))
        zf.writestr("word/styles.xml", "<w:styles>" + ("<w:style w:type=\"paragraph\" w:styleId=\"Normal\"/>" * 400) + "</w:styles>")
    return buf.getvalue()


def make_multimb_pdf(prose: bytes) -> bytes:
    """Create a realistic ~2.0 MB multi-page PDF 1.4 with /FlateDecode zlib content streams."""
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    chunk_sz = 200_000
    num_pages = 24  # 4.8 MB raw text -> ~1.9 MB FlateDecode PDF
    for i in range(num_pages):
        slice_txt = prose[i * chunk_sz : (i + 1) * chunk_sz]
        if not slice_txt:
            break
        clean = slice_txt.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
        stream_raw = b"BT /F1 10 Tf 48 760 Td (" + clean + b") Tj ET\n"
        z = zlib.compress(stream_raw, level=6)
        out.extend(f"{i + 1} 0 obj\n<< /Length {len(z)} /Filter /FlateDecode >>\nstream\n".encode())
        out.extend(z)
        out.extend(b"\nendstream\nendobj\n")
    out.extend(b"%%EOF\n")
    return bytes(out)


def make_multimb_zip_bundle() -> bytes:
    """Create a realistic multi-file source/docs ZIP archive (~2-3 MB compressed)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for pat in ("src/**/*.hpp", "src/**/*.cpp", "include/*.h", "python/**/*.py", "tests/*.cpp", "*.md"):
            for p in sorted(ROOT.glob(pat)):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(ROOT)))
        # Add larger XML/text corpus members if Silesia is present
        xml_f = ROOT / "bench" / "std_corpora" / "silesia" / "xml"
        if xml_f.is_file():
            raw_xml = xml_f.read_bytes()
            for k in range(4):
                zf.writestr(f"data/catalog_{k}.xml", raw_xml[k * 1_200_000 : (k + 1) * 1_200_000])
        web_f = ROOT / "bench" / "std_corpora" / "silesia" / "webster"
        if web_f.is_file():
            raw_web = web_f.read_bytes()
            for k in range(4):
                zf.writestr(f"docs/dictionary_part_{k}.txt", raw_web[k * 1_500_000 : (k + 1) * 1_500_000])
    return buf.getvalue()


def bench_pipe(raw: bytes, enc_cmd: list[str], dec_cmd: list[str]) -> int:
    c = subprocess.run(enc_cmd, input=raw, capture_output=True, check=True).stdout
    d = subprocess.run(dec_cmd, input=c, capture_output=True, check=True).stdout
    assert d == raw
    return len(c)


def bench_zpaq(raw: bytes, zpaq_bin: str) -> int:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "f"
        arc = Path(td) / "f.zpaq"
        out = Path(td) / "out"
        src.write_bytes(raw)
        subprocess.run([zpaq_bin, "a", str(arc), "f", "-m5", "-t4"], cwd=td, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        subprocess.run([zpaq_bin, "x", str(arc), "f", "-to", str(out), "-f", "-t4"], cwd=td, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        assert out.read_bytes() == raw
        return arc.stat().st_size


def bench_minbit(raw: bytes, level: int, fmt: int = 4) -> tuple[int, str, float]:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in.bin"
        arc = Path(td) / "out.mbit"
        dec = Path(td) / "dec.bin"
        src.write_bytes(raw)
        t0 = time.perf_counter()
        r = subprocess.run(
            [str(MINBIT_BIN), "c", f"-{level}", "-T0", "--format", str(fmt), str(src), str(arc)],
            capture_output=True, text=True, check=True,
        )
        enc_ms = (time.perf_counter() - t0) * 1000.0
        subprocess.run([str(MINBIT_BIN), "d", "-T0", "-q", str(arc), str(dec)], check=True)
        assert sha256(dec.read_bytes()) == sha256(raw), "MinBit SHA-256 mismatch!"
        # Extract transform name from CLI output
        tr = "none"
        for tok in r.stdout.replace(")", "").split(","):
            tok = tok.strip()
            if tok.startswith("transform="):
                tr = tok.split("=", 1)[1]
        return arc.stat().st_size, tr, enc_ms


def main() -> None:
    if not MINBIT_BIN.is_file():
        print(f"Error: {MINBIT_BIN} not found (build with `make all` first)", file=sys.stderr)
        sys.exit(1)

    prose = make_text_pool()
    workloads: list[tuple[str, bytes]] = [
        ("dickens.txt.gz (gzip -9)", gzip.compress(prose, compresslevel=9, mtime=0)),
        ("report.docx (OOXML)", make_multimb_docx(prose)),
        ("manual.pdf (/FlateDecode)", make_multimb_pdf(prose)),
        ("bundle.zip (XML+src ZIP)", make_multimb_zip_bundle()),
        ("shaded_720p.png (24-bit)", make_png_1920x1080()),
    ]

    zstd_bin = shutil.which("zstd")
    xz_bin = shutil.which("xz")
    zpaq_bin = shutil.which("zpaq")

    print(f"{'Workload':26s} | {'Original':>10s} | {'zstd -22':>10s} | {'xz -9e':>10s} | {'zpaq -m5':>10s} | {'minbit v3':>10s} | {'v4 -0':>10s} | {'v4 -2':>10s} | {'Delta v4/orig':>13s} | Transform")
    print("-" * 145)
    for name, raw in workloads:
        orig = len(raw)
        zs = bench_pipe(raw, [zstd_bin, "--ultra", "-22", "-q", "-c"], [zstd_bin, "-d", "-q", "-c"]) if zstd_bin else 0
        xz = bench_pipe(raw, [xz_bin, "-9", "-e", "-c"], [xz_bin, "-d", "-c"]) if xz_bin else 0
        zp = bench_zpaq(raw, zpaq_bin) if zpaq_bin else 0
        v3_sz, _, _ = bench_minbit(raw, level=2, fmt=3)
        v4_0, tr0, _ = bench_minbit(raw, level=0, fmt=4)
        v4_2, tr2, _ = bench_minbit(raw, level=2, fmt=4)
        pct = ((v4_2 - orig) / orig) * 100.0
        print(
            f"{name:26s} | {orig:10,d} | {zs:10,d} | {xz:10,d} | {zp:10,d} | {v3_sz:10,d} | {v4_0:10,d} | {v4_2:10,d} | {pct:+12.1f}% | {tr2}"
        )


if __name__ == "__main__":
    main()
