#!/usr/bin/env python3
"""
Generate a diverse, realistic, general-purpose lossless compression benchmark corpus
spanning 8 distinct data modalities (~3.6 MB total):
  1. 01_python_code.py       : Real Python 3.12 stdlib source code
  2. 02_english_prose.txt    : Real English technical documentation (Python Reference Manual)
  3. 03_dictionary_words.txt : Webster's 2nd International Dictionary (/usr/share/dict/words)
  4. 04_json_metadata.json   : Real production conda-meta JSON manifests (nested JSON + SHA256s)
  5. 05_arm64_binary.bin     : Real compiled ARM64 Mach-O executable binary
  6. 06_raw_image_gray.pgm   : 512x512 8-bit grayscale natural-like 2D scene (gradients + edges + noise)
  7. 07_sensor_timeseries.bin: 20,000 x 16-byte fixed binary telemetry records (uint32/float32/int16)
  8. 08_mixed_archive.bin    : Heterogeneous non-stationary stream mixing code, JSON, prose, binary, UTF-8 Vietnamese
"""

import glob
import math
import os
import random
import struct
import sys

CORPUS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus")
TARGET_SIZE = 512 * 1024  # 512 KB per text/code/json file


def write_bytes(name: str, data: bytes) -> None:
    path = os.path.join(CORPUS_DIR, name)
    with open(path, "wb") as f:
        f.write(data)
    print(f"  created {name:28s} : {len(data):>10,d} bytes")


def make_python_code() -> bytes:
    paths = sorted(glob.glob("/opt/anaconda3/lib/python3.12/*.py"))
    chunks = []
    total = 0
    for p in paths:
        if os.path.basename(p).startswith("_"):
            continue
        with open(p, "rb") as f:
            b = f.read()
        chunks.append(b)
        total += len(b)
        if total >= TARGET_SIZE:
            break
    return b"".join(chunks)[:TARGET_SIZE]


def make_english_prose() -> bytes:
    topics_path = "/opt/anaconda3/lib/python3.12/pydoc_data/topics.py"
    with open(topics_path, "rb") as f:
        raw = f.read()
    # Extract clean English documentation paragraphs (strip leading dict wrapper)
    start = raw.find(b"topics = {")
    data = raw[start:] if start >= 0 else raw
    return data[:TARGET_SIZE]


def make_dictionary_words() -> bytes:
    with open("/usr/share/dict/words", "rb") as f:
        return f.read(TARGET_SIZE)


def make_json_metadata() -> bytes:
    paths = sorted(glob.glob("/opt/anaconda3/conda-meta/*.json"))
    chunks = []
    total = 0
    for p in paths:
        with open(p, "rb") as f:
            b = f.read()
        chunks.append(b)
        chunks.append(b"\n")
        total += len(b) + 1
        if total >= TARGET_SIZE:
            break
    return b"".join(chunks)[:TARGET_SIZE]


def make_arm64_binary() -> bytes:
    # Prefer a real ARM64 Mach-O executable (~300-600 KB)
    candidates = [
        os.path.realpath("/opt/homebrew/bin/lz4"),
        os.path.realpath("/opt/homebrew/bin/brotli"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "minbit"),
        "/bin/zsh",
    ]
    for c in candidates:
        if os.path.isfile(c) and os.path.getsize(c) >= 100_000:
            with open(c, "rb") as f:
                data = f.read(TARGET_SIZE)
            return data
    raise RuntimeError("No ARM64 binary candidate found")


def make_raw_image_gray() -> bytes:
    """512x512 8-bit grayscale PGM image with smooth illumination, sharp shapes, texture, and mild noise."""
    w, h = 512, 512
    rng = random.Random(2026)
    header = f"P5\n{w} {h}\n255\n".encode("ascii")
    pixels = bytearray(w * h)
    for y in range(h):
        ny = y / h
        for x in range(w):
            nx = x / w
            # Multi-frequency smooth terrain + circular spotlight + sharp geometric overlay
            val = (
                120.0
                + 50.0 * math.sin(2.0 * math.pi * (nx * 1.5 + ny * 0.7))
                + 28.0 * math.cos(2.0 * math.pi * (nx * 3.1 - ny * 2.4))
                + 15.0 * math.sin(2.0 * math.pi * (nx * 6.0 + ny * 5.0))
            )
            dx, dy = nx - 0.55, ny - 0.42
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < 0.22:
                val += 45.0 * (1.0 - dist / 0.22)
            if 0.12 <= nx <= 0.34 and 0.60 <= ny <= 0.85:
                val = 40.0 + 180.0 * ((nx - 0.12) / 0.22)
            # Subtle realistic camera sensor noise (+/- 1..2 LSBs)
            val += rng.gauss(0.0, 1.35)
            pixels[y * w + x] = max(0, min(255, int(round(val))))
    return header + bytes(pixels)


def make_sensor_timeseries() -> bytes:
    """20,000 x 16-byte fixed binary records: <I f f h h> (timestamp, temp, pressure, ax, ay)."""
    rng = random.Random(314159)
    n = 20000
    buf = bytearray()
    ts = 1700000000
    temp = 24.5
    press = 1013.25
    ax = 0
    ay = 100
    for i in range(n):
        ts += 10 + (i % 3 == 0)  # regular ~10ms sampling with tiny jitter
        temp += 0.015 * math.sin(i * 0.005) + rng.gauss(0.0, 0.008)
        press += 0.004 * math.cos(i * 0.002) + rng.gauss(0.0, 0.005)
        ax = max(-32000, min(32000, int(round(ax * 0.96 + 40.0 * math.sin(i * 0.03) + rng.gauss(0, 6)))))
        ay = max(-32000, min(32000, int(round(ay * 0.96 + 35.0 * math.cos(i * 0.02) + rng.gauss(0, 6)))))
        buf += struct.pack("<Iffhh", ts, temp, press, ax, ay)
    return bytes(buf)


def make_vietnamese_utf8(size_bytes: int) -> bytes:
    """Rich UTF-8 Vietnamese technical text covering information theory & data compression."""
    paragraphs = [
        "Định lý mã hóa nguồn của Claude Shannon khẳng định rằng tốc độ nén trung bình tối ưu của một nguồn tin rời rạc không thể nhỏ hơn entropy H(X) tính bằng bit trên mỗi ký hiệu. Trong thực tế, việc tiến gần tới giới hạn lý thuyết này phụ thuộc hoàn toàn vào chất lượng mô hình xác suất dự đoán ký hiệu tiếp theo dựa trên toàn bộ lịch sử quan sát.\n",
        "Kiến trúc trộn ngữ cảnh (Context Mixing) vượt trội so với các phương pháp dựa trên từ điển như LZ77 hay LZMA nhờ khả năng kết hợp đồng thời hàng chục mô hình thống kê độc lập: ngữ cảnh bậc cao theo byte, ngữ cảnh thưa theo bước nhảy, mô hình từ vựng hỗ trợ đa ngôn ngữ UTF-8, mô hình đối sánh chuỗi dài và mô hình bản ghi hai chiều tự động nhận diện chu kỳ cột.\n",
        "Ở tầng trộn phi tuyến, các xác suất dự đoán được biến đổi sang không gian log-odds thông qua hàm logit (stretch), sau đó kết hợp bằng hồi quy logistic trực tuyến tối ưu hóa trực tiếp hàm mất mát cross-entropy. Cuối cùng, bộ ước lượng ký hiệu thứ cấp (SSE / APM) tinh chỉnh sai lệch phân bố theo ngữ cảnh cục bộ trước khi chuyển sang bộ mã hóa số học nhị phân.\n",
        "Đối với dữ liệu nhị phân thực thi như tệp Mach-O trên kiến trúc Apple Silicon ARM64 hoặc tệp ELF trên x86-64, bộ lọc biến đổi địa chỉ nhánh tương đối sang tuyệt đối (BCJ) hoàn toàn song ánh giúp gom nhóm các lời gọi hàm lặp lại, cải thiện rõ rệt khả năng dự đoán mà vẫn đảm bảo giải nén chính xác từng bit.\n",
        "Khi đánh giá hiệu quả của thuật toán nén không mất dữ liệu tổng quát, ta cần kiểm thử trên nhiều loại dữ liệu khác nhau: mã nguồn chương trình, tài liệu văn bản tự nhiên, từ điển ngôn ngữ, siêu dữ liệu JSON lồng nhau, mã máy biên dịch, ảnh xám chưa nén, chuỗi thời gian cảm biến và kho lưu trữ hỗn hợp phi dừng.\n",
    ]
    rng = random.Random(20261129)
    out = bytearray()
    idx = 0
    while len(out) < size_bytes:
        p = paragraphs[idx % len(paragraphs)]
        # Introduce realistic non-identical variations (section numbers, metrics, dates)
        header = f"## Mục {idx + 1}.{rng.randint(1, 9)} — Thí nghiệm #{1000 + idx} (H ≈ {rng.uniform(1.15, 4.85):.3f} bpb)\n"
        out += header.encode("utf-8")
        out += p.encode("utf-8")
        idx += 1
    return bytes(out[:size_bytes])


def make_mixed_archive(py_b: bytes, en_b: bytes, json_b: bytes, bin_b: bytes) -> bytes:
    """Concatenate distinct modalities inside a single stream to test non-stationary regime adaptation."""
    vn_b = make_vietnamese_utf8(128 * 1024)
    return (
        py_b[:128 * 1024]
        + json_b[:128 * 1024]
        + en_b[:128 * 1024]
        + vn_b
        + bin_b[:128 * 1024]
    )


def main() -> None:
    os.makedirs(CORPUS_DIR, exist_ok=True)
    print(f"Generating MinBit benchmark corpus in {CORPUS_DIR} ...")
    py_b = make_python_code()
    en_b = make_english_prose()
    dict_b = make_dictionary_words()
    json_b = make_json_metadata()
    bin_b = make_arm64_binary()
    img_b = make_raw_image_gray()
    ts_b = make_sensor_timeseries()
    mix_b = make_mixed_archive(py_b, en_b, json_b, bin_b)

    write_bytes("01_python_code.py", py_b)
    write_bytes("02_english_prose.txt", en_b)
    write_bytes("03_dictionary_words.txt", dict_b)
    write_bytes("04_json_metadata.json", json_b)
    write_bytes("05_arm64_binary.bin", bin_b)
    write_bytes("06_raw_image_gray.pgm", img_b)
    write_bytes("07_sensor_timeseries.bin", ts_b)
    write_bytes("08_mixed_archive.bin", mix_b)

    total = sum(len(x) for x in [py_b, en_b, dict_b, json_b, bin_b, img_b, ts_b, mix_b])
    print(f"Total corpus size: {total:,d} bytes ({total / (1024 * 1024):.2f} MiB)")


if __name__ == "__main__":
    main()
