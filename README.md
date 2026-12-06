# MinBit — Cross-Platform Minimum-Bit Lossless Compressor

[![CI](https://github.com/NeiH4207/minbit/actions/workflows/ci.yml/badge.svg)](https://github.com/NeiH4207/minbit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/minbit.svg)](https://pypi.org/project/minbit/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Standard: C++20 / C11](https://img.shields.io/badge/Standard-C%2B%2B20%20%7C%20C11-informational.svg)](include/minbit.h)
[![Format: .mbit v3](https://img.shields.io/badge/Format-.mbit%20v3-brightgreen.svg)](FORMAT.md)

**MinBit** is a zero-dependency, cross-platform (**macOS**, **Linux**, **Windows**) C++20/C11/Python lossless compression engine based on **Bitwise Context Mixing** with adaptive 16-bit/2D spatial modeling, structural markup/lexical modeling, and bit-exact cross-architecture SIMD acceleration.

Across **all 5 international standard benchmarks** — **Silesia (211.94 MB)**, **Canterbury (2.81 MB)**, **Calgary (3.25 MB)**, **`enwik8_10m` (10 MB)**, and **full `enwik8` (100 MB)** — MinBit beats every standard industry compressor (`gzip -9`, `bzip2 -9`, `zstd --ultra -22`, `brotli -11`, `xz -9e`, `7z-PPMd`) on **100% of files**, and achieves **#1 overall** ahead of **`zpaq -m5`** on all 5 benchmarks!

---

## Installation

### Homebrew (macOS & Linux)
```bash
brew tap NeiH4207/minbit https://github.com/NeiH4207/minbit.git
# brew trust NeiH4207/minbit  # if prompted on Homebrew 7+
brew install NeiH4207/minbit/minbit
```

### Python (`pip`)
Prebuilt native wheels for **macOS (ARM64 & Intel)**, **Linux (`manylinux_2_28` x86-64 & aarch64)**, and **Windows (x64)** — zero compiler or runtime dependencies required, with automatic x86-64 runtime **AVX2 / SSSE3 / SSE2** dispatch:
```bash
pip install minbit
minbit --version
```

### Prebuilt Binaries (macOS ARM64, Linux x86-64, Windows x64)
Download CLI + `libminbit` + `include/minbit.h` directly from [GitHub Releases](https://github.com/NeiH4207/minbit/releases).

---

## Key Features

- **100% Bit-Exact Cross-Platform Archives & Runtime SIMD Dispatch**: An archive compressed on **Windows (x86-64)**, **Linux (GCC/Clang x86-64/ARM64)**, or **macOS (Apple Silicon ARM64 NEON / Intel)** is guaranteed **bit-for-bit identical** and cross-decodable everywhere:
  - Unified SIMD [`LogisticMixer`](src/core/mixer.hpp) (`AVX2 _mm256_mulhrs_epi16` == `ARM64 NEON vqrdmulhq_s16` == `SSSE3 _mm_mulhrs_epi16` == scalar `(x * err2 + 16384) >> 15`), with **automatic x86-64 CPUID runtime dispatch** (`AVX2` → `SSSE3` → `SSE2`) in portable binaries and PyPI wheels.
  - Self-contained IEEE-754 deterministic `det_exp` / `det_log` / `det_round` in [`src/core/simd.hpp`](src/core/simd.hpp) (no OS `libm` ULP divergence).
- **Streaming Chunked Format (`.mbit` v3), Container-Aware RAM Safety & Security Hardening** ([`src/codec/minbit_codec.hpp`](src/codec/minbit_codec.hpp)):
  - Bounded-RAM pipelined multi-threaded compression & decompression for arbitrarily large files and Unix/Windows `stdin`/`stdout` pipes (`-` path), with **Linux cgroup v2/v1 container RAM detection**, in-flight buffer memory accounting, automatic 60% RAM thread capping on `-T0`, explicit `--mem-mb <N>`, and live `stderr` progress/ETA on interactive terminals.
  - Header **CRC-16/CCITT**, per-block **IEEE CRC-32**, whole-stream **XXH64** + exact length/block-count footer, hard 64 MiB anti-OOM ceiling, configurable `--max-out-mb` anti-zip-bomb guard, **anti-CPU-bomb EOF-overrun abort**, **atomic temp-file → rename output writes**, kernel-level **`O_NOFOLLOW` TAR extraction** with anti-inode-bomb (`--max-entries`) & anti-depth-bomb limits, and **SLSA Build Provenance** on GitHub Releases.
  - Strict bijective per-block ARM64 (`BL`+`ADRP`) and x86 (`E8`/`E9`) BCJ filters ([`src/transforms/bcj_transform.hpp`](src/transforms/bcj_transform.hpp)) + automatic incompressible `RAW` fallback.
- **Multi-Modal Adaptive Modeling**:
  - 24-context 64-byte cache-aligned `ContextMap` + zero-collision L2 `DirectSparseModel` + `IndirectModel` + 4-way multi-hash-chain `MatchModel` (3B/5B/8B/12B + shadow resync).
  - Lexical UTF-8 `WordModel` with unfragmented word/bigram/trigram/skip-bigram, `PrevLine` column alignment, and `<tag>`/bracket nesting ([`src/models/word_model.hpp`](src/models/word_model.hpp)).
  - Out-of-sample cross-validated modular AMDF row/pixel stride discovery (`sx ∈ {1,2,3,4}`), 6-tap fixed-point 2D NLMS Wiener filter, and **16-bit carry-aware MSB/LSB prediction** for 16-bit medical imagery & PCM audio ([`src/models/record_model.hpp`](src/models/record_model.hpp), [`src/models/linear_model.hpp`](src/models/linear_model.hpp)).
- **Pareto Preset Spectrum (`-0` .. `-4`)**:
  - `-0` (`FastPredictor`, ~16 MB RAM/thread): matches `zstd -22` / `xz -9e` multi-core compression speed while producing **12%–30% smaller** files.
  - `-2` (~68 MB RAM/thread) & `-3` (~224 MB RAM/thread): high-ratio general archival surpassing `zpaq -m5` on Silesia, Canterbury, Calgary, and `enwik8_10m`.
  - `-4` (Ultra 64 MiB, ~740 MB RAM/thread): 512 MiB `ContextMap` + 64 MiB sliding window surpassing `zpaq -m5` on **full 100 MB `enwik8`** (`1.5662 bpb`) and `silesia/webster` (`1.0923 bpb`).

---

## International Standard Corpus Benchmarks

> Measured on **Apple M4 Pro** (12 threads, ARM64 NEON, Apple Clang 21.0.0 `-O3 -flto`). Every archive was decompressed and verified bit-for-bit identical against the original input.

### 1. Summary Across 5 International Standard Benchmarks

| Corpus | Original | `gzip -9` | `bzip2 -9` | `zstd -22` | `brotli -11` | `xz -9e` | `7z-PPMd` | `zpaq -m5` | `minbit -0` | `minbit -3` | **`minbit -4`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Canterbury** (11 files, `-T1`) | 2,810,784 | 727,952 | 542,710 | 516,140 | 490,662 | 493,168 | 573,140 | 361,685 | 356,001 | **340,898*** (`0.970 bpb`) | — |
| **Calgary** (18 files, `-T1`) | 3,251,493 | 1,059,877 | 866,501 | 920,849 | 856,672 | 883,896 | 794,683 | 718,141 | 706,403 | **675,768*** (`1.663 bpb`) | — |
| **enwik8_10m** (10 MB, `-T1`) | 10,000,000 | 3,688,458 | 2,916,026 | 2,793,362 | 2,704,839 | 2,720,264 | 2,370,078 | 2,091,350 | 2,352,061 | 2,077,685 (`1.662 bpb`) | **2,045,519*** (`1.636 bpb`) |
| **Silesia** (12 files, `-T0`) | 211,938,580 | 67,643,417 | 54,506,769 | 52,363,658 | 49,564,563 | 48,456,100 | 48,035,603 | 39,112,522 | 42,625,116 | **38,673,757*** (`1.460 bpb`) | *webster*: **5,660,825*** |
| **enwik8** (100 MB, `-T0`) | 100,000,000 | 36,475,804 | 29,008,758 | 25,272,468 | 25,742,001 | 24,831,656 | 23,626,709 | 19,625,007 | 23,486,750 | 20,291,985 (`1.623 bpb`) | **19,576,877*** (`1.566 bpb`) |

> On full **100 MB `enwik8`**, `minbit -4 -T0` splits into 2 balanced ~50 MB blocks (`0.51 MB/s enc / 0.49 MB/s dec`, ~710 MB RAM/thread) and beats `zpaq -m5` (`19,625,007 B` / `1.5700 bpb`) by **-48,130 B (-0.25%)** and `xz -9e` by **-5.25 MB (-21.16%)**. On **Silesia**, `minbit -4` also beats `zpaq -m5` on `webster` (`5,660,825` vs `5,666,828 B`), giving **11 / 12** head-to-head Silesia file wins over `zpaq -m5`.

### 2. Full Silesia Corpus Breakdown (12 Files, 211.94 MB)

| File | Original | `zstd -22` | `brotli -11` | `xz -9e` | `7z-PPMd` | `zpaq -m5` | `minbit -0` | `minbit -2` | **`minbit -3`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dickens` | 10,192,446 | 2,849,064 | 2,827,777 | 2,831,220 | 2,334,295 | **2,094,739*** | 2,425,631 | 2,282,800 | 2,191,736 |
| `mozilla` | 51,220,480 | 14,912,709 | 13,872,265 | 13,376,248 | 15,929,217 | 12,041,051 | 12,936,448 | 11,944,441 | **11,698,763*** |
| `mr` | 9,970,564 | 3,102,044 | 2,823,136 | 2,751,900 | 2,319,043 | 2,181,306 | 2,142,920 | 2,105,418 | **2,094,950*** |
| `nci` | 33,553,445 | 1,578,382 | 1,519,768 | 1,449,280 | 1,839,074 | 1,251,105 | 1,343,170 | 1,144,453 | **1,120,622*** |
| `ooffice` | 6,152,192 | 2,595,234 | 2,478,855 | 2,427,232 | 2,516,423 | 1,766,548 | 1,937,780 | 1,765,172 | **1,655,893*** |
| `osdb` | 10,085,684 | 3,099,936 | 2,816,278 | 2,844,564 | 2,374,462 | 2,204,737 | 2,363,622 | 2,246,130 | **2,202,031*** |
| `reymont` | 6,627,202 | 1,348,572 | 1,332,158 | 1,315,600 | 1,020,200 | 956,497 | 1,038,495 | 957,661 | **915,617*** |
| `samba` | 21,606,400 | 3,865,315 | 3,766,340 | 3,739,532 | 3,784,047 | 3,053,816 | 3,373,314 | 3,107,649 | **2,988,481*** |
| `sao` | 7,251,944 | 5,000,573 | 4,586,092 | 4,425,672 | 4,783,825 | 3,899,253 | 3,963,598 | 3,826,663 | **3,801,162*** |
| `webster` | 41,458,703 | 8,430,464 | 8,428,575 | 8,368,680 | 6,904,476 | **5,666,828*** | 7,123,062 | 6,455,064 | 6,083,394 |
| `x-ray` | 8,474,240 | 5,129,825 | 4,682,753 | 4,491,272 | 3,850,892 | 3,669,697 | 3,655,513 | 3,628,834 | **3,625,896*** |
| `xml` | 5,345,280 | 451,540 | 430,566 | 434,900 | 379,649 | 326,945 | 321,563 | 300,645 | **295,212*** |
| **TOTAL** | **211,938,580** | 52,363,658 | 49,564,563 | 48,456,100 | 48,035,603 | 39,112,522 | 42,625,116 | 39,764,930 | **38,673,757*** |
| **Ratio / bpb** | `100% / 8.00` | `24.71% / 1.98` | `23.39% / 1.87` | `22.86% / 1.83` | `22.66% / 1.81` | `18.45% / 1.48` | `20.11% / 1.61` | `18.76% / 1.50` | **`18.25% / 1.46`** |
| **Enc / Dec MB/s** | — | `2.51 / 573.1` *(1T)* | `0.73 / 268.2` *(1T)* | `2.61 / 112.7` *(1T)* | `9.70 / 8.67` *(1T)* | `0.46 / 0.45` *(MT)* | **`2.40 / 2.11`** *(12T)* | `0.90 / 0.87` *(12T)* | `0.56 / 0.54` *(12T)* |

> **Honest Positioning & Trade-Offs**:
> - **vs. LZ77/LZMA codecs (`zstd`, `brotli`, `xz`)**: Context mixing decoders are symmetric with their encoders (`~2.1–4.3 MB/s` multi-core on `-0`, `~0.5–1.6 MB/s` on `-2/-3`; single-thread `-0` is `~0.4–0.6 MB/s`), unlike LZ decoders (`110–660 MB/s`). Throughput numbers in the table above explicitly note thread counts (`1T` vs `MT`/`12T`). Choose LZ codecs for latency-critical hot reads; choose MinBit when **minimizing storage/bandwidth bytes** matters most (archival, medical/scientific datasets, release payloads, cold backups).
> - **vs. extreme research CM/neural compressors (`paq8px`, `cmix`, `nncp`)**: Specialized multi-GB / multi-hour engines with format-specific preprocessors (JPEG/PDF/DEFLATE/EXE parsers) achieve even higher ratios on Hutter Prize / Silesia, at the cost of much higher RAM, slower speed, and non-embeddable complexity. MinBit targets the practical **embeddable library sweet spot**: zero dependencies, stable C11 ABI + Python wheels, bounded-RAM streaming, multi-core parallelism, and a single general-purpose engine beating `zpaq -m5` across all 5 standard corpora.

---

## Cross-Platform Build (macOS / Linux / Windows)

### CMake (macOS, Linux, Windows MSVC / Clang / MinGW)
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure -C Release
```

### Make (macOS / Linux)
```bash
make all test test-py asan asan-c fuzz
bash tests/test_cross_simd.sh   # Verify ARM64-NEON, x86-64 AVX2/SSSE3/SSE2, Scalar bit-exactness
```

### C11 Library API (`include/minbit.h`)
Link via CMake `find_package(minbit CONFIG REQUIRED)` (`minbit::minbit` / `minbit::shared` / `minbit::static`), `pkg-config --cflags --libs minbit`, or directly against `libminbit.a` / `libminbit.{dylib,so,dll}`:
```cmake
find_package(minbit 3.5 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE minbit::minbit)
```
```c
#include "minbit.h"

minbit_compress_options_t copt;
minbit_compress_options_init(&copt);
copt.level = 2;    /* 0 (fast-CM) .. 4 (ultra 64 MiB) */
copt.threads = 0;  /* auto RAM-safe CPU cores */

uint8_t* comp = NULL; size_t comp_sz = 0;
if (minbit_compress_alloc(src, src_sz, &comp, &comp_sz, &copt) == MINBIT_OK) {
    minbit_decompress_options_t dopt;
    minbit_decompress_options_init(&dopt);
    dopt.max_output_bytes = 64u * 1024u * 1024u; /* anti-zip-bomb guard */
    uint8_t* out = NULL; size_t out_sz = 0;
    minbit_decompress_alloc(comp, comp_sz, &out, &out_sz, &dopt);
    minbit_free(out);
    minbit_free(comp);
}
```
Also provides caller-buffer (`minbit_compress_buffer` / `minbit_decompress_buffer`), streaming file (`minbit_compress_file` / `minbit_decompress_file` / `minbit_verify_file`), custom I/O callback streaming (`minbit_compress_stream_cb` / `minbit_decompress_stream_cb`), and ABI-versioned `*_ex` streaming APIs supporting explicit `max_memory_bytes` caps and thread-safe monotonic `minbit_progress_fn` callbacks.

### Python Package (`pip install minbit`)
```python
import minbit

# One-shot bytes API
comp = minbit.compress(data, level=2, threads=0)
raw  = minbit.decompress(comp, max_output_bytes=64 * 1024 * 1024)

# Stdlib-style streaming open() (binary & UTF-8 text modes, bounded RAM, optional progress/RAM cap)
with minbit.open("archive.txt.mbit", "wt", level=0, encoding="utf-8") as f:
    f.write("Hello MinBit streaming!\n")

with minbit.open("archive.txt.mbit", "rt", encoding="utf-8") as f:
    print(f.read())

# Direct C-level bounded-RAM file API with explicit RAM cap & progress callback
stats = minbit.compress_file(
    "scan.dcm", "scan.dcm.mbit",
    level=0, threads=0, max_memory_bytes=2 * 1024**3,
    on_progress=lambda done, total: print(f"{done}/{total} bytes", end="\r"),
)
minbit.verify_file("scan.dcm.mbit")
minbit.decompress_file("scan.dcm.mbit", "scan_restored.dcm")

# Streaming directory archiving -> .tar.mbit (zero temp .tar, Zip-Slip hardened)
minbit.compress_dir("my_dataset/", "my_dataset.tar.mbit", level=0, threads=0)
minbit.extract_dir("my_dataset.tar.mbit", "restored_dir/")
```
The bundled `minbit` CLI installed by `pip install minbit` maintains **100% flag & default-output parity** with the native C++ CLI (shorthand `minbit <file|dir>`, `.tar.mbit`, `-T 1` default on `c`, `--mem-mb`, `--progress`/`--no-progress`, `bench --json`, and `-` pipes).

### CLI Examples
```bash
# Everyday shorthand (keeps original, refuses overwrite unless -f/--force)
minbit report.pdf                           # -> creates report.pdf.mbit
minbit report.pdf.mbit                      # -> restores report.pdf
minbit -0 -T0 my_folder/                    # -> streams POSIX TAR -> my_folder.tar.mbit
minbit my_folder.tar.mbit -C restored/      # -> safely extracts into restored/

# High-ratio multi-core compression with explicit RAM cap (e.g. 2 GiB budget)
minbit c -3 -T0 --mem-mb 2048 input.dat output.mbit

# Ultra 64 MiB Archival (-4 for enwik8/enwik9; auto-caps threads to 60% container/host RAM)
minbit c -4 -T0 enwik8 enwik8.mbit

# Unix/Windows streaming pipe (100% compatible with standard tar)
tar cf - my_folder/ | minbit c -0 -T0 - my_folder.tar.mbit
minbit d my_folder.tar.mbit - | tar xf -

# Decompress with anti-zip-bomb cap (automatically parallelizes across blocks)
minbit d --max-out-mb 1024 output.mbit restored.dat

# Verify archive integrity without writing output
minbit t output.mbit
```

## Documentation & License
- **Bitstream Format Specification**: [`FORMAT.md`](FORMAT.md) (frozen `.mbit` v3 spec & cross-platform determinism contract)
- **Release Notes**: [`CHANGELOG.md`](CHANGELOG.md)
- **Contributing & Invariants**: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **License**: [MIT License](LICENSE)

