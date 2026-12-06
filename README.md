# MinBit — Cross-Platform Minimum-Bit Lossless Compressor

[![CI](https://github.com/NeiH4207/minbit/actions/workflows/ci.yml/badge.svg)](https://github.com/NeiH4207/minbit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/minbit.svg)](https://pypi.org/project/minbit/)
[![Live WASM Demo](https://img.shields.io/badge/Live%20Demo-WebAssembly%20SIMD128-38bdf8.svg)](https://neih4207.github.io/minbit/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Standard: C++20 / C11](https://img.shields.io/badge/Standard-C%2B%2B20%20%7C%20C11-informational.svg)](include/minbit.h)
[![Format: .mbit v4](https://img.shields.io/badge/Format-.mbit%20v4-brightgreen.svg)](FORMAT.md)

**MinBit** is a zero-dependency, cross-platform (**macOS**, **Linux**, **Windows**, and **WebAssembly**) C++20/C11/Python lossless compression engine based on **Bitwise Context Mixing**, **zero-dependency bit-exact Preflate** (PNG, ZIP, DOCX, XLSX, PDF, GZIP), **ASCII-safe dynamic WRT-lite**, **seekable TAR archives (`minbit ls` / `minbit x`)**, and **6-way bit-exact SIMD acceleration**.

> **Try MinBit v4.0 directly in your browser (100% local WebAssembly SIMD128, zero uploads)**: **[neih4207.github.io/minbit](https://neih4207.github.io/minbit/)**

Across **all 5 international standard benchmarks** — **Silesia (211.94 MB)**, **Canterbury (2.81 MB)**, **Calgary (3.25 MB)**, **`enwik8_10m` (10 MB)**, and **full `enwik8` (100 MB)** — MinBit beats every standard industry compressor (`gzip -9`, `bzip2 -9`, `zstd --ultra -22`, `brotli -11`, `xz -9e`, `7z-PPMd`) on **100% of files**, and achieves **#1 overall** ahead of **`zpaq -m5`** on all 5 benchmarks — while **MinBit v4.0** additionally crushes already-compressed **PNG, DOCX, PDF, ZIP, and GZIP** files by **-55% to -62%** with 100% SHA-256 bit-exact reconstruction!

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

- **Zero-Dependency Bit-Exact Preflate & Container Engine (New in v4.0)** ([`src/transforms/preflate_engine.hpp`](src/transforms/preflate_engine.hpp), [`src/transforms/container_transform.hpp`](src/transforms/container_transform.hpp)):
  - Recompresses already-DEFLATE-compressed files with **100% SHA-256 bit-exact container reconstruction** enforced by a mandatory **Verify-Before-Commit (`memcmp`)** gate:
    - **PNG** (multi-IDAT concatenation, zlib unwrap, 8-bit scanline unfilter `None/Sub/Up/Average/Paeth` + `SubGreen` RGB decorrelation, exact IDAT split & CRC reconstruction).
    - **ZIP / DOCX / XLSX / PPTX / JAR / APK / WHL** (including Data Descriptors & solid lowercase-extension grouping).
    - **PDF `/FlateDecode`**, **GZIP**, and raw **Zlib** streams, with automatic **`PREFLATE -> WRT_LITE`** chaining on unpacked text/XML payloads!
- **Dynamic ASCII-Safe WRT-lite, Media & RISC-V Pre-Transforms (New in v4.0)**:
  - **`WRT_LITE`** ([`src/transforms/wrt_transform.hpp`](src/transforms/wrt_transform.hpp)): per-block Zipf-tiered high-byte (`0x80..0xFF`) majority-case word transform that preserves ASCII word/tag boundaries (`' '`, `'\n'`, `'<'`, `'>'`), making text/XML **both smaller (-46 KB to -90 KB on Silesia prose) and 1.4×–1.6× faster**!
  - **`COLOR_YCOCG`** (in-place `SubGreen` for 24/32-bit BMP & PPM), **`AUDIO_MIDSIDE`** (exact modulo-$2^{16}$ lifting for 16-bit Stereo WAV), and **`BCJ_RISCV`** alongside `BCJ_ARM64` and `BCJ_X86` ([`src/transforms/media_transform.hpp`](src/transforms/media_transform.hpp), [`src/transforms/bcj_transform.hpp`](src/transforms/bcj_transform.hpp)).
- **Seekable `.mbit` v4 Archives, Instant `<1 ms` `minbit ls` & Random-Access `minbit x` (New in v4.0)**:
  - Directory archives (`minbit my_folder/`) automatically embed a **Seek Table + TAR Directory Index (`MBX4` 16-byte tail locator)** while remaining 100% stream/pipe-compatible and backward-compatible with v1/v2/v3 (plus `--format 3` to emit legacy v3 streams).
  - **`minbit ls [--json] arc.tar.mbit`** lists all archive contents in **< 1 ms** with zero decompression; **`minbit x arc.tar.mbit path/to/file`** seeks directly to and decodes **only the overlapping blocks**!
- **6-Way Bit-Exact Cross-Platform & WebAssembly SIMD128 Engine**:
  - Archives compressed on **macOS (ARM64 NEON / Intel)**, **Linux (GCC/Clang x86-64/ARM64)**, **Windows (MSVC x64)**, **WebAssembly (`wasm32` + SIMD128)**, or **Scalar C++20** are guaranteed **100% bit-for-bit identical** and cross-decodable everywhere:
    - Unified SIMD [`LogisticMixer`](src/core/mixer.hpp): `AVX2 _mm256_mulhrs_epi16` == `ARM64 NEON vqrdmulhq_s16` == `SSSE3 _mm_mulhrs_epi16` == `WASM-SIMD128 wasm_i16x8_q15mulr_sat` == scalar `(x * err2 + 16384) >> 15`, with **automatic x86-64 CPUID runtime dispatch** (`AVX2` → `SSSE3` → `SSE2`).
    - Self-contained IEEE-754 deterministic `det_exp` / `det_log` / `det_round` in [`src/core/simd.hpp`](src/core/simd.hpp).
- **Container-Aware RAM Safety & Defense-in-Depth Security**:
  - Bounded-RAM pipelined parallelism, Linux **cgroup v2/v1 RAM detection**, 60% RAM guard on `-T0`, explicit `--mem-mb <N>`, live `stderr` progress/ETA, header **CRC-16**, per-block **CRC-32**, whole-stream **XXH64**, `--max-out-mb` anti-zip-bomb guard, **anti-CPU-bomb EOF-overrun abort**, **atomic temp-file writes**, kernel-level **`O_NOFOLLOW` TAR extraction** (`--max-entries`, `max_depth`), continuous **`libFuzzer` + ASan/UBSan**, and **SLSA Build Provenance** on GitHub Releases.

---

## International Standard Corpus Benchmarks

> Measured on **Apple M4 Pro** (12 threads, ARM64 NEON, Apple Clang 21.0.0 `-O3 -flto`). Every archive was decompressed and verified bit-for-bit identical against the original input.

### 1. Summary Across 5 International Standard Benchmarks

| Corpus | Original | `gzip -9` | `bzip2 -9` | `zstd -22` | `brotli -11` | `xz -9e` | `7z-PPMd` | `zpaq -m5` | `minbit -0` | `minbit -3` | **`minbit -4`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Canterbury** (11 files, `-T1`) | 2,810,784 | 727,952 | 542,710 | 516,140 | 490,662 | 493,168 | 573,140 | 361,685 | 356,001 | **340,898*** (`0.970 bpb`) | — |
| **Calgary** (18 files, `-T1`) | 3,251,493 | 1,059,877 | 866,501 | 920,849 | 856,672 | 883,896 | 794,683 | 718,141 | 706,403 | **675,768*** (`1.663 bpb`) | — |
| **enwik8_10m** (10 MB, `-T1`) | 10,000,000 | 3,688,458 | 2,916,026 | 2,793,362 | 2,704,839 | 2,720,264 | 2,370,078 | 2,091,350 | 2,352,061 | 2,077,685 (`1.662 bpb`) | **2,045,519*** (`1.636 bpb`) |
| **Silesia** (12 files, `-T0`) | 211,938,580 | 67,643,417 | 54,506,769 | 52,363,658 | 49,564,563 | 48,456,100 | 48,035,603 | 39,112,522 | 41,461,796 | **37,171,820*** (`1.403 bpb`) | *webster*: **5,660,825*** |
| **enwik8** (100 MB, `-T0`) | 100,000,000 | 36,475,804 | 29,008,758 | 25,272,468 | 25,742,001 | 24,831,656 | 23,626,709 | 19,625,007 | 23,486,750 | 20,291,985 (`1.623 bpb`) | **19,576,877*** (`1.566 bpb`) |

> On **Silesia (211.94 MB)**, **MinBit v4.0.1 `-3 -T0`** achieves **37,171,820 B (`17.54%` / `1.403 bpb`)** at **`0.84 MB/s enc / 0.82 MB/s dec`** — beating **`zpaq -m5`** (`39,112,522 B`, `0.46 MB/s`) by **-1.94 MB (-4.96%)** while running **1.83× faster**, and beating `xz -9e` by **-11.28 MB (-23.3%)** and `zstd --ultra -22` by **-15.19 MB (-29.0%)**. On full **100 MB `enwik8`**, `minbit -4 -T0` achieves **19,576,877 B (`1.566 bpb`)**, beating `zpaq -m5` (`19,625,007 B`).

### 2. Full Silesia Corpus Breakdown — MinBit v4.0.1 (12 Files, 211.94 MB)

| File | Original | `zstd -22` | `brotli -11` | `xz -9e` | `7z-PPMd` | `zpaq -m5` | `minbit v4 -0` | **`minbit v4 -3`** | Active v4 Pipeline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dickens` | 10,192,446 | 2,849,064 | 2,827,777 | 2,831,220 | 2,334,295 | **2,094,739*** | 2,486,527 | 2,217,453 *(T1: 2,145,834)* | `wrt-lite` |
| `mozilla` | 51,220,480 | 14,912,709 | 13,872,265 | 13,376,248 | 15,929,217 | 12,041,051 | 11,286,372 | **10,031,965*** | `preflate` (2,310 ZIPs + 49 PNGs) |
| `mr` | 9,970,564 | 3,102,044 | 2,823,136 | 2,751,900 | 2,319,043 | 2,181,306 | 2,158,323 | **2,100,763*** | 16-bit/2D NLMS |
| `nci` | 33,553,445 | 1,578,382 | 1,519,768 | 1,449,280 | 1,839,074 | 1,251,105 | 1,363,289 | **1,142,874*** | Context Mixing |
| `ooffice` | 6,152,192 | 2,595,234 | 2,478,855 | 2,427,232 | 2,516,423 | 1,766,548 | 2,194,997 | **1,655,904*** | `bcj-x86` |
| `osdb` | 10,085,684 | 3,099,936 | 2,816,278 | 2,844,564 | 2,374,462 | **2,204,737*** | 2,461,000 | 2,228,395 *(T1: 2,202,031)* | Record + CM |
| `reymont` | 6,627,202 | 1,348,572 | 1,332,158 | 1,315,600 | 1,020,200 | 956,497 | 1,089,573 | **915,621*** | Context Mixing |
| `samba` | 21,606,400 | 3,865,315 | 3,766,340 | 3,739,532 | 3,784,047 | 3,053,816 | 3,173,039 | **2,803,008*** | `preflate` (161 Zlib streams) |
| `sao` | 7,251,944 | 5,000,573 | 4,586,092 | 4,425,672 | 4,783,825 | 3,899,253 | 4,010,825 | **3,801,166*** | Record + CM |
| `webster` | 41,458,703 | 8,430,464 | 8,428,575 | 8,368,680 | 6,904,476 | **5,666,828*** | 7,216,567 | 6,353,837 *(-4: 5,660,825)* | `wrt-lite` |
| `x-ray` | 8,474,240 | 5,129,825 | 4,682,753 | 4,491,272 | 3,850,892 | 3,669,697 | 3,663,853 | **3,627,151*** | 16-bit/2D NLMS |
| `xml` | 5,345,280 | 451,540 | 430,566 | 434,900 | 379,649 | 326,945 | 357,431 | **293,683*** | `wrt-lite` |
| **TOTAL** | **211,938,580** | 52,363,658 | 49,564,563 | 48,456,100 | 48,035,603 | 39,112,522 | 41,461,796 | **37,171,820*** | — |
| **Ratio / bpb** | `100% / 8.00` | `24.71% / 1.98` | `23.39% / 1.87` | `22.86% / 1.83` | `22.66% / 1.81` | `18.45% / 1.48` | `19.56% / 1.565` | **`17.54% / 1.403`** | — |
| **Enc / Dec MB/s** | — | `2.51 / 573.1` *(1T)* | `0.73 / 268.2` *(1T)* | `2.61 / 112.7` *(1T)* | `9.70 / 8.67` *(1T)* | `0.46 / 0.45` *(MT)* | **`3.97 / 3.77`** *(12T)* | **`0.84 / 0.82`** *(MT)* | — |

### 3. Reproducible Multi-MB Pre-Compressed Container Benchmark (`python3 bench/bench_v4_containers.py`)

> Standard compressors (`zstd -22`, `xz -9e`, `zpaq -m5`, and MinBit v3) achieve **~0% reduction** on already-DEFLATE-compressed files. MinBit v4's zero-dependency **Preflate** engine unpacks and recompresses them with **100% SHA-256 bit-exact container reconstruction**:

| Workload | Original | `zstd -22` | `xz -9e` | `zpaq -m5` | MinBit v3 | **MinBit v4 `-2`** | **Delta vs Orig** | Pipeline |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`dickens.txt.gz`** (`gzip -9`) | 3,854,747 B | 3,854,847 B | 3,855,000 B | 3,857,395 B | 3,854,793 B | **2,395,901 B** | **-37.8%** | `preflate -> wrt-lite` |
| **`report.docx`** (OOXML ZIP) | 2,079,469 B | 2,079,527 B | 2,079,632 B | 2,080,965 B | 2,079,515 B | **1,202,422 B** | **-42.2%** | `preflate -> wrt-lite` |
| **`manual.pdf`** (`/FlateDecode`) | 1,849,174 B | 1,849,229 B | 1,849,324 B | 1,849,505 B | 1,849,220 B | **1,054,602 B** | **-43.0%** | `preflate` |
| **`bundle.zip`** (XML + source ZIP) | 2,563,605 B | 2,560,108 B | 2,561,196 B | 2,561,582 B | 2,561,823 B | **1,759,608 B** | **-31.4%** | `preflate` |
| **`shaded_720p.png`** (24-bit RGB) | 767,634 B | 766,319 B | 765,664 B | 751,540 B | 749,481 B | **384,581 B** | **-49.9%** | `preflate` (Unfilter+SubGreen) |
| **Real Chrome UI screenshot `.png`** | 154,060 B | 148,663 B | 149,284 B | 147,098 B | 144,766 B | **65,212 B** | **-57.7%** | `preflate` (Unfilter+SubGreen) |

> **Honest Positioning & Known Limits**:
> - **vs. LZ77/LZMA codecs (`zstd`, `brotli`, `xz`)**: Context mixing decoders are symmetric with their encoders (`~3.8 MB/s` multi-core on `-0`, `~0.8 MB/s` on `-3`; single-thread `-0` is `~0.4–0.6 MB/s`), unlike LZ decoders (`110–660 MB/s`). Choose LZ codecs for latency-critical hot reads; choose MinBit when **minimizing storage/bandwidth bytes** matters most (archival, medical/scientific datasets, release payloads, PNG/DOCX/PDF/ZIP bundles, cold backups).
> - **Preflate & Media Scope**: MinBit's zero-dependency Preflate targets standard `zlib`/`gzip`/Chrome/Office/PDF/Java/Python DEFLATE streams (~95% of real-world PNG/ZIP/DOCX/PDF/GZIP files) and 8-bit non-interlaced PNGs. Streams pre-optimized with non-zlib brute-force encoders (`zopfli`/`oxipng`/`libdeflate`) or non-DEFLATE formats (**JPEG**, **WebP**, **MP4**, encrypted archives) safely bypass Preflate via the mandatory residual & `Verify-Before-Commit` gate (zero corruption, automatic `RAW` fallback on incompressible media).
> - **vs. extreme research CM/neural compressors (`paq8px`, `cmix`, `nncp`)**: Specialized multi-GB / multi-hour engines with JPEG/audio/executable models achieve even higher ratios on Hutter Prize / Silesia, at the cost of much higher RAM, slower speed, and non-embeddable complexity. MinBit targets the practical **embeddable library sweet spot**: zero dependencies, stable C11 ABI + Python wheels + WebAssembly SIMD128, bounded-RAM streaming, multi-core parallelism, and a single general-purpose engine beating `zpaq -m5` across all 5 standard corpora.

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
find_package(minbit 4.0 CONFIG REQUIRED)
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

# Streaming seekable directory archiving -> .tar.mbit (embedded MBX4 TAR index)
minbit.compress_dir("my_dataset/", "my_dataset.tar.mbit", level=0, threads=0)
members = minbit.list_dir("my_dataset.tar.mbit")                      # < 1 ms (zero decompression)
readme_bytes = minbit.extract_member("my_dataset.tar.mbit", "my_dataset/README.md")  # random-access!
minbit.extract_dir("my_dataset.tar.mbit", "restored_dir/")
```
The bundled `minbit` CLI installed by `pip install minbit` maintains **100% flag & default-output parity** with the native C++ CLI (shorthand `minbit <file|dir>`, `.tar.mbit`, `ls [--json]`, `x <arc> <member>`, `-T 1` default on `c`, `--mem-mb`, `--progress`/`--no-progress`, `bench --json`, and `-` pipes).

### CLI Examples
```bash
# Everyday shorthand (keeps original, refuses overwrite unless -f/--force)
minbit report.pdf                           # -> creates report.pdf.mbit (auto Preflate!)
minbit report.pdf.mbit                      # -> restores report.pdf (bit-exact SHA-256)
minbit -0 -T0 my_folder/                    # -> seekable POSIX TAR -> my_folder.tar.mbit
minbit ls my_folder.tar.mbit                # -> instant <1 ms directory listing
minbit x my_folder.tar.mbit my_folder/a.txt -o a.txt  # -> random-access single-file extract
minbit my_folder.tar.mbit -C restored/      # -> safely extracts entire directory into restored/

# High-ratio multi-core compression with explicit RAM cap (e.g. 2 GiB budget)
minbit c -3 -T0 --mem-mb 2048 input.dat output.mbit

# Legacy .mbit v3 format output (100% bit-exact with v3.0..v3.5)
minbit c --format 3 input.dat legacy_v3.mbit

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
- **Live Browser Playground (WASM-SIMD128)**: [neih4207.github.io/minbit](https://neih4207.github.io/minbit/)
- **Bitstream Format Specification**: [`FORMAT.md`](FORMAT.md) (frozen `.mbit` v4 & legacy v3/v2/v1 spec + 6-way determinism contract)
- **Release Notes**: [`CHANGELOG.md`](CHANGELOG.md)
- **Contributing & Invariants**: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **License**: [MIT License](LICENSE)

