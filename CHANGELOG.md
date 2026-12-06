# Changelog

All notable changes to MinBit are documented in this file.

## [3.1.0] - 2026-12-06

### Preset `-4` (64 MiB Ultra / Archival Mode)
- Added **Preset `-4`** (`cmap_bits=23` 512 MiB `ContextMap`, `match_buf_bits=26` 64 MiB window, `match_hash_bits=21` 112 MiB hash chains, 8×/16× larger `IndirectModel` Order-3/Order-4 tables; ~710 MB RAM/thread; 48–64 MiB auto block sizing for `enwik8`/`enwik9`).
- **Full 100 MB `enwik8` #1 Overall**: `minbit -4 -T0` achieves **19,576,877 B (`1.5662 bpb`)**, beating `zpaq -m5` (`19,625,007 B` / `1.5700 bpb`) by **-48,130 B (-0.25%)** and `xz -9e` by **-21.16%**.
- **`enwik8_10m`**: drops to **2,045,519 B (`1.6364 bpb`)**, **-2.19%** smaller than `zpaq -m5`.
- **Silesia `webster` (41.5 MB)**: drops **-422.6 KB** to **5,660,825 B (`1.0923 bpb`)**, beating `zpaq -m5` (`5,666,828 B`) for **11 / 12** head-to-head Silesia file wins.
- **100% Backward Compatible**: Levels `0..3` produce bit-for-bit identical `.mbit` v3 streams to `v3.0.0`.
- Added `--version` / `-V` CLI flag and `MINBIT_MAX_LEVEL = 4` in C11 and Python APIs.

### PyPI Native-Wheel Packaging & Homebrew Formula
- Root PEP-517 packaging (`pyproject.toml`, `setup.py`, `MANIFEST.in`) compiling self-contained `py3-none-<platform>` wheels (one wheel works across Python 3.9–3.14+ and PyPy!) plus `python -m minbit` CLI.
- Automated multi-OS wheel & sdist CI + OIDC Trusted Publisher workflow (`.github/workflows/pypi.yml`) targeting macOS (`arm64`, `x86_64`), Linux (`manylinux_2_28_x86_64`, `manylinux_2_28_aarch64`), and Windows (`win_amd64` with `/MT` static CRT).
- Added Homebrew formula (`Formula/minbit.rb`) with automated CLI + C11 library `test do` block and `packaging/update_homebrew_formula.py` helper.

## [3.0.0] - 2026-11-30

### Core Compression Engine & Modeling
- **Bitwise Context Mixing Engine** with 24-context 64-byte cache-aligned `ContextMap`, zero-collision L2 `DirectSparseModel`, `IndirectModel`, 4-way multi-hash-chain `MatchModel` (3B/5B/8B/12B + shadow resync), 7-mixer Stage-1 + 3-mixer Stage-2 + 5-APM Stage-3 + post-calibration APM cascade.
- **Pareto Fast-CM Preset (`-0`)** (~12 MB RAM/thread): 32-feature streamlined predictor matching `zstd -22` / `xz -9e` multi-core encode speed while delivering 12%–30% smaller files.
- **16-bit Carry-Aware Spatial Prediction & Out-of-Sample Verified AMDF**: Auto-detects multi-byte pixel/channel stride (`sx ∈ {1,2,3,4}`), 16-bit little-endian byte phase, and exact 2D row widths, resolving MSB carry from the observed LSB.
- **Unfragmented Lexical & Structural `WordModel`**: Unfragmented case-folded word & skip-bigram contexts, `PrevLine` column alignment, and 8-deep XML/HTML `<tag>` + bracket/quote nesting.
- **Cross-Platform Bit-Exact SIMD**: Unified bit-for-bit identical execution across ARM64 NEON, x86-64 AVX2, x86-64 SSSE3/SSE2, and Scalar, backed by deterministic `det_exp` / `det_log` / `det_round`.

### Format v3, Streaming & Security
- **Streaming Chunked `.mbit` v3 Format** (backward-compatible decoding for v1/v2): bounded-RAM pipelined multi-threaded compression & decompression with `stdin`/`stdout` pipe support (`-`).
- **Integrity & Hardening**: Header CRC-16/CCITT, per-block IEEE CRC-32, whole-stream XXH64 + total length/block-count footer, 64 MiB hard anti-OOM ceiling, configurable `--max-out-mb` anti-zip-bomb limit, strictly bijective ARM64 & x86 BCJ filters, and clean `ASan+UBSan` + adversarial fuzzing verification.

### Libraries, Bindings & CI
- **Stable C11 Public API** (`include/minbit.h`, `libminbit.a`, `libminbit.{dylib,so,dll}`): buffer, library-allocated, streaming file, and custom I/O callback tiers (19 clean exported C symbols).
- **Zero-Dependency Python Package** (`python/minbit`): full type annotations (`py.typed`), GIL-releasing native calls, streaming file-like object support with faithful exception propagation.
- **International Standard Corpus Benchmarks**: Verified lossless across all 42 files of Silesia (211.94 MB), Canterbury (2.81 MB), Calgary (3.25 MB), and `enwik8` (10 MB & 100 MB), outperforming `zpaq -m5` on Silesia (-1.12%), Canterbury (-5.75%), Calgary (-5.90%), and `enwik8_10m` (-0.65%).
- **3-OS GitHub Actions CI/CD**: Automated build, unit/C11/Python/fuzz/ASan testing on macOS ARM64, Linux x86-64 (GCC & Clang), and Windows MSVC x64, plus cross-OS bit-exact archive SHA-256 verification.
