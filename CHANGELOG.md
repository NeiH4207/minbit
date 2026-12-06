# Changelog

All notable changes to MinBit are documented in this file.

## [4.0.1] - 2026-12-07

### Multi-Threaded Context-Window Tuning & Preflate Headroom
- **Preset-Aware Multi-Thread Block Floors** (`src/codec/minbit_codec.hpp`): raised auto multi-thread (`-T0`) minimum block size floors for ratio-focused presets (`512 KiB` at `-1`, `2 MiB` at `-2`, `4 MiB` floor / `8 MiB` ceiling at `-3`) while preserving fast `128 KiB..2 MiB` scaling at `-0`. Prevents medium-sized files from over-splitting into tiny blocks under `-3 -T0`, saving **-170 KB on `silesia/dickens`** and **-152 KB on `silesia/samba`** while lifting full 211.94 MB Silesia `-3 -T0` to **`37,171,820 B` (`1.403 bpb`, -1.94 MB smaller and 1.83× faster than `zpaq -m5`)**!
- **8 MiB Minimum `max_coded_size` Floor for Auto-Transforms**: allows high-expansion PNG/DOCX/ZIP blocks (e.g., 100–800 KB PNGs unpacking to several MiB of raw scanlines) to Preflate cleanly even under `-T0` small-file clamping while keeping the strict `128 MiB` hard anti-OOM protocol ceiling intact.

### Tests, Reproducible Multi-MB Benchmarks & WASM Playground Polish
- **Direct Pure C11 v4 API Tests** (`tests/test_c_api.c`): added `test_v4_seekable_dir_and_range_api()` directly testing `minbit_compress_dir_file_ex()`, `MBX4` tail verification, `minbit_decompress_range_file()`, `minbit_decompress_range_alloc()`, partial block decoding (`1/4` blocks), and `max_output_bytes`/bounds guards under `-std=c11 -Werror` and ASan+UBSan.
- **Reproducible Multi-MB Container Benchmark (`bench/bench_v4_containers.py`) & Unified `README.md` Tables**: updated the full 12/12 Silesia breakdown with measured v4.0.1 numbers, added head-to-head multi-MB `.gz` (-37.8%), `.docx` (-42.2%), `.pdf` (-43.0%), `.zip` (-31.4%), and 720p `.png` (-49.9%) comparisons vs `zstd -22`, `xz -9e`, `zpaq -m5`, and MinBit v3, and documented Preflate/media scope transparently.
- **WASM Playground Responsive UI Polish (`docs/index.html`)**: crisp 4×1 / 2×2 symmetrical metric grid, single-line scrollable SHA-256 verification box, and richer 320×240 RGB PNG live sample.
- **100% Bitstream Compatible**: `.mbit` v4 and `--format 3` wire formats are unchanged.

## [4.0.0] - 2026-12-07

### `.mbit` v4 Bitstream Format (100% Backward-Compatible with v1/v2/v3)
- Introduced the **`.mbit` v4** format (`FORMAT.md`): 16-byte stream header carrying `max_coded_size` (128 MiB anti-OOM ceiling), per-block chained bijective pre-transform descriptors (up to 4 chained transforms per block), and optional Seek Table + Embedded TAR Directory Index (`MBX4` 16-byte tail locator).
- **100% Backward Compatible**: MinBit v4 decodes all legacy `.mbit` v1/v2/v3 archives seamlessly, and supports `--format 3` to emit `.mbit` v3 streams bit-for-bit identical to `v3.0.0`–`v3.5.0`.

### Zero-Dependency Bit-Exact Preflate & Container Recompression (`PREFLATE_CONTAINER`)
- Implemented a complete zero-dependency RFC 1951 bit-exact DEFLATE parser/re-encoder (`src/transforms/deflate_codec.hpp`), zlib-compatible LZ77/Huffman/RLE predictor with arithmetic residual stream (`src/transforms/preflate_engine.hpp`), and container scanner (`src/transforms/container_transform.hpp`) with a **mandatory Verify-Before-Commit (`memcmp`)** gate:
  - **PNG**: multi-IDAT concatenation, zlib unwrap, 8-bit non-interlaced scanline unfilter (`None/Sub/Up/Average/Paeth`) + `SubGreen` RGB decorrelation, exact IDAT split & CRC reconstruction (**-55.0%** on real Chrome PNG screenshots vs v3!).
  - **ZIP / DOCX / XLSX / PPTX / JAR / APK / WHL**: local file header + Data Descriptor (`flags & 0x08`) handling + solid lowercase-extension grouping (**-57.8%** on `.docx` vs v3!).
  - **PDF `/FlateDecode` & GZIP / Zlib**: transparent DEFLATE unpacking + automatic `PREFLATE -> WRT_LITE` chaining (**-57.3%** on PDF, **-62.3%** on `gzip -9` vs v3!).
  - **Silesia `mozilla` (51.22 MB, 2,310 ZIPs + 49 PNGs)**: drops from `11,698,763 B` to **`10,009,896 B` (`1.5634 bpb`, -1.69 MB / -14.4% vs v3, -2.03 MB vs `zpaq -m5`)** at `-3 -T0`, and reaches **`11,286,372 B`** at `-0 -T0` (beating `zpaq -m5` even at preset `-0`!).
  - **Full Silesia (211.94 MB, `-0 -T0`)**: drops from `42,625,116 B` (`2.40 MB/s`) to **`41,461,796 B` (`1.565 bpb`, -1.16 MB)** while jumping to **`3.97 MB/s enc / 3.77 MB/s dec` (+65% faster enc / +79% faster dec)**!

### Dynamic ASCII-Safe WRT-lite, Media & RISC-V Pre-Transforms
- **`WRT_LITE`** (`src/transforms/wrt_transform.hpp`): dynamic per-block Zipf-tiered high-byte (`0x80..0xFF`) majority-case word transform with front-coded dictionary and `0x80..0xFC` trailing bytes preserving ASCII word/tag boundaries (`' '`, `'\n'`, `'<'`, `'>'`). Delivers **-45.9 KB on `dickens -3`** and **-89.5 KB on `webster -3`** while accelerating encoding & decoding by **1.4×–1.6×**!
- **`COLOR_YCOCG` & `AUDIO_MIDSIDE`** (`src/transforms/media_transform.hpp`): zero-overhead in-place `SubGreen` RGB transform for 24/32-bit BMP & P6 PPM, and exact bijective modulo-$2^{16}$ Mid/Side lifting for 16-bit LE Stereo PCM WAV.
- **`BCJ_RISCV`** (`src/transforms/bcj_transform.hpp`): bijective RISC-V `JAL` (`0x6F`) filter with ELF `e_machine=243` auto-detection.
- Expanded `tests/fuzz_libfuzzer.cpp` to continuously fuzz `WrtTransform::inverse`, `ContainerTransform::inverse`, and `DeflateCodec::parse` under ASan+UBSan.

### Seekable `.mbit` v4 Archives, Instant `<1 ms` `minbit ls` & Random-Access `minbit x`
- Directory archives (`minbit my_folder/` and Python `minbit.compress_dir()`) now automatically embed the **v4 Seek Table + TAR Directory Index** with a tamper-evident 16-byte `MBX4` Tail Locator (while remaining 100% pipe-safe during streaming decode!).
- Added CLI subcommands **`minbit ls [--json] <archive.tar.mbit>`** (< 1 ms directory listing with zero decompression) and **`minbit x <archive.tar.mbit> <member> [-o <dst>|-] [-C <dir>] [-f]`** (random-access single-file extraction decoding **only** overlapping blocks, with Zip-Slip sanitization & atomic writes), plus `--seekable` for single-file archives.
- Added ABI-safe additive C11 APIs (`minbit_compress_dir_file_ex`, `minbit_decompress_range_file`, `minbit_decompress_range_alloc`) and Python APIs (`minbit.read_seek_index()`, `minbit.list_dir()`, `minbit.extract_member()`, `TarMember`, `SeekIndexInfo`) with 100% C++/Python CLI parity.

### 6-Way Bit-Exact WebAssembly (`wasm32` + SIMD128) & Interactive GitHub Pages Demo
- Added native **`WASM-SIMD128`** acceleration (`wasm_i32x4_dot_i16x8` + `wasm_i16x8_q15mulr_sat`) across all 8 `LogisticMixer` kernels (`src/core/simd.hpp`, `src/core/mixer.hpp`), verified bit-for-bit identical against macOS ARM64 NEON, Linux x86-64 AVX2/SSE2/Scalar, and Windows MSVC in CI (`wasm32-emscripten-simd128`).
- Added Emscripten build & Node.js bit-exactness test (`web/wasm/`) and a zero-upload interactive browser playground (`docs/index.html`, `docs/worker.js`, `.github/workflows/pages.yml`) comparing browser-native `gzip` vs MinBit v4 with 1-click WebCrypto `SHA-256` verification.

## [3.5.0] - 2026-12-06

### Zero-Bitstream-Change Speed Engine (+10%–28% Faster Encoding & Decoding)
- **Per-Worker Reusable Predictors** (`Predictor::reset()`, `FastPredictor::reset()`, `src/codec/minbit_codec.hpp`): eliminates repeated per-block `mmap`/`munmap` allocations and kernel VM-lock page-fault storms across multi-block parallel and streaming workloads.
- **Profiler-Driven `ContextMap` SoA & Overlapped DRAM Prefetching** (`src/models/context_map.hpp`, `src/models/predictor.hpp`, `src/models/fast_predictor.hpp`, `src/models/match_model.hpp`, `src/models/indirect_model.hpp`):
  - Split hot per-bit vs. cold per-byte `ContextMap` state into compact L1-resident Structure-of-Arrays with a single shared nibble-tree node index and contiguous `BitHistoryTable::next_table(y)` transition lookup.
  - Overlapped 24-context low-nibble prefetches with bit-3 updates, byte-start `ContextMap` + `MatchModel` prefetches with `Direct`/`Indirect`/`Linear` models, and high-bucket prefetches at bit 6 ahead of bit-7 run commits.
- **4 KiB Buffered `ArithmeticEncoder`** (`src/core/arithmetic_coder.hpp`): eliminates per-byte `std::vector::push_back` checks on the arithmetic coding hot path.
- **2-Stage Profile-Guided Optimization (PGO)** in `.github/workflows/release.yml` for macOS ARM64 (`clang` `-fprofile-instr-generate`/`-use`) and Linux x86-64 (`gcc` `-fprofile-generate`/`-use`) release binaries.
- Measured on Apple M4 Pro (Silesia): `dickens -2` **+13.3% faster enc / +11.2% faster dec**, `dickens -3` **+11.4% faster enc / +28.3% faster dec** — with **100% bit-exact SHA-256 parity** against `v3.0.0`–`v3.4.0`.

### Defense-in-Depth Security & Supply-Chain Hardening
- **Anti-CPU-Bomb Guard (`ArithmeticDecoder::MAX_EOF_OVERRUN`)**: aborts forged/truncated arithmetic payloads (e.g., 4-byte payload claiming 64 MiB output) in microseconds instead of decoding millions of zero-padded bits before CRC-32 failure.
- **Atomic Output Writes** (`src/main.cpp`, `python/minbit/__main__.py`): CLI file compression and decompression now write to `<dst>.minbit.tmp.<pid>` and atomically `rename()` / `os.replace()` only after full stream `XXH64` + `flush()` verification, automatically unlinking partial files on any error.
- **Kernel-Level `O_NOFOLLOW` TAR Extraction & Bomb Guards** (`src/core/tar_stream.hpp`, `python/minbit/_tar.py`):
  - Eliminates TOCTOU symlink replacement races on POSIX via `open(..., O_WRONLY | O_CREAT | O_NOFOLLOW | O_EXCL/O_TRUNC)`.
  - Enforces configurable anti-inode-bomb (`max_entries = 100,000`, CLI `--max-entries <N>`) and anti-depth-bomb (`max_depth = 64`, `max_path_bytes = 4096`) limits across C++ and Python `minbit.extract_dir()`.
- **Continuous Coverage-Guided `libFuzzer` + SLSA Build Provenance**:
  - Added `tests/fuzz_libfuzzer.cpp` (fuzzing `minbit_inspect_header`, `minbit_decompress_alloc`, and `TarExtractStreamBuf` under ASan+UBSan) to CI (`sanitizers-and-stress-fuzz`) and `Makefile` (`make fuzz-libfuzzer`).
  - Added `actions/attest-build-provenance@v2` in `.github/workflows/release.yml` so every release archive carries verifiable SLSA provenance (`gh attestation verify`).
- **100% Bitstream Compatible**: Format `.mbit` v3 is unchanged; levels `0..4` remain bit-for-bit identical to `v3.0.0`–`v3.4.0`.

## [3.4.0] - 2026-12-06

### Shorthand `.mbit` UX & Zero-Dependency Streaming `.tar.mbit` Directory Archiving
- **Everyday `zstd`-Style Shorthand** (identical across C++ CLI and Python `pip` CLI):
  - `minbit report.pdf` → auto-creates `report.pdf.mbit` (keeps original file; refuses overwrite unless `-f`/`--force`).
  - `minbit report.pdf.mbit` → auto-strips `.mbit` to restore `report.pdf` (with overwrite protection).
  - `minbit my_folder/` → streams a deterministic POSIX USTAR/PAX TAR directly into `my_folder.tar.mbit` with **zero temporary `.tar` file on disk** and bounded RAM.
  - `minbit my_folder.tar.mbit [-C out_dir/]` → safely extracts `.tar.mbit` archives with full `--max-out-mb` anti-zip-bomb enforcement.
  - Added `-f`/`--force`, `-o`/`--output`, `-C`/`--out-dir`, `-d`/`--decompress`, and `-x`/`--untar` flags while keeping **100% backward compatibility** for pipe redirection (`minbit c file > out.mbit` and `minbit d a.tar.mbit | tar xf -`).
- **Deterministic & Solid-Archive-Friendly Streaming POSIX USTAR/PAX TAR** (`src/core/tar_stream.hpp`, `python/minbit/_tar.py`):
  - Sorts directories lexicographically and groups regular files by `(lowercase extension, path)` for deterministic hashes and stronger cross-file Context Mixing compression.
  - Supports long (>100-byte) paths, full UTF-8 filenames, and >8 GiB files via POSIX PAX `'x'` headers, remaining **100% readable by BSD/GNU `tar`**.
  - **Security-Hardened Extraction**: blocks Zip-Slip (`../`), absolute & Windows drive paths, symlink escapes, 2-entry symlink-component traversal, dangerous device/FIFO nodes, and accidental overwrites.
- **Python High-Level Directory API**:
  - Added `minbit.compress_dir()`, `minbit.extract_dir()`, and `minbit.ExtractStats` in `python/minbit/__init__.py`.
- **100% Bitstream Compatible**: Format `.mbit` v3 is unchanged; levels `0..4` remain bit-for-bit identical to `v3.0.0`–`v3.3.0`.

## [3.3.0] - 2026-12-06

### Unified CLI Parity (`pip install minbit` == C++ CLI)
- Brought the Python console script (`minbit` / `python -m minbit`) to **100% behavioral & flag parity** with the native C++ CLI:
  - Unified default `c` thread count (`-T 1`) so `minbit c src dst` produces **bit-for-bit identical** archives whether installed via Homebrew or `pip`.
  - Added `--mem-mb <N>`, `--progress` / `--no-progress` live TTY progress/ETA on `stderr`, `--no-transform`, `--no-raw`, and `minbit bench [--json]`.

### Container-Aware RAM Guard & Fused 7-Bank Stage-1 SIMD
- Added **Linux cgroup v2 (`memory.max`) & cgroup v1 (`memory.limit_in_bytes`)** memory limit detection in `src/core/stream_io.hpp` so `-T0` never triggers container OOM-kills inside Docker/Kubernetes pods.
- Upgraded `MinBitCodec::resolve_safe_threads()` with `estimated_total_ram()` accounting for BOTH per-worker predictor RAM AND bounded-window `(threads + 2)` in-flight raw/payload block buffers.
- Added fused 7-bank `LogisticMixer::predict_7()` / `update_7()` in `src/core/mixer.hpp` & `src/models/predictor.hpp`, loading Stage-1 input features `x` once across all 7 mixers and halving Stage-1 runtime-dispatch call overhead on portable x86-64 builds.

### ABI-Safe C11 `_ex` API, Python Progress/RAM Caps & Downstream CMake/`pkg-config`
- Added strictly additive, forward-compatible (`struct_size`-versioned) C11 APIs in `include/minbit.h` & `src/c_api.cpp`: `minbit_system_ram_bytes()`, `minbit_safe_threads()`, `minbit_compress_file_ex()`, `minbit_decompress_file_ex()`, `minbit_verify_file_ex()`, `minbit_compress_stream_cb_ex()`, and `minbit_decompress_stream_cb_ex()` with serialized, strictly monotonic `minbit_progress_fn` callbacks and explicit `max_memory_bytes` caps (100% ABI-compatible with `v3.0..v3.2`).
- Exposed `minbit.system_ram_bytes()`, `minbit.safe_threads()`, and `max_memory_bytes` / `on_progress` keyword arguments across `compress_file`, `decompress_file`, `verify_file`, `compress_stream`, `decompress_stream`, and `minbit.open()`.
- Exported `minbitConfig.cmake` / `minbitTargets.cmake` (`find_package(minbit CONFIG REQUIRED)`) and `minbit.pc` (`pkg-config --cflags --libs minbit`) in `CMakeLists.txt`, verified across macOS, Linux, and Windows CI + Homebrew `brew test`.
- **100% Bitstream Compatible**: Levels `0..4` produce bit-for-bit identical `.mbit` v3 archives to `v3.0.0`/`v3.1.0`/`v3.2.0`.

## [3.2.0] - 2026-12-06

### x86-64 Runtime CPUID SIMD Dispatch
- Added zero-overhead **x86-64 runtime CPUID + XGETBV dispatch** (`AVX2` → `SSSE3` → `SSE2`) in `src/core/simd.hpp` and `src/core/mixer.hpp` for GCC, Clang, and MSVC.
- Portable x86-64 PyPI wheels, GitHub Release binaries, and Homebrew builds (`-DMINBIT_NATIVE_OPT=OFF`) now automatically run at full **AVX2** speed on modern Intel/AMD CPUs while staying 100% compatible with older SSE2 CPUs and 100% bit-for-bit identical across all architectures.

### System-RAM Safety Guard & Live CLI Progress / ETA
- Added cross-platform physical RAM detection (`sysctlbyname` on macOS, `sysconf` on Linux, `GlobalMemoryStatusEx` on Windows) and automatic **60% physical RAM worker-thread capping** when using `-T0` (preventing accidental OOM with high-memory presets like `-3`/`-4` on smaller hosts).
- Added explicit `--mem-mb <N>` CLI flag to cap total worker RAM budget across `c`, `d`, `t`, and `bench`.
- Added thread-safe, 200ms-throttled **live progress & ETA** on `stderr` (automatically active on interactive TTYs, automatically disabled on pipes / `-q` / `--json`, overridable via `--progress` / `--no-progress`).

### Pythonic Stdlib-Grade UX (`minbit.open()` & Console Script)
- Added stdlib-style `minbit.open(filename, mode="rb"|"wb"|"xb"|"rt"|"wt"|"xt", ...)` supporting bounded-RAM streaming binary and text I/O, existing file-like objects, clean deadlock-free early close, and faithful error propagation (`MinBitCorruptError` / `MinBitLimitError`).
- Exposed `[project.scripts]` `minbit` console script on `pip install minbit`, upgraded with `-0`..`-4` shorthand preset flags, `-q/--quiet`, and binary `stdin`/`stdout` (`-`) streaming pipe support.

### CI & Documentation Improvements
- Added a real `homebrew-formula-test` job on `macos-latest` in `.github/workflows/ci.yml` that taps the repo, builds `Formula/minbit.rb` from source (`--HEAD`), and executes `brew test minbit`.
- Updated `README.md` benchmark tables with explicit thread-count annotations (`1T` vs `MT`/`12T`) and a balanced positioning note vs. LZ codecs and specialized research CM engines.
- **100% Bitstream Compatible**: Levels `0..4` produce bit-for-bit identical `.mbit` v3 archives to `v3.0.0`/`v3.1.0`.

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
