# Contributing to MinBit

Thank you for your interest in contributing to **MinBit**!

## Development Prerequisites
- **C++20 compiler**: Clang 15+, GCC 12+, or MSVC 2022 (`19.30+`)
- **C11 compiler** (for pure C API tests)
- **CMake 3.16+** or **GNU Make**
- **Python 3.9+** (for Python binding tests & benchmark scripts)

## Building & Running Tests

### Via Make (macOS / Linux)
```bash
make all test test-py asan asan-c fuzz fuzz-stress cross-simd
```

### Via CMake (macOS / Linux / Windows)
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure -C Release
```

## Non-Negotiable Engineering Invariants

Any pull request modifying `src/` or `include/` **must** uphold these four invariants:

1. **100% Cross-Platform Bit-Exactness**:
   - Archives generated on macOS ARM64, Linux x86-64 (AVX2/SSE2), Windows MSVC x64, and Scalar (`-DMINBIT_FORCE_SCALAR`) **must be bit-for-bit identical**.
   - Never call host `libm` functions (`std::exp`, `std::log`, `std::pow`, `std::round`) inside any code path that influences bitstream probabilities — always use `det_exp`, `det_log`, `det_round` from `src/core/simd.hpp` or exact integer math.
2. **Strict Bijectivity & Losslessness**:
   - Any preprocessing filter (such as BCJ) must satisfy `inverse(forward(x)) == x` for **all** arbitrary byte arrays `x`, verified by adversarial fuzzing.
3. **Format v3 Backward Compatibility**:
   - Never silently break decoding of existing `.mbit` v3 streams documented in [`FORMAT.md`](FORMAT.md). Any bitstream change requires incrementing the format version while preserving legacy decoders.
4. **Memory & Security Hygiene**:
   - All changes must compile with **zero warnings** (`-Wall -Wextra -Wpedantic` / `/W4`), pass `ASan + UBSan` (`make asan asan-c fuzz-stress`), and preserve bounded-RAM streaming and anti-OOM / anti-zip-bomb checks.
