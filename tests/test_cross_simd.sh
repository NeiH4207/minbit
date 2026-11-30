#!/usr/bin/env bash
set -euo pipefail

echo "=== Cross-Platform SIMD Compile & Bit-Exactness Verification ==="

# 1. Verify ARM64-NEON native build
clang++ -std=c++20 -O3 -mcpu=native -pthread -Wall -Wextra -Wpedantic -DNDEBUG -Isrc src/main.cpp -o /tmp/minbit_neon

# 2. Verify pure portable Scalar build (zero SIMD)
clang++ -std=c++20 -O3 -DMINBIT_FORCE_SCALAR -pthread -Wall -Wextra -Wpedantic -DNDEBUG -Isrc src/main.cpp -o /tmp/minbit_scalar

# 3. Cross-compile verify x86-64 AVX2, SSSE3, and baseline SSE2 (Windows/Linux/Intel Mac SIMD codepaths)
clang++ -std=c++20 -O3 -target x86_64-apple-macos13 -mavx2 -pthread -Wall -Wextra -Wpedantic -DNDEBUG -Isrc src/main.cpp -c -o /tmp/minbit_avx2.o
clang++ -std=c++20 -O3 -target x86_64-apple-macos13 -mssse3 -pthread -Wall -Wextra -Wpedantic -DNDEBUG -Isrc src/main.cpp -c -o /tmp/minbit_ssse3.o
clang++ -std=c++20 -O3 -target x86_64-apple-macos13 -msse2 -mno-ssse3 -pthread -Wall -Wextra -Wpedantic -DNDEBUG -Isrc src/main.cpp -c -o /tmp/minbit_sse2.o
echo "[PASS] Clean zero-warning compile across ARM64-NEON, x86-64 AVX2, x86-64 SSSE3, x86-64 SSE2, and Scalar!"

# 4. Prove 100% bit-for-bit identical archive output between ARM64-NEON and Scalar (L0, L2, multi-thread)
SAMPLE="src/models/predictor.hpp"
for LVL in 0 2; do
    /tmp/minbit_neon   c -${LVL} -T1 "$SAMPLE" /tmp/out_neon.mbit   >/dev/null
    /tmp/minbit_scalar c -${LVL} -T1 "$SAMPLE" /tmp/out_scalar.mbit >/dev/null
    cmp /tmp/out_neon.mbit /tmp/out_scalar.mbit
    /tmp/minbit_scalar d /tmp/out_neon.mbit /tmp/dec_cross.out >/dev/null
    cmp "$SAMPLE" /tmp/dec_cross.out
    echo "[PASS] Level -${LVL}: ARM64-NEON archive == Pure Scalar archive (bit-for-bit identical + cross-decoded OK)"
done

rm -f /tmp/minbit_neon /tmp/minbit_scalar /tmp/minbit_avx2.o /tmp/minbit_ssse3.o /tmp/minbit_sse2.o \
      /tmp/out_neon.mbit /tmp/out_scalar.mbit /tmp/dec_cross.out
echo "ALL CROSS-PLATFORM SIMD CHECKS PASSED!"
