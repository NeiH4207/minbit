#pragma once

#include <cstddef>
#include <cstdint>

// Cross-platform SIMD & compiler intrinsics abstraction for macOS, Linux, and Windows
// (Apple Clang, GCC, Clang, MSVC, MinGW) across ARM64 and x86-64.

#if !defined(MINBIT_FORCE_SCALAR) && defined(__AVX2__)
#include <immintrin.h>
#define MINBIT_SIMD_AVX2 1
#define MINBIT_X86_RUNTIME_DISPATCH 0
#else
#define MINBIT_SIMD_AVX2 0
#if !defined(MINBIT_FORCE_SCALAR) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#define MINBIT_X86_RUNTIME_DISPATCH 1
#else
#define MINBIT_X86_RUNTIME_DISPATCH 0
#endif
#endif

#if !defined(MINBIT_FORCE_SCALAR) && !MINBIT_SIMD_AVX2 && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#include <emmintrin.h>
#if defined(__SSSE3__)
#include <tmmintrin.h>
#define MINBIT_SIMD_SSSE3 1
#else
#define MINBIT_SIMD_SSSE3 0
#endif
#define MINBIT_SIMD_SSE2 1
#else
#define MINBIT_SIMD_SSE2 0
#define MINBIT_SIMD_SSSE3 0
#endif

#if defined(_MSC_VER)
#define MINBIT_TARGET_AVX2 __declspec(noinline)
#define MINBIT_TARGET_SSSE3 __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define MINBIT_TARGET_AVX2 __attribute__((noinline, target("avx2")))
#define MINBIT_TARGET_SSSE3 __attribute__((noinline, target("ssse3")))
#else
#define MINBIT_TARGET_AVX2
#define MINBIT_TARGET_SSSE3
#endif

#if !defined(MINBIT_FORCE_SCALAR) && (defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64))
#if defined(_MSC_VER) && defined(_M_ARM64)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#define MINBIT_SIMD_NEON 1
#else
#define MINBIT_SIMD_NEON 0
#endif

#if !defined(MINBIT_FORCE_SCALAR) && defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define MINBIT_SIMD_WASM 1
#else
#define MINBIT_SIMD_WASM 0
#endif

#if defined(_MSC_VER)
#if defined(_M_X64) || defined(_M_IX86)
#include <xmmintrin.h>
#elif defined(_M_ARM64)
#include <intrin.h>
#endif
#endif

namespace minbit {

// Portable software prefetch helpers (macOS / Linux / Windows).
inline void prefetch_read(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 1);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T1);
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __prefetch(ptr);
#else
    (void)ptr;
#endif
}

inline void prefetch_write(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 1, 1);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T0);
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __prefetch(ptr);
#else
    (void)ptr;
#endif
}

#if MINBIT_X86_RUNTIME_DISPATCH
enum class X86SimdLevel : uint8_t {
    SSE2 = 0,
    SSSE3 = 1,
    AVX2 = 2,
};

inline X86SimdLevel detect_x86_simd_level() noexcept {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    const unsigned int max_leaf = static_cast<unsigned int>(regs[0]);
    if (max_leaf < 1u) return X86SimdLevel::SSE2;
    __cpuidex(regs, 1, 0);
    const unsigned int ecx = static_cast<unsigned int>(regs[2]);
    const bool has_ssse3 = (ecx & (1u << 9)) != 0u;
    const bool has_osxsave = (ecx & (1u << 27)) != 0u;
    const bool has_avx = (ecx & (1u << 28)) != 0u;
    if (has_osxsave && has_avx && max_leaf >= 7u) {
        const unsigned long long xcr0 = _xgetbv(0);
        if ((xcr0 & 0x06ULL) == 0x06ULL) {
            __cpuidex(regs, 7, 0);
            const unsigned int ebx = static_cast<unsigned int>(regs[1]);
            if ((ebx & (1u << 5)) != 0u) return X86SimdLevel::AVX2;
        }
    }
    return has_ssse3 ? X86SimdLevel::SSSE3 : X86SimdLevel::SSE2;
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    const unsigned int max_leaf = __get_cpuid_max(0, nullptr);
    if (max_leaf < 1u) return X86SimdLevel::SSE2;
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    const bool has_ssse3 = (ecx & (1u << 9)) != 0u;
    const bool has_osxsave = (ecx & (1u << 27)) != 0u;
    const bool has_avx = (ecx & (1u << 28)) != 0u;
    if (has_osxsave && has_avx && max_leaf >= 7u) {
        uint32_t xlo = 0, xhi = 0;
        __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
        if ((xlo & 0x06u) == 0x06u) {
            __cpuid_count(7, 0, eax, ebx, ecx, edx);
            if ((ebx & (1u << 5)) != 0u) return X86SimdLevel::AVX2;
        }
    }
    return has_ssse3 ? X86SimdLevel::SSSE3 : X86SimdLevel::SSE2;
#else
    return X86SimdLevel::SSE2;
#endif
}

inline X86SimdLevel runtime_x86_simd() noexcept {
    static const X86SimdLevel lvl = detect_x86_simd_level();
    return lvl;
}
#endif

// Human-readable active SIMD backend name for CLI diagnostics.
inline const char* active_simd_name() noexcept {
#if MINBIT_SIMD_AVX2
    return "x86-AVX2";
#elif MINBIT_SIMD_NEON
    return "ARM64-NEON";
#elif MINBIT_SIMD_WASM
    return "WASM-SIMD128";
#elif MINBIT_X86_RUNTIME_DISPATCH
    switch (runtime_x86_simd()) {
        case X86SimdLevel::AVX2:  return "x86-AVX2 (runtime)";
        case X86SimdLevel::SSSE3: return "x86-SSSE3 (runtime)";
        default:                  return "x86-SSE2";
    }
#elif MINBIT_SIMD_SSSE3
    return "x86-SSSE3";
#elif MINBIT_SIMD_SSE2
    return "x86-SSE2";
#else
    return "Scalar";
#endif
}

// Cross-OS bit-deterministic exp(x) and ln(x) for lookup-table initialization.
// Eliminates potential 1-ULP libm differences between macOS libSystem, Linux glibc, and Windows UCRT.
inline double det_exp(double x) noexcept {
    if (x < -30.0) return 0.0;
    if (x > 30.0) return 1.0686474581524463e13;
    // Range reduction: x = k * ln(2) + r, |r| <= ln(2)/2
    constexpr double INV_LN2 = 1.44269504088896340736;
    constexpr double LN2_HI  = 0.69314718036912381649;
    constexpr double LN2_LO  = 1.90821492927058770002e-10;
    const int k = static_cast<int>(x >= 0.0 ? (x * INV_LN2 + 0.5) : (x * INV_LN2 - 0.5));
    const double r = (x - k * LN2_HI) - k * LN2_LO;

    // 11th-order Taylor polynomial on |r| <= 0.3466 (error < 1e-15)
    double p = 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;

    // Scale by 2^k via pure IEEE-754 multiplication loop (k in [-44..+44])
    if (k > 0) {
        for (int i = 0; i < k; ++i) p *= 2.0;
    } else if (k < 0) {
        for (int i = 0; i < -k; ++i) p *= 0.5;
    }
    return p;
}

inline double det_log(double x) noexcept {
    // Range reduction: x = m * 2^k with m in [sqrt(0.5), sqrt(2)]
    constexpr double LN2 = 0.69314718055994530942;
    int k = 0;
    double m = x;
    while (m >= 1.4142135623730951) { m *= 0.5; ++k; }
    while (m <  0.7071067811865475) { m *= 2.0; --k; }

    // atanh series: ln(m) = 2 * (u + u^3/3 + u^5/5 + ...), |u| <= 0.1716
    const double u = (m - 1.0) / (m + 1.0);
    const double u2 = u * u;
    double term = u;
    double sum = u;
    for (int d = 3; d <= 21; d += 2) {
        term *= u2;
        sum += term / static_cast<double>(d);
    }
    return 2.0 * sum + static_cast<double>(k) * LN2;
}

inline int64_t det_round(double x) noexcept {
    return (x >= 0.0) ? static_cast<int64_t>(x + 0.5) : static_cast<int64_t>(x - 0.5);
}

}  // namespace minbit
