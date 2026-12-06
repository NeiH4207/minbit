#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "prob_tables.hpp"
#include "simd.hpp"

namespace minbit {

// Cross-platform SIMD-accelerated Logistic Mixer (online cross-entropy SGD).
//
// Supports bit-exact identical execution across:
//   - ARM64 NEON   (macOS Apple Silicon, Linux ARM64, Windows ARM64)
//   - x86-64 AVX2  (Windows, Linux, Intel macOS) — 16 weights/iter via madd_epi16 + mulhrs_epi16
//   - x86-64 SSSE3 / SSE2 (universal x86-64 baseline)
//   - WebAssembly SIMD128 (browsers & Node.js via wasm_i32x4_dot_i16x8 + wasm_i16x8_q15mulr_sat)
//   - Portable C++20 scalar fallback
//
// Weight update rule:
//   dw = (x[i] * err2 + 16384) >> 15
// matches NEON vqrdmulhq_s16, AVX2 _mm256_mulhrs_epi16, and SSSE3 _mm_mulhrs_epi16
// bit-for-bit identically in a single SIMD instruction!
//
// Overflow guarantee (up to 72 active inputs, |w| <= 9000, |x| <= 3072):
//   max |sum| = 72 * 9000 * 3072 = 1.99e9 < INT32_MAX (2.147e9).
class LogisticMixer {
public:
    static constexpr int W_SHIFT = 11;       // 2048 == weight 1.0
    static constexpr int16_t W_MAX = 9000;   // +-4.39 weight range
    static constexpr int16_t W_MIN = -9000;

    LogisticMixer(size_t num_inputs,
                  size_t num_contexts,
                  int32_t lr_steady = 700,
                  int32_t lr_boost = 4800,
                  int16_t init_weight = 0)
        : pt_(ProbTables::instance()),
          num_inputs_(num_inputs),
          padded_inputs_((num_inputs + 15u) & ~15u),  // 16-wide for AVX2 & 2x-unrolled NEON
          num_contexts_(num_contexts),
          init_row_(padded_inputs_, 0),
          weights_(num_contexts * padded_inputs_, 0),
          counts_(num_contexts, 0) {
        for (int c = 0; c < 512; ++c) {
            lr_tab_[c] = lr_steady + lr_boost / (c + 4);
        }
        if (init_weight != 0) {
            for (size_t i = 0; i < num_inputs_; ++i) {
                init_row_[i] = init_weight;
            }
            reset();
        }
    }

    void set_init_weight(size_t input_idx, int16_t w) noexcept {
        if (input_idx >= num_inputs_) return;
        init_row_[input_idx] = w;
        for (size_t c = 0; c < num_contexts_; ++c) {
            weights_[c * padded_inputs_ + input_idx] = w;
        }
    }

    void reset() noexcept {
        last_ctx_ = 0;
        last_d_ = 0;
        last_p_ = 32768;
        std::memset(counts_.data(), 0, counts_.size() * sizeof(uint16_t));
        const size_t row_bytes = padded_inputs_ * sizeof(int16_t);
        for (size_t c = 0; c < num_contexts_; ++c) {
            std::memcpy(&weights_[c * padded_inputs_], init_row_.data(), row_bytes);
        }
    }

    inline void prefetch_ctx(size_t ctx) const noexcept {
        const int16_t* w = &weights_[ctx * padded_inputs_];
        prefetch_write(w);
        if (padded_inputs_ > 32u) prefetch_write(w + 32);
        if (padded_inputs_ > 64u) prefetch_write(w + 64);
    }

    inline uint16_t predict(const int16_t* x, size_t ctx) noexcept {
        last_ctx_ = ctx;
        const int16_t* w = &weights_[ctx * padded_inputs_];
        const int32_t sum = dot_product(w, x, padded_inputs_);
        return finish_predict(sum);
    }

    inline int16_t last_stretched() const noexcept { return last_d_; }
    inline uint16_t last_prob() const noexcept { return last_p_; }

    inline void update(const int16_t* x, int y) noexcept {
        const int16_t err2 = compute_err2(y);
        if (err2 == 0) return;
        int16_t* w = &weights_[last_ctx_ * padded_inputs_];
        train_weights(w, x, padded_inputs_, err2);
    }

    // Fused 4-mixer predict: loads input vector x ONCE into SIMD registers and evaluates
    // 4 independent mixers in parallel (maximizes ILP on Apple Silicon NEON and x86 AVX2).
    static inline void predict_4(LogisticMixer& m0, size_t c0,
                                 LogisticMixer& m1, size_t c1,
                                 LogisticMixer& m2, size_t c2,
                                 LogisticMixer& m3, size_t c3,
                                 const int16_t* x) noexcept {
        const size_t n = m0.padded_inputs_;
        m0.last_ctx_ = c0;
        m1.last_ctx_ = c1;
        m2.last_ctx_ = c2;
        m3.last_ctx_ = c3;
        const int16_t* w0 = &m0.weights_[c0 * n];
        const int16_t* w1 = &m1.weights_[c1 * n];
        const int16_t* w2 = &m2.weights_[c2 * n];
        const int16_t* w3 = &m3.weights_[c3 * n];

#if MINBIT_SIMD_AVX2
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        for (size_t i = 0; i < n; i += 16) {
            __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i)), xv));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i)), xv));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + i)), xv));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + i)), xv));
        }
        m0.finish_predict(hsum_avx2_epi32(a0));
        m1.finish_predict(hsum_avx2_epi32(a1));
        m2.finish_predict(hsum_avx2_epi32(a2));
        m3.finish_predict(hsum_avx2_epi32(a3));
#elif MINBIT_SIMD_NEON
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        for (size_t i = 0; i < n; i += 8) {
            int16x8_t xv = vld1q_s16(x + i);
            int16x4_t xlo = vget_low_s16(xv);
            int16x4_t xhi = vget_high_s16(xv);

            int16x8_t v0 = vld1q_s16(w0 + i);
            int16x8_t v1 = vld1q_s16(w1 + i);
            int16x8_t v2 = vld1q_s16(w2 + i);
            int16x8_t v3 = vld1q_s16(w3 + i);

            a0 = vmlal_s16(a0, vget_low_s16(v0), xlo);
            a1 = vmlal_s16(a1, vget_low_s16(v1), xlo);
            a2 = vmlal_s16(a2, vget_low_s16(v2), xlo);
            a3 = vmlal_s16(a3, vget_low_s16(v3), xlo);

            a0 = vmlal_s16(a0, vget_high_s16(v0), xhi);
            a1 = vmlal_s16(a1, vget_high_s16(v1), xhi);
            a2 = vmlal_s16(a2, vget_high_s16(v2), xhi);
            a3 = vmlal_s16(a3, vget_high_s16(v3), xhi);
        }
        m0.finish_predict(vaddvq_s32(a0));
        m1.finish_predict(vaddvq_s32(a1));
        m2.finish_predict(vaddvq_s32(a2));
        m3.finish_predict(vaddvq_s32(a3));
#elif MINBIT_SIMD_WASM
        v128_t a0 = wasm_i32x4_splat(0), a1 = wasm_i32x4_splat(0);
        v128_t a2 = wasm_i32x4_splat(0), a3 = wasm_i32x4_splat(0);
        for (size_t i = 0; i < n; i += 8) {
            const v128_t xv = wasm_v128_load(x + i);
            a0 = wasm_i32x4_add(a0, wasm_i32x4_dot_i16x8(wasm_v128_load(w0 + i), xv));
            a1 = wasm_i32x4_add(a1, wasm_i32x4_dot_i16x8(wasm_v128_load(w1 + i), xv));
            a2 = wasm_i32x4_add(a2, wasm_i32x4_dot_i16x8(wasm_v128_load(w2 + i), xv));
            a3 = wasm_i32x4_add(a3, wasm_i32x4_dot_i16x8(wasm_v128_load(w3 + i), xv));
        }
        m0.finish_predict(hsum_wasm_i32x4(a0));
        m1.finish_predict(hsum_wasm_i32x4(a1));
        m2.finish_predict(hsum_wasm_i32x4(a2));
        m3.finish_predict(hsum_wasm_i32x4(a3));
#elif MINBIT_X86_RUNTIME_DISPATCH
        int32_t sums[4];
        x86_dispatch().dot4(w0, w1, w2, w3, x, n, sums);
        m0.finish_predict(sums[0]);
        m1.finish_predict(sums[1]);
        m2.finish_predict(sums[2]);
        m3.finish_predict(sums[3]);
#else
        m0.finish_predict(dot_product(w0, x, n));
        m1.finish_predict(dot_product(w1, x, n));
        m2.finish_predict(dot_product(w2, x, n));
        m3.finish_predict(dot_product(w3, x, n));
#endif
    }

    // Fused 4-mixer weight update: loads x ONCE into SIMD registers and updates all 4 mixers.
    static inline void update_4(LogisticMixer& m0,
                                LogisticMixer& m1,
                                LogisticMixer& m2,
                                LogisticMixer& m3,
                                const int16_t* x, int y) noexcept {
        const int16_t e0 = m0.compute_err2(y);
        const int16_t e1 = m1.compute_err2(y);
        const int16_t e2 = m2.compute_err2(y);
        const int16_t e3 = m3.compute_err2(y);
        if ((e0 | e1 | e2 | e3) == 0) return;

        const size_t n = m0.padded_inputs_;
        int16_t* w0 = &m0.weights_[m0.last_ctx_ * n];
        int16_t* w1 = &m1.weights_[m1.last_ctx_ * n];
        int16_t* w2 = &m2.weights_[m2.last_ctx_ * n];
        int16_t* w3 = &m3.weights_[m3.last_ctx_ * n];

#if MINBIT_SIMD_AVX2
        const __m256i ev0 = _mm256_set1_epi16(e0);
        const __m256i ev1 = _mm256_set1_epi16(e1);
        const __m256i ev2 = _mm256_set1_epi16(e2);
        const __m256i ev3 = _mm256_set1_epi16(e3);
        const __m256i wmin = _mm256_set1_epi16(W_MIN);
        const __m256i wmax = _mm256_set1_epi16(W_MAX);
        for (size_t i = 0; i < n; i += 16) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            auto upd = [&](int16_t* wp, __m256i ev) {
                __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + i));
                __m256i nw = _mm256_adds_epi16(wv, _mm256_mulhrs_epi16(xv, ev));
                nw = _mm256_min_epi16(_mm256_max_epi16(nw, wmin), wmax);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(wp + i), nw);
            };
            upd(w0, ev0); upd(w1, ev1); upd(w2, ev2); upd(w3, ev3);
        }
#elif MINBIT_SIMD_NEON
        const int16x8_t ev0 = vdupq_n_s16(e0);
        const int16x8_t ev1 = vdupq_n_s16(e1);
        const int16x8_t ev2 = vdupq_n_s16(e2);
        const int16x8_t ev3 = vdupq_n_s16(e3);
        const int16x8_t wmin = vdupq_n_s16(W_MIN);
        const int16x8_t wmax = vdupq_n_s16(W_MAX);
        for (size_t i = 0; i < n; i += 8) {
            const int16x8_t xv = vld1q_s16(x + i);
            auto upd = [&](int16_t* wp, int16x8_t ev) {
                int16x8_t wv = vld1q_s16(wp + i);
                int16x8_t nw = vqaddq_s16(wv, vqrdmulhq_s16(xv, ev));
                nw = vminq_s16(vmaxq_s16(nw, wmin), wmax);
                vst1q_s16(wp + i, nw);
            };
            upd(w0, ev0); upd(w1, ev1); upd(w2, ev2); upd(w3, ev3);
        }
#elif MINBIT_SIMD_WASM
        const v128_t ev0 = wasm_i16x8_splat(e0);
        const v128_t ev1 = wasm_i16x8_splat(e1);
        const v128_t ev2 = wasm_i16x8_splat(e2);
        const v128_t ev3 = wasm_i16x8_splat(e3);
        const v128_t wmin = wasm_i16x8_splat(W_MIN);
        const v128_t wmax = wasm_i16x8_splat(W_MAX);
        for (size_t i = 0; i < n; i += 8) {
            const v128_t xv = wasm_v128_load(x + i);
            auto upd = [&](int16_t* wp, v128_t ev) {
                v128_t wv = wasm_v128_load(wp + i);
                v128_t nw = wasm_i16x8_add_sat(wv, wasm_i16x8_q15mulr_sat(xv, ev));
                nw = wasm_i16x8_min(wasm_i16x8_max(nw, wmin), wmax);
                wasm_v128_store(wp + i, nw);
            };
            upd(w0, ev0); upd(w1, ev1); upd(w2, ev2); upd(w3, ev3);
        }
#elif MINBIT_X86_RUNTIME_DISPATCH
        x86_dispatch().upd4(w0, w1, w2, w3, x, n, e0, e1, e2, e3);
#else
        if (e0) train_weights(w0, x, n, e0);
        if (e1) train_weights(w1, x, n, e1);
        if (e2) train_weights(w2, x, n, e2);
        if (e3) train_weights(w3, x, n, e3);
#endif
    }

    // Fused 3-mixer predict & update (pairs with predict_4/update_4 for a 7-mixer bank).
    static inline void predict_3(LogisticMixer& m0, size_t c0,
                                 LogisticMixer& m1, size_t c1,
                                 LogisticMixer& m2, size_t c2,
                                 const int16_t* x) noexcept {
        const size_t n = m0.padded_inputs_;
        m0.last_ctx_ = c0;
        m1.last_ctx_ = c1;
        m2.last_ctx_ = c2;
        const int16_t* w0 = &m0.weights_[c0 * n];
        const int16_t* w1 = &m1.weights_[c1 * n];
        const int16_t* w2 = &m2.weights_[c2 * n];

#if MINBIT_SIMD_AVX2
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        for (size_t i = 0; i < n; i += 16) {
            __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i)), xv));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i)), xv));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + i)), xv));
        }
        m0.finish_predict(hsum_avx2_epi32(a0));
        m1.finish_predict(hsum_avx2_epi32(a1));
        m2.finish_predict(hsum_avx2_epi32(a2));
#elif MINBIT_SIMD_NEON
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0);
        for (size_t i = 0; i < n; i += 8) {
            int16x8_t xv = vld1q_s16(x + i);
            int16x4_t xlo = vget_low_s16(xv);
            int16x4_t xhi = vget_high_s16(xv);
            int16x8_t v0 = vld1q_s16(w0 + i);
            int16x8_t v1 = vld1q_s16(w1 + i);
            int16x8_t v2 = vld1q_s16(w2 + i);
            a0 = vmlal_s16(a0, vget_low_s16(v0), xlo);
            a1 = vmlal_s16(a1, vget_low_s16(v1), xlo);
            a2 = vmlal_s16(a2, vget_low_s16(v2), xlo);
            a0 = vmlal_s16(a0, vget_high_s16(v0), xhi);
            a1 = vmlal_s16(a1, vget_high_s16(v1), xhi);
            a2 = vmlal_s16(a2, vget_high_s16(v2), xhi);
        }
        m0.finish_predict(vaddvq_s32(a0));
        m1.finish_predict(vaddvq_s32(a1));
        m2.finish_predict(vaddvq_s32(a2));
#elif MINBIT_SIMD_WASM
        v128_t a0 = wasm_i32x4_splat(0), a1 = wasm_i32x4_splat(0), a2 = wasm_i32x4_splat(0);
        for (size_t i = 0; i < n; i += 8) {
            const v128_t xv = wasm_v128_load(x + i);
            a0 = wasm_i32x4_add(a0, wasm_i32x4_dot_i16x8(wasm_v128_load(w0 + i), xv));
            a1 = wasm_i32x4_add(a1, wasm_i32x4_dot_i16x8(wasm_v128_load(w1 + i), xv));
            a2 = wasm_i32x4_add(a2, wasm_i32x4_dot_i16x8(wasm_v128_load(w2 + i), xv));
        }
        m0.finish_predict(hsum_wasm_i32x4(a0));
        m1.finish_predict(hsum_wasm_i32x4(a1));
        m2.finish_predict(hsum_wasm_i32x4(a2));
#elif MINBIT_X86_RUNTIME_DISPATCH
        int32_t sums[3];
        x86_dispatch().dot3(w0, w1, w2, x, n, sums);
        m0.finish_predict(sums[0]);
        m1.finish_predict(sums[1]);
        m2.finish_predict(sums[2]);
#else
        m0.finish_predict(dot_product(w0, x, n));
        m1.finish_predict(dot_product(w1, x, n));
        m2.finish_predict(dot_product(w2, x, n));
#endif
    }

    static inline void update_3(LogisticMixer& m0,
                                LogisticMixer& m1,
                                LogisticMixer& m2,
                                const int16_t* x, int y) noexcept {
        const int16_t e0 = m0.compute_err2(y);
        const int16_t e1 = m1.compute_err2(y);
        const int16_t e2 = m2.compute_err2(y);
        if ((e0 | e1 | e2) == 0) return;

        const size_t n = m0.padded_inputs_;
        int16_t* w0 = &m0.weights_[m0.last_ctx_ * n];
        int16_t* w1 = &m1.weights_[m1.last_ctx_ * n];
        int16_t* w2 = &m2.weights_[m2.last_ctx_ * n];

#if MINBIT_SIMD_AVX2
        const __m256i ev0 = _mm256_set1_epi16(e0);
        const __m256i ev1 = _mm256_set1_epi16(e1);
        const __m256i ev2 = _mm256_set1_epi16(e2);
        const __m256i wmin = _mm256_set1_epi16(W_MIN);
        const __m256i wmax = _mm256_set1_epi16(W_MAX);
        for (size_t i = 0; i < n; i += 16) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            auto upd = [&](int16_t* wp, __m256i ev) {
                __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + i));
                __m256i nw = _mm256_adds_epi16(wv, _mm256_mulhrs_epi16(xv, ev));
                nw = _mm256_min_epi16(_mm256_max_epi16(nw, wmin), wmax);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(wp + i), nw);
            };
            upd(w0, ev0); upd(w1, ev1); upd(w2, ev2);
        }
#elif MINBIT_SIMD_NEON
        const int16x8_t ev0 = vdupq_n_s16(e0);
        const int16x8_t ev1 = vdupq_n_s16(e1);
        const int16x8_t ev2 = vdupq_n_s16(e2);
        const int16x8_t wmin = vdupq_n_s16(W_MIN);
        const int16x8_t wmax = vdupq_n_s16(W_MAX);
        for (size_t i = 0; i < n; i += 8) {
            const int16x8_t xv = vld1q_s16(x + i);
            auto upd = [&](int16_t* wp, int16x8_t ev) {
                int16x8_t wv = vld1q_s16(wp + i);
                int16x8_t nw = vqaddq_s16(wv, vqrdmulhq_s16(xv, ev));
                nw = vminq_s16(vmaxq_s16(nw, wmin), wmax);
                vst1q_s16(wp + i, nw);
            };
            upd(w0, ev0); upd(w1, ev1); upd(w2, ev2);
        }
#elif MINBIT_SIMD_WASM
        const v128_t ev0 = wasm_i16x8_splat(e0);
        const v128_t ev1 = wasm_i16x8_splat(e1);
        const v128_t ev2 = wasm_i16x8_splat(e2);
        const v128_t wmin = wasm_i16x8_splat(W_MIN);
        const v128_t wmax = wasm_i16x8_splat(W_MAX);
        for (size_t i = 0; i < n; i += 8) {
            const v128_t xv = wasm_v128_load(x + i);
            auto upd = [&](int16_t* wp, v128_t ev) {
                v128_t wv = wasm_v128_load(wp + i);
                v128_t nw = wasm_i16x8_add_sat(wv, wasm_i16x8_q15mulr_sat(xv, ev));
                nw = wasm_i16x8_min(wasm_i16x8_max(nw, wmin), wmax);
                wasm_v128_store(wp + i, nw);
            };
            upd(w0, ev0); upd(w1, ev1); upd(w2, ev2);
        }
#elif MINBIT_X86_RUNTIME_DISPATCH
        x86_dispatch().upd3(w0, w1, w2, x, n, e0, e1, e2);
#else
        if (e0) train_weights(w0, x, n, e0);
        if (e1) train_weights(w1, x, n, e1);
        if (e2) train_weights(w2, x, n, e2);
#endif
    }

    // Fused 7-mixer predict & update for Stage-1: loads input vector x ONCE across all 7
    // weight rows (halves Stage-1 x loads on AVX2/NEON and halves runtime-dispatch calls!).
    static inline void predict_7(LogisticMixer& m0, size_t c0,
                                 LogisticMixer& m1, size_t c1,
                                 LogisticMixer& m2, size_t c2,
                                 LogisticMixer& m3, size_t c3,
                                 LogisticMixer& m4, size_t c4,
                                 LogisticMixer& m5, size_t c5,
                                 LogisticMixer& m6, size_t c6,
                                 const int16_t* x) noexcept {
        const size_t n = m0.padded_inputs_;
        m0.last_ctx_ = c0; m1.last_ctx_ = c1; m2.last_ctx_ = c2; m3.last_ctx_ = c3;
        m4.last_ctx_ = c4; m5.last_ctx_ = c5; m6.last_ctx_ = c6;
        const int16_t* ws[7] = {
            &m0.weights_[c0 * n], &m1.weights_[c1 * n], &m2.weights_[c2 * n],
            &m3.weights_[c3 * n], &m4.weights_[c4 * n], &m5.weights_[c5 * n],
            &m6.weights_[c6 * n]
        };

#if MINBIT_SIMD_AVX2
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
        __m256i a6 = _mm256_setzero_si256();
        for (size_t i = 0; i < n; i += 16) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[0] + i)), xv));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[1] + i)), xv));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[2] + i)), xv));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[3] + i)), xv));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[4] + i)), xv));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[5] + i)), xv));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[6] + i)), xv));
        }
        m0.finish_predict(hsum_avx2_epi32(a0));
        m1.finish_predict(hsum_avx2_epi32(a1));
        m2.finish_predict(hsum_avx2_epi32(a2));
        m3.finish_predict(hsum_avx2_epi32(a3));
        m4.finish_predict(hsum_avx2_epi32(a4));
        m5.finish_predict(hsum_avx2_epi32(a5));
        m6.finish_predict(hsum_avx2_epi32(a6));
#elif MINBIT_SIMD_NEON
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        int32x4_t a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0), a6 = vdupq_n_s32(0);
        for (size_t i = 0; i < n; i += 8) {
            const int16x8_t xv = vld1q_s16(x + i);
            const int16x4_t xlo = vget_low_s16(xv);
            const int16x4_t xhi = vget_high_s16(xv);
            int16x8_t v0 = vld1q_s16(ws[0] + i);
            int16x8_t v1 = vld1q_s16(ws[1] + i);
            int16x8_t v2 = vld1q_s16(ws[2] + i);
            int16x8_t v3 = vld1q_s16(ws[3] + i);
            int16x8_t v4 = vld1q_s16(ws[4] + i);
            int16x8_t v5 = vld1q_s16(ws[5] + i);
            int16x8_t v6 = vld1q_s16(ws[6] + i);
            a0 = vmlal_s16(a0, vget_low_s16(v0), xlo);
            a1 = vmlal_s16(a1, vget_low_s16(v1), xlo);
            a2 = vmlal_s16(a2, vget_low_s16(v2), xlo);
            a3 = vmlal_s16(a3, vget_low_s16(v3), xlo);
            a4 = vmlal_s16(a4, vget_low_s16(v4), xlo);
            a5 = vmlal_s16(a5, vget_low_s16(v5), xlo);
            a6 = vmlal_s16(a6, vget_low_s16(v6), xlo);
            a0 = vmlal_s16(a0, vget_high_s16(v0), xhi);
            a1 = vmlal_s16(a1, vget_high_s16(v1), xhi);
            a2 = vmlal_s16(a2, vget_high_s16(v2), xhi);
            a3 = vmlal_s16(a3, vget_high_s16(v3), xhi);
            a4 = vmlal_s16(a4, vget_high_s16(v4), xhi);
            a5 = vmlal_s16(a5, vget_high_s16(v5), xhi);
            a6 = vmlal_s16(a6, vget_high_s16(v6), xhi);
        }
        m0.finish_predict(vaddvq_s32(a0));
        m1.finish_predict(vaddvq_s32(a1));
        m2.finish_predict(vaddvq_s32(a2));
        m3.finish_predict(vaddvq_s32(a3));
        m4.finish_predict(vaddvq_s32(a4));
        m5.finish_predict(vaddvq_s32(a5));
        m6.finish_predict(vaddvq_s32(a6));
#elif MINBIT_SIMD_WASM
        v128_t a0 = wasm_i32x4_splat(0), a1 = wasm_i32x4_splat(0), a2 = wasm_i32x4_splat(0), a3 = wasm_i32x4_splat(0);
        v128_t a4 = wasm_i32x4_splat(0), a5 = wasm_i32x4_splat(0), a6 = wasm_i32x4_splat(0);
        for (size_t i = 0; i < n; i += 8) {
            const v128_t xv = wasm_v128_load(x + i);
            a0 = wasm_i32x4_add(a0, wasm_i32x4_dot_i16x8(wasm_v128_load(ws[0] + i), xv));
            a1 = wasm_i32x4_add(a1, wasm_i32x4_dot_i16x8(wasm_v128_load(ws[1] + i), xv));
            a2 = wasm_i32x4_add(a2, wasm_i32x4_dot_i16x8(wasm_v128_load(ws[2] + i), xv));
            a3 = wasm_i32x4_add(a3, wasm_i32x4_dot_i16x8(wasm_v128_load(ws[3] + i), xv));
            a4 = wasm_i32x4_add(a4, wasm_i32x4_dot_i16x8(wasm_v128_load(ws[4] + i), xv));
            a5 = wasm_i32x4_add(a5, wasm_i32x4_dot_i16x8(wasm_v128_load(ws[5] + i), xv));
            a6 = wasm_i32x4_add(a6, wasm_i32x4_dot_i16x8(wasm_v128_load(ws[6] + i), xv));
        }
        m0.finish_predict(hsum_wasm_i32x4(a0));
        m1.finish_predict(hsum_wasm_i32x4(a1));
        m2.finish_predict(hsum_wasm_i32x4(a2));
        m3.finish_predict(hsum_wasm_i32x4(a3));
        m4.finish_predict(hsum_wasm_i32x4(a4));
        m5.finish_predict(hsum_wasm_i32x4(a5));
        m6.finish_predict(hsum_wasm_i32x4(a6));
#elif MINBIT_X86_RUNTIME_DISPATCH
        int32_t sums[7];
        x86_dispatch().dot7(ws, x, n, sums);
        m0.finish_predict(sums[0]);
        m1.finish_predict(sums[1]);
        m2.finish_predict(sums[2]);
        m3.finish_predict(sums[3]);
        m4.finish_predict(sums[4]);
        m5.finish_predict(sums[5]);
        m6.finish_predict(sums[6]);
#else
        m0.finish_predict(dot_product(ws[0], x, n));
        m1.finish_predict(dot_product(ws[1], x, n));
        m2.finish_predict(dot_product(ws[2], x, n));
        m3.finish_predict(dot_product(ws[3], x, n));
        m4.finish_predict(dot_product(ws[4], x, n));
        m5.finish_predict(dot_product(ws[5], x, n));
        m6.finish_predict(dot_product(ws[6], x, n));
#endif
    }

    static inline void update_7(LogisticMixer& m0,
                                LogisticMixer& m1,
                                LogisticMixer& m2,
                                LogisticMixer& m3,
                                LogisticMixer& m4,
                                LogisticMixer& m5,
                                LogisticMixer& m6,
                                const int16_t* x, int y) noexcept {
        const int16_t errs[7] = {
            m0.compute_err2(y), m1.compute_err2(y), m2.compute_err2(y),
            m3.compute_err2(y), m4.compute_err2(y), m5.compute_err2(y),
            m6.compute_err2(y)
        };
        if ((errs[0] | errs[1] | errs[2] | errs[3] | errs[4] | errs[5] | errs[6]) == 0) return;

        const size_t n = m0.padded_inputs_;
        int16_t* ws[7] = {
            &m0.weights_[m0.last_ctx_ * n], &m1.weights_[m1.last_ctx_ * n],
            &m2.weights_[m2.last_ctx_ * n], &m3.weights_[m3.last_ctx_ * n],
            &m4.weights_[m4.last_ctx_ * n], &m5.weights_[m5.last_ctx_ * n],
            &m6.weights_[m6.last_ctx_ * n]
        };

#if MINBIT_SIMD_AVX2
        const __m256i ev0 = _mm256_set1_epi16(errs[0]);
        const __m256i ev1 = _mm256_set1_epi16(errs[1]);
        const __m256i ev2 = _mm256_set1_epi16(errs[2]);
        const __m256i ev3 = _mm256_set1_epi16(errs[3]);
        const __m256i ev4 = _mm256_set1_epi16(errs[4]);
        const __m256i ev5 = _mm256_set1_epi16(errs[5]);
        const __m256i ev6 = _mm256_set1_epi16(errs[6]);
        const __m256i wmin = _mm256_set1_epi16(W_MIN);
        const __m256i wmax = _mm256_set1_epi16(W_MAX);
        for (size_t i = 0; i < n; i += 16) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            auto upd = [&](int16_t* wp, __m256i ev) {
                __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + i));
                __m256i nw = _mm256_adds_epi16(wv, _mm256_mulhrs_epi16(xv, ev));
                nw = _mm256_min_epi16(_mm256_max_epi16(nw, wmin), wmax);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(wp + i), nw);
            };
            upd(ws[0], ev0); upd(ws[1], ev1); upd(ws[2], ev2); upd(ws[3], ev3);
            upd(ws[4], ev4); upd(ws[5], ev5); upd(ws[6], ev6);
        }
#elif MINBIT_SIMD_NEON
        const int16x8_t ev0 = vdupq_n_s16(errs[0]);
        const int16x8_t ev1 = vdupq_n_s16(errs[1]);
        const int16x8_t ev2 = vdupq_n_s16(errs[2]);
        const int16x8_t ev3 = vdupq_n_s16(errs[3]);
        const int16x8_t ev4 = vdupq_n_s16(errs[4]);
        const int16x8_t ev5 = vdupq_n_s16(errs[5]);
        const int16x8_t ev6 = vdupq_n_s16(errs[6]);
        const int16x8_t wmin = vdupq_n_s16(W_MIN);
        const int16x8_t wmax = vdupq_n_s16(W_MAX);
        for (size_t i = 0; i < n; i += 8) {
            const int16x8_t xv = vld1q_s16(x + i);
            auto upd = [&](int16_t* wp, int16x8_t ev) {
                int16x8_t wv = vld1q_s16(wp + i);
                int16x8_t nw = vqaddq_s16(wv, vqrdmulhq_s16(xv, ev));
                nw = vminq_s16(vmaxq_s16(nw, wmin), wmax);
                vst1q_s16(wp + i, nw);
            };
            upd(ws[0], ev0); upd(ws[1], ev1); upd(ws[2], ev2); upd(ws[3], ev3);
            upd(ws[4], ev4); upd(ws[5], ev5); upd(ws[6], ev6);
        }
#elif MINBIT_SIMD_WASM
        const v128_t ev0 = wasm_i16x8_splat(errs[0]);
        const v128_t ev1 = wasm_i16x8_splat(errs[1]);
        const v128_t ev2 = wasm_i16x8_splat(errs[2]);
        const v128_t ev3 = wasm_i16x8_splat(errs[3]);
        const v128_t ev4 = wasm_i16x8_splat(errs[4]);
        const v128_t ev5 = wasm_i16x8_splat(errs[5]);
        const v128_t ev6 = wasm_i16x8_splat(errs[6]);
        const v128_t wmin = wasm_i16x8_splat(W_MIN);
        const v128_t wmax = wasm_i16x8_splat(W_MAX);
        for (size_t i = 0; i < n; i += 8) {
            const v128_t xv = wasm_v128_load(x + i);
            auto upd = [&](int16_t* wp, v128_t ev) {
                v128_t wv = wasm_v128_load(wp + i);
                v128_t nw = wasm_i16x8_add_sat(wv, wasm_i16x8_q15mulr_sat(xv, ev));
                nw = wasm_i16x8_min(wasm_i16x8_max(nw, wmin), wmax);
                wasm_v128_store(wp + i, nw);
            };
            upd(ws[0], ev0); upd(ws[1], ev1); upd(ws[2], ev2); upd(ws[3], ev3);
            upd(ws[4], ev4); upd(ws[5], ev5); upd(ws[6], ev6);
        }
#elif MINBIT_X86_RUNTIME_DISPATCH
        x86_dispatch().upd7(ws, x, n, errs);
#else
        for (int k = 0; k < 7; ++k) {
            if (errs[k]) train_weights(ws[k], x, n, errs[k]);
        }
#endif
    }

    // Scalar reference routines (verified bit-exact against all SIMD backends in unit tests).
    static inline int32_t dot_product_scalar(const int16_t* w, const int16_t* x, size_t n) noexcept {
        int32_t sum = 0;
        for (size_t i = 0; i < n; ++i) {
            sum += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
        }
        return sum;
    }

    static inline void train_weights_scalar(int16_t* w, const int16_t* x, size_t n, int16_t err2) noexcept {
        for (size_t i = 0; i < n; ++i) {
            int32_t dw = (static_cast<int32_t>(x[i]) * static_cast<int32_t>(err2) + 16384) >> 15;
            int32_t nw = static_cast<int32_t>(w[i]) + dw;
            if (nw > W_MAX) nw = W_MAX;
            if (nw < W_MIN) nw = W_MIN;
            w[i] = static_cast<int16_t>(nw);
        }
    }

    static inline int32_t dot_product(const int16_t* w, const int16_t* x, size_t n) noexcept {
#if MINBIT_SIMD_AVX2
        __m256i acc = _mm256_setzero_si256();
        for (size_t i = 0; i < n; i += 16) {
            __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
            __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(wv, xv));
        }
        return hsum_avx2_epi32(acc);
#elif MINBIT_SIMD_NEON
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        for (size_t i = 0; i < n; i += 8) {
            int16x8_t wv = vld1q_s16(w + i);
            int16x8_t xv = vld1q_s16(x + i);
            acc0 = vmlal_s16(acc0, vget_low_s16(wv), vget_low_s16(xv));
            acc1 = vmlal_s16(acc1, vget_high_s16(wv), vget_high_s16(xv));
        }
        return vaddvq_s32(vaddq_s32(acc0, acc1));
#elif MINBIT_SIMD_WASM
        v128_t acc = wasm_i32x4_splat(0);
        for (size_t i = 0; i < n; i += 8) {
            acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(wasm_v128_load(w + i), wasm_v128_load(x + i)));
        }
        return hsum_wasm_i32x4(acc);
#elif MINBIT_X86_RUNTIME_DISPATCH
        return x86_dispatch().dot1(w, x, n);
#elif MINBIT_SIMD_SSE2
        __m128i acc = _mm_setzero_si128();
        for (size_t i = 0; i < n; i += 8) {
            __m128i wv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
            __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(wv, xv));
        }
        __m128i shuf = _mm_shuffle_epi32(acc, _MM_SHUFFLE(2, 3, 0, 1));
        __m128i sums = _mm_add_epi32(acc, shuf);
        shuf = _mm_shuffle_epi32(sums, _MM_SHUFFLE(1, 0, 3, 2));
        sums = _mm_add_epi32(sums, shuf);
        return _mm_cvtsi128_si32(sums);
#else
        return dot_product_scalar(w, x, n);
#endif
    }

    static inline void train_weights(int16_t* w, const int16_t* x, size_t n, int16_t err2) noexcept {
#if MINBIT_SIMD_AVX2
        const __m256i ev = _mm256_set1_epi16(err2);
        const __m256i wmin = _mm256_set1_epi16(W_MIN);
        const __m256i wmax = _mm256_set1_epi16(W_MAX);
        for (size_t i = 0; i < n; i += 16) {
            __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
            __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            __m256i dw = _mm256_mulhrs_epi16(xv, ev);
            __m256i nw = _mm256_adds_epi16(wv, dw);
            nw = _mm256_min_epi16(_mm256_max_epi16(nw, wmin), wmax);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(w + i), nw);
        }
#elif MINBIT_SIMD_NEON
        const int16x8_t ev = vdupq_n_s16(err2);
        const int16x8_t wmin = vdupq_n_s16(W_MIN);
        const int16x8_t wmax = vdupq_n_s16(W_MAX);
        for (size_t i = 0; i < n; i += 8) {
            int16x8_t wv = vld1q_s16(w + i);
            int16x8_t xv = vld1q_s16(x + i);
            int16x8_t dw = vqrdmulhq_s16(xv, ev);
            int16x8_t nw = vqaddq_s16(wv, dw);
            nw = vminq_s16(vmaxq_s16(nw, wmin), wmax);
            vst1q_s16(w + i, nw);
        }
#elif MINBIT_SIMD_WASM
        const v128_t ev = wasm_i16x8_splat(err2);
        const v128_t wmin = wasm_i16x8_splat(W_MIN);
        const v128_t wmax = wasm_i16x8_splat(W_MAX);
        for (size_t i = 0; i < n; i += 8) {
            v128_t wv = wasm_v128_load(w + i);
            v128_t xv = wasm_v128_load(x + i);
            v128_t nw = wasm_i16x8_add_sat(wv, wasm_i16x8_q15mulr_sat(xv, ev));
            nw = wasm_i16x8_min(wasm_i16x8_max(nw, wmin), wmax);
            wasm_v128_store(w + i, nw);
        }
#elif MINBIT_X86_RUNTIME_DISPATCH
        x86_dispatch().upd1(w, x, n, err2);
#elif MINBIT_SIMD_SSSE3
        const __m128i ev = _mm_set1_epi16(err2);
        const __m128i wmin = _mm_set1_epi16(W_MIN);
        const __m128i wmax = _mm_set1_epi16(W_MAX);
        for (size_t i = 0; i < n; i += 8) {
            __m128i wv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
            __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            __m128i dw = _mm_mulhrs_epi16(xv, ev);
            __m128i nw = _mm_adds_epi16(wv, dw);
            nw = _mm_min_epi16(_mm_max_epi16(nw, wmin), wmax);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(w + i), nw);
        }
#else
        train_weights_scalar(w, x, n, err2);
#endif
    }

    size_t padded_inputs() const noexcept { return padded_inputs_; }
    size_t num_inputs() const noexcept { return num_inputs_; }

    std::vector<double> mean_abs_weights() const {
        std::vector<double> avg(num_inputs_, 0.0);
        size_t active = 0;
        for (size_t c = 0; c < num_contexts_; ++c) {
            if (counts_[c] == 0) continue;
            ++active;
            const int16_t* row = &weights_[c * padded_inputs_];
            for (size_t i = 0; i < num_inputs_; ++i) {
                avg[i] += std::abs(static_cast<double>(row[i])) / static_cast<double>(1 << W_SHIFT);
            }
        }
        if (active > 0) {
            for (auto& v : avg) v /= static_cast<double>(active);
        }
        return avg;
    }

private:
#if MINBIT_SIMD_WASM
    static inline int32_t hsum_wasm_i32x4(v128_t v) noexcept {
        return wasm_i32x4_extract_lane(v, 0) + wasm_i32x4_extract_lane(v, 1) +
               wasm_i32x4_extract_lane(v, 2) + wasm_i32x4_extract_lane(v, 3);
    }
#endif

#if MINBIT_SIMD_AVX2
    static inline int32_t hsum_avx2_epi32(__m256i v) noexcept {
        __m128i lo = _mm256_castsi256_si128(v);
        __m128i hi = _mm256_extracti128_si256(v, 1);
        __m128i sum = _mm_add_epi32(lo, hi);
        __m128i shuf = _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1));
        sum = _mm_add_epi32(sum, shuf);
        shuf = _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2));
        sum = _mm_add_epi32(sum, shuf);
        return _mm_cvtsi128_si32(sum);
    }
#endif

#if MINBIT_X86_RUNTIME_DISPATCH
    // Runtime-dispatched x86-64 kernels (AVX2 / SSSE3 / SSE2) compiled into portable
    // x86-64 binaries so PyPI wheels & GitHub Releases run at full AVX2 speed on modern
    // CPUs while remaining 100% compatible with baseline SSE2 CPUs.
    static MINBIT_TARGET_AVX2 int32_t dot1_avx2_rt(const int16_t* w, const int16_t* x, size_t n) noexcept {
        __m256i acc = _mm256_setzero_si256();
        for (size_t i = 0; i < n; i += 16) {
            __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
            __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(wv, xv));
        }
        __m128i lo = _mm256_castsi256_si128(acc);
        __m128i hi = _mm256_extracti128_si256(acc, 1);
        __m128i sum = _mm_add_epi32(lo, hi);
        __m128i shuf = _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1));
        sum = _mm_add_epi32(sum, shuf);
        shuf = _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2));
        sum = _mm_add_epi32(sum, shuf);
        return _mm_cvtsi128_si32(sum);
    }

    static MINBIT_TARGET_AVX2 void upd1_avx2_rt(int16_t* w, const int16_t* x, size_t n, int16_t err2) noexcept {
        const __m256i ev = _mm256_set1_epi16(err2);
        const __m256i wmin = _mm256_set1_epi16(W_MIN);
        const __m256i wmax = _mm256_set1_epi16(W_MAX);
        for (size_t i = 0; i < n; i += 16) {
            __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
            __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            __m256i nw = _mm256_adds_epi16(wv, _mm256_mulhrs_epi16(xv, ev));
            nw = _mm256_min_epi16(_mm256_max_epi16(nw, wmin), wmax);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(w + i), nw);
        }
    }

    static MINBIT_TARGET_AVX2 void dot4_avx2_rt(const int16_t* w0, const int16_t* w1,
                                                const int16_t* w2, const int16_t* w3,
                                                const int16_t* x, size_t n, int32_t out[4]) noexcept {
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        for (size_t i = 0; i < n; i += 16) {
            __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i)), xv));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i)), xv));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + i)), xv));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + i)), xv));
        }
        const __m256i accs[4] = {a0, a1, a2, a3};
        for (int k = 0; k < 4; ++k) {
            __m128i lo = _mm256_castsi256_si128(accs[k]);
            __m128i hi = _mm256_extracti128_si256(accs[k], 1);
            __m128i sum = _mm_add_epi32(lo, hi);
            __m128i shuf = _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1));
            sum = _mm_add_epi32(sum, shuf);
            shuf = _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2));
            sum = _mm_add_epi32(sum, shuf);
            out[k] = _mm_cvtsi128_si32(sum);
        }
    }

    static MINBIT_TARGET_AVX2 void upd4_avx2_rt(int16_t* w0, int16_t* w1,
                                                int16_t* w2, int16_t* w3,
                                                const int16_t* x, size_t n,
                                                int16_t e0, int16_t e1, int16_t e2, int16_t e3) noexcept {
        const __m256i ev0 = _mm256_set1_epi16(e0);
        const __m256i ev1 = _mm256_set1_epi16(e1);
        const __m256i ev2 = _mm256_set1_epi16(e2);
        const __m256i ev3 = _mm256_set1_epi16(e3);
        const __m256i wmin = _mm256_set1_epi16(W_MIN);
        const __m256i wmax = _mm256_set1_epi16(W_MAX);
        for (size_t i = 0; i < n; i += 16) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            __m256i v0 = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i)), _mm256_mulhrs_epi16(xv, ev0));
            __m256i v1 = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i)), _mm256_mulhrs_epi16(xv, ev1));
            __m256i v2 = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + i)), _mm256_mulhrs_epi16(xv, ev2));
            __m256i v3 = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + i)), _mm256_mulhrs_epi16(xv, ev3));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(w0 + i), _mm256_min_epi16(_mm256_max_epi16(v0, wmin), wmax));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(w1 + i), _mm256_min_epi16(_mm256_max_epi16(v1, wmin), wmax));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(w2 + i), _mm256_min_epi16(_mm256_max_epi16(v2, wmin), wmax));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(w3 + i), _mm256_min_epi16(_mm256_max_epi16(v3, wmin), wmax));
        }
    }

    static MINBIT_TARGET_AVX2 void dot3_avx2_rt(const int16_t* w0, const int16_t* w1, const int16_t* w2,
                                                const int16_t* x, size_t n, int32_t out[3]) noexcept {
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        for (size_t i = 0; i < n; i += 16) {
            __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i)), xv));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i)), xv));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + i)), xv));
        }
        const __m256i accs[3] = {a0, a1, a2};
        for (int k = 0; k < 3; ++k) {
            __m128i lo = _mm256_castsi256_si128(accs[k]);
            __m128i hi = _mm256_extracti128_si256(accs[k], 1);
            __m128i sum = _mm_add_epi32(lo, hi);
            __m128i shuf = _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1));
            sum = _mm_add_epi32(sum, shuf);
            shuf = _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2));
            sum = _mm_add_epi32(sum, shuf);
            out[k] = _mm_cvtsi128_si32(sum);
        }
    }

    static MINBIT_TARGET_AVX2 void upd3_avx2_rt(int16_t* w0, int16_t* w1, int16_t* w2,
                                                const int16_t* x, size_t n,
                                                int16_t e0, int16_t e1, int16_t e2) noexcept {
        const __m256i ev0 = _mm256_set1_epi16(e0);
        const __m256i ev1 = _mm256_set1_epi16(e1);
        const __m256i ev2 = _mm256_set1_epi16(e2);
        const __m256i wmin = _mm256_set1_epi16(W_MIN);
        const __m256i wmax = _mm256_set1_epi16(W_MAX);
        for (size_t i = 0; i < n; i += 16) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            __m256i v0 = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i)), _mm256_mulhrs_epi16(xv, ev0));
            __m256i v1 = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i)), _mm256_mulhrs_epi16(xv, ev1));
            __m256i v2 = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + i)), _mm256_mulhrs_epi16(xv, ev2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(w0 + i), _mm256_min_epi16(_mm256_max_epi16(v0, wmin), wmax));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(w1 + i), _mm256_min_epi16(_mm256_max_epi16(v1, wmin), wmax));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(w2 + i), _mm256_min_epi16(_mm256_max_epi16(v2, wmin), wmax));
        }
    }

    static MINBIT_TARGET_SSSE3 void upd1_ssse3_rt(int16_t* w, const int16_t* x, size_t n, int16_t err2) noexcept {
        const __m128i ev = _mm_set1_epi16(err2);
        const __m128i wmin = _mm_set1_epi16(W_MIN);
        const __m128i wmax = _mm_set1_epi16(W_MAX);
        for (size_t i = 0; i < n; i += 8) {
            __m128i wv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
            __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            __m128i nw = _mm_adds_epi16(wv, _mm_mulhrs_epi16(xv, ev));
            nw = _mm_min_epi16(_mm_max_epi16(nw, wmin), wmax);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(w + i), nw);
        }
    }

    static MINBIT_TARGET_SSSE3 void upd4_ssse3_rt(int16_t* w0, int16_t* w1,
                                                  int16_t* w2, int16_t* w3,
                                                  const int16_t* x, size_t n,
                                                  int16_t e0, int16_t e1, int16_t e2, int16_t e3) noexcept {
        const __m128i ev0 = _mm_set1_epi16(e0);
        const __m128i ev1 = _mm_set1_epi16(e1);
        const __m128i ev2 = _mm_set1_epi16(e2);
        const __m128i ev3 = _mm_set1_epi16(e3);
        const __m128i wmin = _mm_set1_epi16(W_MIN);
        const __m128i wmax = _mm_set1_epi16(W_MAX);
        for (size_t i = 0; i < n; i += 8) {
            const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            __m128i v0 = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + i)), _mm_mulhrs_epi16(xv, ev0));
            __m128i v1 = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + i)), _mm_mulhrs_epi16(xv, ev1));
            __m128i v2 = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + i)), _mm_mulhrs_epi16(xv, ev2));
            __m128i v3 = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + i)), _mm_mulhrs_epi16(xv, ev3));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(w0 + i), _mm_min_epi16(_mm_max_epi16(v0, wmin), wmax));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(w1 + i), _mm_min_epi16(_mm_max_epi16(v1, wmin), wmax));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(w2 + i), _mm_min_epi16(_mm_max_epi16(v2, wmin), wmax));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(w3 + i), _mm_min_epi16(_mm_max_epi16(v3, wmin), wmax));
        }
    }

    static MINBIT_TARGET_SSSE3 void upd3_ssse3_rt(int16_t* w0, int16_t* w1, int16_t* w2,
                                                  const int16_t* x, size_t n,
                                                  int16_t e0, int16_t e1, int16_t e2) noexcept {
        const __m128i ev0 = _mm_set1_epi16(e0);
        const __m128i ev1 = _mm_set1_epi16(e1);
        const __m128i ev2 = _mm_set1_epi16(e2);
        const __m128i wmin = _mm_set1_epi16(W_MIN);
        const __m128i wmax = _mm_set1_epi16(W_MAX);
        for (size_t i = 0; i < n; i += 8) {
            const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            __m128i v0 = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + i)), _mm_mulhrs_epi16(xv, ev0));
            __m128i v1 = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + i)), _mm_mulhrs_epi16(xv, ev1));
            __m128i v2 = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + i)), _mm_mulhrs_epi16(xv, ev2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(w0 + i), _mm_min_epi16(_mm_max_epi16(v0, wmin), wmax));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(w1 + i), _mm_min_epi16(_mm_max_epi16(v1, wmin), wmax));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(w2 + i), _mm_min_epi16(_mm_max_epi16(v2, wmin), wmax));
        }
    }

    static int32_t dot1_sse2_rt(const int16_t* w, const int16_t* x, size_t n) noexcept {
        __m128i acc = _mm_setzero_si128();
        for (size_t i = 0; i < n; i += 8) {
            __m128i wv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
            __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(wv, xv));
        }
        __m128i shuf = _mm_shuffle_epi32(acc, _MM_SHUFFLE(2, 3, 0, 1));
        __m128i sums = _mm_add_epi32(acc, shuf);
        shuf = _mm_shuffle_epi32(sums, _MM_SHUFFLE(1, 0, 3, 2));
        sums = _mm_add_epi32(sums, shuf);
        return _mm_cvtsi128_si32(sums);
    }

    static void dot4_sse2_rt(const int16_t* w0, const int16_t* w1,
                             const int16_t* w2, const int16_t* w3,
                             const int16_t* x, size_t n, int32_t out[4]) noexcept {
        out[0] = dot1_sse2_rt(w0, x, n);
        out[1] = dot1_sse2_rt(w1, x, n);
        out[2] = dot1_sse2_rt(w2, x, n);
        out[3] = dot1_sse2_rt(w3, x, n);
    }

    static void dot3_sse2_rt(const int16_t* w0, const int16_t* w1, const int16_t* w2,
                             const int16_t* x, size_t n, int32_t out[3]) noexcept {
        out[0] = dot1_sse2_rt(w0, x, n);
        out[1] = dot1_sse2_rt(w1, x, n);
        out[2] = dot1_sse2_rt(w2, x, n);
    }

    static void upd4_scalar_rt(int16_t* w0, int16_t* w1, int16_t* w2, int16_t* w3,
                               const int16_t* x, size_t n,
                               int16_t e0, int16_t e1, int16_t e2, int16_t e3) noexcept {
        if (e0) train_weights_scalar(w0, x, n, e0);
        if (e1) train_weights_scalar(w1, x, n, e1);
        if (e2) train_weights_scalar(w2, x, n, e2);
        if (e3) train_weights_scalar(w3, x, n, e3);
    }

    static void upd3_scalar_rt(int16_t* w0, int16_t* w1, int16_t* w2,
                               const int16_t* x, size_t n,
                               int16_t e0, int16_t e1, int16_t e2) noexcept {
        if (e0) train_weights_scalar(w0, x, n, e0);
        if (e1) train_weights_scalar(w1, x, n, e1);
        if (e2) train_weights_scalar(w2, x, n, e2);
    }

    static MINBIT_TARGET_AVX2 void dot7_avx2_rt(const int16_t* const ws[7],
                                                const int16_t* x, size_t n, int32_t out[7]) noexcept {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
        __m256i a6 = _mm256_setzero_si256();
        for (size_t i = 0; i < n; i += 16) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[0] + i)), xv));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[1] + i)), xv));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[2] + i)), xv));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[3] + i)), xv));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[4] + i)), xv));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[5] + i)), xv));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[6] + i)), xv));
        }
        const __m256i accs[7] = {a0, a1, a2, a3, a4, a5, a6};
        for (int k = 0; k < 7; ++k) {
            __m128i lo = _mm256_castsi256_si128(accs[k]);
            __m128i hi = _mm256_extracti128_si256(accs[k], 1);
            __m128i sum = _mm_add_epi32(lo, hi);
            __m128i shuf = _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1));
            sum = _mm_add_epi32(sum, shuf);
            shuf = _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2));
            sum = _mm_add_epi32(sum, shuf);
            out[k] = _mm_cvtsi128_si32(sum);
        }
    }

    static MINBIT_TARGET_AVX2 void upd7_avx2_rt(int16_t* const ws[7],
                                                const int16_t* x, size_t n,
                                                const int16_t errs[7]) noexcept {
        const __m256i ev0 = _mm256_set1_epi16(errs[0]);
        const __m256i ev1 = _mm256_set1_epi16(errs[1]);
        const __m256i ev2 = _mm256_set1_epi16(errs[2]);
        const __m256i ev3 = _mm256_set1_epi16(errs[3]);
        const __m256i ev4 = _mm256_set1_epi16(errs[4]);
        const __m256i ev5 = _mm256_set1_epi16(errs[5]);
        const __m256i ev6 = _mm256_set1_epi16(errs[6]);
        const __m256i wmin = _mm256_set1_epi16(W_MIN);
        const __m256i wmax = _mm256_set1_epi16(W_MAX);
        for (size_t i = 0; i < n; i += 16) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            __m256i v0 = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[0] + i)), _mm256_mulhrs_epi16(xv, ev0));
            __m256i v1 = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[1] + i)), _mm256_mulhrs_epi16(xv, ev1));
            __m256i v2 = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[2] + i)), _mm256_mulhrs_epi16(xv, ev2));
            __m256i v3 = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[3] + i)), _mm256_mulhrs_epi16(xv, ev3));
            __m256i v4 = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[4] + i)), _mm256_mulhrs_epi16(xv, ev4));
            __m256i v5 = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[5] + i)), _mm256_mulhrs_epi16(xv, ev5));
            __m256i v6 = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws[6] + i)), _mm256_mulhrs_epi16(xv, ev6));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(ws[0] + i), _mm256_min_epi16(_mm256_max_epi16(v0, wmin), wmax));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(ws[1] + i), _mm256_min_epi16(_mm256_max_epi16(v1, wmin), wmax));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(ws[2] + i), _mm256_min_epi16(_mm256_max_epi16(v2, wmin), wmax));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(ws[3] + i), _mm256_min_epi16(_mm256_max_epi16(v3, wmin), wmax));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(ws[4] + i), _mm256_min_epi16(_mm256_max_epi16(v4, wmin), wmax));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(ws[5] + i), _mm256_min_epi16(_mm256_max_epi16(v5, wmin), wmax));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(ws[6] + i), _mm256_min_epi16(_mm256_max_epi16(v6, wmin), wmax));
        }
    }

    static MINBIT_TARGET_SSSE3 void upd7_ssse3_rt(int16_t* const ws[7],
                                                  const int16_t* x, size_t n,
                                                  const int16_t errs[7]) noexcept {
        const __m128i ev0 = _mm_set1_epi16(errs[0]);
        const __m128i ev1 = _mm_set1_epi16(errs[1]);
        const __m128i ev2 = _mm_set1_epi16(errs[2]);
        const __m128i ev3 = _mm_set1_epi16(errs[3]);
        const __m128i ev4 = _mm_set1_epi16(errs[4]);
        const __m128i ev5 = _mm_set1_epi16(errs[5]);
        const __m128i ev6 = _mm_set1_epi16(errs[6]);
        const __m128i wmin = _mm_set1_epi16(W_MIN);
        const __m128i wmax = _mm_set1_epi16(W_MAX);
        for (size_t i = 0; i < n; i += 8) {
            const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            __m128i v0 = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[0] + i)), _mm_mulhrs_epi16(xv, ev0));
            __m128i v1 = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[1] + i)), _mm_mulhrs_epi16(xv, ev1));
            __m128i v2 = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[2] + i)), _mm_mulhrs_epi16(xv, ev2));
            __m128i v3 = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[3] + i)), _mm_mulhrs_epi16(xv, ev3));
            __m128i v4 = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[4] + i)), _mm_mulhrs_epi16(xv, ev4));
            __m128i v5 = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[5] + i)), _mm_mulhrs_epi16(xv, ev5));
            __m128i v6 = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws[6] + i)), _mm_mulhrs_epi16(xv, ev6));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(ws[0] + i), _mm_min_epi16(_mm_max_epi16(v0, wmin), wmax));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(ws[1] + i), _mm_min_epi16(_mm_max_epi16(v1, wmin), wmax));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(ws[2] + i), _mm_min_epi16(_mm_max_epi16(v2, wmin), wmax));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(ws[3] + i), _mm_min_epi16(_mm_max_epi16(v3, wmin), wmax));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(ws[4] + i), _mm_min_epi16(_mm_max_epi16(v4, wmin), wmax));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(ws[5] + i), _mm_min_epi16(_mm_max_epi16(v5, wmin), wmax));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(ws[6] + i), _mm_min_epi16(_mm_max_epi16(v6, wmin), wmax));
        }
    }

    static void dot7_sse2_rt(const int16_t* const ws[7],
                             const int16_t* x, size_t n, int32_t out[7]) noexcept {
        for (int k = 0; k < 7; ++k) out[k] = dot1_sse2_rt(ws[k], x, n);
    }

    static void upd7_scalar_rt(int16_t* const ws[7],
                               const int16_t* x, size_t n,
                               const int16_t errs[7]) noexcept {
        for (int k = 0; k < 7; ++k) {
            if (errs[k]) train_weights_scalar(ws[k], x, n, errs[k]);
        }
    }

    struct X86Dispatch {
        int32_t (*dot1)(const int16_t*, const int16_t*, size_t) noexcept;
        void (*upd1)(int16_t*, const int16_t*, size_t, int16_t) noexcept;
        void (*dot4)(const int16_t*, const int16_t*, const int16_t*, const int16_t*, const int16_t*, size_t, int32_t[4]) noexcept;
        void (*upd4)(int16_t*, int16_t*, int16_t*, int16_t*, const int16_t*, size_t, int16_t, int16_t, int16_t, int16_t) noexcept;
        void (*dot3)(const int16_t*, const int16_t*, const int16_t*, const int16_t*, size_t, int32_t[3]) noexcept;
        void (*upd3)(int16_t*, int16_t*, int16_t*, const int16_t*, size_t, int16_t, int16_t, int16_t) noexcept;
        void (*dot7)(const int16_t* const[7], const int16_t*, size_t, int32_t[7]) noexcept;
        void (*upd7)(int16_t* const[7], const int16_t*, size_t, const int16_t[7]) noexcept;
    };

    static const X86Dispatch& x86_dispatch() noexcept {
        static const X86Dispatch tbl = []() noexcept -> X86Dispatch {
            const X86SimdLevel lvl = runtime_x86_simd();
            if (lvl == X86SimdLevel::AVX2) {
                return {dot1_avx2_rt, upd1_avx2_rt, dot4_avx2_rt, upd4_avx2_rt, dot3_avx2_rt, upd3_avx2_rt, dot7_avx2_rt, upd7_avx2_rt};
            }
            if (lvl == X86SimdLevel::SSSE3) {
                return {dot1_sse2_rt, upd1_ssse3_rt, dot4_sse2_rt, upd4_ssse3_rt, dot3_sse2_rt, upd3_ssse3_rt, dot7_sse2_rt, upd7_ssse3_rt};
            }
            return {dot1_sse2_rt, train_weights_scalar, dot4_sse2_rt, upd4_scalar_rt, dot3_sse2_rt, upd3_scalar_rt, dot7_sse2_rt, upd7_scalar_rt};
        }();
        return tbl;
    }
#endif

    inline uint16_t finish_predict(int32_t sum) noexcept {
        const int32_t d = sum >> W_SHIFT;
        last_d_ = static_cast<int16_t>(std::clamp(d, ProbTables::SQUASH_MIN, ProbTables::SQUASH_MAX));
        last_p_ = pt_.squash(last_d_);
        return last_p_;
    }

    inline int16_t compute_err2(int y) noexcept {
        uint16_t& cnt = counts_[last_ctx_];
        const int32_t lr = lr_tab_[cnt];
        if (cnt < 511u) ++cnt;
        const int32_t target = y ? 65536 : 0;
        const int32_t e = target - static_cast<int32_t>(last_p_);
        // 2x-scaled error in [-32767..+32767] for single-instruction mulhrs / vqrdmulhq (>> 15)
        int32_t err2 = (e * lr + (1 << 14)) >> 15;
        return static_cast<int16_t>(std::clamp(err2, -32767, 32767));
    }

    const ProbTables& pt_;
    size_t num_inputs_;
    size_t padded_inputs_;
    size_t num_contexts_;
    size_t last_ctx_ = 0;
    int16_t last_d_ = 0;
    uint16_t last_p_ = 32768;
    std::array<int32_t, 512> lr_tab_{};
    std::vector<int16_t> init_row_;
    std::vector<int16_t> weights_;
    std::vector<uint16_t> counts_;
};

}  // namespace minbit
