#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../core/hash.hpp"
#include "match_model.hpp"

namespace minbit {

// Adaptive Record / Stride / 2D-Image / Linear-Gradient Context Model.
//
// Runs TWO complementary stride detectors in O(1)/byte:
//   1. Exact 2-byte pair periodicity (`r1_`, `r2_` in [2..8192]): locks onto fixed-width
//      binary structs, telemetry rows, CSV tables, and 4-byte ARM64/RISC instructions.
//   2. Edge-quantized 3-byte periodicity (`r_row_` in [16..8192]): uses top-5-bit quantized
//      triples on non-flat edges (|b1-b2|>=3 || |b2-b3|>=3), locking onto true 2D image row
//      widths even in the presence of camera/sensor noise where exact byte pairs rarely match.
//
// Continuously compares exponentially smoothed 2D MED prediction MAE of `r1_` vs `r_row_`
// to expose `spatial_stride()` — the exact stride that minimizes prediction error.
class RecordModel {
public:
    static constexpr uint32_t NUM_HASHES = 3;
    static constexpr uint32_t MAX_STRIDE = 8192;

    RecordModel()
        : cpos1_(65536, 0),
          cpos2_(65536, 0),
          votes_(MAX_STRIDE + 1u, 0),
          qpos1_(32768, 0),
          qpos2_(32768, 0),
          qvotes_(MAX_STRIDE + 1u, 0) {}

    void reset() noexcept {
        std::memset(cpos1_.data(), 0, cpos1_.size() * sizeof(size_t));
        std::memset(cpos2_.data(), 0, cpos2_.size() * sizeof(size_t));
        std::memset(votes_.data(), 0, votes_.size() * sizeof(uint16_t));
        std::memset(qpos1_.data(), 0, qpos1_.size() * sizeof(size_t));
        std::memset(qpos2_.data(), 0, qpos2_.size() * sizeof(size_t));
        std::memset(qvotes_.data(), 0, qvotes_.size() * sizeof(uint16_t));
        r1_ = 4;
        r2_ = 8;
        r_row_ = 16;
        sx_ = 1;
        u16_le_mode_ = 0;
        col_ = 0;
        r1_score_ = 0;
        r2_score_ = 0;
        r_row_score_ = 0;
        amdf_locked_ = false;
        mae_r1_ = 32 << 11;
        mae_row_ = 32 << 11;
    }

    // Called once after each completed byte b1 at position `pos` (= mm.pos() after commit).
    inline void update_byte(uint8_t b1, uint8_t b2, uint8_t b3, const MatchModel& mm) noexcept {
        const size_t pos = mm.pos();
        ++col_;
        if (col_ >= r1_) col_ = 0;
        if (pos < 3) return;

        // 0. Update empirical 2D MED MAE for r1_ vs r_row_ using the just-observed byte b1
        //    (Note: b1 is at mm.prev_byte(0), W_sx is at mm.prev_byte(sx_), etc.)
        const uint32_t sx = sx_;
        const int W_obs = (pos > sx) ? mm.prev_byte(sx) : static_cast<int>(b2);
        if (pos > r1_ + sx) {
            const int N = mm.prev_byte(r1_);
            const int NW = mm.prev_byte(r1_ + sx);
            const int pred = med_predict(W_obs, N, NW);
            const int err = mod_diff(b1, static_cast<uint8_t>(pred));
            mae_r1_ = mae_r1_ - (mae_r1_ >> 7) + (err << 4);
        }
        if (pos > r_row_ + sx) {
            const int N = mm.prev_byte(r_row_);
            const int NW = mm.prev_byte(r_row_ + sx);
            const int pred = med_predict(W_obs, N, NW);
            const int err = mod_diff(b1, static_cast<uint8_t>(pred));
            mae_row_ = mae_row_ - (mae_row_ >> 7) + (err << 4);
        }

        // 1. Exact 2-byte pair stride detector
        const uint32_t pair = (static_cast<uint32_t>(b2) << 8) | b1;
        const size_t p1 = cpos1_[pair];
        const size_t p2 = cpos2_[pair];
        cpos2_[pair] = p1;
        cpos1_[pair] = pos;

        if (p1 > 0 && pos > p1) {
            const size_t d = pos - p1;
            if (d >= 2 && d <= MAX_STRIDE) {
                uint16_t gain = (p2 > 0 && p1 > p2 && (p1 - p2) == d) ? 5u : 1u;
                uint32_t nv = static_cast<uint32_t>(votes_[d]) + gain;
                votes_[d] = static_cast<uint16_t>(nv > 65000u ? 65000u : nv);

                if (d == r1_) {
                    r1_score_ = votes_[d];
                } else if (d == r2_) {
                    r2_score_ = votes_[d];
                    if (r2_score_ > r1_score_ + 4u) {
                        std::swap(r1_, r2_);
                        std::swap(r1_score_, r2_score_);
                        col_ = static_cast<uint32_t>(pos % r1_);
                    }
                } else if (votes_[d] > r1_score_ + 4u) {
                    r2_ = r1_;
                    r2_score_ = r1_score_;
                    r1_ = static_cast<uint32_t>(d);
                    r1_score_ = votes_[d];
                    col_ = static_cast<uint32_t>(pos % r1_);
                } else if (votes_[d] > r2_score_ + 2u) {
                    r2_ = static_cast<uint32_t>(d);
                    r2_score_ = votes_[d];
                }
            }
        }

        // 2. Edge-quantized 3-byte row stride detector (robust under sensor/image noise!)
        if (std::abs(static_cast<int>(b1) - static_cast<int>(b2)) >= 3 ||
            std::abs(static_cast<int>(b2) - static_cast<int>(b3)) >= 3) {
            const uint32_t qsig = (static_cast<uint32_t>(b3 >> 3) << 10) |
                                  (static_cast<uint32_t>(b2 >> 3) << 5) |
                                  static_cast<uint32_t>(b1 >> 3);
            const size_t qp1 = qpos1_[qsig];
            const size_t qp2 = qpos2_[qsig];
            qpos2_[qsig] = qp1;
            qpos1_[qsig] = pos;

            if (qp1 > 0 && pos > qp1) {
                const size_t d = pos - qp1;
                if (d >= 16 && d <= MAX_STRIDE) {
                    uint16_t gain = (qp2 > 0 && qp1 > qp2 && (qp1 - qp2) == d) ? 6u : 1u;
                    uint32_t nv = static_cast<uint32_t>(qvotes_[d]) + gain;
                    qvotes_[d] = static_cast<uint16_t>(nv > 65000u ? 65000u : nv);

                    if (d == r_row_) {
                        r_row_score_ = qvotes_[d];
                    } else if (qvotes_[d] > r_row_score_ + 4u) {
                        r_row_ = static_cast<uint32_t>(d);
                        r_row_score_ = qvotes_[d];
                    }
                }
            }
        }

        // 3. Periodic exponential decay so both detectors adapt across mixed-archive boundaries
        if ((pos & 2047u) == 0u) {
            uint32_t best1 = 4, best2 = 8, best_row = r_row_;
            uint16_t s1 = 0, s2 = 0, s_row = 0;
            for (uint32_t d = 2; d <= MAX_STRIDE; ++d) {
                uint16_t v = votes_[d] >> 1;
                votes_[d] = v;
                if (v > s1) {
                    s2 = s1;
                    best2 = best1;
                    s1 = v;
                    best1 = d;
                } else if (v > s2) {
                    s2 = v;
                    best2 = d;
                }

                if (d >= 16) {
                    uint16_t qv = qvotes_[d] >> 1;
                    qvotes_[d] = qv;
                    if (qv > s_row) {
                        s_row = qv;
                        best_row = d;
                    }
                }
            }
            if (s1 >= 4u) {
                r1_ = best1;
                r1_score_ = s1;
                col_ = static_cast<uint32_t>(pos % r1_);
            }
            if (s2 >= 3u) {
                r2_ = best2;
                r2_score_ = s2;
            }
            if (s_row >= 4u && !amdf_locked_) {
                r_row_ = best_row;
                r_row_score_ = s_row;
            }
        }

        // 4. General-purpose 2D-MED AMDF Lag Discovery (finds exact row/record strides
        //    even under heavy sensor/image noise where exact byte pairs never repeat).
        if (pos == 4096u || pos == 8192u || pos == 16384u || (pos >= 32768u && (pos & 32767u) == 0u)) {
            discover_spatial_lag(mm, pos);
        }
    }

    // Best stride for 2D / column spatial prediction (automatically picks r_row_ on noisy images
    // and r1_ on exact binary structs/tables!).
    inline uint32_t spatial_stride() const noexcept {
        if (amdf_locked_ || (r_row_score_ >= 6u && (mae_row_ < mae_r1_ || r1_ < 4u))) {
            return r_row_;
        }
        return r1_;
    }

    inline uint32_t stride1() const noexcept { return r1_; }
    inline uint32_t row_stride() const noexcept { return r_row_; }
    inline uint32_t pixel_stride() const noexcept { return sx_; }
    // 0 = none, 1 = 16-bit LE (phase 0), 2 = 16-bit LE (phase 1)
    inline uint8_t u16_le_mode() const noexcept { return u16_le_mode_; }
    inline uint32_t col_bucket(size_t /*pos*/) const noexcept { return col_ & 7u; }

    inline void get_hashes(const MatchModel& mm, uint64_t out[NUM_HASHES]) const noexcept {
        const size_t pos = mm.pos();
        const uint32_t rs = spatial_stride();
        const uint32_t sx = sx_;

        const uint8_t W = (pos >= sx) ? mm.prev_byte(sx - 1u) : mm.prev_byte(0);
        const uint8_t Ns = (pos >= rs) ? mm.prev_byte(rs - 1u) : 0u;
        const uint8_t NWs = (pos >= rs + sx) ? mm.prev_byte(rs + sx - 1u) : 0u;

        const uint8_t N1 = (pos >= r1_) ? mm.prev_byte(r1_ - 1u) : 0u;
        const uint8_t NN1 = (pos >= 2u * r1_) ? mm.prev_byte(2u * r1_ - 1u) : 0u;
        const uint8_t N2 = (pos >= r2_) ? mm.prev_byte(r2_ - 1u) : 0u;

        const uint8_t grad = static_cast<uint8_t>(W + Ns - NWs);
        const uint32_t col_compact = (col_ < 32u) ? col_ : (32u + ((col_ >> 4) & 31u));

        // [0]: Spatial 2D North + West context (uses spatial_stride() & pixel_stride())
        out[0] = mix64((static_cast<uint64_t>(Ns) << 16) |
                       (static_cast<uint64_t>(W) << 8) |
                       static_cast<uint64_t>(rs <= 64u ? col_compact : ((rs & 0xFCu) | (sx & 3u))));

        // [1]: Column-specific exact vertical order-2 (col, N1, NN1) — structs, tables, ARM64
        out[1] = mix64((static_cast<uint64_t>(col_compact) << 24) |
                       (static_cast<uint64_t>(N1) << 16) |
                       (static_cast<uint64_t>(NN1) << 8) |
                       static_cast<uint64_t>(r1_ & 0xFFu));

        // [2]: Spatial 2D gradient + secondary stride
        out[2] = mix64((static_cast<uint64_t>(grad) << 16) |
                       (static_cast<uint64_t>(N2) << 8) |
                       static_cast<uint64_t>(static_cast<uint8_t>(W - NWs)));
    }

private:
    static inline int mod_diff(uint8_t a, uint8_t b) noexcept {
        return std::abs(static_cast<int>(static_cast<int8_t>(static_cast<uint8_t>(a - b))));
    }

    void discover_spatial_lag(const MatchModel& mm, size_t pos) noexcept {
        // 1. Auto-detect horizontal pixel/channel stride sx in {1, 2, 3, 4}
        //    (handles 16-bit medical MRI/X-Ray, 24-bit RGB, 32-bit RGBA/stereo PCM).
        if (pos > 4096u) {
            static constexpr size_t SX_SAMPLES = 128;
            static constexpr size_t SX_STEP = 31;
            uint64_t sx_err[5] = {0, 0, 0, 0, 0};
            for (size_t k = 0; k < SX_SAMPLES; ++k) {
                const size_t idx = pos - 1u - k * SX_STEP;
                const uint8_t x = mm.at(idx);
                sx_err[1] += static_cast<uint64_t>(mod_diff(x, mm.at(idx - 1u)));
                sx_err[2] += static_cast<uint64_t>(mod_diff(x, mm.at(idx - 2u)));
                sx_err[3] += static_cast<uint64_t>(mod_diff(x, mm.at(idx - 3u)));
                sx_err[4] += static_cast<uint64_t>(mod_diff(x, mm.at(idx - 4u)));
            }
            uint32_t best_sx = 1;
            uint64_t best_sxe = sx_err[1];
            for (uint32_t cand = 2; cand <= 4; ++cand) {
                if (sx_err[cand] * 100u < best_sxe * 72u) {
                    best_sx = cand;
                    best_sxe = sx_err[cand];
                }
            }
            sx_ = best_sx;

            // Detect 16-bit Little-Endian sample streams & exact byte phase (0 or 1)
            // when sx_ == 2 (e.g., 16-bit medical MRI/X-Ray, 16-bit RAW images, 16-bit PCM WAV).
            u16_le_mode_ = 0;
            if (sx_ == 2u) {
                uint64_t le_err[2] = {0, 0};
                uint64_t be_err[2] = {0, 0};
                for (uint32_t ph = 0; ph < 2u; ++ph) {
                    const size_t start = ((pos - 4u) & ~size_t{1}) + ph;
                    for (size_t k = 0; k < 128u; ++k) {
                        const size_t i = start - k * 30u;  // even step preserves phase!
                        const int x_le = static_cast<int>(mm.at(i)) | (static_cast<int>(mm.at(i + 1u)) << 8);
                        const int w_le = static_cast<int>(mm.at(i - 2u)) | (static_cast<int>(mm.at(i - 1u)) << 8);
                        const int x_be = (static_cast<int>(mm.at(i)) << 8) | static_cast<int>(mm.at(i + 1u));
                        const int w_be = (static_cast<int>(mm.at(i - 2u)) << 8) | static_cast<int>(mm.at(i - 1u));
                        le_err[ph] += static_cast<uint64_t>(std::abs(x_le - w_le));
                        be_err[ph] += static_cast<uint64_t>(std::abs(x_be - w_be));
                    }
                }
                const uint32_t best_ph = (le_err[1] < le_err[0]) ? 1u : 0u;
                // Require 16-bit LE to be >4x smoother than BE AND >2x smoother than opposite phase
                if (le_err[best_ph] * 4u < be_err[best_ph] &&
                    le_err[best_ph] * 2u < le_err[1u - best_ph]) {
                    u16_le_mode_ = static_cast<uint8_t>(best_ph + 1u);
                }
            }
        }

        // 2. Coarse modular L1 AMDF scan across d in [min_lag .. max_lag] (stepping by sx_)
        static constexpr size_t SAMPLES = 48;
        static constexpr size_t STEP = 31;
        static constexpr size_t VAL_SAMPLES = 64;
        static constexpr size_t VAL_STEP = 41;
        const size_t span = (SAMPLES - 1u) * STEP + 2u;
        const size_t val_span = (VAL_SAMPLES - 1u) * VAL_STEP + 20u;
        const size_t req_span = std::max(span, val_span);
        if (pos <= req_span + 64u) return;

        const uint32_t max_lag = static_cast<uint32_t>(
            std::min<size_t>(4096u, pos - req_span - 8u));
        const uint32_t step = sx_;
        const uint32_t min_lag = std::max<uint32_t>(12u, step * 4u);
        if (max_lag < min_lag + step) return;

        std::array<size_t, SAMPLES> p_idx{};
        std::array<uint8_t, SAMPLES> xv{};
        for (size_t k = 0; k < SAMPLES; ++k) {
            const size_t idx = pos - 1u - k * STEP;
            p_idx[k] = idx;
            xv[k] = mm.at(idx);
        }

        uint32_t best_d = min_lag;
        uint64_t best_score = ~0ULL;
        uint64_t sum_score = 0;
        uint32_t count = 0;

        for (uint32_t d = min_lag; d <= max_lag; d += step) {
            uint64_t err_n = 0;
            for (size_t k = 0; k < SAMPLES; ++k) {
                err_n += static_cast<uint64_t>(mod_diff(xv[k], mm.at(p_idx[k] - d)));
            }
            sum_score += err_n;
            ++count;
            if (err_n < best_score) {
                best_score = err_n;
                best_d = d;
            }
        }
        const uint64_t avg_train = (count > 0) ? (sum_score / count) : 1u;

        // 3. Out-of-sample cross-validation & fine ±16*step refinement on independent samples
        //    (eliminates false positives on text/XML while pinpointing exact 2D image row widths!)
        std::array<size_t, VAL_SAMPLES> v_idx{};
        std::array<uint8_t, VAL_SAMPLES> v_x{};
        std::array<uint8_t, VAL_SAMPLES> v_w{};
        const size_t val_base = (pos > req_span + max_lag + 2048u) ? (pos - 1500u) : (pos - 17u);
        for (size_t k = 0; k < VAL_SAMPLES; ++k) {
            const size_t idx = val_base - k * VAL_STEP;
            v_idx[k] = idx;
            v_x[k] = mm.at(idx);
            v_w[k] = mm.at(idx - step);
        }

        auto eval_val = [&](uint32_t d, uint64_t& out_en) -> uint64_t {
            uint64_t en = 0;
            uint64_t ep = 0;
            for (size_t k = 0; k < VAL_SAMPLES; ++k) {
                const uint8_t N = mm.at(v_idx[k] - d);
                const uint8_t NW = mm.at(v_idx[k] - d - step);
                en += static_cast<uint64_t>(mod_diff(v_x[k], N));
                const uint8_t pred = static_cast<uint8_t>(v_w[k] + N - NW);
                ep += static_cast<uint64_t>(mod_diff(v_x[k], pred));
            }
            out_en = en;
            return en + ep;
        };

        uint32_t ref_d = best_d;
        uint64_t ref_en = ~0ULL;
        uint64_t ref_score = eval_val(best_d, ref_en);

        const uint32_t lo = (best_d > min_lag + 16u * step) ? (best_d - 16u * step) : min_lag;
        const uint32_t hi = std::min<uint32_t>(max_lag, best_d + 16u * step);
        for (uint32_t d = lo; d <= hi; d += step) {
            uint64_t en = 0;
            uint64_t sc = eval_val(d, en);
            if (sc < ref_score) {
                ref_score = sc;
                ref_en = en;
                ref_d = d;
            }
        }

        // Snap to fundamental period (d/2, d/3, d/4) if equally accurate on held-out samples
        for (uint32_t k : {2u, 3u, 4u}) {
            if (ref_d % (k * step) == 0u) {
                const uint32_t dd = ref_d / k;
                if (dd >= min_lag) {
                    uint64_t en = 0;
                    uint64_t sc = eval_val(dd, en);
                    if (sc * 100u <= ref_score * 106u) {
                        ref_d = dd;
                        ref_en = en;
                        ref_score = sc;
                    }
                }
            }
        }

        // Compare held-out error against random-lag average AND against exact stride r1_
        const uint64_t scaled_en = ref_en * SAMPLES;
        const uint64_t scaled_avg = avg_train * VAL_SAMPLES;
        bool beats_r1 = true;
        if (r1_ >= 2u && r1_ <= max_lag && r1_score_ >= 6u) {
            uint64_t r1_en = 0;
            eval_val(r1_, r1_en);
            if (ref_en * 100u > r1_en * 105u) {
                beats_r1 = false;
            }
        }

        if (beats_r1 && scaled_en * 100u < scaled_avg * 55u) {
            r_row_ = ref_d;
            r_row_score_ = 100u;
            amdf_locked_ = true;
        } else {
            amdf_locked_ = false;
        }
    }

    static inline int med_predict(int W, int N, int NW) noexcept {
        const int mn = std::min(W, N);
        const int mx = std::max(W, N);
        if (NW >= mx) return mn;
        if (NW <= mn) return mx;
        return std::clamp(W + N - NW, 0, 255);
    }

    std::vector<size_t> cpos1_;
    std::vector<size_t> cpos2_;
    std::vector<uint16_t> votes_;
    std::vector<size_t> qpos1_;
    std::vector<size_t> qpos2_;
    std::vector<uint16_t> qvotes_;

    uint32_t r1_ = 4;
    uint32_t r2_ = 8;
    uint32_t r_row_ = 16;
    uint32_t sx_ = 1;
    uint8_t u16_le_mode_ = 0;
    uint32_t col_ = 0;
    uint16_t r1_score_ = 0;
    uint16_t r2_score_ = 0;
    uint16_t r_row_score_ = 0;
    bool amdf_locked_ = false;

    int32_t mae_r1_ = 32 << 11;
    int32_t mae_row_ = 32 << 11;
};

}  // namespace minbit
