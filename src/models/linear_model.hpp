#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "../core/prob_tables.hpp"
#include "../core/state_map.hpp"
#include "match_model.hpp"
#include "record_model.hpp"

namespace minbit {

// Translation-Invariant Predictive Residual Model with Online Fixed-Point NLMS.
//
// Computes five complementary structural byte predictors once per byte:
//   [0]: 2D MED / LOCO-I edge-adaptive predictor (sharp edges & noiseless ramps)
//   [1]: 6-Tap Online Fixed-Point 2D NLMS Wiener predictor over (W, N, NE, NW, WW, NN)
//        — DC-preserving (sum w = 1), learns optimal noise-vs-gradient filter automatically!
//   [2]: Direct vertical column predictor (N = buf[pos - stride])
//   [3]: Per-Column Adaptive Vertical AR Predictor (N + w_col[col&31] * (N - NN), wrap-safe)
//        — learns each binary struct column's exact slope independently!
//   [4]: 1D horizontal linear extrapolator (clamp(2*W - WW))
//
// Each predicted value is converted to bit probabilities via a translation-invariant
// symmetric 64-bin quantization of (pred - mid) conditioned on local activity variance.
// Uses 100% deterministic integer math (bit-exact across all architectures) in ~40 KB L1 RAM.
class LinearPredictorModel {
public:
    static constexpr size_t NUM_FEATURES = 5;

    LinearPredictorModel()
        : pt_(ProbTables::instance()),
          maps_{
              DirectMap(4 * 8 * 64, 511),
              DirectMap(4 * 8 * 64, 511),
              DirectMap(4 * 8 * 64, 511),
              DirectMap(4 * 8 * 64, 511),
              DirectMap(4 * 8 * 64, 511),
          } {
        init_diff_table();
        reset();
    }

    void reset() noexcept {
        for (size_t i = 0; i < NUM_FEATURES; ++i) {
            maps_[i].reset();
        }
        // Initialize 6-tap 2D NLMS near smooth minimum-variance 2D average (0.40W + 0.35N + 0.15NE + 0.10NW)
        nlms_w_[0] = 5734;  // N - W  (0.35)
        nlms_w_[1] = 2458;  // NE - W (0.15)
        nlms_w_[2] = 1638;  // NW - W (0.10)
        nlms_w_[3] = 0;     // WW - W (0.00)
        nlms_w_[4] = 0;     // NN - W (0.00)

        // Initialize per-column vertical AR slopes to 0.75 (12288 / 16384)
        col_w_.fill(12288);

        pred_.fill(0);
        grad_.fill(0);
        last_dx_.fill(0);
        last_p16_.fill(0);
        last_nlms_q_ = 0;
        last_nlms_delta_q_ = 0;
        last_w_ = 0;
        last_obs_lsb_ = 0;
        last_nlms_wrap_ = false;
        last_u16_lsb_ = false;
        last_u16_msb_ = false;
        last_col_ = 0;
        last_vdiff_ = 0;
        last_nc_ = 0;
        med_pred_ = 0;
        med_grad_ = 0;

        init_maps();
    }

    inline void begin_byte(const MatchModel& mm, const RecordModel& rec) noexcept {
        const size_t pos = mm.pos();
        const uint32_t r1 = rec.spatial_stride();
        const uint32_t r_col = rec.stride1();
        const uint32_t sx = rec.pixel_stride();
        const uint8_t u16_mode = rec.u16_le_mode();

        // Specialized 16-bit Little-Endian exact 2D/1D sample predictor with carry-aware MSB!
        // When encoding the LSB (pos & 1 == phase), predicts full 16-bit sample P16;
        // when encoding the MSB 1 byte later, uses the just-observed LSB to resolve exact
        // 256-carry via clamp((P16 - observed_lsb + 128) >> 8, 0, 255)!
        if (u16_mode != 0u && pos >= 4u && (r1 & 1u) == 0u && r1 >= 4u) {
            const uint32_t ph = static_cast<uint32_t>(u16_mode - 1u);
            auto rd16 = [&](size_t off_from_pos) noexcept -> int {
                // off_from_pos is distance in bytes back to the LSB of a 16-bit LE sample
                if (pos < off_from_pos || off_from_pos < 2u) return 0;
                return static_cast<int>(mm.prev_byte(off_from_pos - 1u)) |
                       (static_cast<int>(mm.prev_byte(off_from_pos - 2u)) << 8);
            };
            if ((pos & 1u) == ph) {
                // LSB lane: compute all 5 predictors in true 16-bit sample space
                const int W16 = rd16(2u);
                const int WW16 = (pos >= 4u) ? rd16(4u) : W16;
                const int N16 = (pos >= r1) ? rd16(r1) : W16;
                const int NW16 = (pos >= r1 + 2u) ? rd16(r1 + 2u) : N16;
                const int NE16 = (pos >= r1 && r1 >= 4u) ? rd16(r1 - 2u) : N16;
                const int NN16 = (pos >= 2u * r1) ? rd16(2u * r1) : N16;

                // [0] 16-bit 2D MED
                const int mn = std::min(W16, N16);
                const int mx = std::max(W16, N16);
                int med16 = (NW16 >= mx) ? mn : ((NW16 <= mn) ? mx : std::clamp(W16 + N16 - NW16, 0, 65535));
                last_p16_[0] = med16;
                pred_[0] = med16 & 255;
                int g2d = std::abs(W16 - NW16) + std::abs(N16 - NW16) + std::abs(N16 - NE16);
                grad_[0] = activity_bucket(g2d, 10, 32, 96);

                // [1] 16-bit 6-Tap Fixed-Point 2D NLMS
                last_u16_lsb_ = true;
                last_u16_msb_ = false;
                last_nlms_wrap_ = false;
                last_w_ = W16;
                last_dx_[0] = std::clamp(N16 - W16, -2048, 2048);
                last_dx_[1] = std::clamp(NE16 - W16, -2048, 2048);
                last_dx_[2] = std::clamp(NW16 - W16, -2048, 2048);
                last_dx_[3] = std::clamp(WW16 - W16, -2048, 2048);
                last_dx_[4] = std::clamp(NN16 - W16, -2048, 2048);
                int64_t sum = 0;
                for (int j = 0; j < 5; ++j) {
                    sum += static_cast<int64_t>(nlms_w_[j]) * last_dx_[j];
                }
                last_nlms_delta_q_ = static_cast<int32_t>(sum);
                last_nlms_q_ = (W16 << 14) + last_nlms_delta_q_;
                const int nlms16 = std::clamp((last_nlms_q_ + 8192) >> 14, 0, 65535);
                last_p16_[1] = nlms16;
                pred_[1] = nlms16 & 255;
                grad_[1] = activity_bucket(std::abs(W16 - N16) + std::abs(N16 - NE16), 8, 24, 72);

                // [2] 16-bit Direct Vertical (N16)
                last_p16_[2] = N16;
                pred_[2] = N16 & 255;
                grad_[2] = activity_bucket(std::abs(N16 - NN16), 6, 20, 64);

                // [3] 16-bit Smooth Average (W16 + N16) / 2
                const int avg16 = (W16 + N16 + 1) >> 1;
                last_p16_[3] = avg16;
                pred_[3] = avg16 & 255;
                grad_[3] = activity_bucket(std::abs(W16 - N16), 6, 20, 64);

                // [4] 16-bit 1D Horizontal Extrapolator
                const int lin16 = std::clamp(2 * W16 - WW16, 0, 65535);
                last_p16_[4] = lin16;
                pred_[4] = lin16 & 255;
                grad_[4] = activity_bucket(std::abs(W16 - WW16), 6, 20, 64);

                med_pred_ = static_cast<uint8_t>(pred_[0]);
                med_grad_ = static_cast<uint8_t>(grad_[0]);
                return;
            } else if (last_u16_lsb_) {
                // MSB lane immediately following LSB: resolve exact 256-carry using observed LSB!
                const int obs_lsb = mm.prev_byte(0);
                last_u16_lsb_ = false;
                last_u16_msb_ = true;
                last_obs_lsb_ = obs_lsb;
                for (size_t i = 0; i < NUM_FEATURES; ++i) {
                    const int p16 = last_p16_[i];
                    pred_[i] = std::clamp((p16 - obs_lsb + 128) >> 8, 0, 255);
                    // Distance from the ±128 carry ambiguity boundary determines confidence!
                    const int err_mod = std::abs(static_cast<int>(static_cast<int8_t>(static_cast<uint8_t>(obs_lsb - (p16 & 255)))));
                    grad_[i] = activity_bucket(err_mod, 24, 64, 104);
                }
                med_pred_ = static_cast<uint8_t>(pred_[0]);
                med_grad_ = static_cast<uint8_t>(grad_[0]);
                return;
            }
        }
        last_u16_lsb_ = false;
        last_u16_msb_ = false;

        const int W = (pos >= sx) ? mm.prev_byte(sx - 1u) : mm.prev_byte(0);
        const int WW = (pos >= 2u * sx) ? mm.prev_byte(2u * sx - 1u) : W;
        const int N = (pos >= r1) ? mm.prev_byte(r1 - 1u) : W;
        const int NW = (pos >= r1 + sx) ? mm.prev_byte(r1 + sx - 1u) : N;
        const int NE = (pos >= r1 && r1 > sx) ? mm.prev_byte(r1 - sx - 1u) : N;
        const int NN = (pos >= 2u * r1) ? mm.prev_byte(2u * r1 - 1u) : N;

        // Detect modular byte wraparound on multi-byte pixel lanes (e.g. 16-bit LSB crossing 255->0)
        auto wrap_d = [](int a, int b) noexcept -> int {
            return static_cast<int>(static_cast<int8_t>(static_cast<uint8_t>(a - b)));
        };
        const bool wrap_mode = (sx > 1u) &&
                               (std::abs(W - N) > 128 || std::abs(W - NW) > 128) &&
                               (std::abs(wrap_d(W, N)) <= 48);

        // [0] 2D MED (JPEG-LS / LOCO-I) edge-adaptive predictor (wrap-safe for multi-byte LSBs)
        if (wrap_mode) {
            const int dN = wrap_d(N, NW);
            const int dW = wrap_d(W, NW);
            int pred_delta;
            if ((dN >= 0 && dW >= 0) || (dN <= 0 && dW <= 0)) {
                pred_delta = dN + dW;
            } else {
                pred_delta = (std::abs(dN) < std::abs(dW)) ? dN : dW;
            }
            pred_[0] = (NW + pred_delta) & 255;
            int g2d = std::abs(dW) + std::abs(dN) + std::abs(wrap_d(N, NE));
            grad_[0] = activity_bucket(g2d, 6, 18, 48);
        } else {
            int med;
            const int mn = std::min(W, N);
            const int mx = std::max(W, N);
            if (NW >= mx) {
                med = mn;
            } else if (NW <= mn) {
                med = mx;
            } else {
                med = W + N - NW;
            }
            pred_[0] = std::clamp(med, 0, 255);
            int g2d = std::abs(W - NW) + std::abs(N - NW) + std::abs(N - NE);
            grad_[0] = activity_bucket(g2d, 6, 18, 48);
        }

        // [1] 6-Tap Online Fixed-Point 2D NLMS Wiener predictor
        last_nlms_wrap_ = wrap_mode;
        last_w_ = W;
        if (wrap_mode) {
            last_dx_[0] = wrap_d(N, W);
            last_dx_[1] = wrap_d(NE, W);
            last_dx_[2] = wrap_d(NW, W);
            last_dx_[3] = wrap_d(WW, W);
            last_dx_[4] = wrap_d(NN, W);
        } else {
            last_dx_[0] = N - W;
            last_dx_[1] = NE - W;
            last_dx_[2] = NW - W;
            last_dx_[3] = WW - W;
            last_dx_[4] = NN - W;
        }
        int64_t sum = 0;
        for (int j = 0; j < 5; ++j) {
            sum += static_cast<int64_t>(nlms_w_[j]) * last_dx_[j];
        }
        last_nlms_delta_q_ = static_cast<int32_t>(sum);
        last_nlms_q_ = (W << 14) + last_nlms_delta_q_;
        if (wrap_mode) {
            pred_[1] = (W + ((last_nlms_delta_q_ + 8192) >> 14)) & 255;
            int g_avg = std::abs(last_dx_[0]) + std::abs(wrap_d(N, NE));
            grad_[1] = activity_bucket(g_avg, 4, 12, 34);
        } else {
            pred_[1] = std::clamp((last_nlms_q_ + 8192) >> 14, 0, 255);
            int g_avg = std::abs(W - N) + std::abs(N - NE);
            grad_[1] = activity_bucket(g_avg, 4, 12, 34);
        }

        // [2] Direct vertical column predictor (N)
        const int Nc = (pos >= r_col) ? mm.prev_byte(r_col - 1u) : N;
        const int NNc = (pos >= 2u * r_col) ? mm.prev_byte(2u * r_col - 1u) : Nc;
        const int NNNc = (pos >= 3u * r_col) ? mm.prev_byte(3u * r_col - 1u) : NNc;
        pred_[2] = Nc;
        grad_[2] = activity_bucket(std::abs(Nc - NNc), 2, 8, 28);

        // [3] Per-Column Adaptive Vertical AR Predictor (wrap-safe for counters & smooth structs)
        last_col_ = static_cast<uint32_t>(pos % r_col) & 31u;
        const int vdiff = static_cast<int8_t>(static_cast<uint8_t>(Nc - NNc));
        last_vdiff_ = vdiff;
        last_nc_ = Nc;
        const int32_t step_q = static_cast<int32_t>(col_w_[last_col_]) * vdiff;
        const int delta_pred = (step_q + 8192) >> 14;
        pred_[3] = (std::abs(vdiff) <= 48)
                       ? ((Nc + delta_pred) & 255)
                       : std::clamp(Nc + delta_pred, 0, 255);
        const int prev_vdiff = static_cast<int8_t>(static_cast<uint8_t>(NNc - NNNc));
        grad_[3] = activity_bucket(std::abs(vdiff - prev_vdiff), 1, 4, 16);

        // [4] 1D horizontal linear extrapolator (lane-aligned with sx, wrap-safe for multi-byte lanes)
        const int hdiff = wrap_d(W, WW);
        if (sx > 1u && std::abs(hdiff) <= 48) {
            pred_[4] = (W + hdiff) & 255;
            grad_[4] = activity_bucket(std::abs(hdiff), 3, 10, 32);
        } else {
            pred_[4] = std::clamp(2 * W - WW, 0, 255);
            grad_[4] = activity_bucket(std::abs(W - WW), 3, 10, 32);
        }

        med_pred_ = static_cast<uint8_t>(pred_[0]);
        med_grad_ = static_cast<uint8_t>(grad_[0]);
    }

    inline size_t predict(int bit_pos, uint8_t c0, int16_t* out) noexcept {
        const int shift = 7 - bit_pos;
        const int prefix = (static_cast<int>(c0) & ((1 << bit_pos) - 1)) << (shift + 1);
        const int mid = prefix + (1 << shift);

        for (size_t i = 0; i < NUM_FEATURES; ++i) {
            const int diff = std::clamp(pred_[i] - mid, -256, 255);
            const uint32_t dbin = diff_bin_[diff + 256];
            const size_t idx = (static_cast<size_t>(grad_[i]) << 9) |
                               (static_cast<size_t>(bit_pos) << 6) |
                               static_cast<size_t>(dbin);
            out[i] = pt_.stretch16(maps_[i].predict16(idx));
        }
        return NUM_FEATURES;
    }

    inline void update(int bit_pos, int y, uint8_t full_byte) noexcept {
        for (size_t i = 0; i < NUM_FEATURES; ++i) {
            maps_[i].update(y);
        }

        if (bit_pos == 7) {
            if (last_u16_lsb_) {
                // Defer 16-bit NLMS update until MSB arrives on the next byte!
                return;
            }
            if (last_u16_msb_) {
                // Update 6-tap 16-bit NLMS weights using the full 16-bit pixel value!
                const int full16 = last_obs_lsb_ | (static_cast<int>(full_byte) << 8);
                const int64_t err64 = (static_cast<int64_t>(full16) << 14) - static_cast<int64_t>(last_nlms_q_);
                const int32_t err = static_cast<int32_t>(std::clamp<int64_t>(err64, -(2048LL << 14), (2048LL << 14)));
                int64_t norm = 1024;
                for (int j = 0; j < 5; ++j) {
                    norm += static_cast<int64_t>(last_dx_[j]) * last_dx_[j];
                }
                const int64_t denom = 24 * norm;
                for (int j = 0; j < 5; ++j) {
                    const int64_t num = static_cast<int64_t>(err) * last_dx_[j];
                    const int32_t dw = static_cast<int32_t>(num / denom);
                    nlms_w_[j] = std::clamp(nlms_w_[j] + dw, -24576, 24576);
                }
                return;
            }

            // Update 6-tap fixed-point 2D NLMS weights (deterministic integer arithmetic)
            const int32_t err = last_nlms_wrap_
                ? ((static_cast<int32_t>(static_cast<int8_t>(static_cast<uint8_t>(full_byte - last_w_))) << 14) - last_nlms_delta_q_)
                : ((static_cast<int32_t>(full_byte) << 14) - last_nlms_q_);
            int32_t norm = 256;
            for (int j = 0; j < 5; ++j) {
                norm += last_dx_[j] * last_dx_[j];
            }
            const int32_t denom = 24 * norm;
            for (int j = 0; j < 5; ++j) {
                const int64_t num = static_cast<int64_t>(err) * last_dx_[j];
                const int32_t dw = static_cast<int32_t>(num / denom);
                nlms_w_[j] = std::clamp(nlms_w_[j] + dw, -24576, 24576);
            }

            // Update per-column vertical AR slope weight
            if (last_vdiff_ != 0 && std::abs(last_vdiff_) <= 48) {
                const int actual_d = static_cast<int8_t>(static_cast<uint8_t>(full_byte - last_nc_));
                const int32_t verr = (actual_d << 14) - col_w_[last_col_] * last_vdiff_;
                const int32_t vdenom = 20 * (64 + last_vdiff_ * last_vdiff_);
                const int32_t vdw = static_cast<int32_t>((static_cast<int64_t>(verr) * last_vdiff_) / vdenom);
                col_w_[last_col_] = std::clamp(col_w_[last_col_] + vdw, -16384, 24576);
            }
        }
    }

    inline uint8_t med_pred() const noexcept { return med_pred_; }
    inline uint8_t med_grad() const noexcept { return med_grad_; }

private:
    static inline uint32_t activity_bucket(int g, int t1, int t2, int t3) noexcept {
        if (g <= t1) return 0;
        if (g <= t2) return 1;
        if (g <= t3) return 2;
        return 3;
    }

    void init_diff_table() noexcept {
        auto pos_bin = [](int d) -> uint32_t {
            if (d < 16) return static_cast<uint32_t>(d);
            if (d < 32) return static_cast<uint32_t>(16 + ((d - 16) >> 1));
            if (d < 64) return static_cast<uint32_t>(24 + ((d - 32) >> 3));
            if (d < 128) return static_cast<uint32_t>(28 + ((d - 64) >> 5));
            if (d < 192) return 30u;
            return 31u;
        };

        for (int diff = -256; diff <= 255; ++diff) {
            uint32_t bin;
            if (diff >= 0) {
                bin = 32u + pos_bin(diff);
            } else {
                bin = 31u - pos_bin(-1 - diff);
            }
            diff_bin_[diff + 256] = bin;
        }
    }

    void init_maps() noexcept {
        static constexpr double sigmas[4] = {2.5, 6.0, 16.0, 48.0};
        for (size_t m = 0; m < NUM_FEATURES; ++m) {
            for (uint32_t g = 0; g < 4; ++g) {
                const double sigma = sigmas[g];
                for (uint32_t bp = 0; bp < 8; ++bp) {
                    for (uint32_t bin = 0; bin < 64; ++bin) {
                        double signed_d;
                        if (bin >= 32) {
                            uint32_t k = bin - 32;
                            signed_d = (k < 16 ? k : (k < 24 ? 16 + (k - 16) * 2 : 32 + (k - 24) * 10)) + 0.5;
                        } else {
                            uint32_t k = 31 - bin;
                            signed_d = -((k < 16 ? k : (k < 24 ? 16 + (k - 16) * 2 : 32 + (k - 24) * 10)) + 0.5);
                        }
                        double prob = 1.0 / (1.0 + det_exp(-signed_d / sigma));
                        uint16_t p16 = static_cast<uint16_t>(std::clamp(
                            static_cast<int>(det_round(prob * 65536.0)), 64, 65472));
                        size_t idx = (static_cast<size_t>(g) << 9) |
                                     (static_cast<size_t>(bp) << 6) |
                                     static_cast<size_t>(bin);
                        maps_[m].init_entry(idx, p16, 1);
                    }
                }
            }
        }
    }

    const ProbTables& pt_;
    std::array<DirectMap, NUM_FEATURES> maps_;
    std::array<uint32_t, 512> diff_bin_{};
    std::array<int, NUM_FEATURES> pred_{};
    std::array<uint32_t, NUM_FEATURES> grad_{};

    std::array<int32_t, 5> nlms_w_{};
    std::array<int32_t, 5> last_dx_{};
    std::array<int, NUM_FEATURES> last_p16_{};
    int32_t last_nlms_q_ = 0;
    int32_t last_nlms_delta_q_ = 0;
    int last_w_ = 0;
    int last_obs_lsb_ = 0;
    bool last_nlms_wrap_ = false;
    bool last_u16_lsb_ = false;
    bool last_u16_msb_ = false;

    std::array<int32_t, 32> col_w_{};
    uint32_t last_col_ = 0;
    int last_vdiff_ = 0;
    int last_nc_ = 0;

    uint8_t med_pred_ = 0;
    uint8_t med_grad_ = 0;
};

}  // namespace minbit
