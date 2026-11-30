#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#include "simd.hpp"

namespace minbit {

// Fixed-point logistic transforms:
//   stretch(p) = round(256 * ln(p / (1 - p)))
//   squash(d)  = round(65536 / (1 + exp(-d / 256))) clamped to [1, 65535]
//
// Range of d is [-3072, +3071] (log-odds +-12.0), supporting probabilities down to
// ~1/162755 and up to ~1 - 1/162755 (~0.000009 bits/bit on ultra-predictable streams).
class ProbTables {
public:
    static constexpr int SQUASH_MIN = -3072;
    static constexpr int SQUASH_MAX = 3071;
    static constexpr int SQUASH_SIZE = SQUASH_MAX - SQUASH_MIN + 1;  // 6144 (~12 KB)

    static const ProbTables& instance() noexcept {
        static const ProbTables inst;
        return inst;
    }

    // Maps 12-bit probability p in [1..4095] -> stretched log-odds in [-2129..+2129].
    inline int16_t stretch12(int p) const noexcept {
        if (p < 1) p = 1;
        if (p > 4095) p = 4095;
        return stretch12_tab_[p];
    }

    // Maps 16-bit probability p in [1..65535] -> stretched log-odds in [-2840..+2840].
    inline int16_t stretch16(int p) const noexcept {
        if (p < 1) p = 1;
        if (p > 65535) p = 65535;
        return stretch16_tab_[p];
    }

    // Maps stretched log-odds d -> 16-bit probability in [1..65535].
    inline uint16_t squash(int d) const noexcept {
        if (d < SQUASH_MIN) d = SQUASH_MIN;
        if (d > SQUASH_MAX) d = SQUASH_MAX;
        return squash_tab_[d - SQUASH_MIN];
    }

    // Maps stretched log-odds d -> 12-bit probability in [1..4095].
    inline uint16_t squash12(int d) const noexcept {
        uint32_t p16 = squash(d);
        uint32_t p12 = (p16 + 8u) >> 4;
        if (p12 < 1u) p12 = 1u;
        if (p12 > 4095u) p12 = 4095u;
        return static_cast<uint16_t>(p12);
    }

    // Fast division table for adaptive probability updates:
    // dt[n] = round(65536 / (n + 1.5)) for n in [0..1023]
    inline uint16_t div_tab(uint32_t n) const noexcept {
        return dt_[n < 1024u ? n : 1023u];
    }

private:
    std::array<int16_t, 4096> stretch12_tab_{};
    std::array<int16_t, 65536> stretch16_tab_{};
    std::array<uint16_t, SQUASH_SIZE> squash_tab_{};
    std::array<uint16_t, 1024> dt_{};

    ProbTables() noexcept {
        stretch12_tab_[0] = -2129;
        for (int p = 1; p < 4096; ++p) {
            double prob = static_cast<double>(p) / 4096.0;
            double s = 256.0 * det_log(prob / (1.0 - prob));
            int v = static_cast<int>(det_round(s));
            stretch12_tab_[p] = static_cast<int16_t>(std::clamp(v, -3072, 3071));
        }

        stretch16_tab_[0] = -2840;
        for (int p = 1; p < 65536; ++p) {
            double prob = static_cast<double>(p) / 65536.0;
            double s = 256.0 * det_log(prob / (1.0 - prob));
            int v = static_cast<int>(det_round(s));
            stretch16_tab_[p] = static_cast<int16_t>(std::clamp(v, -3072, 3071));
        }

        for (int d = SQUASH_MIN; d <= SQUASH_MAX; ++d) {
            double prob = 1.0 / (1.0 + det_exp(-static_cast<double>(d) / 256.0));
            int v = static_cast<int>(det_round(prob * 65536.0));
            squash_tab_[d - SQUASH_MIN] = static_cast<uint16_t>(std::clamp(v, 1, 65535));
        }

        for (int n = 0; n < 1024; ++n) {
            int v = static_cast<int>(det_round(65536.0 / (static_cast<double>(n) + 1.5)));
            dt_[n] = static_cast<uint16_t>(std::clamp(v, 1, 65535));
        }
    }
};

}  // namespace minbit
