#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../core/bit_history.hpp"
#include "../core/hash.hpp"
#include "../core/prob_tables.hpp"
#include "../core/simd.hpp"

namespace minbit {

// Indirect Context Model (ICM) — 6 fast L2-resident 2nd-order indirect predictors,
// with 100% branchless flat-contiguous StateMap predict & update.
class IndirectModel {
public:
    static constexpr size_t NUM_FEATURES = 6;
    static constexpr uint32_t SMAP_LIMIT = 511u;

    explicit IndirectModel(uint32_t h3_bits = 18u, uint32_t h4_bits = 19u)
        : pt_(ProbTables::instance()),
          bh_(BitHistoryTable::instance()),
          h3_mask_((uint32_t{1} << h3_bits) - 1u),
          h4_mask_((uint32_t{1} << h4_bits) - 1u),
          hist1_(256, 0),
          hist2_(65536, 0),
          hist3_(size_t{1} << h3_bits, 0),
          hist4_(size_t{1} << h4_bits, 0),
          hist5_(65536, 0),
          states_flat_(NUM_FEATURES * 65536u, 0),
          smap_flat_(NUM_FEATURES * 256u) {
        reset();
    }

    void reset() noexcept {
        std::memset(hist1_.data(), 0, hist1_.size());
        std::memset(hist2_.data(), 0, hist2_.size());
        std::memset(hist3_.data(), 0, hist3_.size());
        std::memset(hist4_.data(), 0, hist4_.size());
        std::memset(hist5_.data(), 0, hist5_.size());
        std::memset(states_flat_.data(), 0, states_flat_.size());
        for (size_t i = 0; i < NUM_FEATURES; ++i) {
            uint32_t* row = &smap_flat_[i * 256u];
            for (int s = 0; s < 256; ++s) {
                uint32_t p22 = static_cast<uint32_t>(bh_.init_prob(static_cast<uint8_t>(s))) << 10;
                row[s] = (p22 << 10) | 0u;
            }
        }
        k1_ = k2_ = k3_ = k4_ = k5_ = 0;
        h_.fill(0);
        last_idx_.fill(0);
        last_st_.fill(0);
    }

    inline void begin_byte(uint8_t b1, uint8_t b2, uint8_t b3, uint8_t b4) noexcept {
        k1_ = b1;
        k2_ = (static_cast<uint32_t>(b1) << 8) | b2;
        k3_ = static_cast<uint32_t>(
            mix64((static_cast<uint64_t>(b1) << 16) |
                  (static_cast<uint64_t>(b2) << 8) | b3) &
            h3_mask_);
        k4_ = static_cast<uint32_t>(
            mix64((static_cast<uint64_t>(b1) << 24) |
                  (static_cast<uint64_t>(b2) << 16) |
                  (static_cast<uint64_t>(b3) << 8) | b4) &
            h4_mask_);
        k5_ = (static_cast<uint32_t>(b2) << 8) | b4;

        prefetch_read(&hist3_[k3_]);
        prefetch_read(&hist4_[k4_]);

        h_[0] = hist1_[k1_];
        h_[1] = hist2_[k2_];
        h_[2] = hist3_[k3_];
        h_[3] = hist4_[k4_];
        h_[4] = hist5_[k5_];
        h_[5] = static_cast<uint8_t>(((h_[0] & 0xF0u) | (h_[1] >> 4)) ^
                                     ((h_[0] == h_[1]) ? 0x0Fu : 0x00u));
    }

    inline size_t predict(uint8_t c0, int16_t* out) noexcept {
        for (size_t i = 0; i < NUM_FEATURES; ++i) {
            const size_t idx = (i << 16) | (static_cast<size_t>(h_[i]) << 8) | c0;
            last_idx_[i] = idx;
            const uint8_t st = states_flat_[idx];
            last_st_[i] = st;
            const uint32_t p12 = smap_flat_[(i << 8) | st] >> 20;
            out[i] = pt_.stretch12(static_cast<int>(p12));
        }
        return NUM_FEATURES;
    }

    inline void update(int bit_pos, int y, uint8_t full_byte) noexcept {
        const int32_t target = y ? (1 << 22) : 0;
        const uint8_t* bh_next = bh_.next_table(y);
        for (size_t i = 0; i < NUM_FEATURES; ++i) {
            const uint8_t s = last_st_[i];
            const uint32_t nz = (s != 0u) ? 1u : 0u;
            const int32_t mask = -static_cast<int32_t>(nz);
            uint32_t& entry = smap_flat_[(i << 8) | s];
            uint32_t n = entry & 1023u;
            uint32_t p22 = entry >> 10;
            n += (n < SMAP_LIMIT) ? nz : 0u;
            const int32_t err = target - static_cast<int32_t>(p22);
            const int32_t step = static_cast<int32_t>((static_cast<int64_t>(err) * pt_.div_tab(n)) >> 16) & mask;
            const int32_t next_p = std::clamp(static_cast<int32_t>(p22) + step, 1, (1 << 22) - 1);
            entry = (static_cast<uint32_t>(next_p) << 10) | n;

            states_flat_[last_idx_[i]] = bh_next[s];
        }
        if (bit_pos == 7) {
            hist1_[k1_] = full_byte;
            hist2_[k2_] = full_byte;
            hist3_[k3_] = full_byte;
            hist4_[k4_] = full_byte;
            hist5_[k5_] = full_byte;
        }
    }

private:
    const ProbTables& pt_;
    const BitHistoryTable& bh_;
    uint32_t h3_mask_;
    uint32_t h4_mask_;

    std::vector<uint8_t> hist1_;
    std::vector<uint8_t> hist2_;
    std::vector<uint8_t> hist3_;
    std::vector<uint8_t> hist4_;
    std::vector<uint8_t> hist5_;

    uint32_t k1_ = 0, k2_ = 0, k3_ = 0, k4_ = 0, k5_ = 0;
    std::array<uint8_t, NUM_FEATURES> h_{};
    std::array<size_t, NUM_FEATURES> last_idx_{};
    std::array<uint8_t, NUM_FEATURES> last_st_{};

    std::vector<uint8_t> states_flat_;
    std::vector<uint32_t> smap_flat_;
};

}  // namespace minbit
