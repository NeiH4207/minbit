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

namespace minbit {

// Exact, zero-collision direct-array models fitting in L2 cache (~470 KB),
// with 100% branchless flat-contiguous StateMap predict & update.
class DirectSparseModel {
public:
    static constexpr size_t NUM_FEATURES = 9;
    static constexpr uint32_t SMAP_LIMIT = 511u;

    DirectSparseModel()
        : pt_(ProbTables::instance()),
          bh_(BitHistoryTable::instance()),
          st0_(256, 0),
          st1_(65536, 0),
          st_s2_(65536, 0),
          st_s3_(65536, 0),
          st_s4_(65536, 0),
          st_d1_(65536, 0),
          st_cls_(512 * 256, 0),
          st_bit_(16384, 0),
          st_run_(16 * 256, 0),
          smap_flat_(NUM_FEATURES * 256u) {
        reset();
    }

    void reset() noexcept {
        std::memset(st0_.data(), 0, st0_.size());
        std::memset(st1_.data(), 0, st1_.size());
        std::memset(st_s2_.data(), 0, st_s2_.size());
        std::memset(st_s3_.data(), 0, st_s3_.size());
        std::memset(st_s4_.data(), 0, st_s4_.size());
        std::memset(st_d1_.data(), 0, st_d1_.size());
        std::memset(st_cls_.data(), 0, st_cls_.size());
        std::memset(st_bit_.data(), 0, st_bit_.size());
        std::memset(st_run_.data(), 0, st_run_.size());
        for (size_t i = 0; i < NUM_FEATURES; ++i) {
            uint32_t* row = &smap_flat_[i * 256u];
            for (int s = 0; s < 256; ++s) {
                uint32_t p22 = static_cast<uint32_t>(bh_.init_prob(static_cast<uint8_t>(s))) << 10;
                row[s] = (p22 << 10) | 0u;
            }
        }
        idx_.fill(0);
        st_.fill(0);
        b1_ = b2_ = b3_ = b4_ = d1_ = 0;
        cls3_ = 0;
        run_b_ = 0;
        bit_hist_ = 0;
    }

    inline void begin_byte(uint8_t b1, uint8_t b2, uint8_t b3, uint8_t b4,
                           uint32_t byte_run) noexcept {
        b1_ = b1;
        b2_ = b2;
        b3_ = b3;
        b4_ = b4;
        d1_ = static_cast<uint8_t>(b1 - b2);
        cls3_ = (static_cast<uint32_t>(byte_class(b3)) << 6) |
                (static_cast<uint32_t>(byte_class(b2)) << 3) |
                static_cast<uint32_t>(byte_class(b1));
        run_b_ = (byte_run < 15u) ? byte_run : 15u;
    }

    inline size_t predict(uint8_t c0, int16_t* out) noexcept {
        idx_[0] = c0;
        idx_[1] = (static_cast<uint32_t>(b1_) << 8) | c0;
        idx_[2] = (static_cast<uint32_t>(b2_) << 8) | c0;
        idx_[3] = (static_cast<uint32_t>(b3_) << 8) | c0;
        idx_[4] = (static_cast<uint32_t>(b4_) << 8) | c0;
        idx_[5] = (static_cast<uint32_t>(d1_) << 8) | c0;
        idx_[6] = (cls3_ << 8) | c0;
        idx_[7] = bit_hist_ & 16383u;
        idx_[8] = (run_b_ << 8) | c0;

        st_[0] = st0_[idx_[0]];
        st_[1] = st1_[idx_[1]];
        st_[2] = st_s2_[idx_[2]];
        st_[3] = st_s3_[idx_[3]];
        st_[4] = st_s4_[idx_[4]];
        st_[5] = st_d1_[idx_[5]];
        st_[6] = st_cls_[idx_[6]];
        st_[7] = st_bit_[idx_[7]];
        st_[8] = st_run_[idx_[8]];

        // 100% branchless (state 0 permanently holds p=2048 -> stretch12(2048) == 0)
        for (size_t i = 0; i < NUM_FEATURES; ++i) {
            const uint32_t p12 = smap_flat_[(i << 8) | st_[i]] >> 20;
            out[i] = pt_.stretch12(static_cast<int>(p12));
        }
        return NUM_FEATURES;
    }

    inline void update(int y) noexcept {
        const int32_t target = y ? (1 << 22) : 0;
        for (size_t i = 0; i < NUM_FEATURES; ++i) {
            const uint8_t s = st_[i];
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
        }

        const uint8_t* bh_next = bh_.next_table(y);
        st0_[idx_[0]] = bh_next[st_[0]];
        st1_[idx_[1]] = bh_next[st_[1]];
        st_s2_[idx_[2]] = bh_next[st_[2]];
        st_s3_[idx_[3]] = bh_next[st_[3]];
        st_s4_[idx_[4]] = bh_next[st_[4]];
        st_d1_[idx_[5]] = bh_next[st_[5]];
        st_cls_[idx_[6]] = bh_next[st_[6]];
        st_bit_[idx_[7]] = bh_next[st_[7]];
        st_run_[idx_[8]] = bh_next[st_[8]];

        bit_hist_ = ((bit_hist_ << 1) | static_cast<uint32_t>(y)) & 16383u;
    }

    inline uint8_t order0_state() const noexcept { return st_[0]; }
    inline uint8_t order1_state() const noexcept { return st_[1]; }

private:
    const ProbTables& pt_;
    const BitHistoryTable& bh_;
    std::vector<uint8_t> st0_;
    std::vector<uint8_t> st1_;
    std::vector<uint8_t> st_s2_;
    std::vector<uint8_t> st_s3_;
    std::vector<uint8_t> st_s4_;
    std::vector<uint8_t> st_d1_;
    std::vector<uint8_t> st_cls_;
    std::vector<uint8_t> st_bit_;
    std::vector<uint8_t> st_run_;

    std::vector<uint32_t> smap_flat_;
    std::array<uint32_t, NUM_FEATURES> idx_{};
    std::array<uint8_t, NUM_FEATURES> st_{};

    uint8_t b1_ = 0, b2_ = 0, b3_ = 0, b4_ = 0, d1_ = 0;
    uint32_t cls3_ = 0;
    uint32_t run_b_ = 0;
    uint32_t bit_hist_ = 0;
};

}  // namespace minbit
