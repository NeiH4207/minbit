#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "bit_history.hpp"
#include "prob_tables.hpp"
#include "simd.hpp"

namespace minbit {

// Adaptive probability table mapping (context_idx, bit_history_state) -> 12-bit probability.
class StateMap {
public:
    explicit StateMap(uint32_t num_contexts = 1, uint32_t limit = 511)
        : pt_(ProbTables::instance()),
          num_contexts_(num_contexts),
          limit_(std::min(limit, 1023u)),
          table_(static_cast<size_t>(num_contexts) * 256u) {
        reset();
    }

    void reset() noexcept {
        last_idx_ = 0;
        const auto& bh = BitHistoryTable::instance();
        for (uint32_t c = 0; c < num_contexts_; ++c) {
            uint32_t* row = &table_[static_cast<size_t>(c) * 256u];
            for (int s = 0; s < 256; ++s) {
                uint32_t p22 = static_cast<uint32_t>(bh.init_prob(static_cast<uint8_t>(s))) << 10;
                row[s] = (p22 << 10) | 0u;
            }
        }
    }

    inline uint16_t predict(uint32_t ctx, uint8_t state) noexcept {
        last_idx_ = (static_cast<size_t>(ctx) << 8) | state;
        uint32_t p12 = table_[last_idx_] >> 20;
        if (p12 < 1u) p12 = 1u;
        if (p12 > 4095u) p12 = 4095u;
        return static_cast<uint16_t>(p12);
    }

    inline void update(int y) noexcept {
        uint32_t entry = table_[last_idx_];
        uint32_t n = entry & 1023u;
        uint32_t p22 = entry >> 10;
        if (n < limit_) ++n;
        const int32_t target = y ? (1 << 22) : 0;
        const int32_t err = target - static_cast<int32_t>(p22);
        const uint32_t dt = pt_.div_tab(n);
        int32_t next_p = static_cast<int32_t>(p22) +
                         static_cast<int32_t>((static_cast<int64_t>(err) * dt) >> 16);
        next_p = std::clamp(next_p, 1, (1 << 22) - 1);
        table_[last_idx_] = (static_cast<uint32_t>(next_p) << 10) | n;
    }

private:
    const ProbTables& pt_;
    uint32_t num_contexts_;
    uint32_t limit_;
    size_t last_idx_ = 0;
    std::vector<uint32_t> table_;
};

// Direct adaptive probability map returning 16-bit probability [1..65535].
class DirectMap {
public:
    explicit DirectMap(size_t size, uint32_t limit = 511)
        : pt_(ProbTables::instance()),
          limit_(std::min(limit, 1023u)),
          table_(size) {
        reset();
    }

    void reset() noexcept {
        last_idx_ = 0;
        const uint32_t init_p22 = 1u << 21;  // 0.5
        for (auto& e : table_) {
            e = (init_p22 << 10) | 0u;
        }
    }

    inline void init_entry(size_t idx, uint16_t p16, uint32_t init_n = 0) noexcept {
        uint32_t p22 = static_cast<uint32_t>(p16) << 6;
        table_[idx] = (p22 << 10) | std::min(init_n, limit_);
    }

    inline uint16_t predict16(size_t idx) noexcept {
        last_idx_ = idx;
        uint32_t p16 = table_[idx] >> 16;
        if (p16 < 1u) p16 = 1u;
        if (p16 > 65535u) p16 = 65535u;
        return static_cast<uint16_t>(p16);
    }

    inline uint16_t predict12(size_t idx) noexcept {
        last_idx_ = idx;
        uint32_t p12 = table_[idx] >> 20;
        if (p12 < 1u) p12 = 1u;
        if (p12 > 4095u) p12 = 4095u;
        return static_cast<uint16_t>(p12);
    }

    inline void update(int y) noexcept {
        uint32_t entry = table_[last_idx_];
        uint32_t n = entry & 1023u;
        uint32_t p22 = entry >> 10;
        if (n < limit_) ++n;
        const int32_t target = y ? (1 << 22) : 0;
        const int32_t err = target - static_cast<int32_t>(p22);
        const uint32_t dt = pt_.div_tab(n);
        int32_t next_p = static_cast<int32_t>(p22) +
                         static_cast<int32_t>((static_cast<int64_t>(err) * dt) >> 16);
        next_p = std::clamp(next_p, 1, (1 << 22) - 1);
        table_[last_idx_] = (static_cast<uint32_t>(next_p) << 10) | n;
    }

private:
    const ProbTables& pt_;
    uint32_t limit_;
    size_t last_idx_ = 0;
    std::vector<uint32_t> table_;
};

// Count-Adaptive Probability Map (APM / Secondary Symbol Estimator).
// 49 bins spaced by 128 (= 2^7) across log-odds [-3072, +3072] — zero divisions!
class APM {
public:
    static constexpr int BINS = 49;

    explicit APM(uint32_t num_contexts, uint32_t limit = 191, uint32_t init_count = 4)
        : pt_(ProbTables::instance()),
          num_contexts_(num_contexts),
          limit_(std::min(limit, 1023u)),
          init_count_(std::min(init_count, std::min(limit, 1023u))),
          table_(static_cast<size_t>(num_contexts) * BINS) {
        reset();
    }

    void reset() noexcept {
        last_idx_ = 0;
        last_w_ = 0;
        uint32_t init_row[BINS];
        for (int b = 0; b < BINS; ++b) {
            int d = -3072 + b * 128;
            uint32_t p16 = pt_.squash(d);
            uint32_t p22 = p16 << 6;
            init_row[b] = (p22 << 10) | init_count_;
        }
        for (uint32_t c = 0; c < num_contexts_; ++c) {
            uint32_t* row = &table_[static_cast<size_t>(c) * BINS];
            for (int b = 0; b < BINS; ++b) {
                row[b] = init_row[b];
            }
        }
    }

    inline void prefetch_ctx(uint32_t ctx) const noexcept {
        const uint32_t* row = &table_[static_cast<size_t>(ctx) * BINS];
        prefetch_write(row);
        prefetch_write(row + 16);
        prefetch_write(row + 32);
    }

    inline uint16_t predict(uint16_t p16, uint32_t ctx) noexcept {
        const int d = pt_.stretch16(p16);
        const uint32_t shifted = static_cast<uint32_t>(std::clamp(d + 3072, 0, 6143));
        const uint32_t bin = shifted >> 7;
        const uint32_t rem = shifted & 127u;
        last_w_ = rem << 1;
        last_idx_ = static_cast<size_t>(ctx) * BINS + bin;

        const uint32_t p0 = table_[last_idx_] >> 16;
        const uint32_t p1 = table_[last_idx_ + 1] >> 16;
        uint32_t interp = (p0 * (256u - last_w_) + p1 * last_w_ + 128u) >> 8;
        if (interp < 1u) interp = 1u;
        if (interp > 65535u) interp = 65535u;
        return static_cast<uint16_t>(interp);
    }

    inline void update(int y) noexcept {
        update_slot(last_idx_, y, 256u - last_w_);
        update_slot(last_idx_ + 1, y, last_w_);
    }

private:
    inline void update_slot(size_t idx, int y, uint32_t weight) noexcept {
        if (weight < 16u) return;
        uint32_t entry = table_[idx];
        uint32_t n = entry & 1023u;
        uint32_t p22 = entry >> 10;
        if (n < limit_) ++n;
        const int32_t target = y ? (1 << 22) : 0;
        const int32_t err = target - static_cast<int32_t>(p22);
        const uint32_t dt = pt_.div_tab(n);
        int32_t step = static_cast<int32_t>((static_cast<int64_t>(err) * dt) >> 16);
        step = static_cast<int32_t>((static_cast<int64_t>(step) * weight + 128) >> 8);
        int32_t next_p = std::clamp(static_cast<int32_t>(p22) + step, 1, (1 << 22) - 1);
        table_[idx] = (static_cast<uint32_t>(next_p) << 10) | n;
    }

    const ProbTables& pt_;
    uint32_t num_contexts_;
    uint32_t limit_;
    uint32_t init_count_;
    size_t last_idx_ = 0;
    uint32_t last_w_ = 0;
    std::vector<uint32_t> table_;
};

}  // namespace minbit
