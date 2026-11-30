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
#include "../core/state_map.hpp"

namespace minbit {

// Cache-line aligned (64-byte) 3-way set-associative context bucket.
struct alignas(64) ContextBucket64 {
    uint16_t tag[3];
    uint8_t last_byte[3];
    uint8_t run_count[3];
    uint8_t states[3][15];
    uint8_t pad[7];
};
static_assert(sizeof(ContextBucket64) == 64, "ContextBucket64 must fit in one 64-byte cache line");

// High-speed Branchless Multi-Context Hash Table with 4-bit nibble trees,
// compact active-run tracking, bit-position-sliced StateMaps (4 slices/context),
// flat contiguous probability tables, and cross-platform parallel prefetching.
class ContextMap {
public:
    static constexpr uint32_t SMAP_LIMIT = 511u;
    static constexpr uint32_t RMAP_LIMIT = 383u;

    ContextMap(uint32_t table_bits, uint32_t num_contexts)
        : pt_(ProbTables::instance()),
          bh_(BitHistoryTable::instance()),
          mask_((size_t{1} << table_bits) - 1u),
          num_contexts_(num_contexts),
          table_(size_t{1} << table_bits),
          ctx_(num_contexts),
          active_runs_(num_contexts, 0),
          smap_flat_(static_cast<size_t>(num_contexts) * 4u * 256u),
          rmap_flat_(static_cast<size_t>(num_contexts) * 128u) {
        std::memset(table_.data(), 0, table_.size() * sizeof(ContextBucket64));

        // Initialize flat 4-slice StateMaps from BitHistory priors.
        // State 0 is fixed at p = 0.5 (stretch == 0) so predict() is 100% branchless!
        for (uint32_t i = 0; i < num_contexts_; ++i) {
            for (uint32_t sl = 0; sl < 4u; ++sl) {
                uint32_t* row = &smap_flat_[(static_cast<size_t>(i) * 4u + sl) * 256u];
                for (int s = 0; s < 256; ++s) {
                    uint32_t p22 = static_cast<uint32_t>(bh_.init_prob(static_cast<uint8_t>(s))) << 10;
                    row[s] = (p22 << 10) | 0u;
                }
            }
        }

        static constexpr double conf[8] = {0.72, 0.84, 0.90, 0.94, 0.97, 0.985, 0.993, 0.997};
        for (uint32_t i = 0; i < num_contexts_; ++i) {
            uint32_t* row = &rmap_flat_[static_cast<size_t>(i) * 128u];
            for (uint32_t rb = 0; rb < 8u; ++rb) {
                uint32_t p1_16 = static_cast<uint32_t>(std::clamp(
                    static_cast<int>(conf[rb] * 65536.0), 1, 65535));
                uint32_t p0_16 = 65536u - p1_16;
                for (uint32_t bp = 0; bp < 8u; ++bp) {
                    row[(rb << 4) | (bp << 1) | 0u] = ((p0_16 << 6) << 10) | 2u;
                    row[(rb << 4) | (bp << 1) | 1u] = ((p1_16 << 6) << 10) | 2u;
                }
            }
        }
    }

    inline void set_hash(uint32_t idx, uint64_t h) noexcept {
        ctx_[idx].base_hash = h;
    }

    void begin_byte() noexcept {
        for (uint32_t i = 0; i < num_contexts_; ++i) {
            const uint64_t h = mix64(ctx_[i].base_hash ^
                                     (static_cast<uint64_t>(i + 1) * 0x9e3779b97f4a7c15ULL));
            ctx_[i].hi_bucket_idx = static_cast<size_t>(h & mask_);
            ctx_[i].hi_tag = static_cast<uint16_t>((h >> 48) | 1u);
            prefetch_write(&table_[ctx_[i].hi_bucket_idx]);
        }

        num_active_runs_ = 0;
        for (uint32_t i = 0; i < num_contexts_; ++i) {
            auto& c = ctx_[i];
            ContextBucket64& b = table_[c.hi_bucket_idx];
            const int slot = find_or_alloc(b, c.hi_tag);
            c.hi_slot = static_cast<uint8_t>(slot);
            c.cur_states = b.states[slot];
            c.last_byte = b.last_byte[slot];
            const uint8_t rc = b.run_count[slot];
            c.run_bucket_shift = static_cast<uint8_t>(run_bucket(rc) << 4);
            c.nib_node = 0;
            if (rc > 0) {
                active_runs_[num_active_runs_++] = static_cast<uint8_t>(i);
            }
        }
    }

    void begin_low_nibble(uint8_t hi_nibble) noexcept {
        const uint64_t nib_salt = static_cast<uint64_t>(hi_nibble + 17u) * 0x517cc1b727220a95ULL;
        for (uint32_t i = 0; i < num_contexts_; ++i) {
            const uint64_t h = mix64(ctx_[i].base_hash ^ nib_salt ^
                                     (static_cast<uint64_t>(i + 1) * 0xbf58476d1ce4e5b9ULL));
            ctx_[i].lo_bucket_idx = static_cast<size_t>(h & mask_);
            uint16_t tag = static_cast<uint16_t>((h >> 48) & 0xFFFEu);
            if (tag == 0u) tag = 2u;
            ctx_[i].lo_tag = tag;
            prefetch_write(&table_[ctx_[i].lo_bucket_idx]);
        }

        for (uint32_t i = 0; i < num_contexts_; ++i) {
            auto& c = ctx_[i];
            ContextBucket64& b = table_[c.lo_bucket_idx];
            const int slot = find_or_alloc(b, c.lo_tag);
            c.cur_states = b.states[slot];
            c.nib_node = 0;
        }
    }

    // Completely branchless StateMap prediction + compact active-run loop.
    inline size_t predict(int bit_pos, int16_t* out) noexcept {
        const size_t sl = static_cast<size_t>(bit_pos >> 1);
        const size_t bp_shift = static_cast<size_t>(bit_pos) << 1;
        const int bit_shift = 7 - bit_pos;

        // Loop 1: 100% branchless bit-history StateMap predictions (state 0 => stretch12(2048) == 0)
        for (uint32_t i = 0; i < num_contexts_; ++i) {
            auto& c = ctx_[i];
            const uint8_t st = c.cur_states[c.nib_node];
            c.last_state = st;
            const size_t sidx = ((static_cast<size_t>(i) * 4u + sl) << 8) | st;
            c.last_sidx = sidx;
            const uint32_t p12 = smap_flat_[sidx] >> 20;
            out[static_cast<size_t>(i) * 2u] = pt_.stretch12(static_cast<int>(p12));
            out[static_cast<size_t>(i) * 2u + 1u] = 0;
        }

        // Loop 2: Only iterate over still-matching byte runs (shrinks rapidly across bits 0..7)
        for (uint32_t r = 0; r < num_active_runs_; ++r) {
            const uint32_t i = active_runs_[r];
            auto& c = ctx_[i];
            const uint32_t exp_bit = (static_cast<uint32_t>(c.last_byte) >> bit_shift) & 1u;
            const size_t ridx = (static_cast<size_t>(i) << 7) |
                                static_cast<size_t>(c.run_bucket_shift) |
                                bp_shift |
                                static_cast<size_t>(exp_bit);
            c.last_ridx = ridx;
            c.last_exp_bit = static_cast<uint8_t>(exp_bit);
            const uint32_t p16 = rmap_flat_[ridx] >> 16;
            out[static_cast<size_t>(i) * 2u + 1u] = pt_.stretch16(static_cast<int>(p16));
        }

        return static_cast<size_t>(num_contexts_) * 2u;
    }

    // Completely branchless StateMap update + compact active-run update + hoisted bit_pos==7 commit.
    inline void update(int bit_pos, int y, uint8_t full_byte) noexcept {
        const int32_t target = y ? (1 << 22) : 0;

        // Loop 1: 100% branchless StateMap & FSM state transitions
        for (uint32_t i = 0; i < num_contexts_; ++i) {
            auto& c = ctx_[i];
            const uint32_t nz = (c.last_state != 0u) ? 1u : 0u;
            const int32_t mask = -static_cast<int32_t>(nz);

            uint32_t& entry = smap_flat_[c.last_sidx];
            uint32_t n = entry & 1023u;
            uint32_t p22 = entry >> 10;
            n += (n < SMAP_LIMIT) ? nz : 0u;
            const int32_t err = target - static_cast<int32_t>(p22);
            const int32_t step = static_cast<int32_t>((static_cast<int64_t>(err) * pt_.div_tab(n)) >> 16) & mask;
            const int32_t next_p = std::clamp(static_cast<int32_t>(p22) + step, 1, (1 << 22) - 1);
            entry = (static_cast<uint32_t>(next_p) << 10) | n;

            c.cur_states[c.nib_node] = bh_.next(c.last_state, y);
            c.nib_node = static_cast<uint8_t>((c.nib_node << 1) + 1 + y);
        }

        // Loop 2: Update active byte-run maps and compact active list in-place
        uint32_t kept = 0;
        for (uint32_t r = 0; r < num_active_runs_; ++r) {
            const uint32_t i = active_runs_[r];
            auto& c = ctx_[i];
            uint32_t& entry = rmap_flat_[c.last_ridx];
            uint32_t n = entry & 1023u;
            uint32_t p22 = entry >> 10;
            if (n < RMAP_LIMIT) ++n;
            const int32_t err = target - static_cast<int32_t>(p22);
            const int32_t next_p = std::clamp(
                static_cast<int32_t>(p22) +
                    static_cast<int32_t>((static_cast<int64_t>(err) * pt_.div_tab(n)) >> 16),
                1, (1 << 22) - 1);
            entry = (static_cast<uint32_t>(next_p) << 10) | n;

            if (y == c.last_exp_bit) {
                active_runs_[kept++] = static_cast<uint8_t>(i);
            }
        }
        num_active_runs_ = kept;

        // Loop 3: Hoisted byte-end run-counter update (runs once every 8 bits)
        if (bit_pos == 7) {
            for (uint32_t i = 0; i < num_contexts_; ++i) {
                auto& c = ctx_[i];
                ContextBucket64& b = table_[c.hi_bucket_idx];
                if (b.tag[c.hi_slot] == c.hi_tag) {
                    if (b.run_count[c.hi_slot] > 0 && b.last_byte[c.hi_slot] == full_byte) {
                        if (b.run_count[c.hi_slot] < 255u) {
                            ++b.run_count[c.hi_slot];
                        }
                    } else {
                        b.last_byte[c.hi_slot] = full_byte;
                        b.run_count[c.hi_slot] = 1u;
                    }
                }
            }
        }
    }

    uint32_t num_contexts() const noexcept { return num_contexts_; }
    size_t num_features() const noexcept { return static_cast<size_t>(num_contexts_) * 2u; }

private:
    struct ActiveCtx {
        uint64_t base_hash = 0;
        size_t hi_bucket_idx = 0;
        size_t lo_bucket_idx = 0;
        size_t last_sidx = 0;
        size_t last_ridx = 0;
        uint8_t* cur_states = nullptr;
        uint16_t hi_tag = 0;
        uint16_t lo_tag = 0;
        uint8_t hi_slot = 0;
        uint8_t nib_node = 0;
        uint8_t last_state = 0;
        uint8_t last_byte = 0;
        uint8_t run_bucket_shift = 0;
        uint8_t last_exp_bit = 0;
    };

    static inline uint32_t run_bucket(uint8_t rc) noexcept {
        if (rc <= 1) return 0;
        if (rc <= 2) return 1;
        if (rc <= 3) return 2;
        if (rc <= 5) return 3;
        if (rc <= 9) return 4;
        if (rc <= 17) return 5;
        if (rc <= 35) return 6;
        return 7;
    }

    inline int find_or_alloc(ContextBucket64& b, uint16_t tag) const noexcept {
        if (b.tag[0] == tag) return 0;
        if (b.tag[1] == tag) return 1;
        if (b.tag[2] == tag) return 2;

        if (b.tag[0] == 0) {
            b.tag[0] = tag;
            return 0;
        }
        if (b.tag[1] == 0) {
            b.tag[1] = tag;
            return 1;
        }
        if (b.tag[2] == 0) {
            b.tag[2] = tag;
            return 2;
        }

        const uint32_t p0 = bh_.priority(b.states[0][0]) + std::min<uint32_t>(b.run_count[0], 16u) * 2u;
        const uint32_t p1 = bh_.priority(b.states[1][0]) + std::min<uint32_t>(b.run_count[1], 16u) * 2u;
        const uint32_t p2 = bh_.priority(b.states[2][0]) + std::min<uint32_t>(b.run_count[2], 16u) * 2u;

        int victim = 0;
        uint32_t best = p0;
        if (p1 < best) {
            best = p1;
            victim = 1;
        }
        if (p2 < best) {
            victim = 2;
        }

        b.tag[victim] = tag;
        b.last_byte[victim] = 0;
        b.run_count[victim] = 0;
        std::memset(b.states[victim], 0, 15);
        return victim;
    }

    const ProbTables& pt_;
    const BitHistoryTable& bh_;
    size_t mask_;
    uint32_t num_contexts_;
    uint32_t num_active_runs_ = 0;
    std::vector<ContextBucket64> table_;
    std::vector<ActiveCtx> ctx_;
    std::vector<uint8_t> active_runs_;
    std::vector<uint32_t> smap_flat_;
    std::vector<uint32_t> rmap_flat_;
};

}  // namespace minbit
