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
          cur_states_(num_contexts, nullptr),
          last_sidx_(num_contexts, 0),
          last_ridx_(num_contexts, 0),
          last_state_(num_contexts, 0),
          last_byte_(num_contexts, 0),
          run_bucket_shift_(num_contexts, 0),
          last_exp_bit_(num_contexts, 0),
          active_runs_(num_contexts, 0),
          base_hash_(num_contexts, 0),
          hi_bucket_idx_(num_contexts, 0),
          lo_bucket_idx_(num_contexts, 0),
          hi_tag_(num_contexts, 0),
          lo_tag_(num_contexts, 0),
          hi_slot_(num_contexts, 0),
          smap_flat_(static_cast<size_t>(num_contexts) * 4u * 256u),
          rmap_flat_(static_cast<size_t>(num_contexts) * 128u) {
        reset();
    }

    void reset() noexcept {
        std::memset(table_.data(), 0, table_.size() * sizeof(ContextBucket64));
        std::fill(cur_states_.begin(), cur_states_.end(), nullptr);
        std::fill(last_sidx_.begin(), last_sidx_.end(), uint32_t{0});
        std::fill(last_ridx_.begin(), last_ridx_.end(), uint32_t{0});
        std::fill(last_state_.begin(), last_state_.end(), uint8_t{0});
        std::fill(last_byte_.begin(), last_byte_.end(), uint8_t{0});
        std::fill(run_bucket_shift_.begin(), run_bucket_shift_.end(), uint8_t{0});
        std::fill(last_exp_bit_.begin(), last_exp_bit_.end(), uint8_t{0});
        std::fill(active_runs_.begin(), active_runs_.end(), uint8_t{0});
        std::fill(base_hash_.begin(), base_hash_.end(), uint64_t{0});
        std::fill(hi_bucket_idx_.begin(), hi_bucket_idx_.end(), size_t{0});
        std::fill(lo_bucket_idx_.begin(), lo_bucket_idx_.end(), size_t{0});
        std::fill(hi_tag_.begin(), hi_tag_.end(), uint16_t{0});
        std::fill(lo_tag_.begin(), lo_tag_.end(), uint16_t{0});
        std::fill(hi_slot_.begin(), hi_slot_.end(), uint8_t{0});
        num_active_runs_ = 0;
        nib_node_ = 0;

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
        base_hash_[idx] = h;
    }

    // Phase 1 of byte-start lookup: hash & issue parallel hardware prefetches early
    // so DRAM latency overlaps with independent models (Match/Direct/Indirect/Linear).
    void prefetch_byte() noexcept {
        const uint64_t* bh = base_hash_.data();
        size_t* hidx = hi_bucket_idx_.data();
        uint16_t* htag = hi_tag_.data();
        ContextBucket64* tbl = table_.data();
        const size_t mask = mask_;
        for (uint32_t i = 0; i < num_contexts_; ++i) {
            const uint64_t h = mix64(bh[i] ^
                                     (static_cast<uint64_t>(i + 1) * 0x9e3779b97f4a7c15ULL));
            const size_t bidx = static_cast<size_t>(h & mask);
            hidx[i] = bidx;
            htag[i] = static_cast<uint16_t>((h >> 48) | 1u);
            prefetch_write(&tbl[bidx]);
        }
    }

    // Phase 2 of byte-start lookup: bind warm prefetched buckets.
    void finish_begin_byte() noexcept {
        const size_t* hidx = hi_bucket_idx_.data();
        const uint16_t* htag = hi_tag_.data();
        uint8_t* hslot = hi_slot_.data();
        uint8_t** cur = cur_states_.data();
        uint8_t* lbyte = last_byte_.data();
        uint8_t* rshift = run_bucket_shift_.data();
        uint8_t* aruns = active_runs_.data();
        ContextBucket64* tbl = table_.data();

        uint32_t nactive = 0;
        for (uint32_t i = 0; i < num_contexts_; ++i) {
            ContextBucket64& b = tbl[hidx[i]];
            const int slot = find_or_alloc(b, htag[i]);
            hslot[i] = static_cast<uint8_t>(slot);
            cur[i] = b.states[slot];
            lbyte[i] = b.last_byte[slot];
            const uint8_t rc = b.run_count[slot];
            rshift[i] = static_cast<uint8_t>(run_bucket(rc) << 4);
            if (rc > 0) {
                aruns[nactive++] = static_cast<uint8_t>(i);
            }
        }
        num_active_runs_ = nactive;
        nib_node_ = 0;
    }

    void begin_byte() noexcept {
        prefetch_byte();
        finish_begin_byte();
    }

    // Phase 1 of low-nibble lookup: called at top of bit_pos==3 update so DRAM fetches
    // overlap completely with bit-3 APM/Mixer/Model updates (~400-600 cycles)!
    void prefetch_low_nibble(uint8_t hi_nibble) noexcept {
        const uint64_t nib_salt = static_cast<uint64_t>(hi_nibble + 17u) * 0x517cc1b727220a95ULL;
        const uint64_t* bh = base_hash_.data();
        size_t* lidx = lo_bucket_idx_.data();
        uint16_t* ltag = lo_tag_.data();
        ContextBucket64* tbl = table_.data();
        const size_t mask = mask_;
        for (uint32_t i = 0; i < num_contexts_; ++i) {
            const uint64_t h = mix64(bh[i] ^ nib_salt ^
                                     (static_cast<uint64_t>(i + 1) * 0xbf58476d1ce4e5b9ULL));
            const size_t bidx = static_cast<size_t>(h & mask);
            lidx[i] = bidx;
            uint16_t tag = static_cast<uint16_t>((h >> 48) & 0xFFFEu);
            if (tag == 0u) tag = 2u;
            ltag[i] = tag;
            prefetch_write(&tbl[bidx]);
        }
    }

    // Phase 2 of low-nibble lookup: called at start of bit_pos==4 predict().
    void finish_low_nibble() noexcept {
        const size_t* lidx = lo_bucket_idx_.data();
        const uint16_t* ltag = lo_tag_.data();
        uint8_t** cur = cur_states_.data();
        ContextBucket64* tbl = table_.data();
        for (uint32_t i = 0; i < num_contexts_; ++i) {
            ContextBucket64& b = tbl[lidx[i]];
            const int slot = find_or_alloc(b, ltag[i]);
            cur[i] = b.states[slot];
        }
        nib_node_ = 0;
    }

    void begin_low_nibble(uint8_t hi_nibble) noexcept {
        prefetch_low_nibble(hi_nibble);
        finish_low_nibble();
    }

    // Prefetch hi_buckets one bit early (at bit_pos==6) so bit_pos==7 run-counter commit
    // avoids 24 L3/DRAM misses on the 32..512 MiB context table!
    inline void prefetch_hi_buckets() const noexcept {
        const size_t* hidx = hi_bucket_idx_.data();
        const ContextBucket64* tbl = table_.data();
        for (uint32_t i = 0; i < num_contexts_; ++i) {
            prefetch_write(&tbl[hidx[i]]);
        }
    }

    // Completely branchless StateMap prediction + compact active-run loop (SoA L1 layout).
    inline size_t predict(int bit_pos, int16_t* out) noexcept {
        const uint32_t sl = static_cast<uint32_t>(bit_pos >> 1);
        const uint32_t bp_shift = static_cast<uint32_t>(bit_pos) << 1;
        const int bit_shift = 7 - bit_pos;
        const uint8_t node = nib_node_;

        uint8_t* const* cur = cur_states_.data();
        uint8_t* lst = last_state_.data();
        uint32_t* lsidx = last_sidx_.data();
        const uint32_t* smap = smap_flat_.data();

        // Loop 1: 100% branchless bit-history StateMap predictions (state 0 => stretch12(2048) == 0)
        for (uint32_t i = 0; i < num_contexts_; ++i) {
            const uint8_t st = cur[i][node];
            lst[i] = st;
            const uint32_t sidx = ((i * 4u + sl) << 8) | st;
            lsidx[i] = sidx;
            const uint32_t p12 = smap[sidx] >> 20;
            out[static_cast<size_t>(i) * 2u] = pt_.stretch12(static_cast<int>(p12));
            out[static_cast<size_t>(i) * 2u + 1u] = 0;
        }

        // Loop 2: Only iterate over still-matching byte runs (shrinks rapidly across bits 0..7)
        const uint8_t* aruns = active_runs_.data();
        const uint8_t* lbyte = last_byte_.data();
        const uint8_t* rshift = run_bucket_shift_.data();
        uint32_t* lridx = last_ridx_.data();
        uint8_t* lexp = last_exp_bit_.data();
        const uint32_t* rmap = rmap_flat_.data();
        const uint32_t nactive = num_active_runs_;
        for (uint32_t r = 0; r < nactive; ++r) {
            const uint32_t i = aruns[r];
            const uint32_t exp_bit = (static_cast<uint32_t>(lbyte[i]) >> bit_shift) & 1u;
            const uint32_t ridx = (i << 7) | static_cast<uint32_t>(rshift[i]) | bp_shift | exp_bit;
            lridx[i] = ridx;
            lexp[i] = static_cast<uint8_t>(exp_bit);
            const uint32_t p16 = rmap[ridx] >> 16;
            out[static_cast<size_t>(i) * 2u + 1u] = pt_.stretch16(static_cast<int>(p16));
        }

        return static_cast<size_t>(num_contexts_) * 2u;
    }

    // Fast StateMap update + compact active-run update + hoisted bit_pos==7 commit.
    inline void update(int bit_pos, int y, uint8_t full_byte) noexcept {
        const int32_t target = y ? (1 << 22) : 0;
        const uint8_t node = nib_node_;
        const uint8_t* bh_next = bh_.next_table(y);

        uint8_t* const* cur = cur_states_.data();
        const uint8_t* lst = last_state_.data();
        const uint32_t* lsidx = last_sidx_.data();
        uint32_t* smap = smap_flat_.data();

        // Loop 1: StateMap & FSM state transitions (branchless on state, single-lookup bh_next)
        for (uint32_t i = 0; i < num_contexts_; ++i) {
            const uint8_t st = lst[i];
            const uint32_t nz = (st != 0u) ? 1u : 0u;
            const int32_t mask = -static_cast<int32_t>(nz);

            uint32_t& entry = smap[lsidx[i]];
            uint32_t n = entry & 1023u;
            uint32_t p22 = entry >> 10;
            n += (n < SMAP_LIMIT) ? nz : 0u;
            const int32_t err = target - static_cast<int32_t>(p22);
            const int32_t step = static_cast<int32_t>((static_cast<int64_t>(err) * pt_.div_tab(n)) >> 16) & mask;
            const int32_t next_p = std::clamp(static_cast<int32_t>(p22) + step, 1, (1 << 22) - 1);
            entry = (static_cast<uint32_t>(next_p) << 10) | n;

            cur[i][node] = bh_next[st];
        }
        nib_node_ = static_cast<uint8_t>((node << 1) + 1 + y);

        // Loop 2: Update active byte-run maps and compact active list in-place
        uint8_t* aruns = active_runs_.data();
        const uint32_t* lridx = last_ridx_.data();
        const uint8_t* lexp = last_exp_bit_.data();
        uint32_t* rmap = rmap_flat_.data();
        const uint32_t nactive = num_active_runs_;
        uint32_t kept = 0;
        for (uint32_t r = 0; r < nactive; ++r) {
            const uint32_t i = aruns[r];
            uint32_t& entry = rmap[lridx[i]];
            uint32_t n = entry & 1023u;
            uint32_t p22 = entry >> 10;
            if (n < RMAP_LIMIT) ++n;
            const int32_t err = target - static_cast<int32_t>(p22);
            const int32_t next_p = std::clamp(
                static_cast<int32_t>(p22) +
                    static_cast<int32_t>((static_cast<int64_t>(err) * pt_.div_tab(n)) >> 16),
                1, (1 << 22) - 1);
            entry = (static_cast<uint32_t>(next_p) << 10) | n;

            if (y == lexp[i]) {
                aruns[kept++] = static_cast<uint8_t>(i);
            }
        }
        num_active_runs_ = kept;

        // Loop 3: Hoisted byte-end run-counter update (runs once every 8 bits; buckets prefetched at bit 6)
        if (bit_pos == 7) {
            const size_t* hidx = hi_bucket_idx_.data();
            const uint16_t* htag = hi_tag_.data();
            const uint8_t* hslot = hi_slot_.data();
            ContextBucket64* tbl = table_.data();
            for (uint32_t i = 0; i < num_contexts_; ++i) {
                ContextBucket64& b = tbl[hidx[i]];
                const uint8_t sl = hslot[i];
                if (b.tag[sl] == htag[i]) {
                    if (b.run_count[sl] > 0 && b.last_byte[sl] == full_byte) {
                        if (b.run_count[sl] < 255u) {
                            ++b.run_count[sl];
                        }
                    } else {
                        b.last_byte[sl] = full_byte;
                        b.run_count[sl] = 1u;
                    }
                }
            }
        }
    }

    uint32_t num_contexts() const noexcept { return num_contexts_; }
    size_t num_features() const noexcept { return static_cast<size_t>(num_contexts_) * 2u; }

private:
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
    uint8_t nib_node_ = 0;
    std::vector<ContextBucket64> table_;

    // Hot per-bit SoA arrays (compact L1 working set)
    std::vector<uint8_t*> cur_states_;
    std::vector<uint32_t> last_sidx_;
    std::vector<uint32_t> last_ridx_;
    std::vector<uint8_t> last_state_;
    std::vector<uint8_t> last_byte_;
    std::vector<uint8_t> run_bucket_shift_;
    std::vector<uint8_t> last_exp_bit_;
    std::vector<uint8_t> active_runs_;

    // Cold per-byte SoA arrays
    std::vector<uint64_t> base_hash_;
    std::vector<size_t> hi_bucket_idx_;
    std::vector<size_t> lo_bucket_idx_;
    std::vector<uint16_t> hi_tag_;
    std::vector<uint16_t> lo_tag_;
    std::vector<uint8_t> hi_slot_;

    std::vector<uint32_t> smap_flat_;
    std::vector<uint32_t> rmap_flat_;
};

}  // namespace minbit
