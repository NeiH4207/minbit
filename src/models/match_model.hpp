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

// Multi-hash-chain LZ Match Predictor (3B / 5B / 8B / 12B, 4-way recent chains)
// with distance-aware confidence, expected-byte mutation modeling, backup match,
// and 1-byte edit shadow resynchronization.
class MatchModel {
public:
    static constexpr size_t NUM_FEATURES = 4;

    MatchModel(uint32_t buf_bits, uint32_t hash_bits)
        : pt_(ProbTables::instance()),
          bh_(BitHistoryTable::instance()),
          buf_size_(size_t{1} << buf_bits),
          buf_mask_(buf_size_ - 1u),
          hash_mask_((size_t{1} << hash_bits) - 1u),
          buf_(buf_size_, 0),
          ht_short_((size_t{1} << hash_bits) * 4u, 0),
          ht_mid_((size_t{1} << hash_bits) * 4u, 0),
          ht_long_((size_t{1} << hash_bits) * 4u, 0),
          ht_vlong_((size_t{1} << hash_bits) * 2u, 0),
          len_map_(16 * 8 * 2, 511),
          dist_map_(8 * 8 * 2, 511),
          backup_map_(8 * 2, 255),
          mut_states_(65536, 0),
          mut_smap_(1, 511) {
        init_maps();
    }

    // Reset all match state without reallocating or touching the sliding buffer `buf_`
    // (every read of `buf_` is guarded by `pos_` / `total_bytes_`).
    void reset() noexcept {
        pos_ = 0;
        total_bytes_ = 0;
        std::memset(ht_short_.data(), 0, ht_short_.size() * sizeof(uint32_t));
        std::memset(ht_mid_.data(), 0, ht_mid_.size() * sizeof(uint32_t));
        std::memset(ht_long_.data(), 0, ht_long_.size() * sizeof(uint32_t));
        std::memset(ht_vlong_.data(), 0, ht_vlong_.size() * sizeof(uint32_t));
        std::memset(mut_states_.data(), 0, mut_states_.size());

        primary_idx_ = 0;
        primary_len_ = 0;
        primary_exp_byte_ = 0;
        primary_dist_bucket_ = 7;
        primary_matched_ = false;

        backup_idx_ = 0;
        backup_len_ = 0;
        backup_exp_byte_ = 0;
        backup_matched_ = false;

        shadow_idx_ = 0;
        shadow_len_ = 0;

        last_prim_exp_ = 0;
        last_prim_used_ = false;
        last_bak_exp_ = 0;
        last_bak_used_ = false;

        mut_idx_ = 0;
        last_mut_state_ = 0;
        last_mut_used_ = false;
        pref_valid_ = false;
        pref_hv_ = pref_hl_ = pref_hm_ = pref_hs_ = 0;

        len_map_.reset();
        dist_map_.reset();
        backup_map_.reset();
        mut_smap_.reset();
        init_maps();
    }

    inline uint8_t prev_byte(size_t offset) const noexcept {
        if (offset >= total_bytes_) return 0;
        return buf_[(pos_ - 1u - offset) & buf_mask_];
    }

    inline uint8_t at(size_t abs_pos) const noexcept {
        return buf_[abs_pos & buf_mask_];
    }

    inline size_t pos() const noexcept { return pos_; }
    inline uint32_t match_len() const noexcept { return primary_matched_ ? primary_len_ : 0u; }
    inline uint8_t expected_byte() const noexcept { return primary_exp_byte_; }

    inline uint32_t match_len_bucket3() const noexcept {
        if (!primary_matched_ || primary_len_ == 0) return 0;
        if (primary_len_ == 1) return 1;
        if (primary_len_ == 2) return 2;
        if (primary_len_ <= 4) return 3;
        if (primary_len_ <= 7) return 4;
        if (primary_len_ <= 15) return 5;
        if (primary_len_ <= 31) return 6;
        return 7;
    }

    // Early prefetch for match hash-chain buckets (overlapped with Direct/Indirect models).
    inline void prefetch_search() noexcept {
        if (total_bytes_ >= 3 && primary_len_ < 16) {
            pref_hv_ = (total_bytes_ >= 12) ? (hash_vlong() * 2u) : 0u;
            pref_hl_ = (total_bytes_ >= 8) ? (hash_long() * 4u) : 0u;
            pref_hm_ = (total_bytes_ >= 5) ? (hash_mid() * 4u) : 0u;
            pref_hs_ = hash_short() * 4u;
            if (total_bytes_ >= 12) prefetch_read(&ht_vlong_[pref_hv_]);
            if (total_bytes_ >= 8)  prefetch_read(&ht_long_[pref_hl_]);
            if (total_bytes_ >= 5)  prefetch_read(&ht_mid_[pref_hm_]);
            prefetch_read(&ht_short_[pref_hs_]);
            pref_valid_ = true;
        } else {
            pref_valid_ = false;
        }
    }

    void begin_byte() noexcept {
        if (total_bytes_ < 3) {
            primary_len_ = 0;
            primary_matched_ = false;
            backup_len_ = 0;
            backup_matched_ = false;
            return;
        }

        if (primary_len_ < 16) {
            search_matches();
        }

        if (primary_len_ > 0 && is_valid_match_pos(primary_idx_)) {
            primary_exp_byte_ = buf_[primary_idx_ & buf_mask_];
            primary_matched_ = true;
            primary_dist_bucket_ = dist_bucket(pos_ - primary_idx_);
        } else {
            primary_len_ = 0;
            primary_matched_ = false;
            primary_exp_byte_ = 0;
            primary_dist_bucket_ = 7;
        }

        if (backup_len_ > 0 && is_valid_match_pos(backup_idx_)) {
            backup_exp_byte_ = buf_[backup_idx_ & buf_mask_];
            backup_matched_ = true;
        } else {
            backup_len_ = 0;
            backup_matched_ = false;
            backup_exp_byte_ = 0;
        }
    }

    inline size_t predict(int bit_pos, uint8_t c0, int16_t* out) noexcept {
        if (primary_matched_ && primary_len_ > 0) {
            const int exp_bit = (primary_exp_byte_ >> (7 - bit_pos)) & 1;
            const uint32_t lb16 = len_bucket16(primary_len_);
            const uint32_t lb8 = lb16 >> 1;
            const size_t idx0 = (static_cast<size_t>(lb16) << 4) |
                                (static_cast<size_t>(bit_pos) << 1) |
                                static_cast<size_t>(exp_bit);
            const size_t idx1 = (static_cast<size_t>(primary_dist_bucket_) << 4) |
                                (static_cast<size_t>(lb8) << 1) |
                                static_cast<size_t>(exp_bit);
            out[0] = pt_.stretch16(len_map_.predict16(idx0));
            out[1] = pt_.stretch16(dist_map_.predict16(idx1));
            last_prim_exp_ = static_cast<uint8_t>(exp_bit);
            last_prim_used_ = true;
        } else {
            out[0] = 0;
            out[1] = 0;
            last_prim_used_ = false;
        }

        if (primary_len_ > 0) {
            mut_idx_ = (static_cast<uint32_t>(primary_exp_byte_) << 8) | c0;
            const uint8_t st = mut_states_[mut_idx_];
            last_mut_state_ = st;
            out[2] = (st == 0u) ? 0 : pt_.stretch12(mut_smap_.predict(0, st));
            last_mut_used_ = true;
        } else {
            out[2] = 0;
            last_mut_used_ = false;
        }

        if (backup_matched_ && backup_len_ > 0) {
            const int exp_bit = (backup_exp_byte_ >> (7 - bit_pos)) & 1;
            const uint32_t lb8 = len_bucket16(backup_len_) >> 1;
            const size_t idx3 = (static_cast<size_t>(lb8) << 1) | static_cast<size_t>(exp_bit);
            out[3] = pt_.stretch16(backup_map_.predict16(idx3));
            last_bak_exp_ = static_cast<uint8_t>(exp_bit);
            last_bak_used_ = true;
        } else {
            out[3] = 0;
            last_bak_used_ = false;
        }

        return NUM_FEATURES;
    }

    inline void update(int bit_pos, int y, uint8_t full_byte) noexcept {
        if (last_prim_used_) {
            len_map_.update(y);
            dist_map_.update(y);
            if (y != last_prim_exp_) {
                primary_matched_ = false;
            }
        }
        if (last_mut_used_) {
            if (last_mut_state_ != 0u) {
                mut_smap_.update(y);
            }
            mut_states_[mut_idx_] = bh_.next(last_mut_state_, y);
        }
        if (last_bak_used_) {
            backup_map_.update(y);
            if (y != last_bak_exp_) {
                backup_matched_ = false;
            }
        }

        if (bit_pos == 7) {
            commit_byte(full_byte);
        }
    }

private:
    inline bool is_valid_match_pos(size_t mpos) const noexcept {
        return mpos < pos_ && (pos_ - mpos) < buf_size_ - 128u;
    }

    static inline uint32_t len_bucket16(uint32_t len) noexcept {
        if (len <= 1) return 0;
        if (len == 2) return 1;
        if (len == 3) return 2;
        if (len == 4) return 3;
        if (len == 5) return 4;
        if (len == 6) return 5;
        if (len == 7) return 6;
        if (len <= 9) return 7;
        if (len <= 12) return 8;
        if (len <= 16) return 9;
        if (len <= 23) return 10;
        if (len <= 32) return 11;
        if (len <= 48) return 12;
        if (len <= 72) return 13;
        if (len <= 112) return 14;
        return 15;
    }

    static inline uint32_t dist_bucket(size_t dist) noexcept {
        if (dist < 64) return 0;
        if (dist < 256) return 1;
        if (dist < 1024) return 2;
        if (dist < 4096) return 3;
        if (dist < 16384) return 4;
        if (dist < 65536) return 5;
        if (dist < 524288) return 6;
        return 7;
    }

    void init_maps() noexcept {
        static constexpr double len_conf[16] = {
            0.55, 0.62, 0.72, 0.82, 0.89, 0.935, 0.96, 0.975,
            0.985, 0.991, 0.9945, 0.997, 0.9985, 0.9992, 0.9996, 0.99985
        };
        for (uint32_t lb = 0; lb < 16; ++lb) {
            uint16_t p1 = static_cast<uint16_t>(std::clamp(
                static_cast<int>(len_conf[lb] * 65536.0), 1, 65535));
            uint16_t p0 = static_cast<uint16_t>(65536 - p1);
            for (uint32_t bp = 0; bp < 8; ++bp) {
                len_map_.init_entry((lb << 4) | (bp << 1) | 0u, p0, 2);
                len_map_.init_entry((lb << 4) | (bp << 1) | 1u, p1, 2);
            }
        }

        for (uint32_t db = 0; db < 8; ++db) {
            for (uint32_t lb8 = 0; lb8 < 8; ++lb8) {
                double base = len_conf[lb8 * 2 + 1];
                double penalty = (lb8 <= 2) ? (0.04 * db) : (0.005 * db);
                double conf = std::clamp(base - penalty, 0.52, 0.9995);
                uint16_t p1 = static_cast<uint16_t>(std::clamp(static_cast<int>(conf * 65536.0), 1, 65535));
                uint16_t p0 = static_cast<uint16_t>(65536 - p1);
                dist_map_.init_entry((db << 4) | (lb8 << 1) | 0u, p0, 2);
                dist_map_.init_entry((db << 4) | (lb8 << 1) | 1u, p1, 2);
            }
        }

        for (uint32_t lb8 = 0; lb8 < 8; ++lb8) {
            double conf = std::clamp(len_conf[lb8 * 2] - 0.05, 0.52, 0.995);
            uint16_t p1 = static_cast<uint16_t>(std::clamp(static_cast<int>(conf * 65536.0), 1, 65535));
            uint16_t p0 = static_cast<uint16_t>(65536 - p1);
            backup_map_.init_entry((lb8 << 1) | 0u, p0, 2);
            backup_map_.init_entry((lb8 << 1) | 1u, p1, 2);
        }
    }

    inline uint32_t measure_match(size_t cand_pos) const noexcept {
        if (cand_pos == 0 || cand_pos >= pos_) return 0;
        const size_t dist = pos_ - cand_pos;
        if (dist >= buf_size_ - 128u) return 0;

        const size_t max_check = std::min<size_t>({128u, cand_pos, total_bytes_});
        uint32_t len = 0;
        while (len < max_check &&
               buf_[(pos_ - 1u - len) & buf_mask_] == buf_[(cand_pos - 1u - len) & buf_mask_]) {
            ++len;
        }
        return len;
    }

    inline size_t hash_short() const noexcept {
        uint64_t v = static_cast<uint64_t>(buf_[(pos_ - 1u) & buf_mask_]) |
                     (static_cast<uint64_t>(buf_[(pos_ - 2u) & buf_mask_]) << 8) |
                     (static_cast<uint64_t>(buf_[(pos_ - 3u) & buf_mask_]) << 16);
        return static_cast<size_t>(mix64(v ^ 0x1111111111111111ULL) & hash_mask_);
    }

    inline size_t hash_mid() const noexcept {
        uint64_t v = static_cast<uint64_t>(buf_[(pos_ - 1u) & buf_mask_]) |
                     (static_cast<uint64_t>(buf_[(pos_ - 2u) & buf_mask_]) << 8) |
                     (static_cast<uint64_t>(buf_[(pos_ - 3u) & buf_mask_]) << 16) |
                     (static_cast<uint64_t>(buf_[(pos_ - 4u) & buf_mask_]) << 24) |
                     (static_cast<uint64_t>(buf_[(pos_ - 5u) & buf_mask_]) << 32);
        return static_cast<size_t>(mix64(v ^ 0x5555555555555555ULL) & hash_mask_);
    }

    inline size_t hash_long() const noexcept {
        uint64_t v = 0;
        for (size_t k = 1; k <= 8; ++k) {
            v = (v << 8) | buf_[(pos_ - k) & buf_mask_];
        }
        return static_cast<size_t>(mix64(v ^ 0x9999999999999999ULL) & hash_mask_);
    }

    inline size_t hash_vlong() const noexcept {
        uint64_t v = 0x3333333333333333ULL;
        for (size_t k = 1; k <= 12; ++k) {
            v = hash_step(v, buf_[(pos_ - k) & buf_mask_]);
        }
        return static_cast<size_t>(mix64(v) & hash_mask_);
    }

    void search_matches() noexcept {
        uint32_t best_len = primary_matched_ ? primary_len_ : 0u;
        size_t best_idx = primary_idx_;
        uint32_t sec_len = backup_matched_ ? backup_len_ : 0u;
        size_t sec_idx = backup_idx_;

        auto consider = [&](size_t cand) {
            if (cand == 0 || cand == best_idx || cand >= pos_) return;
            uint32_t len = measure_match(cand);
            if (len < 3) return;
            if (len > best_len || (len == best_len && cand > best_idx)) {
                if (best_len >= 3 && best_idx != cand) {
                    sec_len = best_len;
                    sec_idx = best_idx;
                }
                best_len = len;
                best_idx = cand;
            } else if (len > sec_len || (len == sec_len && cand > sec_idx)) {
                sec_len = len;
                sec_idx = cand;
            }
        };

        // Reuse precomputed & prefetched hash indices when prefetch_search() was called early
        size_t hv, hl, hm, hs;
        if (pref_valid_) {
            hv = pref_hv_;
            hl = pref_hl_;
            hm = pref_hm_;
            hs = pref_hs_;
            pref_valid_ = false;
        } else {
            hv = (total_bytes_ >= 12) ? (hash_vlong() * 2u) : 0u;
            hl = (total_bytes_ >= 8) ? (hash_long() * 4u) : 0u;
            hm = (total_bytes_ >= 5) ? (hash_mid() * 4u) : 0u;
            hs = (total_bytes_ >= 3) ? (hash_short() * 4u) : 0u;
            if (total_bytes_ >= 12) prefetch_read(&ht_vlong_[hv]);
            if (total_bytes_ >= 8)  prefetch_read(&ht_long_[hl]);
            if (total_bytes_ >= 5)  prefetch_read(&ht_mid_[hm]);
            if (total_bytes_ >= 3)  prefetch_read(&ht_short_[hs]);
        }

        // Check 1-byte edit shadow resync candidate first!
        if (shadow_len_ >= 4 && is_valid_match_pos(shadow_idx_)) {
            if (best_len < shadow_len_) {
                if (best_len >= 3) {
                    sec_len = best_len;
                    sec_idx = best_idx;
                }
                best_len = shadow_len_;
                best_idx = shadow_idx_;
            }
        }

        if (total_bytes_ >= 12) {
            consider(ht_vlong_[hv]);
            consider(ht_vlong_[hv + 1]);
        }
        if (total_bytes_ >= 8) {
            consider(ht_long_[hl]);
            consider(ht_long_[hl + 1]);
            consider(ht_long_[hl + 2]);
            consider(ht_long_[hl + 3]);
        }
        if (total_bytes_ >= 5) {
            consider(ht_mid_[hm]);
            consider(ht_mid_[hm + 1]);
            consider(ht_mid_[hm + 2]);
            consider(ht_mid_[hm + 3]);
        }
        if (total_bytes_ >= 3 && best_len < 8) {
            consider(ht_short_[hs]);
            consider(ht_short_[hs + 1]);
            consider(ht_short_[hs + 2]);
            consider(ht_short_[hs + 3]);
        }

        primary_len_ = best_len;
        primary_idx_ = best_idx;
        backup_len_ = sec_len;
        backup_idx_ = sec_idx;
    }

    void commit_byte(uint8_t b) noexcept {
        const uint32_t pos32 = static_cast<uint32_t>(pos_);
        const size_t hs = (total_bytes_ >= 3) ? (hash_short() * 4u) : 0u;
        const size_t hm = (total_bytes_ >= 5) ? (hash_mid() * 4u) : 0u;
        const size_t hl = (total_bytes_ >= 8) ? (hash_long() * 4u) : 0u;
        const size_t hv = (total_bytes_ >= 12) ? (hash_vlong() * 2u) : 0u;

        // Overlap cache-line write-allocates across all 4 hash tables!
        if (total_bytes_ >= 3)  prefetch_write(&ht_short_[hs]);
        if (total_bytes_ >= 5)  prefetch_write(&ht_mid_[hm]);
        if (total_bytes_ >= 8)  prefetch_write(&ht_long_[hl]);
        if (total_bytes_ >= 12) prefetch_write(&ht_vlong_[hv]);

        if (total_bytes_ >= 3) {
            ht_short_[hs + 3] = ht_short_[hs + 2];
            ht_short_[hs + 2] = ht_short_[hs + 1];
            ht_short_[hs + 1] = ht_short_[hs];
            ht_short_[hs] = pos32;
        }
        if (total_bytes_ >= 5) {
            ht_mid_[hm + 3] = ht_mid_[hm + 2];
            ht_mid_[hm + 2] = ht_mid_[hm + 1];
            ht_mid_[hm + 1] = ht_mid_[hm];
            ht_mid_[hm] = pos32;
        }
        if (total_bytes_ >= 8) {
            ht_long_[hl + 3] = ht_long_[hl + 2];
            ht_long_[hl + 2] = ht_long_[hl + 1];
            ht_long_[hl + 1] = ht_long_[hl];
            ht_long_[hl] = pos32;
        }
        if (total_bytes_ >= 12) {
            ht_vlong_[hv + 1] = ht_vlong_[hv];
            ht_vlong_[hv] = pos32;
        }

        buf_[pos_ & buf_mask_] = b;
        ++pos_;
        ++total_bytes_;

        // Decay shadow resync unless freshly created below
        shadow_len_ = 0;

        if (primary_len_ > 0) {
            if (primary_matched_) {
                ++primary_idx_;
                if (primary_len_ < 255) ++primary_len_;
            } else {
                // Save shadow resync pointer if a strong match broke on a single byte edit!
                if (primary_len_ >= 6) {
                    shadow_idx_ = primary_idx_ + 1u;
                    shadow_len_ = std::min<uint32_t>(primary_len_ / 2u + 1u, 12u);
                }
                if (backup_matched_ && backup_len_ > 0) {
                    primary_idx_ = backup_idx_ + 1u;
                    primary_len_ = std::min<uint32_t>(255, backup_len_ + 1u);
                    primary_matched_ = true;
                    backup_len_ = 0;
                    backup_matched_ = false;
                } else {
                    primary_len_ = 0;
                }
            }
        }
        if (backup_len_ > 0) {
            if (backup_matched_) {
                ++backup_idx_;
                if (backup_len_ < 255) ++backup_len_;
            } else {
                backup_len_ = 0;
            }
        }
    }

    const ProbTables& pt_;
    const BitHistoryTable& bh_;
    size_t buf_size_;
    size_t buf_mask_;
    size_t hash_mask_;
    size_t pos_ = 0;
    size_t total_bytes_ = 0;

    std::vector<uint8_t> buf_;
    std::vector<uint32_t> ht_short_;
    std::vector<uint32_t> ht_mid_;
    std::vector<uint32_t> ht_long_;
    std::vector<uint32_t> ht_vlong_;

    size_t primary_idx_ = 0;
    uint32_t primary_len_ = 0;
    uint8_t primary_exp_byte_ = 0;
    uint32_t primary_dist_bucket_ = 7;
    bool primary_matched_ = false;

    size_t backup_idx_ = 0;
    uint32_t backup_len_ = 0;
    uint8_t backup_exp_byte_ = 0;
    bool backup_matched_ = false;

    size_t shadow_idx_ = 0;
    uint32_t shadow_len_ = 0;

    uint8_t last_prim_exp_ = 0;
    bool last_prim_used_ = false;
    uint8_t last_bak_exp_ = 0;
    bool last_bak_used_ = false;

    uint32_t mut_idx_ = 0;
    uint8_t last_mut_state_ = 0;
    bool last_mut_used_ = false;
    bool pref_valid_ = false;
    size_t pref_hv_ = 0, pref_hl_ = 0, pref_hm_ = 0, pref_hs_ = 0;

    DirectMap len_map_;
    DirectMap dist_map_;
    DirectMap backup_map_;
    std::vector<uint8_t> mut_states_;
    StateMap mut_smap_;
};

}  // namespace minbit
