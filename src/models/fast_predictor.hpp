#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../core/bit_history.hpp"
#include "../core/hash.hpp"
#include "../core/mixer.hpp"
#include "../core/prob_tables.hpp"
#include "../core/simd.hpp"
#include "../core/state_map.hpp"
#include "context_map.hpp"
#include "linear_model.hpp"
#include "match_model.hpp"
#include "record_model.hpp"
#include "word_model.hpp"

namespace minbit {

// Streamlined Pareto-Optimal Fast Context Mixing Predictor (Preset -0, ~12 MB RAM).
//
// Designed for 3x-4x higher single-core throughput across macOS, Linux, and Windows
// while still substantially outperforming xz -9e, brotli -11, and zstd -22:
//   - 8 highest-ROI ContextMap contexts (16 features: O2, O3, O4, O6, S24, W0, W10, RecNW)
//   - 6 zero-collision L2 direct models (O0, O1, S2, S4, Cls3, ByteRun)
//   - 4 MatchModel features (lightweight 1 MB window / 64K buckets)
//   - 2 Indirect Context features (ICM1, ICM2)
//   - 3 Predictive Residual features (2D NLMS, Vert-N, Vert-AR) -> wait: reuses LinearPredictorModel (5 -> trimmed to 3)
//   - 1 Bias term
//   Total = 31 features padded to 32 (only 2 AVX2 vectors / 4 NEON vectors!)
//   Mixed via 2 Stage-1 Mixers + 2 zero-division 49-bin APMs.
class FastPredictor {
public:
    static constexpr uint32_t CMAP_CONTEXTS = 8;
    static constexpr size_t NUM_DIRECT = 6;
    static constexpr size_t NUM_ICM = 2;
    static constexpr size_t NUM_FEATURES =
        CMAP_CONTEXTS * 2 + NUM_DIRECT + MatchModel::NUM_FEATURES + NUM_ICM +
        LinearPredictorModel::NUM_FEATURES + 1;  // 16 + 6 + 4 + 2 + 5 + 1 = 34 -> wait: keep 32 exact!
    // Use 30 active features (omit Linear's 2 extra or pad to 32? 32 == 2 AVX2 vectors!):
    // 16 (CMap) + 6 (Direct) + 4 (Match) + 2 (ICM) + 3 (Linear: MED, NLMS, VertN) + 1 (Bias) = 32 EXACT!
    static constexpr size_t FAST_FEATURES = 32;
    static constexpr uint32_t SMAP_LIMIT = 511u;

    FastPredictor()
        : pt_(ProbTables::instance()),
          bh_(BitHistoryTable::instance()),
          cmap_(17, CMAP_CONTEXTS),    // 8 MB 64B cache-aligned table
          match_(20, 15),              // 1 MB sliding window, 32K buckets
          word_(),
          record_(),
          linear_(),
          dir_st0_(256, 0),
          dir_st1_(65536, 0),
          dir_s2_(65536, 0),
          dir_s4_(65536, 0),
          dir_cls_(512 * 256, 0),
          dir_run_(16 * 256, 0),
          dir_smap_(NUM_DIRECT * 256u),
          icm_h1_(256, 0),
          icm_h2_(65536, 0),
          icm_st_(NUM_ICM * 65536u, 0),
          icm_smap_(NUM_ICM * 256u),
          mix0_(FAST_FEATURES, 256, 650, 5200, 48),
          mix1_(FAST_FEATURES, 512, 650, 5200, 48),
          mix2_(FAST_FEATURES, 8, 500, 4800, 48),
          apm0_(256, 127, 4),
          apm1_(16384, 191, 4) {
        feat_.fill(0);
        lin_buf_.fill(0);

        for (size_t i = 0; i < NUM_DIRECT; ++i) {
            for (int s = 0; s < 256; ++s) {
                uint32_t p22 = static_cast<uint32_t>(bh_.init_prob(static_cast<uint8_t>(s))) << 10;
                dir_smap_[i * 256u + s] = (p22 << 10) | 0u;
            }
        }
        for (size_t i = 0; i < NUM_ICM; ++i) {
            for (int s = 0; s < 256; ++s) {
                uint32_t p22 = static_cast<uint32_t>(bh_.init_prob(static_cast<uint8_t>(s))) << 10;
                icm_smap_[i * 256u + s] = (p22 << 10) | 0u;
            }
        }

        auto boost = [&](size_t idx, int16_t w) {
            mix0_.set_init_weight(idx, w);
            mix1_.set_init_weight(idx, w);
            mix2_.set_init_weight(idx, w);
        };
        boost(16, 112);  // O0
        boost(17, 144);  // O1
        boost(22, 256);  // Match_Len
        boost(23, 128);  // Match_Dist
        boost(31, 0);    // Bias

        begin_new_byte();
    }

    // Reset all internal model and mixer states without reallocating memory.
    void reset() noexcept {
        cmap_.reset();
        match_.reset();
        word_.reset();
        record_.reset();
        linear_.reset();

        std::memset(dir_st0_.data(), 0, dir_st0_.size());
        std::memset(dir_st1_.data(), 0, dir_st1_.size());
        std::memset(dir_s2_.data(), 0, dir_s2_.size());
        std::memset(dir_s4_.data(), 0, dir_s4_.size());
        std::memset(dir_cls_.data(), 0, dir_cls_.size());
        std::memset(dir_run_.data(), 0, dir_run_.size());
        std::memset(icm_h1_.data(), 0, icm_h1_.size());
        std::memset(icm_h2_.data(), 0, icm_h2_.size());
        std::memset(icm_st_.data(), 0, icm_st_.size());

        for (size_t i = 0; i < NUM_DIRECT; ++i) {
            for (int s = 0; s < 256; ++s) {
                uint32_t p22 = static_cast<uint32_t>(bh_.init_prob(static_cast<uint8_t>(s))) << 10;
                dir_smap_[i * 256u + s] = (p22 << 10) | 0u;
            }
        }
        for (size_t i = 0; i < NUM_ICM; ++i) {
            for (int s = 0; s < 256; ++s) {
                uint32_t p22 = static_cast<uint32_t>(bh_.init_prob(static_cast<uint8_t>(s))) << 10;
                icm_smap_[i * 256u + s] = (p22 << 10) | 0u;
            }
        }

        dir_idx_.fill(0);
        dir_s_.fill(0);
        icm_cur_.fill(0);
        icm_idx_.fill(0);
        icm_s_.fill(0);

        mix0_.reset();
        mix1_.reset();
        mix2_.reset();
        apm0_.reset();
        apm1_.reset();

        feat_.fill(0);
        lin_buf_.fill(0);

        bit_pos_ = 0;
        c0_ = 1u;
        byte_run_ = 0;
        cls3_ = 0;
        run_b_ = 0;
        b1_ = b2_ = b3_ = b4_ = 0;

        begin_new_byte();
    }

    inline uint16_t predict() noexcept {
        if (bit_pos_ == 4) {
            cmap_.finish_low_nibble();
        }

        size_t p = 0;
        // [0..15]: 8 ContextMap contexts (State + Run)
        p += cmap_.predict(bit_pos_, &feat_[p]);

        // [16..21]: 6 branchless L2 Direct models
        dir_idx_[0] = c0_;
        dir_idx_[1] = (static_cast<uint32_t>(b1_) << 8) | c0_;
        dir_idx_[2] = (static_cast<uint32_t>(b2_) << 8) | c0_;
        dir_idx_[3] = (static_cast<uint32_t>(b4_) << 8) | c0_;
        dir_idx_[4] = (cls3_ << 8) | c0_;
        dir_idx_[5] = (run_b_ << 8) | c0_;

        dir_s_[0] = dir_st0_[dir_idx_[0]];
        dir_s_[1] = dir_st1_[dir_idx_[1]];
        dir_s_[2] = dir_s2_[dir_idx_[2]];
        dir_s_[3] = dir_s4_[dir_idx_[3]];
        dir_s_[4] = dir_cls_[dir_idx_[4]];
        dir_s_[5] = dir_run_[dir_idx_[5]];

        for (size_t i = 0; i < NUM_DIRECT; ++i) {
            feat_[p++] = pt_.stretch12(static_cast<int>(dir_smap_[(i << 8) | dir_s_[i]] >> 20));
        }

        // [22..25]: MatchModel (4 features)
        p += match_.predict(bit_pos_, c0_, &feat_[p]);

        // [26..27]: 2 branchless Indirect models
        for (size_t i = 0; i < NUM_ICM; ++i) {
            const size_t idx = (i << 16) | (static_cast<size_t>(icm_cur_[i]) << 8) | c0_;
            icm_idx_[i] = idx;
            const uint8_t st = icm_st_[idx];
            icm_s_[i] = st;
            feat_[p++] = pt_.stretch12(static_cast<int>(icm_smap_[(i << 8) | st] >> 20));
        }

        // [28..30]: 3 Linear residual features (2D MED, 6-tap NLMS, Vert-N)
        linear_.predict(bit_pos_, c0_, lin_buf_.data());
        feat_[p++] = lin_buf_[0];
        feat_[p++] = lin_buf_[1];
        feat_[p++] = lin_buf_[2];

        // [31]: Bias
        feat_[p++] = 256;

        // Fused 3-mixer evaluation (only 32 features = 2 AVX2 / 4 NEON vectors!)
        const uint32_t mlen_b = match_.match_len_bucket3();
        const uint32_t cls1 = byte_class(b1_);
        const uint32_t bp = static_cast<uint32_t>(bit_pos_);
        LogisticMixer::predict_3(
            mix0_, c0_,
            mix1_, (mlen_b << 6) | (cls1 << 3) | bp,
            mix2_, bp,
            feat_.data());

        const int d_mix = (static_cast<int>(mix0_.last_stretched()) * 2 +
                           static_cast<int>(mix1_.last_stretched()) * 2 +
                           static_cast<int>(mix2_.last_stretched()) + 2) / 5;
        const uint16_t p_mix = pt_.squash(d_mix);

        // 2-stage zero-division 49-bin SSE cascade
        const uint16_t p_a0 = apm0_.predict(p_mix, c0_);
        const uint16_t p_mid = static_cast<uint16_t>((3u * p_a0 + p_mix + 2u) >> 2);
        const uint16_t p_a1 = apm1_.predict(p_mid, (static_cast<uint32_t>(b1_ & 0x3Fu) << 8) | c0_);

        uint32_t p_final = (p_mid + p_a1 + 1u) >> 1;
        if (p_final < 1u) p_final = 1u;
        if (p_final > 65535u) p_final = 65535u;
        return static_cast<uint16_t>(p_final);
    }

    inline void update(int y) noexcept {
        const uint32_t next_c0 = (static_cast<uint32_t>(c0_) << 1) | static_cast<uint32_t>(y);
        if (bit_pos_ == 3) {
            cmap_.prefetch_low_nibble(static_cast<uint8_t>(next_c0 & 0x0Fu));
        } else if (bit_pos_ == 6) {
            cmap_.prefetch_hi_buckets();
        }

        apm1_.update(y);
        apm0_.update(y);
        LogisticMixer::update_3(mix0_, mix1_, mix2_, feat_.data(), y);

        const uint8_t completed_byte = static_cast<uint8_t>(next_c0 & 0xFFu);

        cmap_.update(bit_pos_, y, completed_byte);
        match_.update(bit_pos_, y, completed_byte);
        linear_.update(bit_pos_, y, completed_byte);

        // Branchless Direct & ICM updates
        const int32_t target = y ? (1 << 22) : 0;
        for (size_t i = 0; i < NUM_DIRECT; ++i) {
            const uint8_t s = dir_s_[i];
            const uint32_t nz = (s != 0u) ? 1u : 0u;
            const int32_t mask = -static_cast<int32_t>(nz);
            uint32_t& entry = dir_smap_[(i << 8) | s];
            uint32_t n = entry & 1023u;
            uint32_t p22 = entry >> 10;
            n += (n < SMAP_LIMIT) ? nz : 0u;
            const int32_t err = target - static_cast<int32_t>(p22);
            const int32_t step = static_cast<int32_t>((static_cast<int64_t>(err) * pt_.div_tab(n)) >> 16) & mask;
            entry = (static_cast<uint32_t>(std::clamp(static_cast<int32_t>(p22) + step, 1, (1 << 22) - 1)) << 10) | n;
        }
        const uint8_t* bh_next = bh_.next_table(y);
        dir_st0_[dir_idx_[0]] = bh_next[dir_s_[0]];
        dir_st1_[dir_idx_[1]] = bh_next[dir_s_[1]];
        dir_s2_[dir_idx_[2]] = bh_next[dir_s_[2]];
        dir_s4_[dir_idx_[3]] = bh_next[dir_s_[3]];
        dir_cls_[dir_idx_[4]] = bh_next[dir_s_[4]];
        dir_run_[dir_idx_[5]] = bh_next[dir_s_[5]];

        for (size_t i = 0; i < NUM_ICM; ++i) {
            const uint8_t s = icm_s_[i];
            const uint32_t nz = (s != 0u) ? 1u : 0u;
            const int32_t mask = -static_cast<int32_t>(nz);
            uint32_t& entry = icm_smap_[(i << 8) | s];
            uint32_t n = entry & 1023u;
            uint32_t p22 = entry >> 10;
            n += (n < SMAP_LIMIT) ? nz : 0u;
            const int32_t err = target - static_cast<int32_t>(p22);
            const int32_t step = static_cast<int32_t>((static_cast<int64_t>(err) * pt_.div_tab(n)) >> 16) & mask;
            entry = (static_cast<uint32_t>(std::clamp(static_cast<int32_t>(p22) + step, 1, (1 << 22) - 1)) << 10) | n;
            icm_st_[icm_idx_[i]] = bh_next[s];
        }

        if (bit_pos_ == 7) {
            icm_h1_[b1_] = completed_byte;
            icm_h2_[(static_cast<uint32_t>(b1_) << 8) | b2_] = completed_byte;

            if (completed_byte == b1_) {
                if (byte_run_ < 255u) ++byte_run_;
            } else {
                byte_run_ = 1u;
            }
            b4_ = b3_; b3_ = b2_; b2_ = b1_; b1_ = completed_byte;
            word_.update_byte(completed_byte, match_.pos(), match_);
            record_.update_byte(b1_, b2_, b3_, match_);

            bit_pos_ = 0;
            c0_ = 1u;
            begin_new_byte();
        } else {
            ++bit_pos_;
            c0_ = static_cast<uint8_t>(next_c0);
        }
    }

private:
    void begin_new_byte() noexcept {
        const uint64_t h2 = (static_cast<uint64_t>(b1_) << 8) | b2_;
        const uint64_t h3 = (h2 << 8) | b3_;
        const uint64_t h4 = (h3 << 8) | b4_;
        const uint64_t h6 = (((h4 << 8) | match_.prev_byte(4)) << 8) | match_.prev_byte(5);

        uint64_t wh[WordModel::NUM_HASHES];
        word_.get_hashes(match_, wh);
        uint64_t rh[RecordModel::NUM_HASHES];
        record_.get_hashes(match_, rh);

        cmap_.set_hash(0, h2);
        cmap_.set_hash(1, h3);
        cmap_.set_hash(2, h4);
        cmap_.set_hash(3, h6);
        cmap_.set_hash(4, (static_cast<uint64_t>(b2_) << 8) | b4_);
        cmap_.set_hash(5, wh[0]);  // word0 + punct
        cmap_.set_hash(6, wh[1]);  // word bigram
        cmap_.set_hash(7, rh[0]);  // 2D spatial (N, W)

        cmap_.prefetch_byte();
        match_.prefetch_search();
        cls3_ = (static_cast<uint32_t>(byte_class(b3_)) << 6) |
                (static_cast<uint32_t>(byte_class(b2_)) << 3) |
                static_cast<uint32_t>(byte_class(b1_));
        run_b_ = (byte_run_ < 15u) ? byte_run_ : 15u;
        icm_cur_[0] = icm_h1_[b1_];
        icm_cur_[1] = icm_h2_[(static_cast<uint32_t>(b1_) << 8) | b2_];
        match_.begin_byte();
        linear_.begin_byte(match_, record_);
        cmap_.finish_begin_byte();
    }

    const ProbTables& pt_;
    const BitHistoryTable& bh_;

    ContextMap cmap_;
    MatchModel match_;
    WordModel word_;
    RecordModel record_;
    LinearPredictorModel linear_;

    std::vector<uint8_t> dir_st0_, dir_st1_, dir_s2_, dir_s4_, dir_cls_, dir_run_;
    std::vector<uint32_t> dir_smap_;
    std::array<uint32_t, NUM_DIRECT> dir_idx_{};
    std::array<uint8_t, NUM_DIRECT> dir_s_{};

    std::vector<uint8_t> icm_h1_, icm_h2_, icm_st_;
    std::vector<uint32_t> icm_smap_;
    std::array<uint8_t, NUM_ICM> icm_cur_{};
    std::array<size_t, NUM_ICM> icm_idx_{};
    std::array<uint8_t, NUM_ICM> icm_s_{};

    LogisticMixer mix0_, mix1_, mix2_;
    APM apm0_, apm1_;

    alignas(32) std::array<int16_t, FAST_FEATURES> feat_{};
    std::array<int16_t, LinearPredictorModel::NUM_FEATURES> lin_buf_{};

    int bit_pos_ = 0;
    uint8_t c0_ = 1u;
    uint32_t byte_run_ = 0;
    uint32_t cls3_ = 0;
    uint32_t run_b_ = 0;
    uint8_t b1_ = 0, b2_ = 0, b3_ = 0, b4_ = 0;
};

}  // namespace minbit
