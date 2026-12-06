#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "../core/bit_history.hpp"
#include "../core/hash.hpp"
#include "../core/mixer.hpp"
#include "../core/prob_tables.hpp"
#include "../core/state_map.hpp"
#include "context_map.hpp"
#include "indirect_model.hpp"
#include "linear_model.hpp"
#include "match_model.hpp"
#include "record_model.hpp"
#include "sparse_model.hpp"
#include "word_model.hpp"

namespace minbit {

struct PredictorConfig {
    uint32_t cmap_bits = 19;        // 2^19 * 64B = 32 MB ContextMap
    uint32_t match_buf_bits = 23;   // 8 MB match sliding window
    uint32_t match_hash_bits = 18;  // 256K buckets x 4 slots
    uint32_t icm_h3_bits = 18;      // 256 KB Order-3 ICM history
    uint32_t icm_h4_bits = 19;      // 512 KB Order-4 ICM history

    static PredictorConfig from_level(int level) noexcept {
        if (level <= 1) {
            return {17, 21, 16, 18, 19};  // ~18 MB RAM/thread (fast)
        }
        if (level == 2) {
            return {19, 23, 18, 18, 19};  // ~58 MB RAM/thread (default)
        }
        if (level == 3) {
            return {21, 25, 20, 18, 19};  // ~210 MB RAM/thread (high)
        }
        return {23, 26, 21, 21, 23};      // ~710 MB RAM/thread (ultra 64 MiB archival)
    }
};

// Full MinBit v3 Bitwise Context Mixing Predictor.
//
// Architecture:
//   [68 diverse stretched features (NEON-padded to 72)]
//     - 44 ContextMap features (22 contexts x {4-slice BitHistory StateMap + Byte-Run}):
//         Order-2,3,4,5,6,8,14 | Case-Folded Order-4 | Sparse(1,3)(1,4)(2,4)(1,2,4) |
//         7 Word/Code/UTF-8/Indent/PrevLine/SkipBigram | 3 Spatial-2D/Record/Gradient
//     -  9 Direct zero-collision L2 features (O0, O1, S2..4, Delta-1, Cls3, Bit14, Run)
//     -  4 Multi-hash-chain LZ Match features (3B/5B/8B/12B + shadow resync + mutation)
//     -  6 Indirect Context Model features (ICM1..ICM4_o4, ICM_sparse24, ICM_meta)
//     -  4 Translation-Invariant Predictive Residual features (MAE-selected spatial stride)
//     -  1 Bias term
//         |
//         v
//   [Stage-1: 7 orthogonal context-indexed NEON Logistic Mixers]
//         |
//         v
//   [Stage-2: 3 complementary context-indexed Meta-Mixers]
//         |
//         v
//   [Stage-3: 5 Complementary 49-bin APMs (SSE) + Adaptive Calibration Mixer]
//         |
//         v
//   [Stage-4: Cascaded Post-Calibration APM]
//         |
//         v
//   p_final in [1..65535] -> Arithmetic Coder
class Predictor {
public:
    static constexpr uint32_t CMAP_CONTEXTS = 24;
    static constexpr size_t NUM_STAGE1_FEATURES =
        CMAP_CONTEXTS * 2 + DirectSparseModel::NUM_FEATURES +
        MatchModel::NUM_FEATURES + IndirectModel::NUM_FEATURES +
        LinearPredictorModel::NUM_FEATURES + 1;  // 73 (<= 76 overflow limit, padded to 80)
    static constexpr size_t PADDED_STAGE1 = (NUM_STAGE1_FEATURES + 15u) & ~15u;  // 80 (16-wide AVX2/NEON)

    explicit Predictor(PredictorConfig cfg = PredictorConfig::from_level(2))
        : pt_(ProbTables::instance()),
          bh_(BitHistoryTable::instance()),
          cmap_(cfg.cmap_bits, CMAP_CONTEXTS),
          match_(cfg.match_buf_bits, cfg.match_hash_bits),
          direct_(),
          indirect_(cfg.icm_h3_bits, cfg.icm_h4_bits),
          word_(),
          record_(),
          linear_(),
          mix0_(NUM_STAGE1_FEATURES, 256, 580, 5200, 26),
          mix1_(NUM_STAGE1_FEATURES, 256, 580, 5200, 26),
          mix2_(NUM_STAGE1_FEATURES, 512, 580, 5200, 26),
          mix3_(NUM_STAGE1_FEATURES, 512, 580, 5200, 26),
          mix4_(NUM_STAGE1_FEATURES, 256, 580, 5200, 26),
          mix5_(NUM_STAGE1_FEATURES, 512, 580, 5200, 26),
          mix6_(NUM_STAGE1_FEATURES, 8, 420, 4600, 26),
          meta_a_(8, 64, 650, 5000, 0),
          meta_b_(8, 64, 650, 5000, 0),
          meta_c_(8, 256, 650, 5000, 0),
          apm0_(256, 127, 4),
          apm1_(16384, 191, 4),
          apm2_(2048, 191, 4),
          apm3_(16384, 191, 4),
          apm4_(2048, 191, 4),
          cal_mixer_(7, 8, 480, 3600, 0),
          apm_post_(4096, 255, 6) {
        s1_feat_.fill(0);
        s2_feat_.fill(0);
        s3_feat_.fill(0);

        for (size_t i = 0; i < 7; ++i) {
            meta_a_.set_init_weight(i, 293);
            meta_b_.set_init_weight(i, 293);
            meta_c_.set_init_weight(i, 293);
        }
        meta_a_.set_init_weight(7, 0);
        meta_b_.set_init_weight(7, 0);
        meta_c_.set_init_weight(7, 0);

        cal_mixer_.set_init_weight(0, 460);  // p_meta
        cal_mixer_.set_init_weight(1, 380);  // apm0 (c0)
        cal_mixer_.set_init_weight(2, 340);  // apm1 (b1_low6, c0)
        cal_mixer_.set_init_weight(3, 280);  // apm2 (mlen, c0)
        cal_mixer_.set_init_weight(4, 280);  // apm3 (cls2, cls1, c0)
        cal_mixer_.set_init_weight(5, 308);  // apm4 (b1, bit_pos)
        cal_mixer_.set_init_weight(6, 0);    // bias

        auto boost_init = [&](size_t idx, int16_t w) {
            mix0_.set_init_weight(idx, w);
            mix1_.set_init_weight(idx, w);
            mix2_.set_init_weight(idx, w);
            mix3_.set_init_weight(idx, w);
            mix4_.set_init_weight(idx, w);
            mix5_.set_init_weight(idx, w);
            mix6_.set_init_weight(idx, w);
        };
        boost_init(48, 96);   // Dir_O0
        boost_init(49, 128);  // Dir_O1
        boost_init(57, 256);  // Match_Len
        boost_init(58, 128);  // Match_Dist
        boost_init(67, 72);   // Lin2D_MED
        boost_init(68, 72);   // Lin2D_Avg
        boost_init(69, 72);   // LinVert_N
        boost_init(72, 0);    // Bias

        begin_new_byte();
    }

    // Reset all internal model and mixer states to an exact freshly-constructed state
    // without reallocating memory (preserves hot virtual pages across blocks).
    void reset() noexcept {
        cmap_.reset();
        match_.reset();
        direct_.reset();
        indirect_.reset();
        word_.reset();
        record_.reset();
        linear_.reset();

        mix0_.reset();
        mix1_.reset();
        mix2_.reset();
        mix3_.reset();
        mix4_.reset();
        mix5_.reset();
        mix6_.reset();
        meta_a_.reset();
        meta_b_.reset();
        meta_c_.reset();

        apm0_.reset();
        apm1_.reset();
        apm2_.reset();
        apm3_.reset();
        apm4_.reset();
        cal_mixer_.reset();
        apm_post_.reset();

        s1_feat_.fill(0);
        s2_feat_.fill(0);
        s3_feat_.fill(0);

        bit_pos_ = 0;
        c0_ = 1u;
        byte_run_ = 0;
        b1_ = b2_ = b3_ = b4_ = 0;

        begin_new_byte();
    }

    inline uint16_t predict() noexcept {
        if (bit_pos_ == 4) {
            cmap_.finish_low_nibble();
        }

        // 1. Collect all 73 stretched Stage-1 features
        size_t p = 0;
        p += cmap_.predict(bit_pos_, &s1_feat_[p]);             // [0..47]
        p += direct_.predict(c0_, &s1_feat_[p]);                // [48..56]
        p += match_.predict(bit_pos_, c0_, &s1_feat_[p]);       // [57..60]
        p += indirect_.predict(c0_, &s1_feat_[p]);              // [61..66]
        p += linear_.predict(bit_pos_, c0_, &s1_feat_[p]);      // [67..71]
        s1_feat_[p++] = 256;                                    // [72] bias

        // 2. Stage-1 Ensemble of 7 orthogonal mixers (fused 4 + 3 SIMD batches)
        const uint32_t mlen_b = match_.match_len_bucket3();
        const uint32_t cls1 = byte_class(b1_);
        const uint32_t cls2 = byte_class(b2_);
        const uint32_t o0_cls = bh_.state_class(direct_.order0_state());
        const uint32_t o1_cls = bh_.state_class(direct_.order1_state());
        const uint32_t col_b = record_.col_bucket(match_.pos());
        const uint32_t lcol_b = word_.line_col_bucket();
        const uint32_t bp = static_cast<uint32_t>(bit_pos_);

        LogisticMixer::predict_7(
            mix0_, c0_,
            mix1_, b1_,
            mix2_, (mlen_b << 6) | (cls1 << 3) | bp,
            mix3_, (cls2 << 6) | (cls1 << 3) | bp,
            mix4_, (o0_cls << 5) | (o1_cls << 2) | (bp >> 1),
            mix5_, (col_b << 6) | (lcol_b << 3) | bp,
            mix6_, bp,
            s1_feat_.data());

        // 3. Stage-2: 3 complementary Meta-Mixers combined in log-odds space (fused batch)
        s2_feat_[0] = mix0_.last_stretched();
        s2_feat_[1] = mix1_.last_stretched();
        s2_feat_[2] = mix2_.last_stretched();
        s2_feat_[3] = mix3_.last_stretched();
        s2_feat_[4] = mix4_.last_stretched();
        s2_feat_[5] = mix5_.last_stretched();
        s2_feat_[6] = mix6_.last_stretched();
        s2_feat_[7] = 256;

        LogisticMixer::predict_3(
            meta_a_, (mlen_b << 3) | bp,
            meta_b_, (cls1 << 3) | bp,
            meta_c_, c0_,
            s2_feat_.data());

        const int d_meta = (static_cast<int>(meta_a_.last_stretched()) * 2 +
                            static_cast<int>(meta_b_.last_stretched()) +
                            static_cast<int>(meta_c_.last_stretched()) + 2) >> 2;
        const uint16_t p_meta = pt_.squash(d_meta);

        // 4. Stage-3 SSE: 5 Complementary 49-bin APMs + Adaptive Calibration Mixer
        const uint16_t p_a0 = apm0_.predict(p_meta, c0_);
        const uint16_t p_mid = static_cast<uint16_t>((3u * p_a0 + p_meta + 2u) >> 2);

        const uint32_t apm1_ctx = (static_cast<uint32_t>(b1_ & 0x3Fu) << 8) | c0_;
        const uint32_t apm2_ctx = (mlen_b << 8) | c0_;
        const uint32_t apm3_ctx = (cls2 << 11) | (cls1 << 8) | c0_;
        const uint32_t apm4_ctx = (static_cast<uint32_t>(b1_) << 3) | bp;

        const uint16_t p_a1 = apm1_.predict(p_mid, apm1_ctx);
        const uint16_t p_a2 = apm2_.predict(p_mid, apm2_ctx);
        const uint16_t p_a3 = apm3_.predict(p_mid, apm3_ctx);
        const uint16_t p_a4 = apm4_.predict(p_mid, apm4_ctx);

        s3_feat_[0] = static_cast<int16_t>(std::clamp(d_meta, -3072, 3071));
        s3_feat_[1] = pt_.stretch16(p_a0);
        s3_feat_[2] = pt_.stretch16(p_a1);
        s3_feat_[3] = pt_.stretch16(p_a2);
        s3_feat_[4] = pt_.stretch16(p_a3);
        s3_feat_[5] = pt_.stretch16(p_a4);
        s3_feat_[6] = 256;

        const uint16_t p_cal = cal_mixer_.predict(s3_feat_.data(), bp);

        // 5. Stage-4: Cascaded Post-Calibration APM
        const uint32_t post_ctx = (static_cast<uint32_t>(b1_ & 0xF0u) << 4) | c0_;
        const uint16_t p_post = apm_post_.predict(p_cal, post_ctx);
        uint32_t p_final = (3u * p_cal + p_post + 2u) >> 2;
        if (p_final < 1u) p_final = 1u;
        if (p_final > 65535u) p_final = 65535u;
        return static_cast<uint16_t>(p_final);
    }

    inline void update(int y) noexcept {
        const uint32_t next_c0 = (static_cast<uint32_t>(c0_) << 1) | static_cast<uint32_t>(y);

        // Overlap 24-context DRAM prefetches with the entire ~500-cycle bit update!
        if (bit_pos_ == 3) {
            cmap_.prefetch_low_nibble(static_cast<uint8_t>(next_c0 & 0x0Fu));
        } else if (bit_pos_ == 6) {
            cmap_.prefetch_hi_buckets();
        }

        apm_post_.update(y);
        cal_mixer_.update(s3_feat_.data(), y);
        apm0_.update(y);
        apm1_.update(y);
        apm2_.update(y);
        apm3_.update(y);
        apm4_.update(y);

        LogisticMixer::update_3(meta_a_, meta_b_, meta_c_, s2_feat_.data(), y);
        LogisticMixer::update_7(mix0_, mix1_, mix2_, mix3_, mix4_, mix5_, mix6_, s1_feat_.data(), y);

        const uint8_t completed_byte = static_cast<uint8_t>(next_c0 & 0xFFu);

        cmap_.update(bit_pos_, y, completed_byte);
        direct_.update(y);
        match_.update(bit_pos_, y, completed_byte);
        indirect_.update(bit_pos_, y, completed_byte);
        linear_.update(bit_pos_, y, completed_byte);

        if (bit_pos_ == 7) {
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

    std::vector<std::pair<std::string, double>> feature_importance() const {
        static const char* names[NUM_STAGE1_FEATURES] = {
            "O2_st", "O2_run", "O3_st", "O3_run", "O4_st", "O4_run",
            "O5_st", "O5_run", "O6_st", "O6_run", "O8_st", "O8_run",
            "O10_st", "O10_run", "O14_st", "O14_run", "O4f_st", "O4f_run",
            "S13_st", "S13_run", "S14_st", "S14_run", "S24_st", "S24_run",
            "S124_st", "S124_run",
            "W0_st", "W0_run", "W10_st", "W10_run", "W210_st", "W210_run",
            "Wex_st", "Wex_run", "Line_st", "Line_run", "PrevLn_st", "PrevLn_run",
            "W20_st", "W20_run", "TagNest_st", "TagNest_run",
            "RecNW_st", "RecNW_run", "RecV_st", "RecV_run", "RecGrad_st", "RecGrad_run",
            "Dir_O0", "Dir_O1", "Dir_S2", "Dir_S3", "Dir_S4",
            "Dir_D1", "Dir_Cls3", "Dir_Bit14", "Dir_Run",
            "Match_Len", "Match_Dist", "Match_Mut", "Match_Bak",
            "ICM_1", "ICM_2", "ICM_3", "ICM_4", "ICM_S24", "ICM_Meta",
            "Lin2D_MED", "Lin2D_Avg", "LinVert_N", "LinVert_2N", "Lin1D",
            "Bias"
        };
        auto w = mix6_.mean_abs_weights();
        std::vector<std::pair<std::string, double>> res;
        res.reserve(NUM_STAGE1_FEATURES);
        for (size_t i = 0; i < NUM_STAGE1_FEATURES; ++i) {
            res.emplace_back(names[i], w[i]);
        }
        return res;
    }

private:
    static inline uint8_t fold_ascii(uint8_t b) noexcept {
        return (b >= 'A' && b <= 'Z') ? static_cast<uint8_t>(b + 32u) : b;
    }

    void begin_new_byte() noexcept {
        const uint64_t h2 = (static_cast<uint64_t>(b1_) << 8) | b2_;
        const uint64_t h3 = (h2 << 8) | b3_;
        const uint64_t h4 = (h3 << 8) | b4_;
        const uint64_t h5 = (h4 << 8) | match_.prev_byte(4);
        const uint64_t h6 = (h5 << 8) | match_.prev_byte(5);
        uint64_t h8 = (h6 << 8) | match_.prev_byte(6);
        h8 = hash_step(h8, match_.prev_byte(7));
        uint64_t h10 = hash_step(h8, match_.prev_byte(8));
        h10 = hash_step(h10, match_.prev_byte(9));
        uint64_t h14 = h10;
        for (size_t k = 10; k < 14; ++k) {
            h14 = hash_step(h14, match_.prev_byte(k));
        }

        // Case-folded Order-4 (bridges sentence capitalization & mixed-case identifiers)
        const uint64_t h4_fold = (static_cast<uint64_t>(fold_ascii(b1_)) << 24) |
                                 (static_cast<uint64_t>(fold_ascii(b2_)) << 16) |
                                 (static_cast<uint64_t>(fold_ascii(b3_)) << 8) |
                                 static_cast<uint64_t>(fold_ascii(b4_));

        // 0..8: Dense orders (O2, O3, O4, O5, O6, O8, O10, O14, O4_fold)
        cmap_.set_hash(0, h2);
        cmap_.set_hash(1, h3);
        cmap_.set_hash(2, h4);
        cmap_.set_hash(3, h5);
        cmap_.set_hash(4, h6);
        cmap_.set_hash(5, h8);
        cmap_.set_hash(6, h10);
        cmap_.set_hash(7, h14);
        cmap_.set_hash(8, h4_fold ^ 0xF01DF01DF01DF01DULL);

        // 9..12: Sparse multi-byte contexts
        cmap_.set_hash(9, (static_cast<uint64_t>(b1_) << 8) | b3_);
        cmap_.set_hash(10, (static_cast<uint64_t>(b1_) << 8) | b4_);
        cmap_.set_hash(11, (static_cast<uint64_t>(b2_) << 8) | b4_);
        cmap_.set_hash(12, (static_cast<uint64_t>(b1_) << 16) |
                           (static_cast<uint64_t>(b2_) << 8) | b4_);

        // 13..20: Word / Code / UTF-8 / Indentation / PrevLine / Skip-Bigram / TagNest (8 hashes)
        uint64_t wh[WordModel::NUM_HASHES];
        word_.get_hashes(match_, wh);
        for (uint32_t i = 0; i < WordModel::NUM_HASHES; ++i) {
            cmap_.set_hash(13u + i, wh[i]);
        }

        // 21..23: Record / 2D Spatial / Gradient (3 hashes)
        uint64_t rh[RecordModel::NUM_HASHES];
        record_.get_hashes(match_, rh);
        for (uint32_t i = 0; i < RecordModel::NUM_HASHES; ++i) {
            cmap_.set_hash(21u + i, rh[i]);
        }

        // Overlap 24 ContextMap + 4 MatchModel DRAM prefetches with Direct/Indirect/Linear work!
        cmap_.prefetch_byte();
        match_.prefetch_search();
        direct_.begin_byte(b1_, b2_, b3_, b4_, byte_run_);
        indirect_.begin_byte(b1_, b2_, b3_, b4_);
        match_.begin_byte();
        linear_.begin_byte(match_, record_);
        cmap_.finish_begin_byte();
    }

    const ProbTables& pt_;
    const BitHistoryTable& bh_;

    ContextMap cmap_;
    MatchModel match_;
    DirectSparseModel direct_;
    IndirectModel indirect_;
    WordModel word_;
    RecordModel record_;
    LinearPredictorModel linear_;

    LogisticMixer mix0_;
    LogisticMixer mix1_;
    LogisticMixer mix2_;
    LogisticMixer mix3_;
    LogisticMixer mix4_;
    LogisticMixer mix5_;
    LogisticMixer mix6_;
    LogisticMixer meta_a_;
    LogisticMixer meta_b_;
    LogisticMixer meta_c_;

    APM apm0_;
    APM apm1_;
    APM apm2_;
    APM apm3_;
    APM apm4_;
    LogisticMixer cal_mixer_;
    APM apm_post_;

    alignas(32) std::array<int16_t, PADDED_STAGE1> s1_feat_{};
    alignas(32) std::array<int16_t, 16> s2_feat_{};
    alignas(32) std::array<int16_t, 16> s3_feat_{};

    int bit_pos_ = 0;
    uint8_t c0_ = 1u;
    uint32_t byte_run_ = 0;
    uint8_t b1_ = 0, b2_ = 0, b3_ = 0, b4_ = 0;
};

}  // namespace minbit
