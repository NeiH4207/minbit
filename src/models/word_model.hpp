#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "../core/hash.hpp"
#include "match_model.hpp"

namespace minbit {

// Lexical / Token / Code / UTF-8 / Indentation / Prev-Line Column / Structural Markup Extractor.
// Tracks case-folded & case-sensitive word hashes (including UTF-8 multibyte letters),
// word bigrams, trigrams & skip-bigrams, delimiter/punctuation context, line/column/indentation,
// exact column alignment with the previous line, and lightweight XML/HTML/bracket nesting.
// Produces 8 high-value 64-bit hashes consumed by ContextMap.
class WordModel {
public:
    static constexpr uint32_t NUM_HASHES = 8;

    void reset() noexcept { *this = WordModel{}; }

    inline void update_byte(uint8_t b, size_t next_pos, const MatchModel& mm) noexcept {
        prev_byte2_ = last_byte_;
        last_byte_ = b;

        if (b == '\n') {
            if (!in_indent_) {
                prev_indent_ = cur_indent_;
            }
            prev_line_start_ = cur_line_start_;
            prev_line_len_ = (next_pos > cur_line_start_) ? (next_pos - 1u - cur_line_start_) : 0u;
            cur_line_start_ = next_pos;
            cur_indent_ = 0;
            in_indent_ = true;
            line_col_ = 0;
            line_match_len_ = 0;
            line_still_matching_ = (prev_line_len_ > 0);
            in_quote_ = false;
        } else {
            // Track exact prefix match against previous line
            if (line_still_matching_) {
                if (line_col_ < prev_line_len_ && mm.at(prev_line_start_ + line_col_) == b) {
                    if (line_match_len_ < 255u) ++line_match_len_;
                } else {
                    line_still_matching_ = false;
                }
            }
            if (line_col_ < 65535u) ++line_col_;
            if (in_indent_) {
                if (b == ' ') {
                    if (cur_indent_ < 63u) ++cur_indent_;
                } else if (b == '\t') {
                    cur_indent_ = static_cast<uint8_t>(cur_indent_ + 4u < 63u ? cur_indent_ + 4u : 63u);
                } else if (b != '\r') {
                    in_indent_ = false;
                }
            }
        }

        const bool is_alpha = (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b == '_' || b >= 0x80u;
        const bool is_digit = (b >= '0' && b <= '9');
        const uint8_t fold = (b >= 'A' && b <= 'Z') ? static_cast<uint8_t>(b + 32u) : b;

        // Lightweight general-purpose XML/HTML <tag> & bracket nesting tracker
        if (b == '<') {
            in_angle_ = true;
            reading_tag_ = true;
            is_close_tag_ = false;
            tag_acc_ = 0x7A677A67ULL;
            tag_len_ = 0;
        } else if (in_angle_) {
            if (b == '>') {
                if (tag_len_ > 0) {
                    if (is_close_tag_) {
                        if (tag_depth_ > 0) --tag_depth_;
                    } else if (prev_byte2_ != '/') {
                        if (tag_depth_ < 8u) {
                            tag_stack_[tag_depth_++] = tag_acc_;
                        } else {
                            // Shift stack left to keep innermost 8 tags
                            for (uint8_t i = 0; i < 7u; ++i) tag_stack_[i] = tag_stack_[i + 1u];
                            tag_stack_[7] = tag_acc_;
                        }
                    }
                }
                in_angle_ = false;
                reading_tag_ = false;
            } else if (reading_tag_) {
                if (b == '/' && tag_len_ == 0) {
                    is_close_tag_ = true;
                } else if (is_alpha || is_digit || b == ':' || b == '-') {
                    tag_acc_ = hash_step(tag_acc_, fold);
                    if (tag_len_ < 31u) ++tag_len_;
                } else {
                    reading_tag_ = false;
                }
            }
        } else {
            if (b == '(') {
                bracket_stack_ = static_cast<uint16_t>((bracket_stack_ << 2) | 1u);
            } else if (b == '[') {
                bracket_stack_ = static_cast<uint16_t>((bracket_stack_ << 2) | 2u);
            } else if (b == '{') {
                bracket_stack_ = static_cast<uint16_t>((bracket_stack_ << 2) | 3u);
            } else if (b == ')' && (bracket_stack_ & 3u) == 1u) {
                bracket_stack_ >>= 2;
            } else if (b == ']' && (bracket_stack_ & 3u) == 2u) {
                bracket_stack_ >>= 2;
            } else if (b == '}' && (bracket_stack_ & 3u) == 3u) {
                bracket_stack_ >>= 2;
            } else if (b == '"') {
                in_quote_ = !in_quote_;
            }
        }

        if (is_alpha || (is_digit && word_len_ > 0)) {
            word0_ = hash_step(word0_ ^ 0xA5A5A5A5A5A5A5A5ULL, fold);
            word0_exact_ = hash_step(word0_exact_ ^ 0x5A5A5A5A5A5A5A5AULL, b);
            if (word_len_ < 31u) ++word_len_;
            gap_len_ = 0;
        } else {
            if (word_len_ > 0) {
                word2_ = word1_;
                word1_ = word0_;
                word0_ = 0;
                word0_exact_ = 0;
                word_len_ = 0;
            }
            if (b != ' ' && b != '\t' && b != '\r' && b != '\n') {
                last_punct_ = b;
            }
            if (gap_len_ < 15u) ++gap_len_;
        }
    }

    inline void get_hashes(const MatchModel& mm, uint64_t out[NUM_HASHES]) const noexcept {
        // [0]: Pure unfragmented case-folded current word (or delimiter gap when between words)
        if (word_len_ > 0) {
            out[0] = hash_combine(word0_, static_cast<uint64_t>(word_len_));
        } else {
            out[0] = mix64((static_cast<uint64_t>(last_punct_) << 16) |
                           (static_cast<uint64_t>(gap_len_) << 8) |
                           static_cast<uint64_t>(last_byte_));
        }

        // [1]: word bigram (prev_word, cur_word)
        out[1] = hash_combine(word1_, word0_ ^ (static_cast<uint64_t>(gap_len_) << 56));

        // [2]: word trigram (prev2_word, prev_word, cur_word)
        out[2] = hash_combine(hash_combine(word2_, word1_), word0_);

        // [3]: exact-case word + last byte
        out[3] = hash_combine(word0_exact_, (static_cast<uint64_t>(last_byte_) << 8) | word_len_);

        // [4]: line column + indentation + punctuation + last byte
        uint32_t col_c = (line_col_ > 48u) ? (48u + ((line_col_ >> 4) & 31u)) : line_col_;
        uint64_t col_key = (static_cast<uint64_t>(col_c) << 24) |
                           (static_cast<uint64_t>(prev_indent_) << 16) |
                           (static_cast<uint64_t>(last_punct_) << 8) |
                           static_cast<uint64_t>(last_byte_);
        out[4] = mix64(col_key ^ (static_cast<uint64_t>(in_indent_ ? 1u : 0u) << 32));

        // [5]: Previous-line column-aligned byte + match-prefix state + current byte
        uint8_t pl_cur = 0;
        uint8_t pl_prev = 0;
        if (prev_line_len_ > 0 && line_col_ <= prev_line_len_) {
            pl_cur = mm.at(prev_line_start_ + line_col_);
            if (line_col_ > 0) {
                pl_prev = mm.at(prev_line_start_ + line_col_ - 1u);
            }
        }
        uint32_t lmb = line_still_matching_
                           ? std::min<uint32_t>(7u, (line_match_len_ == 0 ? 1u : (1u + (line_match_len_ >> 1))))
                           : 0u;
        out[5] = mix64((static_cast<uint64_t>(pl_cur) << 24) |
                       (static_cast<uint64_t>(pl_prev) << 16) |
                       (static_cast<uint64_t>(last_byte_) << 8) |
                       (static_cast<uint64_t>(lmb) << 4) |
                       (in_indent_ ? 1u : 0u));

        // [6]: Pure unfragmented word skip-bigram (word2, word0)
        out[6] = hash_combine(word2_, word0_);

        // [7]: Structural XML/HTML enclosing <tag> + bracket/quote nesting + Order-2/Word context
        const uint64_t scope = in_angle_
                                   ? tag_acc_
                                   : ((tag_depth_ > 0) ? tag_stack_[tag_depth_ - 1u] : word1_);
        const uint32_t nest_sig = (static_cast<uint32_t>(bracket_stack_ & 0x3Fu) << 3) |
                                  (in_angle_ ? 4u : 0u) |
                                  (in_quote_ ? 2u : 0u) |
                                  ((tag_depth_ > 0) ? 1u : 0u);
        out[7] = hash_combine(scope,
                              (static_cast<uint64_t>(nest_sig) << 16) |
                              (static_cast<uint64_t>(prev_byte2_) << 8) |
                              static_cast<uint64_t>(last_byte_));
    }

    inline uint8_t line_col_bucket() const noexcept {
        if (line_col_ == 0) return 0;
        if (line_col_ <= 4) return 1;
        if (line_col_ <= 12) return 2;
        if (line_col_ <= 24) return 3;
        if (line_col_ <= 48) return 4;
        if (line_col_ <= 80) return 5;
        if (line_col_ <= 120) return 6;
        return 7;
    }

private:
    uint64_t word0_ = 0;
    uint64_t word0_exact_ = 0;
    uint64_t word1_ = 0;
    uint64_t word2_ = 0;
    uint8_t word_len_ = 0;
    uint8_t gap_len_ = 0;
    uint8_t last_punct_ = 0;
    uint8_t last_byte_ = 0;
    uint8_t prev_byte2_ = 0;
    uint16_t line_col_ = 0;
    uint8_t cur_indent_ = 0;
    uint8_t prev_indent_ = 0;
    bool in_indent_ = true;

    std::array<uint64_t, 8> tag_stack_{};
    uint64_t tag_acc_ = 0;
    uint8_t tag_depth_ = 0;
    uint8_t tag_len_ = 0;
    uint16_t bracket_stack_ = 0;
    bool in_angle_ = false;
    bool reading_tag_ = false;
    bool is_close_tag_ = false;
    bool in_quote_ = false;

    size_t cur_line_start_ = 0;
    size_t prev_line_start_ = 0;
    size_t prev_line_len_ = 0;
    uint8_t line_match_len_ = 0;
    bool line_still_matching_ = false;
};

}  // namespace minbit
