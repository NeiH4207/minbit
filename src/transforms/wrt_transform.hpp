#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace minbit {

// Strictly Bijective Dynamic Per-Block Word Replacement Transform (WRT-lite).
//
// Designed specifically to synergize with MinBit's Bitwise Context Mixer + WordModel:
//   - Dynamically learns up to 64 Tier-1 (1-byte) + 7,500 Tier-2 (2-byte) frequent
//     lowercase ASCII words [a-z]{2..24} directly from each block (zero hardcoded dict).
//   - ASCII-safe high-byte codebook (ALL code bytes strictly in 0x80..0xFF):
//       * ASCII 0x00..0x7F (' ', '\n', '<', '>', '"', punctuation) are NEVER aliased by
//         code bytes, keeping WordModel's word boundaries, <tag> stack, indentation,
//         PrevLine column alignment, and byte_class() 100% intact!
//   - Zipf frequency-tiered Tier-2 layout: words are partitioned into 125-word frequency
//     tiers (sorted lexicographically within each tier for compact front-coding), giving
//     lead bytes 0xC0..0xFB a steep Zipf skew that Order-0/1/2 models exploit heavily.
//   - 100% lossless capitalization escapes (CAP_FIRST, CAP_ALL) and ESC_LITERAL guarantee
//     `inverse(forward(x)) == x` for ALL byte arrays.
//
// Code table (bytes 0x80..0xFF):
//   0x00..0x7F           : literal ASCII byte (zero overhead; preserves exact word/tag/line boundaries)
//   0x80 .. 0x80+n1-1    : dict1[b - 0x80] (adaptive Tier-1: up to 96 1-byte top-frequency words!)
//   0x80+n1 .. 0xFB      : dict2[(b - t2_base) * 125 + (next - 0x80)] (2-byte words; next in 0x80..0xFC)
//   0xFC                 : reserved
//   0xFD                 : ESC_TOGGLE_FIRST (toggles case of first letter of immediately following dict word)
//   0xFE                 : ESC_CAP_ALL      (uppercases all letters of immediately following dict word)
//   0xFF                 : ESC_LITERAL      (emit immediately following raw byte verbatim)
class WrtTransform {
public:
    static constexpr uint8_t WRT_VERSION = 1u;
    static constexpr size_t MIN_BLOCK_LEN = 4096u;
    static constexpr size_t MIN_WORD_LEN = 2u;
    static constexpr size_t MAX_WORD_LEN = 24u;
    static constexpr size_t TOTAL_CODE_BYTES = 124u;     // 0x80 .. 0xFB
    static constexpr size_t MAX_TIER1 = 96u;
    static constexpr size_t TIER2_TRAILS = 125u;         // 0x80 .. 0xFC (strictly >= 0x80!)
    static constexpr size_t MAX_TIER2 = TOTAL_CODE_BYTES * TIER2_TRAILS;

    static constexpr uint8_t T1_BASE       = 0x80u;
    static constexpr uint8_t T2_TRAIL_BASE = 0x80u;
    static constexpr uint8_t ESC_CAP_FIRST = 0xFDu;      // toggles first letter case
    static constexpr uint8_t ESC_CAP_ALL   = 0xFEu;
    static constexpr uint8_t ESC_LITERAL   = 0xFFu;

    // Fast O(1)-capped heuristic check to avoid wasting time on binary/image/dense-UTF8 blocks.
    static bool is_text_candidate(const uint8_t* data, size_t len) noexcept {
        if (len < MIN_BLOCK_LEN) return false;

        size_t ascii_print = 0;
        size_t high_bytes = 0;
        size_t alpha_bytes = 0;
        size_t sampled = 0;

        auto scan = [&](size_t start, size_t count) {
            const size_t end = std::min(len, start + count);
            for (size_t i = start; i < end; ++i) {
                const uint8_t b = data[i];
                if (b >= 0x80u) {
                    ++high_bytes;
                } else if ((b >= 32u && b <= 126u) || b == '\n' || b == '\r' || b == '\t') {
                    ++ascii_print;
                    if ((b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')) {
                        ++alpha_bytes;
                    }
                }
            }
            sampled += (end - start);
        };

        scan(0, 32768u);
        if (len > 65536u) {
            scan(len / 2u, 32768u);
        }
        if (sampled == 0) return false;
        return (ascii_print * 100u >= sampled * 88u) &&
               (high_bytes * 100u <= sampled * 5u) &&
               (alpha_bytes * 100u >= sampled * 35u);
    }

    // Attempt forward WRT-lite transform.
    // Returns true and populates `out` ONLY if WRT-lite achieves >= 12% net shrinkage
    // (including embedded dictionary header). Returns false if skipped.
    static bool forward(const uint8_t* data, size_t len, std::vector<uint8_t>& out) {
        if (!is_text_candidate(data, len)) return false;

        // 1. Count lowercase word frequencies AND per-case counts (lowercase / CapFirst / ALLCAPS)
        //    so proper nouns ("Mr", "London", "Pickwick") are stored in their majority case
        //    with ZERO escape bytes!
        struct WordStat {
            uint32_t cnt_lower = 0;
            uint32_t cnt_cap1 = 0;
            uint32_t cnt_all = 0;
            uint32_t total() const noexcept { return cnt_lower + cnt_cap1 + cnt_all; }
        };
        std::unordered_map<std::string, WordStat> freq;
        freq.reserve(16384u);

        std::string tmp;
        tmp.reserve(MAX_WORD_LEN);

        size_t i = 0;
        while (i < len) {
            if (is_alpha(data[i])) {
                const size_t start = i;
                while (i < len && is_alpha(data[i])) ++i;
                const size_t wlen = i - start;
                if (wlen >= MIN_WORD_LEN && wlen <= MAX_WORD_LEN) {
                    const uint8_t ckind = classify_case(data + start, wlen);
                    if (ckind != CASE_MIXED) {
                        tmp.resize(wlen);
                        for (size_t k = 0; k < wlen; ++k) {
                            tmp[k] = static_cast<char>(to_lower(data[start + k]));
                        }
                        auto& st = freq[tmp];
                        if (ckind == CASE_LOWER) ++st.cnt_lower;
                        else if (ckind == CASE_CAP_FIRST) ++st.cnt_cap1;
                        else ++st.cnt_all;
                    }
                }
            } else {
                ++i;
            }
        }

        if (freq.empty()) return false;

        // 2. Rank words using majority-case escape cost (0 escapes for majority form!)
        struct Cand {
            std::string word;      // stored in majority case (lowercase or CapFirst)
            std::string lower;     // lowercase key for lookup
            bool default_cap1;
            int64_t score_t1;
            int64_t score_t2;
            uint32_t total;
        };
        std::vector<Cand> cands;
        cands.reserve(freq.size());
        for (auto& kv : freq) {
            const int64_t wl = static_cast<int64_t>(kv.first.size());
            const auto& st = kv.second;
            const int64_t tot = static_cast<int64_t>(st.total());
            const bool def_cap1 = (st.cnt_cap1 > st.cnt_lower);
            const int64_t esc_cost = static_cast<int64_t>(
                (def_cap1 ? st.cnt_lower : st.cnt_cap1) + st.cnt_all);

            const int64_t s1 = tot * (wl - 1) - esc_cost - (wl + 2);
            const bool ok_t2 = (wl >= 3 && tot >= 10) || (wl >= 6 && tot >= 7);
            const int64_t s2 = ok_t2 ? (tot * (wl - 2) - esc_cost - (wl + 6)) : -1;

            if ((tot >= 12 && s1 > 24) || s2 > 24) {
                std::string canon = kv.first;
                if (def_cap1) {
                    canon[0] = static_cast<char>(canon[0] - 32);
                }
                cands.push_back({std::move(canon), kv.first, def_cap1, s1, s2, st.total()});
            }
        }
        if (cands.empty()) return false;

        // Pick top Tier-1 candidates by score_t1; dynamically balance n1 vs n2 lead budget!
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.score_t1 != b.score_t1) return a.score_t1 > b.score_t1;
            return a.lower < b.lower;
        });

        // Estimate how many Tier-2 lead bytes are needed so we give the rest to Tier-1 (up to 96)!
        size_t total_t2_eligible = 0;
        for (const auto& c : cands) {
            if (c.score_t2 > 24) ++total_t2_eligible;
        }
        const size_t min_t2_leads = std::min<size_t>(
            64u, (total_t2_eligible + TIER2_TRAILS - 1u) / TIER2_TRAILS);
        const size_t t1_cap = std::min<size_t>(
            MAX_TIER1,
            (TOTAL_CODE_BYTES > min_t2_leads) ? (TOTAL_CODE_BYTES - min_t2_leads) : 60u);

        std::vector<std::string> dict1;
        std::vector<std::pair<std::string, bool>> dict1_meta;
        dict1.reserve(t1_cap);
        dict1_meta.reserve(t1_cap);
        size_t next_idx = 0;
        while (next_idx < cands.size() && dict1.size() < t1_cap &&
               cands[next_idx].total >= 12u && cands[next_idx].score_t1 > 24) {
            dict1.push_back(cands[next_idx].word);
            dict1_meta.emplace_back(cands[next_idx].lower, cands[next_idx].default_cap1);
            ++next_idx;
        }

        const size_t t2_leads = TOTAL_CODE_BYTES - dict1.size();
        const size_t t2_cap = t2_leads * TIER2_TRAILS;

        std::vector<Cand> rem;
        rem.reserve(cands.size() - next_idx);
        for (size_t k = next_idx; k < cands.size(); ++k) {
            if (cands[k].score_t2 > 24) {
                rem.push_back(std::move(cands[k]));
            }
        }
        std::sort(rem.begin(), rem.end(), [](const Cand& a, const Cand& b) {
            if (a.total != b.total) return a.total > b.total;
            if (a.score_t2 != b.score_t2) return a.score_t2 > b.score_t2;
            return a.lower < b.lower;
        });
        if (rem.size() > t2_cap) {
            rem.resize(t2_cap);
        }

        // Sort lexicographically WITHIN each 125-word Zipf tier!
        for (size_t b = 0; b < rem.size(); b += TIER2_TRAILS) {
            const size_t e = std::min(rem.size(), b + TIER2_TRAILS);
            std::sort(rem.begin() + static_cast<std::ptrdiff_t>(b),
                      rem.begin() + static_cast<std::ptrdiff_t>(e),
                      [](const Cand& a, const Cand& b) { return a.word < b.word; });
        }

        std::vector<std::string> dict2;
        dict2.reserve(rem.size());
        for (const auto& c : rem) {
            dict2.push_back(c.word);
        }

        if (dict1.empty() && dict2.empty()) return false;

        // Lookup entry: bit 15 = tier2, bit 14 = default_cap1, bits [13:0] = index
        std::unordered_map<std::string_view, uint16_t> lut;
        lut.reserve((dict1.size() + dict2.size()) * 2u + 16u);
        for (size_t k = 0; k < dict1.size(); ++k) {
            const uint16_t flags = dict1_meta[k].second ? 0x4000u : 0u;
            lut.emplace(dict1_meta[k].first, static_cast<uint16_t>(flags | k));
        }
        for (size_t k = 0; k < rem.size(); ++k) {
            const uint16_t flags = 0x8000u | (rem[k].default_cap1 ? 0x4000u : 0u);
            lut.emplace(rem[k].lower, static_cast<uint16_t>(flags | k));
        }

        // 3. Serialize WRT header (8B: ver, n1, n2_lo, n2_hi, orig_len_le32)
        //    + Tier-1 dict + per-tier front-coded Tier-2 dict.
        out.clear();
        out.reserve(len * 3u / 4u + 1024u);
        out.push_back(WRT_VERSION);
        out.push_back(static_cast<uint8_t>(dict1.size()));
        out.push_back(static_cast<uint8_t>(dict2.size() & 0xFFu));
        out.push_back(static_cast<uint8_t>((dict2.size() >> 8) & 0xFFu));
        const uint32_t orig_len32 = static_cast<uint32_t>(len);
        out.push_back(static_cast<uint8_t>(orig_len32 & 0xFFu));
        out.push_back(static_cast<uint8_t>((orig_len32 >> 8) & 0xFFu));
        out.push_back(static_cast<uint8_t>((orig_len32 >> 16) & 0xFFu));
        out.push_back(static_cast<uint8_t>((orig_len32 >> 24) & 0xFFu));

        for (const auto& w : dict1) {
            out.push_back(static_cast<uint8_t>(w.size()));
            out.insert(out.end(), w.begin(), w.end());
        }
        std::string_view prev_w;
        for (size_t k = 0; k < dict2.size(); ++k) {
            const auto& w = dict2[k];
            size_t shared = 0;
            if ((k % TIER2_TRAILS) != 0u) {
                const size_t mlen = std::min(prev_w.size(), w.size());
                while (shared < mlen && prev_w[shared] == w[shared]) ++shared;
            }
            const size_t suff = w.size() - shared;
            out.push_back(static_cast<uint8_t>(shared));
            out.push_back(static_cast<uint8_t>(suff));
            out.insert(out.end(), w.begin() + static_cast<std::ptrdiff_t>(shared), w.end());
            prev_w = w;
        }

        // 4. Encode body strictly bijectively (leaving ALL ASCII 0x00..0x7F untouched!).
        const uint8_t t2_lead_base = static_cast<uint8_t>(T1_BASE + dict1.size());
        i = 0;
        while (i < len) {
            const uint8_t b = data[i];
            if (is_alpha(b)) {
                const size_t start = i;
                while (i < len && is_alpha(data[i])) ++i;
                const size_t wlen = i - start;
                if (wlen >= MIN_WORD_LEN && wlen <= MAX_WORD_LEN) {
                    const uint8_t ckind = classify_case(data + start, wlen);
                    if (ckind != CASE_MIXED) {
                        tmp.resize(wlen);
                        for (size_t k = 0; k < wlen; ++k) {
                            tmp[k] = static_cast<char>(to_lower(data[start + k]));
                        }
                        auto it = lut.find(tmp);
                        if (it != lut.end()) {
                            const uint16_t slot = it->second;
                            const bool def_cap1 = (slot & 0x4000u) != 0u;
                            if (ckind == CASE_CAP_ALL) {
                                out.push_back(ESC_CAP_ALL);
                            } else if ((ckind == CASE_CAP_FIRST) != def_cap1) {
                                out.push_back(ESC_CAP_FIRST);
                            }
                            const uint16_t idx = slot & 0x3FFFu;
                            if ((slot & 0x8000u) == 0u) {
                                out.push_back(static_cast<uint8_t>(T1_BASE + idx));
                            } else {
                                const uint8_t lead = static_cast<uint8_t>(t2_lead_base + (idx / TIER2_TRAILS));
                                const uint8_t trail = static_cast<uint8_t>(T2_TRAIL_BASE + (idx % TIER2_TRAILS));
                                out.push_back(lead);
                                out.push_back(trail);
                            }
                            continue;
                        }
                    }
                }
                out.insert(out.end(), data + start, data + i);
                continue;
            }
            if (b >= 0x80u) {
                out.push_back(ESC_LITERAL);
            }
            out.push_back(b);
            ++i;
        }

        // Only accept WRT-lite if it achieves at least 12% net shrinkage!
        if (out.size() * 100u > len * 88u) {
            out.clear();
            return false;
        }
        return true;
    }

    // Exact inverse transform with strict bounds & security validation.
    static void inverse(const uint8_t* src, size_t src_len,
                        size_t max_out_len, std::vector<uint8_t>& out) {
        if (src_len < 8u) {
            throw std::runtime_error("minbit: truncated WRT_LITE header");
        }
        if (src[0] != WRT_VERSION) {
            throw std::runtime_error("minbit: unsupported WRT_LITE version");
        }
        const size_t n1 = src[1];
        const size_t n2 = static_cast<size_t>(src[2]) | (static_cast<size_t>(src[3]) << 8);
        const size_t expected_raw_len =
            static_cast<size_t>(src[4]) |
            (static_cast<size_t>(src[5]) << 8) |
            (static_cast<size_t>(src[6]) << 16) |
            (static_cast<size_t>(src[7]) << 24);
        if (n1 > MAX_TIER1) {
            throw std::runtime_error("minbit: WRT_LITE tier-1 size out of bounds");
        }
        const size_t t2_leads = TOTAL_CODE_BYTES - n1;
        if (n2 > t2_leads * TIER2_TRAILS) {
            throw std::runtime_error("minbit: WRT_LITE tier-2 size out of bounds");
        }
        if (expected_raw_len > max_out_len) {
            throw std::runtime_error("minbit: WRT_LITE orig_len exceeds block limit (anti-bomb guard)");
        }

        auto check_dict_word = [](const std::string& w) {
            if (w.size() < MIN_WORD_LEN || w.size() > MAX_WORD_LEN) {
                throw std::runtime_error("minbit: corrupt WRT_LITE dictionary word length");
            }
            const char c0 = w[0];
            if (!((c0 >= 'a' && c0 <= 'z') || (c0 >= 'A' && c0 <= 'Z'))) {
                throw std::runtime_error("minbit: invalid first character in WRT_LITE dictionary");
            }
            for (size_t j = 1; j < w.size(); ++j) {
                if (w[j] < 'a' || w[j] > 'z') {
                    throw std::runtime_error("minbit: invalid character in WRT_LITE dictionary");
                }
            }
        };

        size_t pos = 8u;
        std::vector<std::string> dict1(n1);
        for (size_t k = 0; k < n1; ++k) {
            if (pos >= src_len) {
                throw std::runtime_error("minbit: truncated WRT_LITE tier-1 dictionary");
            }
            const size_t wl = src[pos++];
            if (wl < MIN_WORD_LEN || wl > MAX_WORD_LEN || pos + wl > src_len) {
                throw std::runtime_error("minbit: corrupt WRT_LITE tier-1 word length");
            }
            dict1[k].assign(reinterpret_cast<const char*>(src + pos), wl);
            check_dict_word(dict1[k]);
            pos += wl;
        }

        std::vector<std::string> dict2(n2);
        for (size_t k = 0; k < n2; ++k) {
            if (pos + 2u > src_len) {
                throw std::runtime_error("minbit: truncated WRT_LITE tier-2 dictionary");
            }
            const size_t shared = src[pos++];
            const size_t suff = src[pos++];
            if (((k % TIER2_TRAILS) == 0u && shared != 0) ||
                ((k % TIER2_TRAILS) != 0u && shared > dict2[k - 1u].size())) {
                throw std::runtime_error("minbit: corrupt WRT_LITE front-coding prefix");
            }
            const size_t wl = shared + suff;
            if (wl < MIN_WORD_LEN || wl > MAX_WORD_LEN || pos + suff > src_len) {
                throw std::runtime_error("minbit: corrupt WRT_LITE tier-2 word length");
            }
            std::string& w = dict2[k];
            w.reserve(wl);
            if (shared > 0) {
                w.append(dict2[k - 1u], 0, shared);
            }
            w.append(reinterpret_cast<const char*>(src + pos), suff);
            check_dict_word(w);
            pos += suff;
        }

        out.clear();
        out.reserve(expected_raw_len);

        auto emit_word = [&](const std::string& w, uint8_t cap_mode) {
            if (out.size() + w.size() > expected_raw_len) {
                throw std::runtime_error("minbit: WRT_LITE output overflow (corrupt stream)");
            }
            if (cap_mode == CASE_LOWER) {
                out.insert(out.end(), w.begin(), w.end());
            } else if (cap_mode == CASE_CAP_FIRST) {
                const uint8_t c0 = static_cast<uint8_t>(w[0]);
                const uint8_t toggled = (c0 >= 'a' && c0 <= 'z')
                                            ? static_cast<uint8_t>(c0 - 32u)
                                            : static_cast<uint8_t>(c0 + 32u);
                out.push_back(toggled);
                out.insert(out.end(), w.begin() + 1, w.end());
            } else {
                for (char c : w) {
                    const uint8_t u = static_cast<uint8_t>(c);
                    out.push_back((u >= 'a' && u <= 'z') ? static_cast<uint8_t>(u - 32u) : u);
                }
            }
        };

        const uint8_t t2_lead_base = static_cast<uint8_t>(T1_BASE + n1);
        uint8_t pending_cap = CASE_LOWER;
        while (pos < src_len) {
            const uint8_t b = src[pos++];
            if (b < 0x80u) {
                if (pending_cap != CASE_LOWER) {
                    throw std::runtime_error("minbit: dangling WRT_LITE case escape");
                }
                if (out.size() >= expected_raw_len) {
                    throw std::runtime_error("minbit: WRT_LITE output overflow (corrupt stream)");
                }
                out.push_back(b);
                continue;
            }
            if (b == ESC_LITERAL) {
                if (pending_cap != CASE_LOWER || pos >= src_len) {
                    throw std::runtime_error("minbit: corrupt WRT_LITE literal escape");
                }
                if (out.size() >= expected_raw_len) {
                    throw std::runtime_error("minbit: WRT_LITE output overflow (corrupt stream)");
                }
                out.push_back(src[pos++]);
                continue;
            }
            if (b == ESC_CAP_FIRST || b == ESC_CAP_ALL) {
                if (pending_cap != CASE_LOWER) {
                    throw std::runtime_error("minbit: duplicate WRT_LITE case escape");
                }
                pending_cap = (b == ESC_CAP_FIRST) ? CASE_CAP_FIRST : CASE_CAP_ALL;
                continue;
            }
            if (b >= T1_BASE && b < t2_lead_base) {
                const size_t idx = static_cast<size_t>(b - T1_BASE);
                emit_word(dict1[idx], pending_cap);
                pending_cap = CASE_LOWER;
                continue;
            }
            if (b >= t2_lead_base && b < T1_BASE + TOTAL_CODE_BYTES) {
                if (pos >= src_len) throw std::runtime_error("minbit: truncated WRT_LITE tier-2 token");
                const uint8_t tr = src[pos++];
                if (tr < T2_TRAIL_BASE || tr >= T2_TRAIL_BASE + TIER2_TRAILS) {
                    throw std::runtime_error("minbit: WRT_LITE tier-2 trail byte out of range");
                }
                const size_t idx = static_cast<size_t>(b - t2_lead_base) * TIER2_TRAILS +
                                   static_cast<size_t>(tr - T2_TRAIL_BASE);
                if (idx >= n2) throw std::runtime_error("minbit: WRT_LITE tier-2 index out of range");
                emit_word(dict2[idx], pending_cap);
                pending_cap = CASE_LOWER;
                continue;
            }
            throw std::runtime_error("minbit: invalid reserved WRT_LITE opcode");
        }

        if (pending_cap != CASE_LOWER || out.size() != expected_raw_len) {
            throw std::runtime_error("minbit: WRT_LITE restored length mismatch");
        }
    }

private:
    static constexpr uint8_t CASE_LOWER     = 0u;
    static constexpr uint8_t CASE_CAP_FIRST = 1u;
    static constexpr uint8_t CASE_CAP_ALL   = 2u;
    static constexpr uint8_t CASE_MIXED     = 3u;

    static inline bool is_alpha(uint8_t b) noexcept {
        return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z');
    }

    static inline bool is_upper(uint8_t b) noexcept {
        return b >= 'A' && b <= 'Z';
    }

    static inline uint8_t to_lower(uint8_t b) noexcept {
        return is_upper(b) ? static_cast<uint8_t>(b + 32u) : b;
    }

    static inline uint8_t classify_case(const uint8_t* w, size_t n) noexcept {
        bool first_up = is_upper(w[0]);
        bool any_up_rest = false;
        bool any_lo_rest = false;
        for (size_t k = 1; k < n; ++k) {
            if (is_upper(w[k])) any_up_rest = true;
            else any_lo_rest = true;
        }
        if (!first_up && !any_up_rest) return CASE_LOWER;
        if (first_up && !any_up_rest) return CASE_CAP_FIRST;
        if (first_up && !any_lo_rest) return CASE_CAP_ALL;
        return CASE_MIXED;
    }
};

}  // namespace minbit
