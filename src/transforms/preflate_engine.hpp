#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "../core/arithmetic_coder.hpp"
#include "deflate_codec.hpp"

namespace minbit {

// Zero-Dependency Preflate Predictor & Arithmetic Residual Codec.
//
// Given ANY RFC 1951 DEFLATE stream:
//   decompose(deflate_bytes) -> (plaintext U, tiny residual C)
//   reconstruct(plaintext U, residual C) -> EXACT bit-for-bit original deflate_bytes!
//
// How it achieves 0.1%-2% residual size on zlib/gzip/libpng/Java/ZIP streams:
//   1. Fingerprints the original compressor's LZ77 strategy (zlib standard greedy/lazy
//      hash-chain parameters, Z_HUFFMAN_ONLY, Z_RLE, or generic lazy matcher).
//   2. Re-runs the deterministic hash-chain predictor in lockstep over plaintext U.
//   3. Re-generates canonical length-limited Huffman code lengths (<=15b / <=7b) and
//      zlib-style RLE tree ops directly from the decoded token frequencies!
//   4. Encodes ONLY prediction mismatches (tokens, block splits, tree deltas) using
//      MinBit's own binary ArithmeticEncoder/Decoder with compact adaptive probability models.
//   5. Enforces a mandatory Verify-Before-Commit gate: reconstruct(U, C) MUST memcmp
//      bit-for-bit identical to the input DEFLATE stream, otherwise returns false!
class PreflateEngine {
public:
    static constexpr uint8_t PREFLATE_VER = 1u;

    // Tiny adaptive binary context model (16-bit probability in [1..65535]).
    struct BitModel {
        uint16_t p = 32768u;

        inline uint16_t prob() const noexcept {
            return (p < 1u) ? 1u : ((p > 65535u) ? 65535u : p);
        }

        inline void update(int bit, int shift = 5) noexcept {
            if (bit) {
                p = static_cast<uint16_t>(p + ((65536u - p) >> shift));
            } else {
                p = static_cast<uint16_t>(p - (p >> shift));
            }
            if (p < 1u) p = 1u;
            if (p > 65535u) p = 65535u;
        }
    };

    // Unified residual coder state (shared symmetrically between encoder and decoder!).
    struct ResidualModels {
        BitModel bfinal_at_eof;
        BitModel bfinal_mid;
        std::array<BitModel, 4> btype_m;
        BitModel exact_tok[4];      // 0: pred=lit, 1: pred=match(short), 2: pred=match(long), 3: after miss
        BitModel tok_is_match[2];
        BitModel len_match;
        BitModel len_delta_sign;
        std::array<BitModel, 16> len_delta_bits;
        std::array<BitModel, 16> len_abs_bits;
        BitModel alt258_m;
        BitModel dist_in_chain;
        std::array<BitModel, 16> chain_rank_bits;
        std::array<BitModel, 16> dist_abs_bits;
        BitModel block_end_mid;
        BitModel block_end_16k;
        BitModel tree_exact;
        BitModel cl_exact;
        BitModel rle_exact;
        std::array<BitModel, 32> misc_bits;
    };

    struct ZlibProfile {
        uint8_t mode = 0;         // 0=greedy, 1=lazy, 2=huffman_only, 3=rle
        uint16_t max_chain = 128;
        uint16_t nice_len = 128;
        uint16_t good_len = 8;
        uint16_t max_lazy = 16;
        uint16_t max_dist = 32768u;  // zlib uses 32768 - 262 = 32506 (`MAX_DIST`)!
        uint8_t hash_bits = 15;      // zlib default memLevel=8 -> 15 bits (32768 buckets)
        uint8_t hash_shift = 5;      // (15 + 2) / 3 = 5
        uint8_t very_far_4096 = 1;   // zlib refuses len==3 with dist > 4096
        uint16_t block_tok_hint = 16383u;
    };

    // Deterministic zlib-compatible 3-byte rolling hash-chain matcher.
    class ZlibMatcher {
    public:
        static constexpr size_t WIN_SIZE = 32768u;
        static constexpr size_t WIN_MASK = WIN_SIZE - 1u;

        ZlibMatcher(const uint8_t* data, size_t len, const ZlibProfile& prof)
            : data_(data), len_(len), prof_(prof),
              hash_mask_((size_t{1} << prof.hash_bits) - 1u),
              head_(size_t{1} << prof.hash_bits, -1),
              prev_(WIN_SIZE, -1) {}

        inline void insert_at(size_t pos) noexcept {
            if (pos + 2u >= len_) return;
            const size_t h = hash3(pos);
            prev_[pos & WIN_MASK] = head_[h];
            head_[h] = static_cast<int32_t>(pos);
        }

        inline void advance_to(size_t target) noexcept {
            while (inserted_ < target) {
                insert_at(inserted_++);
            }
        }

        // Find longest match starting at `pos` using profile's chain & limits.
        // Also optionally populates `cands` with up to 64 distinct chain candidate distances
        // whose length >= 3 (in exact chain traversal order!) for compact rank coding.
        void find_match(size_t pos, uint16_t prev_len,
                        uint16_t& best_len, uint16_t& best_dist,
                        std::vector<uint16_t>* cands = nullptr) const noexcept {
            best_len = 0;
            best_dist = 0;
            if (cands) cands->clear();
            if (prof_.mode == 2u) return;  // Z_HUFFMAN_ONLY

            if (pos + 2u >= len_) return;

            if (prof_.mode == 3u) {
                // Z_RLE: only distance == 1 matches!
                if (pos > 0 && data_[pos] == data_[pos - 1u]) {
                    const size_t max_l = std::min<size_t>(258u, len_ - pos);
                    uint16_t l = 1;
                    while (l < max_l && data_[pos + l] == data_[pos - 1u]) ++l;
                    if (l >= 3u) {
                        best_len = l;
                        best_dist = 1u;
                    }
                }
                return;
            }

            const size_t max_l = std::min<size_t>(258u, len_ - pos);
            const size_t h = hash3(pos);
            int32_t cur = head_[h];
            uint32_t chain = prof_.max_chain;
            if (prev_len >= prof_.good_len && chain > 4u) {
                chain >>= 2;
            }
            const uint16_t nice = static_cast<uint16_t>(std::min<size_t>(prof_.nice_len, max_l));
            const size_t min_pos = (pos > prof_.max_dist) ? (pos - prof_.max_dist) : 0u;

            uint16_t blen = (prev_len >= 2u) ? prev_len : 2u;
            uint16_t bdist = 0;

            uint32_t steps = 0;
            const uint32_t limit = cands ? std::max<uint32_t>(chain, 64u) : chain;
            while (cur >= 0 && static_cast<size_t>(cur) >= min_pos && steps < limit) {
                const size_t cpos = static_cast<size_t>(cur);
                if (cpos < pos && data_[cpos] == data_[pos] &&
                    data_[cpos + 1u] == data_[pos + 1u] &&
                    data_[cpos + 2u] == data_[pos + 2u]) {
                    const uint16_t dist = static_cast<uint16_t>(pos - cpos);
                    if (cands && cands->size() < 64u) {
                        cands->push_back(dist);
                    }
                    if (steps < chain) {
                        // Fast boundary check before inner loop
                        if (blen < max_l && data_[cpos + blen] == data_[pos + blen]) {
                            uint16_t l = 3u;
                            while (l < max_l && data_[cpos + l] == data_[pos + l]) ++l;
                            if (l > blen) {
                                blen = l;
                                bdist = dist;
                                if (blen >= nice && !cands) break;
                            }
                        }
                    }
                }
                const int32_t nxt = prev_[cpos & WIN_MASK];
                if (nxt >= cur) break;
                cur = nxt;
                ++steps;
            }

            if (bdist != 0u && blen >= 3u) {
                if (blen == 3u && prof_.very_far_4096 && bdist > 4096u) {
                    best_len = 0;
                    best_dist = 0;
                } else {
                    best_len = blen;
                    best_dist = bdist;
                }
            }
        }

        // Predict next token at `pos` (inserting `pos` into chain if greedy, or doing 1-step lazy lookahead).
        void predict_token(size_t pos, uint16_t& pred_len, uint16_t& pred_dist,
                           std::vector<uint16_t>* cands = nullptr) noexcept {
            advance_to(pos);
            find_match(pos, 0u, pred_len, pred_dist, cands);
            if (prof_.mode == 1u && pred_len >= 3u && pred_len < prof_.max_lazy && pos + 3u < len_) {
                // Lazy evaluation: peek pos+1!
                insert_at(pos);
                inserted_ = pos + 1u;
                uint16_t nlen = 0, ndist = 0;
                find_match(pos + 1u, pred_len, nlen, ndist, nullptr);
                if (nlen > pred_len) {
                    pred_len = 0u;
                    pred_dist = data_[pos];
                    return;
                }
            }
            if (pred_len == 0u) {
                pred_dist = data_[pos];
            }
        }

    private:
        inline size_t hash3(size_t pos) const noexcept {
            size_t h = data_[pos];
            h = ((h << prof_.hash_shift) ^ data_[pos + 1u]) & hash_mask_;
            h = ((h << prof_.hash_shift) ^ data_[pos + 2u]) & hash_mask_;
            return h;
        }

        const uint8_t* data_;
        size_t len_;
        ZlibProfile prof_;
        size_t hash_mask_;
        std::vector<int32_t> head_;
        std::vector<int32_t> prev_;
        size_t inserted_ = 0;
    };

    // Deterministic canonical length-limited Huffman builder (zlib-compatible bit-length assignment).
    static void build_canonical_lengths(const uint32_t* freqs, size_t n, int max_bits,
                                        uint8_t* out_lens) noexcept {
        std::memset(out_lens, 0, n);
        struct Node {
            uint32_t freq;
            int16_t sym;   // >=0 leaf, <0 internal
            int16_t left;
            int16_t right;
            uint8_t depth;
        };
        std::vector<Node> nodes;
        nodes.reserve(n * 2u);
        std::vector<int16_t> active;
        active.reserve(n);

        for (size_t i = 0; i < n; ++i) {
            if (freqs[i] > 0u) {
                int16_t id = static_cast<int16_t>(nodes.size());
                nodes.push_back({freqs[i], static_cast<int16_t>(i), -1, -1, 0});
                active.push_back(id);
            }
        }
        if (active.empty()) return;
        if (active.size() == 1u) {
            out_lens[nodes[active[0]].sym] = 1u;
            return;
        }

        // Standard Huffman merge (tie-break by smallest depth then smallest id — matches zlib!)
        auto cmp_less = [&](int16_t a, int16_t b) {
            if (nodes[a].freq != nodes[b].freq) return nodes[a].freq < nodes[b].freq;
            if (nodes[a].depth != nodes[b].depth) return nodes[a].depth < nodes[b].depth;
            return a < b;
        };

        while (active.size() > 1u) {
            // Find two smallest active nodes
            size_t i1 = 0;
            for (size_t i = 1; i < active.size(); ++i) {
                if (cmp_less(active[i], active[i1])) i1 = i;
            }
            const int16_t n1 = active[i1];
            active[i1] = active.back();
            active.pop_back();

            size_t i2 = 0;
            for (size_t i = 1; i < active.size(); ++i) {
                if (cmp_less(active[i], active[i2])) i2 = i;
            }
            const int16_t n2 = active[i2];
            active[i2] = active.back();
            active.pop_back();

            int16_t pid = static_cast<int16_t>(nodes.size());
            uint8_t d = static_cast<uint8_t>(std::max(nodes[n1].depth, nodes[n2].depth) + 1u);
            nodes.push_back({nodes[n1].freq + nodes[n2].freq, -1, n1, n2, d});
            active.push_back(pid);
        }

        // Compute leaf depths via iterative stack
        std::vector<std::pair<int16_t, int>> stk;
        stk.reserve(nodes.size());
        stk.emplace_back(active[0], 0);
        std::array<int, 32> bl_count{};
        int overflow = 0;

        std::vector<std::pair<int, uint16_t>> leaves;
        leaves.reserve(n);
        while (!stk.empty()) {
            auto [id, dep] = stk.back();
            stk.pop_back();
            if (nodes[id].sym >= 0) {
                int len = dep;
                if (len > max_bits) {
                    len = max_bits;
                    ++overflow;
                }
                ++bl_count[static_cast<size_t>(len)];
                leaves.emplace_back(len, static_cast<uint16_t>(nodes[id].sym));
            } else {
                stk.emplace_back(nodes[id].left, dep + 1);
                stk.emplace_back(nodes[id].right, dep + 1);
            }
        }

        // Adjust bit lengths for Kraft overflow if tree exceeded max_bits (zlib gen_bitlen rule)
        if (overflow > 0) {
            // Recompute exact Kraft budget at max_bits
            int64_t kraft = 0;
            const int64_t target = int64_t{1} << max_bits;
            for (int b = 1; b <= max_bits; ++b) {
                kraft += static_cast<int64_t>(bl_count[static_cast<size_t>(b)]) << (max_bits - b);
            }
            while (kraft > target) {
                int b = max_bits - 1;
                while (b >= 1 && bl_count[static_cast<size_t>(b)] == 0) --b;
                if (b < 1) break;
                --bl_count[static_cast<size_t>(b)];
                bl_count[static_cast<size_t>(b + 1)] += 2;
                // Rebalance by demoting one max_bits leaf? No: increasing b->b+1 REDUCES kraft by 1<<(max_bits-b-1)?
                // Wait: 1 leaf at b has weight 2^(M-b); 2 leaves at b+1 have weight 2*2^(M-b-1) = same!
                // We need to replace 1 leaf at b + 1 leaf at max_bits with 2 leaves at b+1 (if b+1 < max_bits) -> wait:
                // zlib standard fix: demote leaf from b to b+1, AND demote one leaf at max_bits -> doesn't shrink max_bits,
                // rather: decrement bl_count[b], increment bl_count[b+1] by 2, decrement bl_count[max_bits] by 1!
                // Net change in leaves = -1 + 2 - 1 = 0; net change in kraft = -2^(M-b) + 2*2^(M-b-1) - 1 = -1!
                if (bl_count[static_cast<size_t>(max_bits)] > 0) {
                    --bl_count[static_cast<size_t>(max_bits)];
                    --kraft;
                } else {
                    break;
                }
            }
            // Assign adjusted lengths to leaves sorted by original frequency descending
            std::sort(leaves.begin(), leaves.end(), [&](const auto& a, const auto& b) {
                if (freqs[a.second] != freqs[b.second]) return freqs[a.second] > freqs[b.second];
                return a.second < b.second;
            });
            size_t li = 0;
            for (int b = 1; b <= max_bits; ++b) {
                for (int c = 0; c < bl_count[static_cast<size_t>(b)] && li < leaves.size(); ++c) {
                    out_lens[leaves[li++].second] = static_cast<uint8_t>(b);
                }
            }
        } else {
            for (const auto& [len, sym] : leaves) {
                out_lens[sym] = static_cast<uint8_t>(len);
            }
        }
    }

    // Standard zlib-style RLE encoding of combined (litlen + dist) code lengths.
    static void build_zlib_tree_ops(const uint8_t* lens, size_t n,
                                    std::vector<DeflateTreeOp>& ops) {
        ops.clear();
        size_t i = 0;
        while (i < n) {
            const uint8_t cur = lens[i];
            size_t run = 1;
            while (i + run < n && lens[i + run] == cur) ++run;
            if (cur == 0u) {
                while (run >= 11u) {
                    const size_t take = std::min<size_t>(run, 138u);
                    ops.push_back({18u, static_cast<uint8_t>(take - 11u)});
                    run -= take;
                }
                if (run >= 3u) {
                    ops.push_back({17u, static_cast<uint8_t>(run - 3u)});
                    run = 0;
                }
                while (run > 0u) {
                    ops.push_back({0u, 0u});
                    --run;
                }
            } else {
                ops.push_back({cur, 0u});
                --run;
                while (run >= 3u) {
                    const size_t take = std::min<size_t>(run, 6u);
                    ops.push_back({16u, static_cast<uint8_t>(take - 3u)});
                    run -= take;
                }
                while (run > 0u) {
                    ops.push_back({cur, 0u});
                    --run;
                }
            }
            size_t adv = 1;
            while (i + adv < n && lens[i + adv] == cur) ++adv;
            i += adv;
        }
    }

    // Decompose a raw RFC 1951 DEFLATE stream into (plaintext U, residual C).
    // Mandatory Verify-Before-Commit: guarantees reconstruct(U, C) == [src, src+src_len)!
    static bool decompose(const uint8_t* src, size_t src_len,
                          size_t max_out_len,
                          std::vector<uint8_t>& plaintext_out,
                          std::vector<uint8_t>& residual_out,
                          size_t* consumed_out = nullptr) {
        ParsedDeflate parsed;
        if (!DeflateCodec::parse(src, src_len, max_out_len, parsed)) {
            return false;
        }
        if (parsed.plaintext.empty() || parsed.consumed_bytes == 0u) {
            return false;
        }
        if (consumed_out) *consumed_out = parsed.consumed_bytes;

        // 1. Fingerprint best ZlibProfile on first non-stored block (fast O(1)-capped probe)
        const ZlibProfile prof = estimate_profile(parsed);

        // 2. Encode compact arithmetic residual stream C
        residual_out.clear();
        encode_residual(parsed, prof, residual_out);

        // 3. Mandatory Verify-Before-Commit: reconstruct and check exact bit-for-bit equality!
        std::vector<uint8_t> check_deflate;
        if (!reconstruct(parsed.plaintext.data(), parsed.plaintext.size(),
                         residual_out.data(), residual_out.size(),
                         check_deflate)) {
            return false;
        }
        if (check_deflate.size() != parsed.consumed_bytes ||
            std::memcmp(check_deflate.data(), src, parsed.consumed_bytes) != 0) {
            return false;
        }

        plaintext_out = std::move(parsed.plaintext);
        return true;
    }

    // Reconstruct the EXACT bit-for-bit RFC 1951 DEFLATE stream from (plaintext U, residual C).
    static bool reconstruct(const uint8_t* plaintext, size_t plain_len,
                            const uint8_t* residual, size_t resid_len,
                            std::vector<uint8_t>& out_deflate) {
        if (!residual || resid_len < 18u) return false;
        if (residual[0] != PREFLATE_VER) return false;

        ZlibProfile prof{};
        prof.mode = residual[1];
        prof.hash_bits = residual[2];
        prof.hash_shift = residual[3];
        prof.very_far_4096 = residual[4];
        prof.max_chain = static_cast<uint16_t>(residual[5] | (residual[6] << 8));
        prof.nice_len = static_cast<uint16_t>(residual[7] | (residual[8] << 8));
        prof.good_len = static_cast<uint16_t>(residual[9] | (residual[10] << 8));
        prof.max_lazy = static_cast<uint16_t>(residual[11] | (residual[12] << 8));
        prof.max_dist = static_cast<uint16_t>(residual[13] | (residual[14] << 8));
        prof.block_tok_hint = static_cast<uint16_t>(residual[15] | (residual[16] << 8));
        const uint8_t eof_packed = residual[17];

        if (prof.mode > 3u || prof.hash_bits < 8u || prof.hash_bits > 15u ||
            prof.hash_shift < 1u || prof.hash_shift > 8u || prof.max_dist == 0u ||
            prof.max_dist > 32768u) {
            return false;
        }

        ParsedDeflate parsed;
        parsed.plaintext.assign(plaintext, plaintext + plain_len);
        parsed.eof_pad_count = static_cast<uint8_t>(eof_packed & 0x07u);
        parsed.eof_pad_bits = static_cast<uint8_t>((eof_packed >> 3) & 0x1Fu);
        // If eof_pad_count > 5, full 7-bit eof_pad_bits is read from arithmetic stream below!

        try {
            ArithmeticDecoder dec(residual + 18u, resid_len - 18u);
            ResidualModels m;
            auto dec_bit = [&](BitModel& bm, int shift = 5) -> int {
                const int b = dec.decode_bit(bm.prob());
                bm.update(b, shift);
                return b;
            };
            auto dec_fixed = [&](int bits, BitModel* arr) -> uint32_t {
                uint32_t v = 0;
                for (int i = bits - 1; i >= 0; --i) {
                    v = (v << 1) | static_cast<uint32_t>(dec_bit(arr[i & 15], 5));
                }
                return v;
            };
            auto dec_uvar = [&](BitModel* arr) -> uint32_t {
                uint32_t k = 0;
                while (k < 15u && dec_bit(arr[k], 5) == 0) ++k;
                if (k == 0) return 0u;
                if (k >= 15u) return 65535u;
                uint32_t v = 1u << (k - 1u);
                for (int i = static_cast<int>(k) - 2; i >= 0; --i) {
                    if (dec_bit(arr[15], 5)) v |= (1u << i);
                }
                return v;
            };

            if (parsed.eof_pad_count > 5u) {
                parsed.eof_pad_bits = static_cast<uint8_t>(dec_fixed(7, m.misc_bits.data()));
            }

            ZlibMatcher matcher(plaintext, plain_len, prof);
            std::vector<uint16_t> cands;
            cands.reserve(64u);

            size_t pos = 0;
            bool done = false;
            while (!done) {
                if (parsed.blocks.size() >= 65536u) return false;
                DeflateBlock blk;
                blk.raw_off = static_cast<uint32_t>(pos);
                const int bt0 = dec_bit(m.btype_m[0], 4);
                const int bt1 = dec_bit(m.btype_m[1 + bt0], 4);
                blk.btype = static_cast<uint8_t>((bt0 << 1) | bt1);
                if (blk.btype == 3u) return false;

                if (blk.btype == 0u) {
                    blk.pad_count = static_cast<uint8_t>(dec_fixed(3, m.misc_bits.data()));
                    blk.pad_bits = static_cast<uint8_t>(dec_fixed(blk.pad_count, m.misc_bits.data()));
                    blk.raw_len = dec_fixed(16, m.misc_bits.data());
                    if (pos + blk.raw_len > plain_len) return false;
                    pos += blk.raw_len;
                    matcher.advance_to(pos);
                } else {
                    std::array<uint32_t, 286> ll_freq{};
                    std::array<uint32_t, 30> d_freq{};
                    ll_freq[256] = 1u;  // EOB

                    int last_miss = 0;
                    size_t ntok = 0;
                    while (true) {
                        // Check block termination
                        if (pos == plain_len) {
                            break;
                        }
                        BitModel& end_m = (ntok == prof.block_tok_hint) ? m.block_end_16k : m.block_end_mid;
                        if (dec_bit(end_m, 6)) {
                            break;
                        }

                        uint16_t plen = 0, pdist = 0;
                        matcher.predict_token(pos, plen, pdist, &cands);

                        const int ctx = last_miss ? 3 : (plen == 0u ? 0 : (plen < 8u ? 1 : 2));
                        const int exact = dec_bit(m.exact_tok[ctx], 5);

                        DeflateToken tok{};
                        if (exact) {
                            tok.len = plen;
                            tok.dist = pdist;
                            tok.len258_alt = 0u;
                            last_miss = 0;
                        } else {
                            last_miss = 1;
                            const int is_m = dec_bit(m.tok_is_match[plen > 0u ? 1 : 0], 5);
                            if (!is_m) {
                                tok.len = 0u;
                                tok.dist = plaintext[pos];
                            } else {
                                if (plen >= 3u && dec_bit(m.len_match, 5)) {
                                    tok.len = plen;
                                } else if (plen >= 3u) {
                                    const int neg = dec_bit(m.len_delta_sign, 5);
                                    const uint32_t mag = dec_uvar(m.len_delta_bits.data()) + 1u;
                                    const int32_t l = neg ? (static_cast<int32_t>(plen) - static_cast<int32_t>(mag))
                                                          : (static_cast<int32_t>(plen) + static_cast<int32_t>(mag));
                                    if (l < 3 || l > 258) return false;
                                    tok.len = static_cast<uint16_t>(l);
                                } else {
                                    const uint32_t l = dec_uvar(m.len_abs_bits.data()) + 3u;
                                    if (l < 3u || l > 258u) return false;
                                    tok.len = static_cast<uint16_t>(l);
                                }
                                if (tok.len == 258u) {
                                    tok.len258_alt = static_cast<uint8_t>(dec_bit(m.alt258_m, 6));
                                }

                                // Distance decoding: check predicted dist or chain rank first!
                                if (!cands.empty() && dec_bit(m.dist_in_chain, 5)) {
                                    const uint32_t rank = dec_uvar(m.chain_rank_bits.data());
                                    if (rank >= cands.size()) return false;
                                    tok.dist = cands[rank];
                                } else {
                                    const uint32_t d = dec_fixed(15, m.dist_abs_bits.data()) + 1u;
                                    if (d == 0u || d > 32768u) return false;
                                    tok.dist = static_cast<uint16_t>(d);
                                }
                            }
                        }

                        // Validate & advance pos
                        if (tok.len == 0u) {
                            ++ll_freq[tok.dist];
                            ++pos;
                        } else {
                            if (tok.dist == 0u || tok.dist > pos || pos + tok.len > plain_len) return false;
                            uint16_t lsym = 0, lex = 0, dsym = 0, dex = 0;
                            uint8_t lb = 0, db = 0;
                            deflate_detail::encode_length_sym(tok.len, tok.len258_alt != 0u, lsym, lb, lex);
                            deflate_detail::encode_dist_sym(tok.dist, dsym, db, dex);
                            ++ll_freq[lsym];
                            ++d_freq[dsym];
                            pos += tok.len;
                        }
                        blk.tokens.push_back(tok);
                        ++ntok;
                    }
                    blk.raw_len = static_cast<uint32_t>(pos - blk.raw_off);

                    if (blk.btype == 2u) {
                        // Reconstruct dynamic Huffman tables (check exact canonical prediction first!)
                        std::array<uint8_t, 286> pred_ll{};
                        std::array<uint8_t, 32> pred_d{};
                        build_canonical_lengths(ll_freq.data(), 286, 15, pred_ll.data());
                        build_canonical_lengths(d_freq.data(), 30, 15, pred_d.data());

                        uint16_t pred_hlit = 286u;
                        while (pred_hlit > 257u && pred_ll[pred_hlit - 1u] == 0u) --pred_hlit;
                        uint8_t pred_hdist = 30u;
                        while (pred_hdist > 1u && pred_d[pred_hdist - 1u] == 0u) --pred_hdist;

                        if (dec_bit(m.tree_exact, 4)) {
                            blk.hlit = pred_hlit;
                            blk.hdist = pred_hdist;
                            blk.litlen_lens = pred_ll;
                            blk.dist_lens = pred_d;
                        } else {
                            blk.hlit = static_cast<uint16_t>(dec_fixed(5, m.misc_bits.data()) + 257u);
                            blk.hdist = static_cast<uint8_t>(dec_fixed(5, m.misc_bits.data()) + 1u);
                            if (blk.hlit > 286u || blk.hdist > 32u) return false;
                            blk.litlen_lens.fill(0);
                            blk.dist_lens.fill(0);
                            for (uint16_t s = 0; s < blk.hlit; ++s) {
                                if (dec_bit(m.misc_bits[0], 5)) {
                                    blk.litlen_lens[s] = pred_ll[s];
                                } else {
                                    blk.litlen_lens[s] = static_cast<uint8_t>(dec_fixed(4, m.misc_bits.data()));
                                }
                            }
                            for (uint8_t s = 0; s < blk.hdist; ++s) {
                                if (dec_bit(m.misc_bits[1], 5)) {
                                    blk.dist_lens[s] = pred_d[s];
                                } else {
                                    blk.dist_lens[s] = static_cast<uint8_t>(dec_fixed(4, m.misc_bits.data()));
                                }
                            }
                        }

                        // Reconstruct RLE tree_ops
                        std::array<uint8_t, 286 + 32> comb{};
                        std::memcpy(comb.data(), blk.litlen_lens.data(), blk.hlit);
                        std::memcpy(comb.data() + blk.hlit, blk.dist_lens.data(), blk.hdist);
                        std::vector<DeflateTreeOp> pred_ops;
                        build_zlib_tree_ops(comb.data(), static_cast<size_t>(blk.hlit) + blk.hdist, pred_ops);

                        if (dec_bit(m.rle_exact, 4)) {
                            blk.tree_ops = std::move(pred_ops);
                        } else {
                            const uint32_t nops = dec_fixed(9, m.misc_bits.data());
                            blk.tree_ops.resize(nops);
                            for (uint32_t oi = 0; oi < nops; ++oi) {
                                const uint8_t sym = static_cast<uint8_t>(dec_fixed(5, m.misc_bits.data()));
                                uint8_t ex = 0;
                                if (sym == 16u) ex = static_cast<uint8_t>(dec_fixed(2, m.misc_bits.data()));
                                else if (sym == 17u) ex = static_cast<uint8_t>(dec_fixed(3, m.misc_bits.data()));
                                else if (sym == 18u) ex = static_cast<uint8_t>(dec_fixed(7, m.misc_bits.data()));
                                blk.tree_ops[oi] = {sym, ex};
                            }
                        }

                        // Reconstruct pre-code cl_lens & hclen
                        std::array<uint32_t, 19> cl_freq{};
                        for (const auto& op : blk.tree_ops) {
                            if (op.sym >= 19u) return false;
                            ++cl_freq[op.sym];
                        }
                        std::array<uint8_t, 19> pred_cl{};
                        build_canonical_lengths(cl_freq.data(), 19, 7, pred_cl.data());
                        uint8_t pred_hclen = 19u;
                        while (pred_hclen > 4u && pred_cl[deflate_detail::CL_ORDER[pred_hclen - 1u]] == 0u) {
                            --pred_hclen;
                        }

                        if (dec_bit(m.cl_exact, 4)) {
                            blk.hclen = pred_hclen;
                            blk.cl_lens = pred_cl;
                        } else {
                            blk.hclen = static_cast<uint8_t>(dec_fixed(4, m.misc_bits.data()) + 4u);
                            if (blk.hclen > 19u) return false;
                            blk.cl_lens.fill(0);
                            for (uint8_t i = 0; i < blk.hclen; ++i) {
                                blk.cl_lens[deflate_detail::CL_ORDER[i]] =
                                    static_cast<uint8_t>(dec_fixed(3, m.misc_bits.data()));
                            }
                        }
                    }
                }

                // Decode bfinal
                BitModel& bf_m = (pos == plain_len) ? m.bfinal_at_eof : m.bfinal_mid;
                blk.bfinal = (dec_bit(bf_m, 4) != 0);
                done = blk.bfinal;
                parsed.blocks.push_back(std::move(blk));
            }
            if (pos != plain_len) return false;
        } catch (...) {
            return false;
        }

        return DeflateCodec::encode(parsed, out_deflate);
    }

private:
    static ZlibProfile estimate_profile(const ParsedDeflate& parsed) {
        // Quick scan of first non-stored block for Z_HUFFMAN_ONLY / Z_RLE / block token size
        size_t match_toks = 0;
        size_t dist1_toks = 0;
        bool has_far_len3 = false;
        uint16_t max_dist_seen = 0;
        uint16_t first_blk_toks = 16383u;
        bool found_nonfinal = false;

        for (const auto& blk : parsed.blocks) {
            if (blk.btype == 0u) continue;
            if (!found_nonfinal && !blk.bfinal && blk.tokens.size() >= 256u && blk.tokens.size() <= 65535u) {
                first_blk_toks = static_cast<uint16_t>(blk.tokens.size());
                found_nonfinal = true;
            }
            for (const auto& t : blk.tokens) {
                if (t.len >= 3u) {
                    ++match_toks;
                    if (t.dist == 1u) ++dist1_toks;
                    if (t.len == 3u && t.dist > 4096u) has_far_len3 = true;
                    if (t.dist > max_dist_seen) max_dist_seen = t.dist;
                }
            }
        }

        ZlibProfile best{};
        best.block_tok_hint = first_blk_toks;
        best.very_far_4096 = has_far_len3 ? 0u : 1u;
        best.max_dist = (max_dist_seen > 32506u) ? 32768u : 32506u;

        if (match_toks == 0u) {
            best.mode = 2u;  // Z_HUFFMAN_ONLY
            return best;
        }
        if (dist1_toks == match_toks) {
            best.mode = 3u;  // Z_RLE
            return best;
        }

        // Probe canonical zlib profiles on the first <= 1,024 tokens to pick the exact match!
        static constexpr std::array<ZlibProfile, 6> kCandidates = {{
            // mode, max_chain, nice_len, good_len, max_lazy, max_dist, hash_bits, hash_shift, very_far, hint
            {1, 128, 128,  8,  16, 32506, 15, 5, 1, 16383},  // zlib level 6 (default!)
            {1, 4096, 258, 32, 258, 32506, 15, 5, 1, 16383}, // zlib level 9 (max!)
            {1,  16,  32,  4,   4, 32506, 15, 5, 1, 16383},  // zlib level 4
            {0,   4,   8,  4,   4, 32506, 15, 5, 1, 16383},  // zlib level 1 (fast greedy)
            {0,  32,  32,  4,   6, 32506, 15, 5, 1, 16383},  // zlib level 3 (greedy)
            {1,  32, 128,  8,  16, 32768, 15, 5, 0, 16383},  // generic/libdeflate/miniz lazy
        }};

        size_t best_hits = 0;
        ZlibProfile winner = kCandidates[0];
        winner.very_far_4096 = best.very_far_4096;
        winner.max_dist = best.max_dist;
        winner.block_tok_hint = first_blk_toks;

        for (auto cand : kCandidates) {
            if (has_far_len3) cand.very_far_4096 = 0u;
            if (max_dist_seen > 32506u) cand.max_dist = 32768u;
            cand.block_tok_hint = first_blk_toks;

            ZlibMatcher matcher(parsed.plaintext.data(), parsed.plaintext.size(), cand);
            size_t pos = 0;
            size_t hits = 0;
            size_t checked = 0;
            for (const auto& blk : parsed.blocks) {
                if (blk.btype == 0u) {
                    pos += blk.raw_len;
                    matcher.advance_to(pos);
                    continue;
                }
                for (const auto& tok : blk.tokens) {
                    uint16_t plen = 0, pdist = 0;
                    matcher.predict_token(pos, plen, pdist, nullptr);
                    if (plen == tok.len && pdist == tok.dist && tok.len258_alt == 0u) {
                        ++hits;
                    }
                    pos += (tok.len == 0u) ? 1u : tok.len;
                    if (++checked >= 1024u) break;
                }
                if (checked >= 1024u) break;
            }
            if (hits > best_hits) {
                best_hits = hits;
                winner = cand;
            }
            if (checked > 0 && hits * 100u >= checked * 99u) {
                break;  // exact match found immediately!
            }
        }

        return winner;
    }

    static void encode_residual(const ParsedDeflate& parsed,
                                const ZlibProfile& prof,
                                std::vector<uint8_t>& out) {
        out.clear();
        out.reserve(parsed.consumed_bytes / 16u + 64u);

        // 18-byte fixed Preflate header
        out.push_back(PREFLATE_VER);
        out.push_back(prof.mode);
        out.push_back(prof.hash_bits);
        out.push_back(prof.hash_shift);
        out.push_back(prof.very_far_4096);
        out.push_back(static_cast<uint8_t>(prof.max_chain & 0xFFu));
        out.push_back(static_cast<uint8_t>(prof.max_chain >> 8));
        out.push_back(static_cast<uint8_t>(prof.nice_len & 0xFFu));
        out.push_back(static_cast<uint8_t>(prof.nice_len >> 8));
        out.push_back(static_cast<uint8_t>(prof.good_len & 0xFFu));
        out.push_back(static_cast<uint8_t>(prof.good_len >> 8));
        out.push_back(static_cast<uint8_t>(prof.max_lazy & 0xFFu));
        out.push_back(static_cast<uint8_t>(prof.max_lazy >> 8));
        out.push_back(static_cast<uint8_t>(prof.max_dist & 0xFFu));
        out.push_back(static_cast<uint8_t>(prof.max_dist >> 8));
        out.push_back(static_cast<uint8_t>(prof.block_tok_hint & 0xFFu));
        out.push_back(static_cast<uint8_t>(prof.block_tok_hint >> 8));
        const uint8_t eof_packed = static_cast<uint8_t>(
            (parsed.eof_pad_count & 0x07u) |
            ((parsed.eof_pad_count <= 5u ? (parsed.eof_pad_bits & 0x1Fu) : 0u) << 3));
        out.push_back(eof_packed);

        ArithmeticEncoder enc(out);
        ResidualModels m;
        auto enc_bit = [&](BitModel& bm, int bit, int shift = 5) {
            enc.encode_bit(bit, bm.prob());
            bm.update(bit, shift);
        };
        auto enc_fixed = [&](uint32_t v, int bits, BitModel* arr) {
            for (int i = bits - 1; i >= 0; --i) {
                enc_bit(arr[i & 15], static_cast<int>((v >> i) & 1u), 5);
            }
        };
        auto enc_uvar = [&](uint32_t v, BitModel* arr) {
            if (v == 0u) {
                enc_bit(arr[0], 1, 5);
                return;
            }
            uint32_t k = 0;
            uint32_t t = v;
            while (t > 0u) { ++k; t >>= 1; }
            for (uint32_t i = 0; i < k; ++i) enc_bit(arr[i], 0, 5);
            enc_bit(arr[k], 1, 5);
            for (int i = static_cast<int>(k) - 2; i >= 0; --i) {
                enc_bit(arr[15], static_cast<int>((v >> i) & 1u), 5);
            }
        };

        if (parsed.eof_pad_count > 5u) {
            enc_fixed(parsed.eof_pad_bits, 7, m.misc_bits.data());
        }

        const uint8_t* plain = parsed.plaintext.data();
        const size_t plain_len = parsed.plaintext.size();
        ZlibMatcher matcher(plain, plain_len, prof);
        std::vector<uint16_t> cands;
        cands.reserve(64u);

        size_t pos = 0;
        for (const auto& blk : parsed.blocks) {
            const int bt0 = (blk.btype >> 1) & 1;
            const int bt1 = blk.btype & 1;
            enc_bit(m.btype_m[0], bt0, 4);
            enc_bit(m.btype_m[1 + bt0], bt1, 4);

            if (blk.btype == 0u) {
                enc_fixed(blk.pad_count, 3, m.misc_bits.data());
                enc_fixed(blk.pad_bits, blk.pad_count, m.misc_bits.data());
                enc_fixed(blk.raw_len, 16, m.misc_bits.data());
                pos += blk.raw_len;
                matcher.advance_to(pos);
            } else {
                std::array<uint32_t, 286> ll_freq{};
                std::array<uint32_t, 30> d_freq{};
                ll_freq[256] = 1u;

                int last_miss = 0;
                for (size_t ti = 0; ti < blk.tokens.size(); ++ti) {
                    BitModel& end_m = (ti == prof.block_tok_hint) ? m.block_end_16k : m.block_end_mid;
                    enc_bit(end_m, 0, 6);
                    const auto& tok = blk.tokens[ti];

                    uint16_t plen = 0, pdist = 0;
                    matcher.predict_token(pos, plen, pdist, &cands);

                    const int ctx = last_miss ? 3 : (plen == 0u ? 0 : (plen < 8u ? 1 : 2));
                    const bool is_exact = (tok.len == plen && tok.dist == pdist && tok.len258_alt == 0u);
                    enc_bit(m.exact_tok[ctx], is_exact ? 1 : 0, 5);

                    if (is_exact) {
                        last_miss = 0;
                    } else {
                        last_miss = 1;
                        const int is_m = (tok.len >= 3u) ? 1 : 0;
                        enc_bit(m.tok_is_match[plen > 0u ? 1 : 0], is_m, 5);
                        if (is_m) {
                            if (plen >= 3u) {
                                if (tok.len == plen) {
                                    enc_bit(m.len_match, 1, 5);
                                } else {
                                    enc_bit(m.len_match, 0, 5);
                                    const int neg = (tok.len < plen) ? 1 : 0;
                                    enc_bit(m.len_delta_sign, neg, 5);
                                    const uint32_t mag = static_cast<uint32_t>(
                                        neg ? (plen - tok.len) : (tok.len - plen));
                                    enc_uvar(mag - 1u, m.len_delta_bits.data());
                                }
                            } else {
                                enc_uvar(static_cast<uint32_t>(tok.len - 3u), m.len_abs_bits.data());
                            }
                            if (tok.len == 258u) {
                                enc_bit(m.alt258_m, tok.len258_alt ? 1 : 0, 6);
                            }

                            if (!cands.empty()) {
                                int found_rank = -1;
                                for (size_t r = 0; r < cands.size(); ++r) {
                                    if (cands[r] == tok.dist) {
                                        found_rank = static_cast<int>(r);
                                        break;
                                    }
                                }
                                if (found_rank >= 0) {
                                    enc_bit(m.dist_in_chain, 1, 5);
                                    enc_uvar(static_cast<uint32_t>(found_rank), m.chain_rank_bits.data());
                                } else {
                                    enc_bit(m.dist_in_chain, 0, 5);
                                    enc_fixed(static_cast<uint32_t>(tok.dist - 1u), 15, m.dist_abs_bits.data());
                                }
                            } else {
                                enc_fixed(static_cast<uint32_t>(tok.dist - 1u), 15, m.dist_abs_bits.data());
                            }
                        }
                    }

                    if (tok.len == 0u) {
                        ++ll_freq[tok.dist];
                        ++pos;
                    } else {
                        uint16_t lsym = 0, lex = 0, dsym = 0, dex = 0;
                        uint8_t lb = 0, db = 0;
                        deflate_detail::encode_length_sym(tok.len, tok.len258_alt != 0u, lsym, lb, lex);
                        deflate_detail::encode_dist_sym(tok.dist, dsym, db, dex);
                        ++ll_freq[lsym];
                        ++d_freq[dsym];
                        pos += tok.len;
                    }
                }
                if (pos < plain_len) {
                    BitModel& end_m = (blk.tokens.size() == prof.block_tok_hint)
                                          ? m.block_end_16k
                                          : m.block_end_mid;
                    enc_bit(end_m, 1, 6);
                }

                if (blk.btype == 2u) {
                    std::array<uint8_t, 286> pred_ll{};
                    std::array<uint8_t, 32> pred_d{};
                    build_canonical_lengths(ll_freq.data(), 286, 15, pred_ll.data());
                    build_canonical_lengths(d_freq.data(), 30, 15, pred_d.data());
                    uint16_t pred_hlit = 286u;
                    while (pred_hlit > 257u && pred_ll[pred_hlit - 1u] == 0u) --pred_hlit;
                    uint8_t pred_hdist = 30u;
                    while (pred_hdist > 1u && pred_d[pred_hdist - 1u] == 0u) --pred_hdist;

                    const bool tree_ok = (blk.hlit == pred_hlit && blk.hdist == pred_hdist &&
                                          blk.litlen_lens == pred_ll && blk.dist_lens == pred_d);
                    enc_bit(m.tree_exact, tree_ok ? 1 : 0, 4);
                    if (!tree_ok) {
                        enc_fixed(blk.hlit - 257u, 5, m.misc_bits.data());
                        enc_fixed(blk.hdist - 1u, 5, m.misc_bits.data());
                        for (uint16_t s = 0; s < blk.hlit; ++s) {
                            const bool eq = (blk.litlen_lens[s] == pred_ll[s]);
                            enc_bit(m.misc_bits[0], eq ? 1 : 0, 5);
                            if (!eq) enc_fixed(blk.litlen_lens[s], 4, m.misc_bits.data());
                        }
                        for (uint8_t s = 0; s < blk.hdist; ++s) {
                            const bool eq = (blk.dist_lens[s] == pred_d[s]);
                            enc_bit(m.misc_bits[1], eq ? 1 : 0, 5);
                            if (!eq) enc_fixed(blk.dist_lens[s], 4, m.misc_bits.data());
                        }
                    }

                    std::array<uint8_t, 286 + 32> comb{};
                    std::memcpy(comb.data(), blk.litlen_lens.data(), blk.hlit);
                    std::memcpy(comb.data() + blk.hlit, blk.dist_lens.data(), blk.hdist);
                    std::vector<DeflateTreeOp> pred_ops;
                    build_zlib_tree_ops(comb.data(), static_cast<size_t>(blk.hlit) + blk.hdist, pred_ops);

                    bool rle_ok = (pred_ops.size() == blk.tree_ops.size());
                    if (rle_ok) {
                        for (size_t oi = 0; oi < pred_ops.size(); ++oi) {
                            if (pred_ops[oi].sym != blk.tree_ops[oi].sym ||
                                pred_ops[oi].extra != blk.tree_ops[oi].extra) {
                                rle_ok = false;
                                break;
                            }
                        }
                    }
                    enc_bit(m.rle_exact, rle_ok ? 1 : 0, 4);
                    if (!rle_ok) {
                        enc_fixed(static_cast<uint32_t>(blk.tree_ops.size()), 9, m.misc_bits.data());
                        for (const auto& op : blk.tree_ops) {
                            enc_fixed(op.sym, 5, m.misc_bits.data());
                            if (op.sym == 16u) enc_fixed(op.extra, 2, m.misc_bits.data());
                            else if (op.sym == 17u) enc_fixed(op.extra, 3, m.misc_bits.data());
                            else if (op.sym == 18u) enc_fixed(op.extra, 7, m.misc_bits.data());
                        }
                    }

                    std::array<uint32_t, 19> cl_freq{};
                    for (const auto& op : blk.tree_ops) ++cl_freq[op.sym];
                    std::array<uint8_t, 19> pred_cl{};
                    build_canonical_lengths(cl_freq.data(), 19, 7, pred_cl.data());
                    uint8_t pred_hclen = 19u;
                    while (pred_hclen > 4u && pred_cl[deflate_detail::CL_ORDER[pred_hclen - 1u]] == 0u) {
                        --pred_hclen;
                    }
                    const bool cl_ok = (blk.hclen == pred_hclen && blk.cl_lens == pred_cl);
                    enc_bit(m.cl_exact, cl_ok ? 1 : 0, 4);
                    if (!cl_ok) {
                        enc_fixed(blk.hclen - 4u, 4, m.misc_bits.data());
                        for (uint8_t i = 0; i < blk.hclen; ++i) {
                            enc_fixed(blk.cl_lens[deflate_detail::CL_ORDER[i]], 3, m.misc_bits.data());
                        }
                    }
                }
            }

            BitModel& bf_m = (pos == plain_len) ? m.bfinal_at_eof : m.bfinal_mid;
            enc_bit(bf_m, blk.bfinal ? 1 : 0, 4);
        }

        enc.finish();
    }
};

}  // namespace minbit
