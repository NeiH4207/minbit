#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace minbit {

// Zero-dependency Exact RFC 1951 DEFLATE Bitstream Parser & Bit-Exact Re-Encoder.
//
// Captures EVERY bit-level detail of any valid RFC 1951 stream (Stored, Fixed Huffman,
// Dynamic Huffman, exact RLE code-length tree operations, length-258 alternate symbol 284+31,
// stored-block padding bits, and final-byte trailing bits) so that:
//   DeflateCodec::encode(DeflateCodec::parse(stream)) == stream (100% bit-for-bit identical!)
// for streams created by ANY encoder (zlib, libdeflate, zopfli, miniz, Go, Java, Chromium, 7-Zip).
namespace deflate_detail {

static constexpr uint16_t LEN_BASE[29] = {
    3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258
};
static constexpr uint8_t LEN_EXTRA[29] = {
    0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4,
    5, 5, 5, 5, 0
};
static constexpr uint16_t DIST_BASE[30] = {
    1, 2, 3, 4, 5, 7, 9, 13,
    17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073,
    4097, 6145, 8193, 12289, 16385, 24577
};
static constexpr uint8_t DIST_EXTRA[30] = {
    0, 0, 0, 0, 1, 1, 2, 2,
    3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10,
    11, 11, 12, 12, 13, 13
};
static constexpr uint8_t CL_ORDER[19] = {
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
};

inline uint16_t reverse_bits(uint16_t v, int n) noexcept {
    uint16_t r = 0;
    for (int i = 0; i < n; ++i) {
        r = static_cast<uint16_t>((r << 1) | (v & 1u));
        v >>= 1;
    }
    return r;
}

// Map length (3..258) to RFC 1951 symbol (257..285) + extra bits.
inline void encode_length_sym(uint16_t len, bool alt_258,
                              uint16_t& sym, uint8_t& extra_bits, uint16_t& extra_val) noexcept {
    if (len == 258u) {
        if (alt_258) {
            sym = 284u;
            extra_bits = 5u;
            extra_val = 31u;
        } else {
            sym = 285u;
            extra_bits = 0u;
            extra_val = 0u;
        }
        return;
    }
    for (int i = 27; i >= 0; --i) {
        if (len >= LEN_BASE[i]) {
            sym = static_cast<uint16_t>(257 + i);
            extra_bits = LEN_EXTRA[i];
            extra_val = static_cast<uint16_t>(len - LEN_BASE[i]);
            return;
        }
    }
    sym = 257u;
    extra_bits = 0u;
    extra_val = 0u;
}

// Map distance (1..32768) to RFC 1951 symbol (0..29) + extra bits.
inline void encode_dist_sym(uint16_t dist,
                            uint16_t& sym, uint8_t& extra_bits, uint16_t& extra_val) noexcept {
    for (int i = 29; i >= 0; --i) {
        if (dist >= DIST_BASE[i]) {
            sym = static_cast<uint16_t>(i);
            extra_bits = DIST_EXTRA[i];
            extra_val = static_cast<uint16_t>(dist - DIST_BASE[i]);
            return;
        }
    }
    sym = 0u;
    extra_bits = 0u;
    extra_val = 0u;
}

// Standard Adler-32 checksum (used by zlib / PNG / PDF FlateDecode).
inline uint32_t adler32(const uint8_t* data, size_t len) noexcept {
    uint32_t s1 = 1u;
    uint32_t s2 = 0u;
    size_t i = 0;
    while (i < len) {
        const size_t chunk = std::min<size_t>(len - i, 5552u);
        for (size_t k = 0; k < chunk; ++k) {
            s1 += data[i + k];
            s2 += s1;
        }
        s1 %= 65521u;
        s2 %= 65521u;
        i += chunk;
    }
    return (s2 << 16) | s1;
}

class BitReader {
public:
    BitReader(const uint8_t* data, size_t len) noexcept
        : data_(data), len_(len), pos_(0), buf_(0), bits_(0) {}

    inline bool ensure(int n) noexcept {
        while (bits_ < n) {
            if (pos_ >= len_) return false;
            buf_ |= static_cast<uint64_t>(data_[pos_++]) << bits_;
            bits_ += 8;
        }
        return true;
    }

    inline uint32_t peek(int n) const noexcept {
        return static_cast<uint32_t>(buf_ & ((uint64_t{1} << n) - 1u));
    }

    inline void drop(int n) noexcept {
        buf_ >>= n;
        bits_ -= n;
    }

    inline bool read_bits(int n, uint32_t& out) noexcept {
        if (n == 0) { out = 0; return true; }
        if (!ensure(n)) return false;
        out = peek(n);
        drop(n);
        return true;
    }

    // Align to next byte boundary and capture the exact skipped padding bits!
    inline void align_byte(uint8_t& pad_bits, uint8_t& pad_count) noexcept {
        const int rem = bits_ & 7;
        pad_count = static_cast<uint8_t>(rem);
        pad_bits = rem > 0 ? static_cast<uint8_t>(peek(rem)) : 0u;
        if (rem > 0) drop(rem);
    }

    inline bool read_aligned_bytes(uint8_t* dst, size_t n) noexcept {
        // Drain any whole bytes sitting in bit buffer first
        size_t i = 0;
        while (i < n && bits_ >= 8) {
            dst[i++] = static_cast<uint8_t>(buf_ & 0xFFu);
            buf_ >>= 8;
            bits_ -= 8;
        }
        if (i < n) {
            const size_t need = n - i;
            if (pos_ + need > len_) return false;
            std::memcpy(dst + i, data_ + pos_, need);
            pos_ += need;
        }
        return true;
    }

    // Exact number of input bytes consumed after aligning to byte boundary.
    inline size_t bytes_consumed() const noexcept {
        return pos_ - static_cast<size_t>(bits_ >> 3);
    }

private:
    const uint8_t* data_;
    size_t len_;
    size_t pos_;
    uint64_t buf_;
    int bits_;
};

class BitWriter {
public:
    explicit BitWriter(std::vector<uint8_t>& out) noexcept : out_(out), buf_(0), bits_(0) {}

    inline void write_bits(uint32_t val, int n) {
        if (n == 0) return;
        buf_ |= (static_cast<uint64_t>(val) & ((uint64_t{1} << n) - 1u)) << bits_;
        bits_ += n;
        while (bits_ >= 8) {
            out_.push_back(static_cast<uint8_t>(buf_ & 0xFFu));
            buf_ >>= 8;
            bits_ -= 8;
        }
    }

    inline void write_aligned_bytes(const uint8_t* src, size_t n) {
        out_.insert(out_.end(), src, src + n);
    }

    inline void flush(uint8_t pad_bits, uint8_t pad_count) {
        if (pad_count > 0) {
            write_bits(pad_bits, pad_count);
        }
        if (bits_ > 0) {
            out_.push_back(static_cast<uint8_t>(buf_ & 0xFFu));
            buf_ = 0;
            bits_ = 0;
        }
    }

private:
    std::vector<uint8_t>& out_;
    uint64_t buf_;
    int bits_;
};

// Fast Canonical Huffman Decoder (RFC 1951 max code length = 15 bits).
struct HuffDecoder {
    static constexpr int MAX_BITS = 15;
    std::array<uint16_t, MAX_BITS + 1> count{};
    std::array<uint16_t, MAX_BITS + 1> first_code{};
    std::array<uint16_t, MAX_BITS + 1> first_sym{};
    std::array<uint16_t, 288> symbols{};
    int max_len = 0;

    bool build(const uint8_t* lens, size_t num_syms) noexcept {
        count.fill(0);
        max_len = 0;
        for (size_t i = 0; i < num_syms; ++i) {
            if (lens[i] > MAX_BITS) return false;
            if (lens[i] > 0) {
                ++count[lens[i]];
                if (lens[i] > max_len) max_len = lens[i];
            }
        }
        if (max_len == 0) {
            // Empty tree (valid for unused distance tree in all-literal blocks!)
            return true;
        }
        // Check Kraft inequality (oversubscribed tree check; allow incomplete single-symbol tree)
        int left = 1;
        for (int b = 1; b <= max_len; ++b) {
            left = (left << 1) - count[b];
            if (left < 0) return false;
        }
        // RFC 1951 permits incomplete trees ONLY when total non-zero symbols <= 1 (e.g. 1-symbol dist tree)
        uint32_t total_syms = 0;
        for (int b = 1; b <= max_len; ++b) total_syms += count[b];
        if (left > 0 && !(total_syms == 1u && max_len == 1)) {
            return false;
        }

        uint16_t code = 0;
        uint16_t off = 0;
        std::array<uint16_t, MAX_BITS + 1> next_off{};
        for (int b = 1; b <= max_len; ++b) {
            first_code[b] = code;
            first_sym[b] = off;
            next_off[b] = off;
            code = static_cast<uint16_t>((code + count[b]) << 1);
            off = static_cast<uint16_t>(off + count[b]);
        }
        for (size_t i = 0; i < num_syms; ++i) {
            if (lens[i] > 0) {
                symbols[next_off[lens[i]]++] = static_cast<uint16_t>(i);
            }
        }
        return true;
    }

    inline bool decode(BitReader& br, uint16_t& out_sym) const noexcept {
        if (max_len == 0) return false;
        uint32_t code = 0;
        for (int b = 1; b <= max_len; ++b) {
            uint32_t bit = 0;
            if (!br.read_bits(1, bit)) return false;
            code = (code << 1) | bit;
            if (count[b] > 0 && code >= first_code[b] &&
                code < static_cast<uint32_t>(first_code[b] + count[b])) {
                out_sym = symbols[first_sym[b] + (code - first_code[b])];
                return true;
            }
        }
        return false;
    }
};

// Canonical Huffman Encoder (builds bit-reversed LSB-first codes per RFC 1951).
struct HuffEncoder {
    static constexpr int MAX_BITS = 15;
    std::array<uint16_t, 288> codes{};
    std::array<uint8_t, 288> lens{};

    bool build(const uint8_t* sym_lens, size_t num_syms) noexcept {
        std::array<uint16_t, MAX_BITS + 1> bl_count{};
        int max_b = 0;
        for (size_t i = 0; i < num_syms; ++i) {
            lens[i] = sym_lens[i];
            if (sym_lens[i] > MAX_BITS) return false;
            if (sym_lens[i] > 0) {
                ++bl_count[sym_lens[i]];
                if (sym_lens[i] > max_b) max_b = sym_lens[i];
            }
        }
        std::array<uint16_t, MAX_BITS + 1> next_code{};
        uint16_t code = 0;
        for (int b = 1; b <= MAX_BITS; ++b) {
            code = static_cast<uint16_t>((code + bl_count[b - 1]) << 1);
            next_code[b] = code;
        }
        for (size_t i = 0; i < num_syms; ++i) {
            if (lens[i] > 0) {
                codes[i] = reverse_bits(next_code[lens[i]]++, lens[i]);
            }
        }
        return true;
    }

    inline void write(BitWriter& bw, uint16_t sym) const {
        bw.write_bits(codes[sym], lens[sym]);
    }
};

inline void fill_fixed_tables(uint8_t ll[288], uint8_t dist[32]) noexcept {
    for (int i = 0; i <= 143; ++i) ll[i] = 8;
    for (int i = 144; i <= 255; ++i) ll[i] = 9;
    for (int i = 256; i <= 279; ++i) ll[i] = 7;
    for (int i = 280; i <= 287; ++i) ll[i] = 8;
    for (int i = 0; i < 32; ++i) dist[i] = 5;
}

}  // namespace deflate_detail

struct DeflateToken {
    uint16_t len = 0;        // 0 => literal in `dist` (0..255); 3..258 => match length
    uint16_t dist = 0;       // literal byte (0..255) OR match distance (1..32768)
    uint8_t len258_alt = 0;  // 1 if len==258 used sym 284+31 instead of sym 285
};

struct DeflateTreeOp {
    uint8_t sym = 0;    // 0..18
    uint8_t extra = 0;  // repeat count offset for 16 (0..3), 17 (0..7), 18 (0..127)
};

struct DeflateBlock {
    bool bfinal = false;
    uint8_t btype = 0;      // 0 = stored, 1 = fixed, 2 = dynamic
    uint8_t pad_bits = 0;   // stored block alignment padding bits
    uint8_t pad_count = 0;

    // Dynamic Huffman metadata (btype == 2)
    uint16_t hlit = 0;      // 257..286
    uint8_t hdist = 0;      // 1..32
    uint8_t hclen = 0;      // 4..19
    std::array<uint8_t, 19> cl_lens{};
    std::vector<DeflateTreeOp> tree_ops;
    std::array<uint8_t, 286> litlen_lens{};
    std::array<uint8_t, 32> dist_lens{};

    // Plaintext slice covered by this block + LZ77 tokens (empty for stored blocks)
    uint32_t raw_off = 0;
    uint32_t raw_len = 0;
    std::vector<DeflateToken> tokens;
};

struct ParsedDeflate {
    std::vector<uint8_t> plaintext;
    std::vector<DeflateBlock> blocks;
    uint8_t eof_pad_bits = 0;
    uint8_t eof_pad_count = 0;
    size_t consumed_bytes = 0;
};

class DeflateCodec {
public:
    // Strictly parse ANY RFC 1951 DEFLATE stream from [src, src+src_len).
    // Returns false cleanly on malformed input or if uncompressed size exceeds `max_out_len`.
    static bool parse(const uint8_t* src, size_t src_len,
                      size_t max_out_len, ParsedDeflate& out) {
        out.plaintext.clear();
        out.blocks.clear();
        out.eof_pad_bits = 0;
        out.eof_pad_count = 0;
        out.consumed_bytes = 0;

        if (!src || src_len == 0) return false;
        deflate_detail::BitReader br(src, src_len);

        uint8_t fixed_ll[288], fixed_dist[32];
        deflate_detail::fill_fixed_tables(fixed_ll, fixed_dist);

        bool done = false;
        while (!done) {
            if (out.blocks.size() >= 65536u) return false;  // anti-bomb block count limit
            uint32_t bfinal = 0, btype = 0;
            if (!br.read_bits(1, bfinal) || !br.read_bits(2, btype)) return false;
            if (btype == 3u) return false;  // reserved invalid block type

            DeflateBlock blk;
            blk.bfinal = (bfinal != 0u);
            blk.btype = static_cast<uint8_t>(btype);
            blk.raw_off = static_cast<uint32_t>(out.plaintext.size());

            if (btype == 0u) {
                // Stored (uncompressed) block
                br.align_byte(blk.pad_bits, blk.pad_count);
                uint8_t len_hdr[4];
                if (!br.read_aligned_bytes(len_hdr, 4)) return false;
                const uint16_t slen = static_cast<uint16_t>(len_hdr[0] | (len_hdr[1] << 8));
                const uint16_t nlen = static_cast<uint16_t>(len_hdr[2] | (len_hdr[3] << 8));
                if (static_cast<uint16_t>(slen ^ 0xFFFFu) != nlen) return false;
                if (out.plaintext.size() + slen > max_out_len) return false;
                const size_t old_sz = out.plaintext.size();
                out.plaintext.resize(old_sz + slen);
                if (slen > 0 && !br.read_aligned_bytes(out.plaintext.data() + old_sz, slen)) {
                    return false;
                }
                blk.raw_len = slen;
            } else {
                deflate_detail::HuffDecoder ll_dec, d_dec;
                if (btype == 1u) {
                    if (!ll_dec.build(fixed_ll, 288) || !d_dec.build(fixed_dist, 32)) return false;
                } else {
                    // Dynamic Huffman block
                    uint32_t hlit_r = 0, hdist_r = 0, hclen_r = 0;
                    if (!br.read_bits(5, hlit_r) || !br.read_bits(5, hdist_r) || !br.read_bits(4, hclen_r)) {
                        return false;
                    }
                    const uint16_t hlit = static_cast<uint16_t>(hlit_r + 257u);
                    const uint8_t hdist = static_cast<uint8_t>(hdist_r + 1u);
                    const uint8_t hclen = static_cast<uint8_t>(hclen_r + 4u);
                    if (hlit > 286u || hdist > 32u || hclen > 19u) return false;

                    blk.hlit = hlit;
                    blk.hdist = hdist;
                    blk.hclen = hclen;
                    blk.cl_lens.fill(0);
                    for (uint8_t i = 0; i < hclen; ++i) {
                        uint32_t v = 0;
                        if (!br.read_bits(3, v)) return false;
                        blk.cl_lens[deflate_detail::CL_ORDER[i]] = static_cast<uint8_t>(v);
                    }

                    deflate_detail::HuffDecoder cl_dec;
                    if (!cl_dec.build(blk.cl_lens.data(), 19)) return false;

                    const size_t total_codes = static_cast<size_t>(hlit) + static_cast<size_t>(hdist);
                    std::array<uint8_t, 286 + 32> all_lens{};
                    size_t idx = 0;
                    while (idx < total_codes) {
                        uint16_t sym = 0;
                        if (!cl_dec.decode(br, sym)) return false;
                        if (sym < 16u) {
                            all_lens[idx++] = static_cast<uint8_t>(sym);
                            blk.tree_ops.push_back({static_cast<uint8_t>(sym), 0u});
                        } else if (sym == 16u) {
                            if (idx == 0) return false;
                            uint32_t ex = 0;
                            if (!br.read_bits(2, ex)) return false;
                            const size_t rep = 3u + ex;
                            if (idx + rep > total_codes) return false;
                            const uint8_t prev = all_lens[idx - 1u];
                            for (size_t r = 0; r < rep; ++r) all_lens[idx++] = prev;
                            blk.tree_ops.push_back({16u, static_cast<uint8_t>(ex)});
                        } else if (sym == 17u) {
                            uint32_t ex = 0;
                            if (!br.read_bits(3, ex)) return false;
                            const size_t rep = 3u + ex;
                            if (idx + rep > total_codes) return false;
                            for (size_t r = 0; r < rep; ++r) all_lens[idx++] = 0u;
                            blk.tree_ops.push_back({17u, static_cast<uint8_t>(ex)});
                        } else if (sym == 18u) {
                            uint32_t ex = 0;
                            if (!br.read_bits(7, ex)) return false;
                            const size_t rep = 11u + ex;
                            if (idx + rep > total_codes) return false;
                            for (size_t r = 0; r < rep; ++r) all_lens[idx++] = 0u;
                            blk.tree_ops.push_back({18u, static_cast<uint8_t>(ex)});
                        } else {
                            return false;
                        }
                    }

                    blk.litlen_lens.fill(0);
                    blk.dist_lens.fill(0);
                    std::memcpy(blk.litlen_lens.data(), all_lens.data(), hlit);
                    std::memcpy(blk.dist_lens.data(), all_lens.data() + hlit, hdist);
                    if (blk.litlen_lens[256] == 0u) return false;  // EOB symbol MUST exist!
                    if (!ll_dec.build(blk.litlen_lens.data(), hlit)) return false;
                    if (!d_dec.build(blk.dist_lens.data(), hdist)) return false;
                }

                // Decode LZ77 symbol stream until EOB (256)
                while (true) {
                    uint16_t sym = 0;
                    if (!ll_dec.decode(br, sym)) return false;
                    if (sym < 256u) {
                        if (out.plaintext.size() >= max_out_len) return false;
                        out.plaintext.push_back(static_cast<uint8_t>(sym));
                        blk.tokens.push_back({0u, sym, 0u});
                    } else if (sym == 256u) {
                        break;
                    } else if (sym <= 285u) {
                        const int li = static_cast<int>(sym - 257u);
                        uint32_t lex = 0;
                        if (!br.read_bits(deflate_detail::LEN_EXTRA[li], lex)) return false;
                        const uint16_t mlen = static_cast<uint16_t>(deflate_detail::LEN_BASE[li] + lex);
                        const uint8_t alt258 = (mlen == 258u && sym == 284u) ? 1u : 0u;

                        uint16_t dsym = 0;
                        if (!d_dec.decode(br, dsym) || dsym >= 30u) return false;
                        uint32_t dex = 0;
                        if (!br.read_bits(deflate_detail::DIST_EXTRA[dsym], dex)) return false;
                        const uint16_t dist = static_cast<uint16_t>(deflate_detail::DIST_BASE[dsym] + dex);

                        if (dist == 0u || dist > out.plaintext.size()) return false;
                        if (out.plaintext.size() + mlen > max_out_len) return false;

                        const size_t base = out.plaintext.size();
                        out.plaintext.resize(base + mlen);
                        for (uint16_t k = 0; k < mlen; ++k) {
                            out.plaintext[base + k] = out.plaintext[base + k - dist];
                        }
                        blk.tokens.push_back({mlen, dist, alt258});
                    } else {
                        return false;  // invalid litlen symbol 286/287
                    }
                }
                blk.raw_len = static_cast<uint32_t>(out.plaintext.size() - blk.raw_off);
            }

            done = blk.bfinal;
            out.blocks.push_back(std::move(blk));
        }

        br.align_byte(out.eof_pad_bits, out.eof_pad_count);
        out.consumed_bytes = br.bytes_consumed();
        return out.consumed_bytes > 0u;
    }

    // Re-encode ParsedDeflate into the EXACT bit-for-bit original RFC 1951 bitstream.
    static bool encode(const ParsedDeflate& in, std::vector<uint8_t>& out) {
        out.clear();
        deflate_detail::BitWriter bw(out);

        uint8_t fixed_ll[288], fixed_dist[32];
        deflate_detail::fill_fixed_tables(fixed_ll, fixed_dist);

        for (const auto& blk : in.blocks) {
            bw.write_bits(blk.bfinal ? 1u : 0u, 1);
            bw.write_bits(blk.btype, 2);

            if (blk.btype == 0u) {
                bw.write_bits(blk.pad_bits, blk.pad_count);
                const uint16_t slen = static_cast<uint16_t>(blk.raw_len);
                const uint16_t nlen = static_cast<uint16_t>(slen ^ 0xFFFFu);
                uint8_t hdr[4] = {
                    static_cast<uint8_t>(slen & 0xFFu),
                    static_cast<uint8_t>(slen >> 8),
                    static_cast<uint8_t>(nlen & 0xFFu),
                    static_cast<uint8_t>(nlen >> 8),
                };
                bw.write_aligned_bytes(hdr, 4);
                if (blk.raw_off + blk.raw_len > in.plaintext.size()) return false;
                if (blk.raw_len > 0) {
                    bw.write_aligned_bytes(in.plaintext.data() + blk.raw_off, blk.raw_len);
                }
            } else {
                deflate_detail::HuffEncoder ll_enc, d_enc;
                if (blk.btype == 1u) {
                    if (!ll_enc.build(fixed_ll, 288) || !d_enc.build(fixed_dist, 32)) return false;
                } else {
                    if (blk.hlit < 257u || blk.hlit > 286u || blk.hdist < 1u || blk.hdist > 32u ||
                        blk.hclen < 4u || blk.hclen > 19u) {
                        return false;
                    }
                    bw.write_bits(blk.hlit - 257u, 5);
                    bw.write_bits(blk.hdist - 1u, 5);
                    bw.write_bits(blk.hclen - 4u, 4);
                    for (uint8_t i = 0; i < blk.hclen; ++i) {
                        bw.write_bits(blk.cl_lens[deflate_detail::CL_ORDER[i]], 3);
                    }

                    deflate_detail::HuffEncoder cl_enc;
                    if (!cl_enc.build(blk.cl_lens.data(), 19)) return false;

                    for (const auto& op : blk.tree_ops) {
                        if (op.sym >= 19u || cl_enc.lens[op.sym] == 0u) return false;
                        cl_enc.write(bw, op.sym);
                        if (op.sym == 16u) bw.write_bits(op.extra, 2);
                        else if (op.sym == 17u) bw.write_bits(op.extra, 3);
                        else if (op.sym == 18u) bw.write_bits(op.extra, 7);
                    }
                    if (!ll_enc.build(blk.litlen_lens.data(), blk.hlit) ||
                        !d_enc.build(blk.dist_lens.data(), blk.hdist)) {
                        return false;
                    }
                }

                for (const auto& tok : blk.tokens) {
                    if (tok.len == 0u) {
                        if (tok.dist >= 256u || ll_enc.lens[tok.dist] == 0u) return false;
                        ll_enc.write(bw, tok.dist);
                    } else {
                        uint16_t lsym = 0, lex = 0, dsym = 0, dex = 0;
                        uint8_t lb = 0, db = 0;
                        deflate_detail::encode_length_sym(tok.len, tok.len258_alt != 0u, lsym, lb, lex);
                        deflate_detail::encode_dist_sym(tok.dist, dsym, db, dex);
                        if (ll_enc.lens[lsym] == 0u || d_enc.lens[dsym] == 0u) return false;
                        ll_enc.write(bw, lsym);
                        if (lb > 0) bw.write_bits(lex, lb);
                        d_enc.write(bw, dsym);
                        if (db > 0) bw.write_bits(dex, db);
                    }
                }
                if (ll_enc.lens[256] == 0u) return false;
                ll_enc.write(bw, 256u);
            }
        }

        bw.flush(in.eof_pad_bits, in.eof_pad_count);
        return true;
    }
};

}  // namespace minbit
