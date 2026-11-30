#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace minbit {

// Fast, high-avalanche 64-bit integer finalizer (SplitMix64 / Murmur3-style).
inline constexpr uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

// Fast incremental hash combiner for rolling context keys.
inline constexpr uint64_t hash_combine(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

// Fast multiplicative-xor step ideal for byte-by-byte context hashing.
inline constexpr uint64_t hash_step(uint64_t h, uint64_t v) noexcept {
    return (h ^ v) * 0x9e3779b97f4a7c15ULL;
}

// Semantic 3-bit character class for general-purpose text/code/binary modeling.
// 0 = null, 1 = control, 2 = whitespace, 3 = digit,
// 4 = lowercase, 5 = uppercase, 6 = ASCII punctuation, 7 = high/UTF-8 byte.
inline constexpr uint8_t byte_class(uint8_t b) noexcept {
    if (b == 0) return 0;
    if (b == ' ' || b == '\t' || b == '\n' || b == '\r') return 2;
    if (b < 32 || b == 127) return 1;
    if (b >= '0' && b <= '9') return 3;
    if (b >= 'a' && b <= 'z') return 4;
    if (b >= 'A' && b <= 'Z') return 5;
    if (b < 128) return 6;
    return 7;
}

// Standard IEEE 802.3 CRC-32 (supports incremental updates via `seed`).
inline uint32_t crc32(const uint8_t* data, size_t len, uint32_t seed = 0) noexcept {
    static const struct Table {
        uint32_t t[256];
        constexpr Table() noexcept : t{} {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (int k = 0; k < 8; ++k) {
                    c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
                }
                t[i] = c;
            }
        }
    } table{};

    uint32_t c = ~seed;
    for (size_t i = 0; i < len; ++i) {
        c = table.t[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

// Standard CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) for fast stream header validation.
inline constexpr uint16_t crc16_ccitt(const uint8_t* data, size_t len) noexcept {
    uint16_t crc = 0xFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8;
        for (int k = 0; k < 8; ++k) {
            crc = (crc & 0x8000u) ? static_cast<uint16_t>((crc << 1) ^ 0x1021u)
                                  : static_cast<uint16_t>(crc << 1);
        }
    }
    return crc;
}

// Exact Streaming XXH64 (Yann Collet's xxHash64 specification) for whole-stream integrity.
// Pure portable C++20, endian-independent, zero external dependencies.
class Xxh64 {
public:
    static constexpr uint64_t P1 = 0x9E3779B185EBCA87ULL;
    static constexpr uint64_t P2 = 0xC2B2AE3D27D4EB4FULL;
    static constexpr uint64_t P3 = 0x165667B19E3779F9ULL;
    static constexpr uint64_t P4 = 0x85EBCA77C2B2AE63ULL;
    static constexpr uint64_t P5 = 0x27D4EB2F165667C5ULL;

    explicit Xxh64(uint64_t seed = 0) noexcept { reset(seed); }

    void reset(uint64_t seed = 0) noexcept {
        seed_ = seed;
        v1_ = seed + P1 + P2;
        v2_ = seed + P2;
        v3_ = seed;
        v4_ = seed - P1;
        total_len_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (len == 0) return;
        total_len_ += len;
        const uint8_t* p = data;
        const uint8_t* const end = data + len;

        if (buf_len_ + len < 32u) {
            std::memcpy(buf_ + buf_len_, p, len);
            buf_len_ += len;
            return;
        }

        if (buf_len_ > 0) {
            const size_t fill = 32u - buf_len_;
            std::memcpy(buf_ + buf_len_, p, fill);
            process_stripe(buf_);
            p += fill;
            buf_len_ = 0;
        }

        while (p + 32u <= end) {
            process_stripe(p);
            p += 32u;
        }

        if (p < end) {
            buf_len_ = static_cast<size_t>(end - p);
            std::memcpy(buf_, p, buf_len_);
        }
    }

    uint64_t digest() const noexcept {
        uint64_t h64;
        if (total_len_ >= 32u) {
            h64 = std::rotl(v1_, 1) + std::rotl(v2_, 7) +
                  std::rotl(v3_, 12) + std::rotl(v4_, 18);
            h64 = merge_round(h64, v1_);
            h64 = merge_round(h64, v2_);
            h64 = merge_round(h64, v3_);
            h64 = merge_round(h64, v4_);
        } else {
            h64 = seed_ + P5;
        }
        h64 += total_len_;

        const uint8_t* p = buf_;
        const uint8_t* const end = buf_ + buf_len_;
        while (p + 8u <= end) {
            const uint64_t k1 = round(0, read_le64(p));
            h64 ^= k1;
            h64 = std::rotl(h64, 27) * P1 + P4;
            p += 8u;
        }
        if (p + 4u <= end) {
            h64 ^= static_cast<uint64_t>(read_le32(p)) * P1;
            h64 = std::rotl(h64, 23) * P2 + P3;
            p += 4u;
        }
        while (p < end) {
            h64 ^= static_cast<uint64_t>(*p++) * P5;
            h64 = std::rotl(h64, 11) * P1;
        }

        h64 ^= h64 >> 33;
        h64 *= P2;
        h64 ^= h64 >> 29;
        h64 *= P3;
        h64 ^= h64 >> 32;
        return h64;
    }

    static uint64_t hash(const uint8_t* data, size_t len, uint64_t seed = 0) noexcept {
        Xxh64 h(seed);
        h.update(data, len);
        return h.digest();
    }

private:
    static inline uint32_t read_le32(const uint8_t* p) noexcept {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    }

    static inline uint64_t read_le64(const uint8_t* p) noexcept {
        return static_cast<uint64_t>(read_le32(p)) |
               (static_cast<uint64_t>(read_le32(p + 4)) << 32);
    }

    static inline uint64_t round(uint64_t acc, uint64_t input) noexcept {
        acc += input * P2;
        acc = std::rotl(acc, 31);
        acc *= P1;
        return acc;
    }

    static inline uint64_t merge_round(uint64_t acc, uint64_t val) noexcept {
        val = round(0, val);
        acc ^= val;
        acc = acc * P1 + P4;
        return acc;
    }

    inline void process_stripe(const uint8_t* p) noexcept {
        v1_ = round(v1_, read_le64(p));
        v2_ = round(v2_, read_le64(p + 8));
        v3_ = round(v3_, read_le64(p + 16));
        v4_ = round(v4_, read_le64(p + 24));
    }

    uint64_t seed_ = 0;
    uint64_t v1_ = 0, v2_ = 0, v3_ = 0, v4_ = 0;
    uint64_t total_len_ = 0;
    uint8_t buf_[32]{};
    size_t buf_len_ = 0;
};

}  // namespace minbit
