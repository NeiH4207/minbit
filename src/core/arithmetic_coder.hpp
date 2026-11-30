#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace minbit {

// Carryless 32-bit binary arithmetic encoder with 16-bit probability resolution.
// Probability p in [1..65535] represents P(bit == 1) = p / 65536.
//
// Invariant:
//   0 <= x1 <= xmid < x2 <= 0xFFFFFFFF at every step.
//   Since p <= 65535 and x2 > x1:
//     ((uint64_t)(x2 - x1) * p) >> 16 < (x2 - x1)
//   so x1 <= xmid < x2 is guaranteed without underflow or range collapse.
class ArithmeticEncoder {
public:
    explicit ArithmeticEncoder(std::vector<uint8_t>& out) noexcept : out_(out) {}

    inline void encode_bit(int bit, uint16_t p) {
        if (p == 0) p = 1;
        const uint32_t xmid =
            x1_ + static_cast<uint32_t>((static_cast<uint64_t>(x2_ - x1_) * p) >> 16);
        if (bit) {
            x2_ = xmid;
        } else {
            x1_ = xmid + 1u;
        }
        while (((x1_ ^ x2_) & 0xFF000000u) == 0u) {
            out_.push_back(static_cast<uint8_t>(x2_ >> 24));
            x1_ <<= 8;
            x2_ = (x2_ << 8) | 0xFFu;
        }
    }

    // Flush the final 32-bit state so the decoder unambiguously lands in [x1_, x2_].
    inline void finish() {
        out_.push_back(static_cast<uint8_t>(x1_ >> 24));
        out_.push_back(static_cast<uint8_t>(x1_ >> 16));
        out_.push_back(static_cast<uint8_t>(x1_ >> 8));
        out_.push_back(static_cast<uint8_t>(x1_));
    }

private:
    std::vector<uint8_t>& out_;
    uint32_t x1_ = 0u;
    uint32_t x2_ = 0xFFFFFFFFu;
};

// Matching binary arithmetic decoder.
class ArithmeticDecoder {
public:
    ArithmeticDecoder(const uint8_t* data, size_t size) noexcept
        : data_(data), size_(size), pos_(0) {
        x_ = 0u;
        for (int i = 0; i < 4; ++i) {
            x_ = (x_ << 8) | read_byte();
        }
    }

    inline int decode_bit(uint16_t p) noexcept {
        if (p == 0) p = 1;
        const uint32_t xmid =
            x1_ + static_cast<uint32_t>((static_cast<uint64_t>(x2_ - x1_) * p) >> 16);
        const int bit = (x_ <= xmid) ? 1 : 0;
        if (bit) {
            x2_ = xmid;
        } else {
            x1_ = xmid + 1u;
        }
        while (((x1_ ^ x2_) & 0xFF000000u) == 0u) {
            x1_ <<= 8;
            x2_ = (x2_ << 8) | 0xFFu;
            x_ = (x_ << 8) | read_byte();
        }
        return bit;
    }

private:
    inline uint32_t read_byte() noexcept {
        return (pos_ < size_) ? static_cast<uint32_t>(data_[pos_++]) : 0u;
    }

    const uint8_t* data_;
    size_t size_;
    size_t pos_;
    uint32_t x1_ = 0u;
    uint32_t x2_ = 0xFFFFFFFFu;
    uint32_t x_ = 0u;
};

}  // namespace minbit
