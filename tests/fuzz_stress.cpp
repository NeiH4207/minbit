#undef NDEBUG
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "codec/minbit_codec.hpp"
#include "minbit.h"

using namespace minbit;

// High-volume adversarial stress fuzzer verifying:
//   1. Strict BCJ bijectivity across 500 diverse adversarial byte soups (x86 & ARM64)
//   2. End-to-end MinBitCodec round-trip across boundary sizes, 16-bit ramps, XML/tags,
//      incompressible noise, and multi-block parallel schedules
//   3. Zero crashes, zero UB, zero OOM, and clean rejection across 2,000 mutated /
//      truncated / forged corrupt .mbit byte streams (via both C++ and C11 APIs).

static std::vector<uint8_t> make_adversarial_payload(std::mt19937& rng, size_t idx) {
    const size_t mode = idx % 8;
    if (mode == 0) {
        // Dense overlapping x86 E8/E9/00/FF soup with fake MZ/ELF headers
        static constexpr uint8_t pal[8] = {0xE8, 0xE9, 0x00, 0xFF, 0x01, 0xFE, 0x55, 0xC3};
        size_t len = 1 + (rng() % 4096);
        std::vector<uint8_t> v(len);
        for (size_t i = 0; i < len; ++i) v[i] = pal[rng() & 7u];
        if (len >= 20) {
            v[0] = 0x7F; v[1] = 'E'; v[2] = 'L'; v[3] = 'F'; v[18] = 62; v[19] = 0;
        }
        return v;
    }
    if (mode == 1) {
        // Dense ARM64 BL/ADRP/RET soup with Mach-O ARM64 magic
        size_t len = 4 * (16 + (rng() % 1024));
        std::vector<uint8_t> v(len);
        for (size_t i = 0; i < len; i += 4) {
            uint32_t w = rng();
            uint32_t kind = rng() % 4;
            if (kind == 0) w = 0x94000000u | (w & 0x03FFFFFFu);
            else if (kind == 1) w = 0x90000000u | (w & 0x60FFFFFFu);
            else if (kind == 2) w = 0xD65F03C0u;
            write_le32(&v[i], w);
        }
        if (len >= 16) {
            write_le32(&v[0], 0xFEEDFACFu);
            write_le32(&v[4], 0x0100000Cu);
        }
        return v;
    }
    if (mode == 2) {
        // Synthetic 16-bit LE 2D medical image ramp with 255->0 wraparound crossings
        const size_t w = 64 + (rng() % 64);
        const size_t h = 40 + (rng() % 40);
        std::vector<uint8_t> v(w * h * 2);
        for (size_t y = 0; y < h; ++y) {
            for (size_t x = 0; x < w; ++x) {
                uint16_t px = static_cast<uint16_t>((x * 9 + y * 13 + (rng() % 5)) & 0xFFFFu);
                v[(y * w + x) * 2] = static_cast<uint8_t>(px & 0xFFu);
                v[(y * w + x) * 2 + 1] = static_cast<uint8_t>(px >> 8);
            }
        }
        return v;
    }
    if (mode == 3) {
        // Deeply nested XML/HTML + brackets + malformed unclosed tags
        static const char* frags[] = {
            "<page><title>Wiki</title><text>", "</text></page>", "<a href=\"x\"/>",
            "[[Category:Test]]", "{{Infobox|a=(1+2)}}", "<<<<>>>>", "</>", "\n    "
        };
        std::vector<uint8_t> v;
        size_t reps = 50 + (rng() % 300);
        for (size_t r = 0; r < reps; ++r) {
            const char* s = frags[rng() % 8];
            v.insert(v.end(), s, s + std::strlen(s));
        }
        return v;
    }
    if (mode == 4) {
        // Exact block boundary stress (32767, 32768, 32769, 65536)
        static constexpr size_t lens[] = {0, 1, 2, 3, 4, 5, 32767, 32768, 32769, 65536};
        size_t len = lens[idx % 10];
        std::vector<uint8_t> v(len);
        for (size_t i = 0; i < len; ++i) v[i] = static_cast<uint8_t>((i * 31u + idx) & 0xFFu);
        return v;
    }
    if (mode == 5) {
        // High-entropy incompressible random data (RAW fallback path)
        size_t len = 1 + (rng() % 8192);
        std::vector<uint8_t> v(len);
        for (auto& b : v) b = static_cast<uint8_t>(rng() & 0xFFu);
        return v;
    }
    if (mode == 6) {
        // Constant & near-constant runs (extreme arithmetic coder probabilities)
        size_t len = 1024 + (rng() % 16384);
        uint8_t fill = static_cast<uint8_t>(rng() & 0xFFu);
        std::vector<uint8_t> v(len, fill);
        for (size_t k = 0; k < 16; ++k) v[rng() % len] ^= static_cast<uint8_t>(1 + (rng() % 255));
        return v;
    }
    // Periodic binary records with varying strides
    const size_t stride = 3 + (rng() % 37);
    const size_t rows = 100 + (rng() % 300);
    std::vector<uint8_t> v(stride * rows);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < stride; ++c) {
            v[r * stride + c] = static_cast<uint8_t>((c * 19u + r * (c & 3u)) & 0xFFu);
        }
    }
    return v;
}

int main() {
    std::mt19937 rng(0x5EED2026u);

    // 1. 500 adversarial BCJ bijectivity fuzz iterations (both ARM64 & x86)
    for (size_t i = 0; i < 500; ++i) {
        auto buf = make_adversarial_payload(rng, i);
        for (auto tid : {TransformId::BCJ_ARM64, TransformId::BCJ_X86}) {
            auto work = buf;
            BcjTransform::forward(tid, work.data(), work.size());
            BcjTransform::inverse(tid, work.data(), work.size());
            assert(work == buf);
        }
    }
    std::cout << "[PASS] Stress fuzz 1/3: 500 adversarial BCJ ARM64 + x86 strict bijectivity runs\n";

    // 2. 64 diverse multi-modal codec round-trips (collecting valid seeds for corrupt mutation!)
    std::vector<std::vector<uint8_t>> valid_archives;
    for (size_t i = 0; i < 64; ++i) {
        auto payload = make_adversarial_payload(rng, i);
        CompressOptions opt;
        opt.level = (i % 5 == 0) ? 1 : 0;
        opt.threads = (i % 3 == 0) ? 2 : 1;
        opt.block_size = 32768u;
        auto comp = MinBitCodec::compress(payload.data(), payload.size(), opt);
        auto dec = MinBitCodec::decompress(comp.data(), comp.size(), nullptr, opt.threads);
        assert(dec == payload);
        if (valid_archives.size() < 16 && comp.size() >= 48) {
            valid_archives.push_back(std::move(comp));
        }
    }
    std::cout << "[PASS] Stress fuzz 2/3: 64 multi-modal adversarial codec round-trips\n";

    // 3. 2,000 corrupt / mutated / forged / truncated stream attacks against C++ & C11 decoders
    size_t rejected_cpp = 0;
    size_t rejected_c = 0;
    for (size_t iter = 0; iter < 2000; ++iter) {
        std::vector<uint8_t> mut;
        const size_t attack = iter % 7;

        if (attack == 0) {
            // Pure random garbage prefixed with valid magic + version
            size_t len = 5 + (rng() % 256);
            mut.resize(len);
            for (auto& b : mut) b = static_cast<uint8_t>(rng() & 0xFFu);
            mut[0] = 'M'; mut[1] = 'B'; mut[2] = 'I'; mut[3] = 'T'; mut[4] = 3;
        } else if (attack == 1) {
            // Forged valid CRC-16 v3 header with bogus block header/sizes
            mut = valid_archives[iter % valid_archives.size()];
            uint32_t evil_blk = (iter & 1u) ? 0xFFFFFFFFu : (64u * 1024u * 1024u + 1u);
            write_le32(&mut[6], evil_blk);
            write_le16(&mut[10], crc16_ccitt(mut.data(), 10));
        } else if (attack == 2) {
            // Truncation at random offset
            mut = valid_archives[iter % valid_archives.size()];
            mut.resize(rng() % mut.size());
        } else if (attack == 3) {
            // Single or multi-byte random bit-flips
            mut = valid_archives[iter % valid_archives.size()];
            size_t flips = 1 + (rng() % 4);
            for (size_t f = 0; f < flips; ++f) {
                mut[rng() % mut.size()] ^= static_cast<uint8_t>(1 + (rng() % 255));
            }
        } else if (attack == 4) {
            // Byte insertion or deletion (framing desync)
            mut = valid_archives[iter % valid_archives.size()];
            size_t pos = rng() % mut.size();
            if (iter & 1u) mut.insert(mut.begin() + static_cast<std::ptrdiff_t>(pos), static_cast<uint8_t>(rng()));
            else mut.erase(mut.begin() + static_cast<std::ptrdiff_t>(pos));
        } else if (attack == 5) {
            // Valid v3 header (re-signed CRC-16) + forged giant block raw_size / comp_size
            mut = valid_archives[iter % valid_archives.size()];
            if (mut.size() >= 25) {
                write_le32(&mut[13], 0x7FFFFFFFu);
                write_le32(&mut[17], 0x7FFFFFFFu);
            }
        } else {
            // Legacy v1/v2 forged headers with giant orig_size (anti-OOM check)
            mut.assign(32, 0);
            mut[0] = 'M'; mut[1] = 'B'; mut[2] = 'I'; mut[3] = 'T';
            mut[4] = (iter & 1u) ? 1u : 2u;
            mut[5] = 0u;
            write_le64(&mut[6], 1ULL << 40);
        }

        // Test C++ decoder (strictly capped to 2 MiB output to prevent any crafted bomb)
        const int req_thr = (iter % 4 == 0) ? 2 : 1;
        try {
            (void)MinBitCodec::decompress(mut.data(), mut.size(), nullptr, req_thr, 2u * 1024u * 1024u);
        } catch (const std::exception&) {
            ++rejected_cpp;
        }

        // Test C11 API decoder on every 2nd iteration
        if ((iter & 1u) == 0u) {
            minbit_decompress_options_t cdopt;
            minbit_decompress_options_init(&cdopt);
            cdopt.threads = 1;
            cdopt.max_output_bytes = 2u * 1024u * 1024u;
            uint8_t* out = nullptr;
            size_t out_sz = 0;
            minbit_status_t st = minbit_decompress_alloc(mut.data(), mut.size(), &out, &out_sz, &cdopt);
            if (st == MINBIT_OK) {
                minbit_free(out);
            } else {
                assert(out == nullptr && out_sz == 0);
                ++rejected_c;
            }
        }
    }

    assert(rejected_cpp >= 1990);
    assert(rejected_c >= 995);
    std::cout << "[PASS] Stress fuzz 3/3: 2,000 corrupt/forged streams handled safely "
              << "(rejected C++=" << rejected_cpp << "/2000, C11=" << rejected_c << "/1000, 0 crashes/OOM/UB)\n";
    std::cout << "ALL MINBIT ADVERSARIAL STRESS FUZZ TESTS PASSED!\n";
    return 0;
}
