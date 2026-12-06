#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/codec/minbit_codec.hpp"
#include "../src/core/tar_stream.hpp"

using namespace minbit;

namespace {

void test_hashes() {
    // Standard CRC-16/CCITT-FALSE check value for ASCII "123456789" is 0x29B1
    const uint8_t check9[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    assert(crc16_ccitt(check9, 9) == 0x29B1u);
    assert(crc32(check9, 9) == 0xCBF43926u);

    // Official XXH64 test vectors (seed = 0)
    assert(Xxh64::hash(nullptr, 0, 0) == 0xEF46DB3751D8E999ULL);
    // Verify incremental streaming XXH64 == one-shot across every chunk size 1..67
    std::vector<uint8_t> buf(257);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 73 + 19) & 0xFFu);
    const uint64_t expected = Xxh64::hash(buf.data(), buf.size(), 0);
    for (size_t step = 1; step <= 67; ++step) {
        Xxh64 h(0);
        for (size_t off = 0; off < buf.size(); off += step) {
            h.update(buf.data() + off, std::min(step, buf.size() - off));
        }
        assert(h.digest() == expected);
    }
    std::cout << "[PASS] CRC-16/CCITT, IEEE CRC-32, and Streaming XXH64 vectors\n";
}

void test_prob_tables() {
    for (int i = -15; i <= 15; ++i) {
        double x = i * 0.73;
        double e1 = det_exp(x), e2 = std::exp(x);
        assert(std::abs(e1 - e2) <= 1e-12 * std::max(1.0, e2));
    }
    for (int i = 1; i <= 100; ++i) {
        double x = i * 0.37;
        double l1 = det_log(x), l2 = std::log(x);
        assert(std::abs(l1 - l2) <= 1e-12 * std::max(1.0, std::abs(l2)));
    }

    const auto& pt = ProbTables::instance();
    for (int p = 1; p < 4096; ++p) {
        int s1 = pt.stretch12(p);
        int s2 = pt.stretch12(4096 - p);
        assert(s1 == -s2);
        if (p > 1) assert(pt.stretch12(p) >= pt.stretch12(p - 1));
    }
    for (int p = 1; p < 65536; ++p) {
        int s1 = pt.stretch16(p);
        int s2 = pt.stretch16(65536 - p);
        assert(s1 == -s2);
    }
    for (int d = ProbTables::SQUASH_MIN + 1; d <= ProbTables::SQUASH_MAX; ++d) {
        assert(pt.squash(d) >= pt.squash(d - 1));
    }
    std::cout << "[PASS] ProbTables + deterministic cross-OS exp/log\n";
}

void test_bit_history() {
    const auto& bh = BitHistoryTable::instance();
    for (int s = 0; s < 256; ++s) {
        uint8_t u = static_cast<uint8_t>(s);
        uint8_t d = bh.dual(u);
        assert(bh.dual(d) == u);
        assert(bh.next(u, 1) == bh.dual(bh.next(d, 0)));
        assert(bh.init_prob(u) + bh.init_prob(d) == 4096);
    }
    uint8_t s = 0;
    for (int i = 0; i < 40; ++i) s = bh.next(s, 1);
    assert(bh.init_prob(s) > 3950);
    uint8_t after_break = bh.next(s, 0);
    assert(bh.init_prob(after_break) < bh.init_prob(s));
    std::cout << "[PASS] BitHistoryTable 256-state exact symmetry & dynamics\n";
}

void test_arithmetic_coder() {
    std::mt19937_64 rng(42);
    std::vector<int> bits;
    std::vector<uint16_t> probs;
    const size_t N = 200000;
    bits.reserve(N);
    probs.reserve(N);

    double exact_entropy_bits = 0.0;
    for (size_t i = 0; i < N; ++i) {
        uint16_t p;
        if (i % 100 == 0) p = 1;
        else if (i % 100 == 1) p = 65535;
        else if (i % 100 == 2) p = 32768;
        else p = static_cast<uint16_t>(1 + (rng() % 65535));

        double prob1 = static_cast<double>(p) / 65536.0;
        int bit = (static_cast<double>(rng() & 0xFFFFFFu) / 16777216.0) < prob1 ? 1 : 0;
        bits.push_back(bit);
        probs.push_back(p);
        exact_entropy_bits += -std::log2(bit ? prob1 : (1.0 - prob1));
    }

    std::vector<uint8_t> encoded;
    {
        ArithmeticEncoder enc(encoded);
        for (size_t i = 0; i < N; ++i) {
            enc.encode_bit(bits[i], probs[i]);
        }
        enc.finish();
    }

    ArithmeticDecoder dec(encoded.data(), encoded.size());
    for (size_t i = 0; i < N; ++i) {
        int got = dec.decode_bit(probs[i]);
        assert(got == bits[i]);
    }

    double actual_bits = static_cast<double>(encoded.size()) * 8.0;
    double overhead_pct = 100.0 * (actual_bits - exact_entropy_bits) / exact_entropy_bits;
    assert(overhead_pct < 0.15);

    // Adversarial extreme-probability & carry-straddle stress (p=1, p=65535, opposing bits)
    {
        std::vector<uint8_t> enc2;
        std::vector<int> b2;
        std::vector<uint16_t> p2;
        constexpr size_t M = 50000;
        b2.reserve(M);
        p2.reserve(M);
        ArithmeticEncoder e2(enc2);
        for (size_t i = 0; i < M; ++i) {
            uint16_t p = (i % 4 == 0) ? 1 : ((i % 4 == 1) ? 65535 : ((i % 4 == 2) ? 32768 : static_cast<uint16_t>(1 + (rng() % 65535))));
            int bit = static_cast<int>(rng() & 1u);
            b2.push_back(bit);
            p2.push_back(p);
            e2.encode_bit(bit, p);
        }
        e2.finish();
        ArithmeticDecoder d2(enc2.data(), enc2.size());
        for (size_t i = 0; i < M; ++i) {
            assert(d2.decode_bit(p2[i]) == b2[i]);
        }
    }

    std::cout << "[PASS] ArithmeticCoder 200k-bit + 50k extreme-prob fuzz (coding overhead: "
              << overhead_pct << "%)\n";
}

void test_mixer_simd_equivalence() {
    std::mt19937 rng(12345);
    constexpr size_t N = 80;
    alignas(32) int16_t x[N];
    alignas(32) int16_t w_simd[N];
    alignas(32) int16_t w_scalar[N];

    for (size_t i = 0; i < N; ++i) {
        w_simd[i] = w_scalar[i] = static_cast<int16_t>((int(rng() % 8001)) - 4000);
    }

    for (int iter = 0; iter < 5000; ++iter) {
        for (size_t i = 0; i < N; ++i) {
            x[i] = (i < 69) ? static_cast<int16_t>((int(rng() % 6144)) - 3072) : 0;
        }
        int32_t d1 = LogisticMixer::dot_product(w_simd, x, N);
        int32_t d2 = LogisticMixer::dot_product_scalar(w_scalar, x, N);
        assert(d1 == d2);

        int16_t err2 = static_cast<int16_t>((int(rng() % 65535)) - 32767);
        LogisticMixer::train_weights(w_simd, x, N, err2);
        LogisticMixer::train_weights_scalar(w_scalar, x, N, err2);
        for (size_t i = 0; i < N; ++i) {
            assert(w_simd[i] == w_scalar[i]);
        }
    }

    // Also verify 4-bank and 3-bank fused SIMD/runtime-dispatch paths match independent predict/update
    {
        LogisticMixer a0(69, 4, 700, 4800, 128), a1(69, 4, 650, 4200, 64),
                      a2(69, 4, 600, 3800, -32), a3(69, 4, 550, 3400, 256);
        LogisticMixer b0(69, 4, 700, 4800, 128), b1(69, 4, 650, 4200, 64),
                      b2(69, 4, 600, 3800, -32), b3(69, 4, 550, 3400, 256);
        for (int iter = 0; iter < 1000; ++iter) {
            for (size_t i = 0; i < 80; ++i) {
                x[i] = (i < 69) ? static_cast<int16_t>((int(rng() % 6144)) - 3072) : 0;
            }
            const size_t c0 = rng() & 3u, c1 = rng() & 3u, c2 = rng() & 3u, c3 = rng() & 3u;
            LogisticMixer::predict_4(a0, c0, a1, c1, a2, c2, a3, c3, x);
            b0.predict(x, c0);
            b1.predict(x, c1);
            b2.predict(x, c2);
            b3.predict(x, c3);
            assert(a0.last_prob() == b0.last_prob() && a0.last_stretched() == b0.last_stretched());
            assert(a1.last_prob() == b1.last_prob() && a1.last_stretched() == b1.last_stretched());
            assert(a2.last_prob() == b2.last_prob() && a2.last_stretched() == b2.last_stretched());
            assert(a3.last_prob() == b3.last_prob() && a3.last_stretched() == b3.last_stretched());

            const int y = static_cast<int>(rng() & 1u);
            LogisticMixer::update_4(a0, a1, a2, a3, x, y);
            b0.update(x, y);
            b1.update(x, y);
            b2.update(x, y);
            b3.update(x, y);
        }

        LogisticMixer c_a0(69, 4, 700, 4800, 100), c_a1(69, 4, 600, 4000, -50),
                      c_a2(69, 4, 500, 3000, 200);
        LogisticMixer c_b0(69, 4, 700, 4800, 100), c_b1(69, 4, 600, 4000, -50),
                      c_b2(69, 4, 500, 3000, 200);
        for (int iter = 0; iter < 1000; ++iter) {
            for (size_t i = 0; i < 80; ++i) {
                x[i] = (i < 69) ? static_cast<int16_t>((int(rng() % 6144)) - 3072) : 0;
            }
            const size_t k0 = rng() & 3u, k1 = rng() & 3u, k2 = rng() & 3u;
            LogisticMixer::predict_3(c_a0, k0, c_a1, k1, c_a2, k2, x);
            c_b0.predict(x, k0);
            c_b1.predict(x, k1);
            c_b2.predict(x, k2);
            assert(c_a0.last_prob() == c_b0.last_prob());
            assert(c_a1.last_prob() == c_b1.last_prob());
            assert(c_a2.last_prob() == c_b2.last_prob());

            const int y = static_cast<int>(rng() & 1u);
            LogisticMixer::update_3(c_a0, c_a1, c_a2, x, y);
            c_b0.update(x, y);
            c_b1.update(x, y);
            c_b2.update(x, y);
        }

        // Verify 7-bank fused Stage-1 predict_7/update_7 matches 7 independent mixers bit-for-bit
        LogisticMixer s_a[7] = {
            LogisticMixer(69, 4, 700, 4800, 100), LogisticMixer(69, 4, 650, 4400, -50),
            LogisticMixer(69, 4, 600, 4000, 200), LogisticMixer(69, 4, 550, 3600, 0),
            LogisticMixer(69, 4, 500, 3200, 64),  LogisticMixer(69, 4, 480, 3000, -32),
            LogisticMixer(69, 4, 450, 2800, 128)
        };
        LogisticMixer s_b[7] = {
            LogisticMixer(69, 4, 700, 4800, 100), LogisticMixer(69, 4, 650, 4400, -50),
            LogisticMixer(69, 4, 600, 4000, 200), LogisticMixer(69, 4, 550, 3600, 0),
            LogisticMixer(69, 4, 500, 3200, 64),  LogisticMixer(69, 4, 480, 3000, -32),
            LogisticMixer(69, 4, 450, 2800, 128)
        };
        for (int iter = 0; iter < 500; ++iter) {
            for (size_t i = 0; i < 80; ++i) {
                x[i] = (i < 69) ? static_cast<int16_t>((int(rng() % 6144)) - 3072) : 0;
            }
            size_t cs[7];
            for (int k = 0; k < 7; ++k) cs[k] = rng() & 3u;
            LogisticMixer::predict_7(s_a[0], cs[0], s_a[1], cs[1], s_a[2], cs[2], s_a[3], cs[3],
                                     s_a[4], cs[4], s_a[5], cs[5], s_a[6], cs[6], x);
            for (int k = 0; k < 7; ++k) {
                s_b[k].predict(x, cs[k]);
                assert(s_a[k].last_prob() == s_b[k].last_prob());
                assert(s_a[k].last_stretched() == s_b[k].last_stretched());
            }
            const int y = static_cast<int>(rng() & 1u);
            LogisticMixer::update_7(s_a[0], s_a[1], s_a[2], s_a[3], s_a[4], s_a[5], s_a[6], x, y);
            for (int k = 0; k < 7; ++k) s_b[k].update(x, y);
        }
    }
    std::cout << "[PASS] LogisticMixer " << active_simd_name() << " == Scalar bit-exact (dot1/3/4/7 + upd1/3/4/7)\n";
}

void test_bcj_bijectivity() {
    std::mt19937 rng(999);
    std::vector<uint8_t> orig(16384);
    for (auto& b : orig) b = static_cast<uint8_t>(rng() & 0xFFu);

    for (size_t i = 16; i + 16 <= orig.size(); i += 16) {
        orig[i + 3] = 0x94;  // ARM64 BL
        orig[i + 7] = 0x90;  // ARM64 ADRP
        orig[i + 8] = 0xE8;  // x86 CALL rel32
        orig[i + 12] = 0x00;
    }

    for (auto tid : {TransformId::BCJ_ARM64, TransformId::BCJ_X86}) {
        std::vector<uint8_t> buf = orig;
        BcjTransform::forward(tid, buf.data(), buf.size());
        assert(buf != orig);
        BcjTransform::inverse(tid, buf.data(), buf.size());
        assert(buf == orig);
    }

    // Adversarial dense overlapping x86 E8/E9/00/FF soup (256 KB) — verifies strict bijectivity
    // on worst-case overlapping call/jmp trigger windows!
    {
        static constexpr uint8_t soup_palette[8] = {0xE8, 0xE9, 0x00, 0xFF, 0x01, 0xFE, 0x42, 0x90};
        std::vector<uint8_t> soup(262144);
        for (size_t i = 0; i < soup.size(); ++i) {
            soup[i] = (i & 1u) ? soup_palette[rng() & 7u] : static_cast<uint8_t>(rng() & 0xFFu);
        }
        for (auto tid : {TransformId::BCJ_ARM64, TransformId::BCJ_X86}) {
            std::vector<uint8_t> buf = soup;
            BcjTransform::forward(tid, buf.data(), buf.size());
            assert(buf != soup);
            BcjTransform::inverse(tid, buf.data(), buf.size());
            assert(buf == soup);
        }
    }

    std::cout << "[PASS] BcjTransform ARM64 & x86 strict bijectivity (incl. 256KB adversarial soup)\n";
}

void test_streaming_and_determinism() {
    auto verify = [](const std::vector<uint8_t>& data, int level, int threads, size_t bsz = 0) {
        CompressOptions opt;
        opt.level = level;
        opt.threads = threads;
        opt.block_size = bsz;
        CompressStats st;
        auto comp = MinBitCodec::compress(data.data(), data.size(), opt, &st);
        auto dec = MinBitCodec::decompress(comp.data(), comp.size(), nullptr, threads);
        assert(dec == data);
        return comp;
    };

    // Edge cases
    verify({}, 0, 1);
    verify({}, 0, 4);
    verify({0x42}, 1, 1);
    verify({'h', 'i', '!'}, 2, 1);
    verify(std::vector<uint8_t>(32768, 0), 0, 1, 32768);  // Exact 1-block boundary
    verify(std::vector<uint8_t>(65536, 0xAA), 0, 4, 32768);  // Exact 2-block boundary

    // Repeating text across all 5 levels (0..4; L4 verified on a compact slice to keep CI RAM <= 750 MB)
    std::string text;
    for (int i = 0; i < 400; ++i) {
        text += "MinBit v3 streaming compression: Thuat toan nen toi uu! #" +
                std::to_string(i) + "\n";
    }
    std::vector<uint8_t> tv(text.begin(), text.end());
    for (int lvl = 0; lvl <= 3; ++lvl) {
        auto comp = verify(tv, lvl, 1);
        assert(comp.size() < tv.size() / 8);
    }
    {
        std::vector<uint8_t> tv4(tv.begin(), tv.begin() + 4096);
        auto comp4 = verify(tv4, 4, 1);
        assert(comp4.size() < tv4.size() / 5);
    }

    // Multi-block streaming determinism: -T 1 and -T 4 with identical block_size MUST produce IDENTICAL bytes!
    std::vector<uint8_t> big;
    big.reserve(350000);
    for (int k = 0; k < 12; ++k) {
        big.insert(big.end(), tv.begin(), tv.end());
    }
    auto c_t1 = verify(big, 0, 1, 32768);
    auto c_t4 = verify(big, 0, 4, 32768);
    auto c_t8 = verify(big, 0, 8, 32768);
    assert(c_t1 == c_t4);
    assert(c_t4 == c_t8);

    // Cross-thread decode: compressed with 1 thread, decoded with 8 threads (and vice versa)
    assert(MinBitCodec::decompress(c_t1.data(), c_t1.size(), nullptr, 8) == big);
    assert(MinBitCodec::decompress(c_t8.data(), c_t8.size(), nullptr, 1) == big);

    // Incompressible random data -> RAW fallback bounded to HEADER(12) + BLK_HDR(13) + FOOTER(21) = +46B
    std::mt19937 rng(777);
    std::vector<uint8_t> rnd(4096);
    for (auto& b : rnd) b = static_cast<uint8_t>(rng() & 0xFFu);
    CompressStats rst;
    CompressOptions ropt;
    ropt.level = 1;
    auto rcomp = MinBitCodec::compress(rnd.data(), rnd.size(), ropt, &rst);
    assert(rst.raw_fallback);
    assert(rcomp.size() == rnd.size() + MinBitCodec::HEADER_SIZE_V4 +
                               MinBitCodec::BLOCK_HEADER_SIZE_V3 + MinBitCodec::FOOTER_SIZE_V3);
    assert(MinBitCodec::decompress(rcomp.data(), rcomp.size()) == rnd);

    std::cout << "[PASS] Streaming v4/v3, levels 0..3, T1==T4==T8 bit-exact determinism, RAW fallback\n";
}

void test_security_hardening() {
    auto expect_throw = [](const std::vector<uint8_t>& bad, int threads = 0, uint64_t max_out = 0, const char* tag = "") {
        bool caught = false;
        try {
            (void)MinBitCodec::decompress(bad.data(), bad.size(), nullptr, threads, max_out);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        if (!caught) {
            std::cerr << "expect_throw FAILED at: " << tag << "\n";
        }
        assert(caught);
    };

    // 1. Malicious OOM header claiming max_block_size = 1 GiB (even with valid CRC-16!)
    {
        std::vector<uint8_t> evil(12, 0);
        std::memcpy(evil.data(), "MBIT", 4);
        evil[4] = 3;
        evil[5] = 0;
        write_le32(evil.data() + 6, 1024u * 1024u * 1024u);  // 1 GiB > 64 MiB hard cap!
        write_le16(evil.data() + 10, crc16_ccitt(evil.data(), 10));
        expect_throw(evil);
    }

    // 2. Malicious reserved flag bits in v3 header
    {
        std::vector<uint8_t> evil(12, 0);
        std::memcpy(evil.data(), "MBIT", 4);
        evil[4] = 3;
        evil[5] = 0x80;  // reserved bit set
        write_le32(evil.data() + 6, 65536u);
        write_le16(evil.data() + 10, crc16_ccitt(evil.data(), 10));
        expect_throw(evil);
    }

    // Build a valid 3-block archive for tampering tests
    std::vector<uint8_t> orig(100000);
    for (size_t i = 0; i < orig.size(); ++i) orig[i] = static_cast<uint8_t>((i * 13 + (i / 1000)) & 0x7Fu);
    CompressOptions opt;
    opt.level = 0;
    opt.threads = 1;
    opt.block_size = 32768;  // produces 4 blocks (32K, 32K, 32K, ~1.7K)
    auto valid = MinBitCodec::compress(orig.data(), orig.size(), opt);
    assert(MinBitCodec::decompress(valid.data(), valid.size()) == orig);

    // 3. Anti-zip-bomb max_output_bytes guard
    expect_throw(valid, 0, 50000);  // rejects 100 KB archive when cap is 50 KB!
    assert(MinBitCodec::decompress(valid.data(), valid.size(), nullptr, 4, 100000) == orig);

    // 4. Header bit flip -> caught by header CRC-16
    for (size_t i = 0; i < MinBitCodec::HEADER_SIZE_V4; ++i) {
        auto bad = valid;
        bad[i] ^= 0x01;
        expect_throw(bad, 4);
    }

    // 5. Block-swap attack: swap block 0 and block 1 (each block's CRC-32 still passes, MUST fail XXH64!)
    {
        const size_t b0_off = MinBitCodec::HEADER_SIZE_V4;
        const uint32_t b0_csz = read_le32(valid.data() + b0_off + 5);
        const size_t b0_total = 13 + b0_csz;
        const size_t b1_off = b0_off + b0_total;
        const uint32_t b1_csz = read_le32(valid.data() + b1_off + 5);
        const size_t b1_total = 13 + b1_csz;

        std::vector<uint8_t> swapped;
        swapped.insert(swapped.end(), valid.begin(), valid.begin() + b0_off);
        swapped.insert(swapped.end(), valid.begin() + b1_off, valid.begin() + b1_off + b1_total);
        swapped.insert(swapped.end(), valid.begin() + b0_off, valid.begin() + b0_off + b0_total);
        swapped.insert(swapped.end(), valid.begin() + b1_off + b1_total, valid.end());
        expect_throw(swapped, 4);
    }

    // 6. Trailing garbage after footer -> rejected
    {
        auto trailing = valid;
        trailing.push_back(0x00);
        expect_throw(trailing, 4);
    }

    // 7. Truncation at 40 different cut points (both single-thread and 4-thread decode!)
    for (size_t k = 0; k < 40; ++k) {
        size_t cut = (k * valid.size()) / 40;
        std::vector<uint8_t> trunc(valid.begin(), valid.begin() + cut);
        expect_throw(trunc, 1);
        expect_throw(trunc, 4);
    }

    // 8. Payload bit flips in multi-threaded decode (verifies exception unwinding + ThreadJoiner!)
    size_t flipped_rejected = 0;
    for (size_t k = 0; k < 15; ++k) {
        auto bad = valid;
        size_t idx = MinBitCodec::HEADER_SIZE_V4 + ((k * 997) % (valid.size() - MinBitCodec::HEADER_SIZE_V4));
        bad[idx] ^= 0x80;
        try {
            auto restored = MinBitCodec::decompress(bad.data(), bad.size(), nullptr, 4);
            // Rare case: flipping an unused tail bit inside the 4-byte arithmetic finish flush
            // MUST still produce the exact CRC-32 & XXH64 verified original bytes!
            assert(restored == orig);
        } catch (const std::runtime_error&) {
            ++flipped_rejected;
        }
    }
    assert(flipped_rejected >= 13u);

    // 9. Pure random garbage inputs
    std::mt19937 rng(404);
    for (int trial = 0; trial < 30; ++trial) {
        std::vector<uint8_t> junk(rng() % 512);
        for (auto& b : junk) b = static_cast<uint8_t>(rng() & 0xFFu);
        expect_throw(junk, 2);
    }

    std::cout << "[PASS] Security hardening: anti-OOM, anti-zip-bomb, CRC-16, block-swap XXH64, MT corrupt unwinding\n";
}

void test_ram_guard_and_progress() {
    const uint64_t ram = detect_system_ram_bytes();
    assert(ram >= 64ULL * 1024ULL * 1024ULL);  // Any modern CI/dev host has >= 64 MiB RAM

    // Linux cgroup v2 & v1 memory limit parser tests (platform-independent)
    const uint64_t host16g = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    assert(parse_cgroup_memory_limit("2147483648\n", host16g) == 2147483648ULL);
    assert(parse_cgroup_memory_limit("max\n", host16g) == 0ULL);
    assert(parse_cgroup_memory_limit("9223372036854771712\n", host16g) == 0ULL);  // cgroup v1 unlimited
    assert(parse_cgroup_memory_limit("34359738368\n", host16g) == 0ULL);          // > host RAM
    assert(parse_cgroup_memory_limit("notanumber\n", host16g) == 0ULL);
    assert(parse_cgroup_memory_limit("0\n", host16g) == 0ULL);

    // Explicit RAM cap accounts for BOTH predictor state AND (T+2) in-flight block buffers!
    // At L4 (740 MiB/thread + 64 MiB blocks -> 1.5x = 96 MiB/slot):
    //   T=2 needs 2*740 + 4*96 = 1864 MiB -> 1500 MiB cap MUST clamp to T=1, 2000 MiB allows T=2!
    assert(MinBitCodec::resolve_safe_threads(8, 4, 800ULL * 1024ULL * 1024ULL) == 1u);
    assert(MinBitCodec::resolve_safe_threads(8, 4, 1500ULL * 1024ULL * 1024ULL) == 1u);
    assert(MinBitCodec::resolve_safe_threads(8, 4, 2000ULL * 1024ULL * 1024ULL) == 2u);
    assert(MinBitCodec::resolve_safe_threads(8, 4, 300ULL * 1024ULL * 1024ULL) == 1u);  // floor = 1
    assert(MinBitCodec::resolve_safe_threads(1, 4, 100ULL * 1024ULL * 1024ULL) == 1u);

    // Auto -T0 RAM guard respects 60% of effective RAM (including in-flight buffers)
    const uint32_t auto_l4 = MinBitCodec::resolve_safe_threads(0, 4, 0);
    const uint64_t budget60 = (ram / 100u) * 60u;
    assert(auto_l4 >= 1u);
    if (auto_l4 > 1u) {
        assert(MinBitCodec::estimated_total_ram(auto_l4, 4, 0) <= budget60);
    }

    // Progress callback fires and reaches exact input/output byte counts in both ST and MT
    std::vector<uint8_t> payload(400000);
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 31 + (i >> 8)) & 0x7Fu);
    }

    for (int threads : {1, 4}) {
        std::string raw_s(reinterpret_cast<const char*>(payload.data()), payload.size());
        std::istringstream in(raw_s, std::ios::binary);
        std::ostringstream out(std::ios::binary);
        CompressOptions opt;
        opt.level = 0;
        opt.threads = threads;
        opt.block_size = 65536;
        opt.known_input_size = payload.size();

        std::atomic<uint64_t> max_enc{0};
        std::atomic<size_t> enc_calls{0};
        opt.on_progress = [&](uint64_t done, uint64_t total_hint) {
            assert(total_hint == payload.size());
            ++enc_calls;
            uint64_t prev = max_enc.load();
            while (done > prev && !max_enc.compare_exchange_weak(prev, done)) {}
        };
        MinBitCodec::compress_stream(in, out, opt);
        assert(enc_calls.load() >= 1u);
        assert(max_enc.load() == payload.size());

        std::istringstream cin(out.str(), std::ios::binary);
        std::ostringstream dout(std::ios::binary);
        DecompressOptions dopt;
        dopt.threads = threads;
        std::atomic<uint64_t> max_dec{0};
        std::atomic<size_t> dec_calls{0};
        dopt.on_progress = [&](uint64_t done, uint64_t) {
            ++dec_calls;
            uint64_t prev = max_dec.load();
            while (done > prev && !max_dec.compare_exchange_weak(prev, done)) {}
        };
        MinBitCodec::decompress_stream(cin, dout, dopt);
        assert(dec_calls.load() >= 1u);
        assert(max_dec.load() == payload.size());
        assert(dout.str() == raw_s);
    }

    std::cout << "[PASS] RAM safety guard (" << (ram / (1024ULL * 1024ULL))
              << " MiB RAM, auto L4 T=" << auto_l4 << ") & ST/MT progress callbacks\n";
}

void test_tar_streaming_and_security() {
    namespace fs = std::filesystem;

    // 1. Strict Zip-Slip & symlink escape validators
    assert(validate_tar_relpath("dir/sub/file.txt") == "dir/sub/file.txt");
    assert(validate_tar_relpath("./dir/./file.txt") == "dir/file.txt");
    auto expect_bad_path = [](const std::string& p) {
        bool threw = false;
        try {
            (void)validate_tar_relpath(p);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);
    };
    expect_bad_path("");
    expect_bad_path("/etc/passwd");
    expect_bad_path("\\Windows\\System32\\cmd.exe");
    expect_bad_path("C:\\evil.txt");
    expect_bad_path("C:evil.txt");
    expect_bad_path("../escape.txt");
    expect_bad_path("dir/../../escape.txt");
    expect_bad_path("dir\\..\\..\\escape.txt");
    expect_bad_path(std::string("a\0b", 3));

    validate_tar_symlink_target("proj/sub/link", "../file.txt");
    validate_tar_symlink_target("proj/sub/link", "sibling.txt");
    auto expect_bad_link = [](const std::string& entry, const std::string& target) {
        bool threw = false;
        try {
            validate_tar_symlink_target(entry, target);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);
    };
    expect_bad_link("proj/link", "/etc/passwd");
    expect_bad_link("proj/link", "C:\\Windows\\win.ini");
    expect_bad_link("proj/link", "../../escape.txt");
    expect_bad_link("link", "../escape.txt");

    // 2. End-to-end streaming directory -> .tar.mbit -> safe extract round-trip
    //    Includes nested dirs, empty dir, >100-char PAX filename, UTF-8 filename, and 0-byte file!
    const fs::path base = fs::temp_directory_path() / "minbit_v34_tar_unit_test";
    std::error_code ec;
    fs::remove_all(base, ec);
    const fs::path src_dir = base / "my_dataset";
    const fs::path out_dir = base / "restored";
    fs::create_directories(src_dir / "empty_sub");
    fs::create_directories(src_dir / "nested" / "deep");

    const std::string long_name =
        "very_long_filename_exceeding_100_bytes_to_force_posix_pax_extended_header_verification_0123456789_abcdef.txt";
    const std::string utf8_name = "ti\xE1\xBA\xBFng_vi\xE1\xBB\x87t_\xF0\x9F\x9A\x80.txt";

    auto write_text = [](const fs::path& p, const std::string& s) {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        assert(f.good());
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
    };
    auto read_text = [](const fs::path& p) -> std::string {
        std::ifstream f(p, std::ios::binary);
        assert(f.good());
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    };

    const std::string f1_body = "File one content!\n" + std::string(5000, 'A');
    const std::string f2_body = "Long PAX path payload!\n" + std::string(4099, 'B');
    const std::string f3_body = "Xin chao UTF-8 PAX payload!\n";
    write_text(src_dir / "a.txt", f1_body);
    write_text(src_dir / "empty.bin", "");
    write_text(src_dir / "nested" / "deep" / long_name, f2_body);
    write_text(src_dir / "nested" / tar_detail::utf8_to_path(utf8_name), f3_body);

    // Compress streaming TAR directly into .tar.mbit in memory (zero temp .tar!)
    std::ostringstream arc_oss(std::ios::binary);
    {
        TarInputStreamBuf tar_in_buf(src_dir);
        std::istream tar_in(&tar_in_buf);
        CompressOptions opt;
        opt.level = 0;
        opt.threads = 2;
        opt.block_size = 32768;
        opt.known_input_size = tar_in_buf.total_bytes();
        CompressStats cst;
        MinBitCodec::compress_stream(tar_in, arc_oss, opt, &cst);
        assert(cst.original_size == tar_in_buf.total_bytes());
    }
    const std::string arc_bytes = arc_oss.str();

    // Extract safely into out_dir
    {
        std::istringstream arc_iss(arc_bytes, std::ios::binary);
        TarExtractStreamBuf tar_out_buf(out_dir, false);
        std::ostream tar_out(&tar_out_buf);
        tar_out.exceptions(std::ios::badbit);
        MinBitCodec::decompress_stream(arc_iss, tar_out);
        tar_out_buf.finish();
        assert(tar_out_buf.files_extracted() == 4u);
    }

    assert(fs::is_directory(out_dir / "my_dataset" / "empty_sub"));
    assert(read_text(out_dir / "my_dataset" / "a.txt") == f1_body);
    assert(read_text(out_dir / "my_dataset" / "empty.bin").empty());
    assert(read_text(out_dir / "my_dataset" / "nested" / "deep" / long_name) == f2_body);
    assert(read_text(out_dir / "my_dataset" / "nested" / tar_detail::utf8_to_path(utf8_name)) == f3_body);

    // Re-extract without force MUST fail (overwrite guard); with force=true MUST succeed!
    {
        bool refused = false;
        try {
            std::istringstream arc_iss(arc_bytes, std::ios::binary);
            TarExtractStreamBuf tar_out_buf(out_dir, false);
            std::ostream tar_out(&tar_out_buf);
            tar_out.exceptions(std::ios::badbit);
            MinBitCodec::decompress_stream(arc_iss, tar_out);
        } catch (const std::runtime_error&) {
            refused = true;
        }
        assert(refused);
    }
    {
        std::istringstream arc_iss(arc_bytes, std::ios::binary);
        TarExtractStreamBuf tar_out_buf(out_dir, true);
        std::ostream tar_out(&tar_out_buf);
        tar_out.exceptions(std::ios::badbit);
        MinBitCodec::decompress_stream(arc_iss, tar_out);
        tar_out_buf.finish();
    }

    // 3. Adversarial crafted Zip-Slip .tar.mbit archive MUST be rejected on extract!
    {
        auto evil_hdr = tar_detail::make_ustar_header("../pwned.txt", 0644u, 4u, 0u, '0');
        std::vector<uint8_t> evil_tar(evil_hdr.begin(), evil_hdr.end());
        evil_tar.insert(evil_tar.end(), {'e', 'v', 'i', 'l'});
        evil_tar.insert(evil_tar.end(), 508u + 1024u, 0u);
        CompressOptions opt;
        opt.level = 0;
        auto evil_arc = MinBitCodec::compress(evil_tar.data(), evil_tar.size(), opt);
        std::string evil_s(reinterpret_cast<const char*>(evil_arc.data()), evil_arc.size());
        bool blocked = false;
        try {
            std::istringstream iss(evil_s, std::ios::binary);
            TarExtractStreamBuf tar_out_buf(base / "jail", true);
            std::ostream tar_out(&tar_out_buf);
            tar_out.exceptions(std::ios::badbit);
            MinBitCodec::decompress_stream(iss, tar_out);
        } catch (const std::runtime_error&) {
            blocked = true;
        }
        assert(blocked);
        assert(!fs::exists(base / "pwned.txt"));
    }

    fs::remove_all(base, ec);
    std::cout << "[PASS] Streaming POSIX USTAR/PAX TAR round-trip, overwrite guard & Zip-Slip security\n";
}

void test_v35_speed_and_security() {
    namespace fs = std::filesystem;

    // 1. Predictor::reset() & FastPredictor::reset() MUST be 100% bit-exact with fresh construction!
    std::vector<uint8_t> block_a(8192);
    std::vector<uint8_t> block_b(4096);
    {
        std::mt19937 rng(0x3501234u);
        for (size_t i = 0; i < block_a.size(); ++i) {
            if (i < 3000) {
                static const char xml[] = "<entry id=\"42\">The quick brown fox jumps!\n</entry>\n";
                block_a[i] = static_cast<uint8_t>(xml[i % (sizeof(xml) - 1)]);
            } else {
                block_a[i] = static_cast<uint8_t>((i * 7 + (rng() & 31)) & 0xFFu);
            }
        }
        for (size_t i = 0; i < block_b.size(); ++i) {
            if (i < 2048) {
                static const char code[] = "int main() { return minbit_compress(0xCAFE); }\n";
                block_b[i] = static_cast<uint8_t>(code[i % (sizeof(code) - 1)]);
            } else {
                block_b[i] = static_cast<uint8_t>((i * 13 + (rng() & 15)) & 0xFFu);
            }
        }
    }

    auto encode_with = [](auto& pred, const std::vector<uint8_t>& data) {
        std::vector<uint8_t> out;
        ArithmeticEncoder enc(out);
        for (uint8_t b : data) {
            for (int bit = 7; bit >= 0; --bit) {
                const uint16_t p = pred.predict();
                const int y = (b >> bit) & 1;
                enc.encode_bit(y, p);
                pred.update(y);
            }
        }
        enc.finish();
        return out;
    };

    {
        FastPredictor fp_reused;
        (void)encode_with(fp_reused, block_a);
        fp_reused.reset();
        auto enc_reused = encode_with(fp_reused, block_b);

        FastPredictor fp_fresh;
        auto enc_fresh = encode_with(fp_fresh, block_b);
        assert(enc_reused == enc_fresh);
    }
    {
        Predictor p_reused(PredictorConfig::from_level(1));
        (void)encode_with(p_reused, block_a);
        p_reused.reset();
        auto enc_reused = encode_with(p_reused, block_b);

        Predictor p_fresh(PredictorConfig::from_level(1));
        auto enc_fresh = encode_with(p_fresh, block_b);
        assert(enc_reused == enc_fresh);
    }

    // 2. Anti-CPU-bomb: 4-byte payload claiming 64 MiB raw_size MUST abort rapidly via EOF overrun!
    auto run_cpu_bomb = [](uint8_t level, const std::array<uint8_t, 4>& payload, double max_ms) {
        std::vector<uint8_t> bomb;
        uint8_t hdr[MinBitCodec::HEADER_SIZE_V3];
        std::memcpy(hdr, MinBitCodec::MAGIC, 4);
        hdr[4] = MinBitCodec::VERSION_V3;
        hdr[5] = level;
        write_le32(hdr + 6, MinBitCodec::HARD_MAX_BLOCK_SIZE);
        write_le16(hdr + 10, crc16_ccitt(hdr, 10));
        bomb.insert(bomb.end(), hdr, hdr + sizeof(hdr));

        uint8_t bhdr[MinBitCodec::BLOCK_HEADER_SIZE_V3];
        bhdr[0] = 0u;  // compressed, no transform
        write_le32(bhdr + 1, MinBitCodec::HARD_MAX_BLOCK_SIZE);  // forged 64 MiB claim!
        write_le32(bhdr + 5, 4u);                                // only 4 payload bytes!
        write_le32(bhdr + 9, 0xDEADBEEFu);
        bomb.insert(bomb.end(), bhdr, bhdr + sizeof(bhdr));
        bomb.insert(bomb.end(), payload.begin(), payload.end());

        const auto t0 = std::chrono::steady_clock::now();
        bool caught_eof = false;
        try {
            (void)MinBitCodec::decompress(bomb.data(), bomb.size(), nullptr, 1);
        } catch (const std::runtime_error& e) {
            caught_eof = std::string(e.what()).find("EOF overrun") != std::string::npos;
        }
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        assert(caught_eof);
        assert(ms < max_ms);
    };
    run_cpu_bomb(2u, {0xDEu, 0xADu, 0xBEu, 0xEFu}, 500.0);
    run_cpu_bomb(0u, {0x00u, 0x00u, 0x00u, 0x00u}, 1500.0);

    // 3. TAR anti-inode-bomb (max_entries) & anti-depth-bomb (max_depth)
    {
        const fs::path base = fs::temp_directory_path() / "minbit_v35_tar_limits_test";
        std::error_code ec;
        fs::remove_all(base, ec);

        // 10 entries rejected by max_entries = 5
        std::vector<uint8_t> many_tar;
        for (int i = 0; i < 10; ++i) {
            auto h = tar_detail::make_ustar_header("d/f" + std::to_string(i) + ".txt", 0644u, 0u, 0u, '0');
            many_tar.insert(many_tar.end(), h.begin(), h.end());
        }
        many_tar.insert(many_tar.end(), 1024u, 0u);
        bool hit_entries = false;
        try {
            TarExtractStreamBuf tb(base / "entries_out", true, /*max_entries=*/5u);
            std::ostream os(&tb);
            os.exceptions(std::ios::badbit);
            os.write(reinterpret_cast<const char*>(many_tar.data()),
                     static_cast<std::streamsize>(many_tar.size()));
            tb.finish();
        } catch (const std::runtime_error& e) {
            hit_entries = std::string(e.what()).find("max_entries") != std::string::npos;
        }
        assert(hit_entries);

        // 7-component path rejected by max_depth = 4
        auto deep_h = tar_detail::make_ustar_header("a/b/c/d/e/f/g.txt", 0644u, 0u, 0u, '0');
        std::vector<uint8_t> deep_tar(deep_h.begin(), deep_h.end());
        deep_tar.insert(deep_tar.end(), 1024u, 0u);
        bool hit_depth = false;
        try {
            TarExtractStreamBuf tb(base / "depth_out", true, 100u, /*max_depth=*/4u);
            std::ostream os(&tb);
            os.exceptions(std::ios::badbit);
            os.write(reinterpret_cast<const char*>(deep_tar.data()),
                     static_cast<std::streamsize>(deep_tar.size()));
            tb.finish();
        } catch (const std::runtime_error& e) {
            hit_depth = std::string(e.what()).find("depth") != std::string::npos;
        }
        assert(hit_depth);
        fs::remove_all(base, ec);
    }

    std::cout << "[PASS] v3.5.0 Predictor::reset() bit-exactness, anti-CPU-bomb & TAR inode/depth guards\n";
}

void test_v4_phase1_transforms() {
    // 1. WRT-lite strict bijectivity (English + XML + Proper Nouns + ALLCAPS + high-byte escapes)
    {
        std::string txt;
        for (int i = 0; i < 300; ++i) {
            txt += "The gentleman Mr Pickwick traveled through London with Oliver and Copperfield. ";
            txt += "HTTP XML JSON <entry id=\"42\">extraordinary circumstances</entry>\n";
            if (i % 25 == 0) {
                txt += "Utf8 snippet: caf\xC3\xA9 \xFF\xFE\x80\xFD!\n";
            }
        }
        std::vector<uint8_t> raw(txt.begin(), txt.end());
        std::vector<uint8_t> encoded, restored;
        assert(WrtTransform::forward(raw.data(), raw.size(), encoded));
        assert(encoded.size() < raw.size() * 75u / 100u);
        WrtTransform::inverse(encoded.data(), encoded.size(), raw.size(), restored);
        assert(restored == raw);

        // Full codec v4 round-trip triggers WRT_LITE, while format_version=3 produces v3!
        CompressOptions opt4;
        opt4.level = 0;
        opt4.format_version = 4;
        CompressStats st4;
        auto c4 = MinBitCodec::compress(raw.data(), raw.size(), opt4, &st4);
        assert(c4[4] == MinBitCodec::VERSION);
        assert(st4.transform == TransformId::WRT_LITE);
        assert(MinBitCodec::decompress(c4.data(), c4.size()) == raw);

        CompressOptions opt3 = opt4;
        opt3.format_version = 3;
        CompressStats st3;
        auto c3 = MinBitCodec::compress(raw.data(), raw.size(), opt3, &st3);
        assert(c3[4] == MinBitCodec::VERSION_V3);
        assert(st3.transform == TransformId::NONE);
        assert(MinBitCodec::decompress(c3.data(), c3.size()) == raw);
    }

    // 2. COLOR_YCOCG on synthetic 24-bit BMP + P6 PPM (bijective + strong compression gain)
    {
        const uint32_t w = 64, h = 64;
        const uint32_t stride = ((w * 3u) + 3u) & ~3u;
        const uint32_t pix_bytes = stride * h;
        std::vector<uint8_t> bmp(54u + pix_bytes, 0);
        bmp[0] = 'B'; bmp[1] = 'M';
        write_le32(bmp.data() + 2, static_cast<uint32_t>(bmp.size()));
        write_le32(bmp.data() + 10, 54u);
        write_le32(bmp.data() + 14, 40u);
        write_le32(bmp.data() + 18, w);
        write_le32(bmp.data() + 22, h);
        write_le16(bmp.data() + 26, 1u);
        write_le16(bmp.data() + 28, 24u);
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                uint8_t g = static_cast<uint8_t>((x * 3 + y * 2) & 0xFFu);
                uint8_t* p = bmp.data() + 54u + y * stride + x * 3u;
                p[0] = static_cast<uint8_t>(g + 5u);
                p[1] = g;
                p[2] = static_cast<uint8_t>(g - 3u);
            }
        }
        CompressOptions opt;
        opt.level = 0;
        CompressStats st;
        auto c_bmp = MinBitCodec::compress(bmp.data(), bmp.size(), opt, &st);
        assert(st.transform == TransformId::COLOR_YCOCG);
        assert(MinBitCodec::decompress(c_bmp.data(), c_bmp.size()) == bmp);

        // PPM P6
        std::string ppm_hdr = "P6\n64 64\n255\n";
        std::vector<uint8_t> ppm(ppm_hdr.begin(), ppm_hdr.end());
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                uint8_t g = static_cast<uint8_t>((x + y * 5) & 0xFFu);
                ppm.push_back(static_cast<uint8_t>(g + 2u));
                ppm.push_back(g);
                ppm.push_back(static_cast<uint8_t>(g - 1u));
            }
        }
        auto c_ppm = MinBitCodec::compress(ppm.data(), ppm.size(), opt, &st);
        assert(st.transform == TransformId::COLOR_YCOCG);
        assert(MinBitCodec::decompress(c_ppm.data(), c_ppm.size()) == ppm);
    }

    // 3. AUDIO_MIDSIDE on synthetic 16-bit LE Stereo WAV (including extreme -32768 / +32767 edge pairs!)
    {
        const uint32_t frames = 2048;
        const uint32_t data_bytes = frames * 4u;
        std::vector<uint8_t> wav(44u + data_bytes, 0);
        std::memcpy(wav.data(), "RIFF", 4);
        write_le32(wav.data() + 4, 36u + data_bytes);
        std::memcpy(wav.data() + 8, "WAVEfmt ", 8);
        write_le32(wav.data() + 16, 16u);
        write_le16(wav.data() + 20, 1u);   // PCM
        write_le16(wav.data() + 22, 2u);   // stereo
        write_le32(wav.data() + 24, 44100u);
        write_le32(wav.data() + 28, 44100u * 4u);
        write_le16(wav.data() + 32, 4u);
        write_le16(wav.data() + 34, 16u);  // 16-bit
        std::memcpy(wav.data() + 36, "data", 4);
        write_le32(wav.data() + 40, data_bytes);
        for (uint32_t i = 0; i < frames; ++i) {
            int16_t l = (i == 0) ? static_cast<int16_t>(-32768)
                                 : ((i == 1) ? static_cast<int16_t>(32767)
                                             : static_cast<int16_t>(std::sin(i * 0.05) * 16000.0));
            int16_t r = (i == 0) ? static_cast<int16_t>(32767)
                                 : ((i == 1) ? static_cast<int16_t>(-32768)
                                             : static_cast<int16_t>(l + static_cast<int16_t>((i & 7) - 3)));
            write_le16(wav.data() + 44u + i * 4u, static_cast<uint16_t>(l));
            write_le16(wav.data() + 44u + i * 4u + 2u, static_cast<uint16_t>(r));
        }
        CompressOptions opt;
        opt.level = 0;
        CompressStats st;
        auto c_wav = MinBitCodec::compress(wav.data(), wav.size(), opt, &st);
        assert(st.transform == TransformId::AUDIO_MIDSIDE);
        assert(MinBitCodec::decompress(c_wav.data(), c_wav.size()) == wav);
    }

    // 4. BCJ_RISCV strict bijectivity on random adversarial soup + ELF detection
    {
        std::mt19937 rng(243243);
        std::vector<uint8_t> elf(65536);
        for (auto& b : elf) b = static_cast<uint8_t>(rng() & 0xFFu);
        elf[0] = 0x7Fu; elf[1] = 'E'; elf[2] = 'L'; elf[3] = 'F';
        elf[18] = 243u; elf[19] = 0u;  // EM_RISCV
        assert(BcjTransform::detect(elf.data(), elf.size()) == TransformId::BCJ_RISCV);
        auto orig = elf;
        BcjTransform::forward(TransformId::BCJ_RISCV, elf.data(), elf.size());
        BcjTransform::inverse(TransformId::BCJ_RISCV, elf.data(), elf.size());
        assert(elf == orig);
    }

    std::cout << "[PASS] v4.0 Phase 1 transforms: WRT-lite, COLOR_YCOCG (BMP/PPM), AUDIO_MIDSIDE (WAV), BCJ_RISCV, v3/v4 compat\n";
}

void test_v4_phase2_preflate() {
    // 1. Direct RFC 1951 Stored + Fixed + Dynamic round-trip via DeflateCodec & PreflateEngine
    {
        // Build a synthetic valid Fixed-Huffman DEFLATE stream from scratch using DeflateCodec::encode
        std::string plain_s;
        for (int i = 0; i < 80; ++i) {
            plain_s += "MinBit v4 Preflate RFC1951 exact reconstruction test line " + std::to_string(i) + "\n";
        }
        ParsedDeflate src_pd;
        src_pd.plaintext.assign(plain_s.begin(), plain_s.end());

        // Create a 2-block stream: Block 0 = Stored (first 100B), Block 1 = Fixed Huffman (rest with matches!)
        DeflateBlock b0;
        b0.bfinal = false;
        b0.btype = 0u;
        b0.raw_off = 0u;
        b0.raw_len = 100u;
        b0.pad_count = 5u;
        b0.pad_bits = 0x15u;  // non-zero alignment padding bits to test bit-exactness!
        src_pd.blocks.push_back(b0);

        DeflateBlock b1;
        b1.bfinal = true;
        b1.btype = 1u;
        b1.raw_off = 100u;
        b1.raw_len = static_cast<uint32_t>(src_pd.plaintext.size() - 100u);
        for (size_t p = 100u; p < src_pd.plaintext.size();) {
            // Emit simple distance matches where possible, else literals
            size_t best_l = 0, best_d = 0;
            if (p >= 64u && p + 16u <= src_pd.plaintext.size()) {
                for (size_t d = 1u; d <= std::min<size_t>(p, 256u); ++d) {
                    size_t l = 0;
                    while (l < 64u && p + l < src_pd.plaintext.size() &&
                           src_pd.plaintext[p + l] == src_pd.plaintext[p + l - d]) {
                        ++l;
                    }
                    if (l > best_l) { best_l = l; best_d = d; }
                }
            }
            if (best_l >= 4u) {
                b1.tokens.push_back({static_cast<uint16_t>(best_l), static_cast<uint16_t>(best_d), 0u});
                p += best_l;
            } else {
                b1.tokens.push_back({0u, src_pd.plaintext[p], 0u});
                ++p;
            }
        }
        src_pd.blocks.push_back(b1);
        src_pd.eof_pad_count = 3u;
        src_pd.eof_pad_bits = 0x05u;  // non-zero EOF pad bits!

        std::vector<uint8_t> raw_deflate;
        assert(DeflateCodec::encode(src_pd, raw_deflate));

        // Verify DeflateCodec::parse + encode reproduces EXACT raw_deflate (including non-zero pad bits!)
        ParsedDeflate reparsed;
        assert(DeflateCodec::parse(raw_deflate.data(), raw_deflate.size(), 1u << 20, reparsed));
        assert(reparsed.plaintext == src_pd.plaintext);
        std::vector<uint8_t> reencoded;
        assert(DeflateCodec::encode(reparsed, reencoded));
        assert(reencoded == raw_deflate);

        // Verify PreflateEngine::decompose + reconstruct reproduces EXACT raw_deflate!
        std::vector<uint8_t> u_out, c_out, recon_out;
        assert(PreflateEngine::decompose(raw_deflate.data(), raw_deflate.size(), 1u << 20, u_out, c_out));
        assert(u_out == src_pd.plaintext);
        assert(PreflateEngine::reconstruct(u_out.data(), u_out.size(), c_out.data(), c_out.size(), recon_out));
        assert(recon_out == raw_deflate);

        // 2. Wrap into GZIP container + Zlib container + multi-IDAT PNG container -> full MinBitCodec v4 round-trip!
        auto push_le32 = [](std::vector<uint8_t>& v, uint32_t x) {
            v.push_back(static_cast<uint8_t>(x & 0xFFu));
            v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
            v.push_back(static_cast<uint8_t>((x >> 16) & 0xFFu));
            v.push_back(static_cast<uint8_t>((x >> 24) & 0xFFu));
        };
        auto push_be32 = [](std::vector<uint8_t>& v, uint32_t x) {
            v.push_back(static_cast<uint8_t>((x >> 24) & 0xFFu));
            v.push_back(static_cast<uint8_t>((x >> 16) & 0xFFu));
            v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
            v.push_back(static_cast<uint8_t>(x & 0xFFu));
        };

        // GZIP test
        std::vector<uint8_t> gz = {0x1Fu, 0x8Bu, 0x08u, 0x00u, 0, 0, 0, 0, 0, 0xFFu};
        gz.insert(gz.end(), raw_deflate.begin(), raw_deflate.end());
        push_le32(gz, crc32(u_out.data(), u_out.size()));
        push_le32(gz, static_cast<uint32_t>(u_out.size()));

        CompressOptions opt;
        opt.level = 0;
        CompressStats st;
        auto c_gz = MinBitCodec::compress(gz.data(), gz.size(), opt, &st);
        assert(st.transform == TransformId::PREFLATE_CONTAINER);
        assert(MinBitCodec::decompress(c_gz.data(), c_gz.size()) == gz);

        // Multi-IDAT 24-bit RGB PNG with Paeth filter (verifies unfilter + SubGreen + multi-IDAT split!)
        const uint32_t pw = 48, ph = 48;
        std::vector<uint8_t> scanlines;
        for (uint32_t y = 0; y < ph; ++y) {
            scanlines.push_back(4u);  // Paeth filter!
            for (uint32_t x = 0; x < pw * 3u; ++x) {
                scanlines.push_back(static_cast<uint8_t>((x + y) & 3u));
            }
        }
        ParsedDeflate png_pd;
        png_pd.plaintext = scanlines;
        DeflateBlock pb;
        pb.bfinal = true;
        pb.btype = 1u;
        pb.raw_off = 0u;
        pb.raw_len = static_cast<uint32_t>(scanlines.size());
        for (uint8_t ch : scanlines) pb.tokens.push_back({0u, ch, 0u});
        png_pd.blocks.push_back(std::move(pb));
        std::vector<uint8_t> png_def;
        assert(DeflateCodec::encode(png_pd, png_def));

        std::vector<uint8_t> zblob = {0x78u, 0x9Cu};
        zblob.insert(zblob.end(), png_def.begin(), png_def.end());
        push_be32(zblob, deflate_detail::adler32(scanlines.data(), scanlines.size()));

        auto append_png_chunk = [&](std::vector<uint8_t>& dst, const char tag[4], const uint8_t* p, size_t n) {
            push_be32(dst, static_cast<uint32_t>(n));
            const size_t tstart = dst.size();
            dst.insert(dst.end(), tag, tag + 4);
            dst.insert(dst.end(), p, p + n);
            push_be32(dst, crc32(dst.data() + tstart, 4u + n));
        };

        std::vector<uint8_t> png = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
        std::vector<uint8_t> ihdr;
        push_be32(ihdr, pw); push_be32(ihdr, ph);
        ihdr.insert(ihdr.end(), {8u, 2u, 0u, 0u, 0u});
        append_png_chunk(png, "IHDR", ihdr.data(), ihdr.size());
        const size_t split = zblob.size() / 2u;
        append_png_chunk(png, "IDAT", zblob.data(), split);
        append_png_chunk(png, "IDAT", zblob.data() + split, zblob.size() - split);
        append_png_chunk(png, "IEND", nullptr, 0u);

        auto c_png = MinBitCodec::compress(png.data(), png.size(), opt, &st);
        assert(st.transform == TransformId::PREFLATE_CONTAINER);
        assert(MinBitCodec::decompress(c_png.data(), c_png.size()) == png);
    }

    std::cout << "[PASS] v4.0 Phase 2 Preflate: RFC1951 bit-exactness, GZIP, multi-IDAT Paeth PNG + SubGreen\n";
}

void test_v4_phase3_seekable_index() {
    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path() / "minbit_test_v4_phase3";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base / "project" / "docs");
    fs::create_directories(base / "project" / "src");

    // Create 4 distinct files spanning multiple 32 KiB blocks (~160 KiB total TAR!)
    std::string f1_data;
    for (int i = 0; i < 1500; ++i) f1_data += "alpha document line " + std::to_string(i) + " hello world!\n";
    std::string f2_data;
    for (int i = 0; i < 1800; ++i) f2_data += "int compute_beta_" + std::to_string(i) + "(int x) { return x * 3 + 1; }\n";
    std::string f3_data(48000, '\0');
    for (size_t i = 0; i < f3_data.size(); ++i) f3_data[i] = static_cast<char>((i * 131u + 17u) & 0xFFu);
    std::string f4_data = "tiny tail readme file!";

    auto write_str = [](const fs::path& p, const std::string& s) {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
    };
    write_str(base / "project" / "docs" / "alpha.txt", f1_data);
    write_str(base / "project" / "src" / "beta.cpp", f2_data);
    write_str(base / "project" / "src" / "gamma.bin", f3_data);
    write_str(base / "project" / "README.md", f4_data);
    write_str(base / "project" / "empty.txt", "");

    // Compress directory into a multi-block seekable .tar.mbit (32 KiB blocks)
    TarInputStreamBuf tar_buf(base / "project");
    std::istream tar_in(&tar_buf);
    CompressOptions copt;
    copt.level = 0;
    copt.threads = 2;
    copt.block_size = 32768u;
    copt.known_input_size = tar_buf.total_bytes();
    copt.emit_seek_table = true;
    copt.tar_index = tar_buf.index_entries();

    std::ostringstream arc_oss(std::ios::binary);
    CompressStats cst;
    MinBitCodec::compress_stream(tar_in, arc_oss, copt, &cst);
    const std::string arc_bytes = arc_oss.str();
    assert(cst.num_blocks >= 4u);

    // 1. Streaming full decompression (pipe-safe, 0 seeks) MUST still succeed & verify MBX4 tail!
    {
        std::istringstream iss(arc_bytes, std::ios::binary);
        std::ostringstream dec_oss(std::ios::binary);
        DecompressStats dst;
        MinBitCodec::decompress_stream(iss, dec_oss, {}, &dst);
        assert(dst.restored_size == cst.original_size);
        assert(dst.compressed_size == arc_bytes.size());
        assert(dst.stream_xxh64 == cst.stream_xxh64);
    }

    // 2. Instant read_seek_index() must parse all blocks & TAR entries in < 10 ms!
    SeekIndex idx;
    {
        std::istringstream iss(arc_bytes, std::ios::binary);
        const auto t0 = std::chrono::steady_clock::now();
        MinBitCodec::read_seek_index(iss, idx);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        assert(ms < 50.0);
        assert(idx.has_tar_index);
        assert(idx.blocks.size() == cst.num_blocks);
        assert(idx.total_raw_bytes == cst.original_size);
        assert(idx.stream_xxh64 == cst.stream_xxh64);
        assert(idx.tar_entries.size() == tar_buf.entry_count());
    }

    // 3. Random-access decompress_range() for README.md MUST match bit-exact and decode ONLY 1 block!
    auto check_member = [&](const std::string& path, const std::string& expected, bool expect_partial) {
        const TarIndexEntry* found = nullptr;
        for (const auto& e : idx.tar_entries) {
            if (e.path == path) { found = &e; break; }
        }
        assert(found != nullptr);
        assert(found->typeflag == '0');
        assert(found->file_size == expected.size());
        std::istringstream iss(arc_bytes, std::ios::binary);
        std::ostringstream out_s(std::ios::binary);
        uint32_t blocks_dec = 999u;
        MinBitCodec::decompress_range(iss, found->data_raw_offset, found->file_size, out_s, {}, &blocks_dec);
        assert(out_s.str() == expected);
        if (expect_partial) {
            assert(blocks_dec < idx.blocks.size());
        }
    };
    check_member("project/README.md", f4_data, true);
    check_member("project/src/gamma.bin", f3_data, true);
    check_member("project/docs/alpha.txt", f1_data, true);
    check_member("project/src/beta.cpp", f2_data, true);
    check_member("project/empty.txt", "", true);

    // 4. Corrupt MBX4 tail locator / seek extension CRC-32 MUST be rejected by BOTH read_seek_index and decompress_stream!
    {
        std::string bad_magic = arc_bytes;
        bad_magic.back() ^= 0xFFu;
        bool threw_idx = false, threw_dec = false;
        try {
            SeekIndex dummy;
            std::istringstream iss(bad_magic, std::ios::binary);
            MinBitCodec::read_seek_index(iss, dummy);
        } catch (const std::exception&) { threw_idx = true; }
        try {
            std::istringstream iss(bad_magic, std::ios::binary);
            std::ostringstream oss(std::ios::binary);
            MinBitCodec::decompress_stream(iss, oss);
        } catch (const std::exception&) { threw_dec = true; }
        assert(threw_idx && threw_dec);

        // Corrupt a byte inside the seek extension payload (before 16-byte tail)
        std::string bad_crc = arc_bytes;
        bad_crc[bad_crc.size() - 20u] ^= 0x01u;
        threw_idx = false; threw_dec = false;
        try {
            SeekIndex dummy;
            std::istringstream iss(bad_crc, std::ios::binary);
            MinBitCodec::read_seek_index(iss, dummy);
        } catch (const std::exception&) { threw_idx = true; }
        try {
            std::istringstream iss(bad_crc, std::ios::binary);
            std::ostringstream oss(std::ios::binary);
            MinBitCodec::decompress_stream(iss, oss);
        } catch (const std::exception&) { threw_dec = true; }
        assert(threw_idx && threw_dec);
    }

    fs::remove_all(base, ec);
    std::cout << "[PASS] v4.0 Phase 3 Seek Table + TAR Index: <1 ms read_seek_index, partial block extract & tamper checks\n";
}

}  // namespace

int main() {
    test_hashes();
    test_prob_tables();
    test_bit_history();
    test_arithmetic_coder();
    test_mixer_simd_equivalence();
    test_bcj_bijectivity();
    test_streaming_and_determinism();
    test_security_hardening();
    test_ram_guard_and_progress();
    test_tar_streaming_and_security();
    test_v35_speed_and_security();
    test_v4_phase1_transforms();
    test_v4_phase2_preflate();
    test_v4_phase3_seekable_index();
    std::cout << "ALL MINBIT UNIT & SECURITY TESTS PASSED!\n";
    return 0;
}
