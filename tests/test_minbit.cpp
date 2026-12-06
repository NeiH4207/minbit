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
    assert(rcomp.size() == rnd.size() + MinBitCodec::HEADER_SIZE_V3 +
                               MinBitCodec::BLOCK_HEADER_SIZE_V3 + MinBitCodec::FOOTER_SIZE_V3);
    assert(MinBitCodec::decompress(rcomp.data(), rcomp.size()) == rnd);

    std::cout << "[PASS] Streaming v3, levels 0..3, T1==T4==T8 bit-exact determinism, RAW fallback\n";
}

void test_security_hardening() {
    auto expect_throw = [](const std::vector<uint8_t>& bad, int threads = 0, uint64_t max_out = 0) {
        bool caught = false;
        try {
            (void)MinBitCodec::decompress(bad.data(), bad.size(), nullptr, threads, max_out);
        } catch (const std::runtime_error&) {
            caught = true;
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
    for (size_t i = 0; i < 12; ++i) {
        auto bad = valid;
        bad[i] ^= 0x01;
        expect_throw(bad, 4);
    }

    // 5. Block-swap attack: swap block 0 and block 1 (each block's CRC-32 still passes, MUST fail XXH64!)
    {
        const size_t b0_off = 12;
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
    for (size_t k = 0; k < 15; ++k) {
        auto bad = valid;
        size_t idx = 12 + ((k * 997) % (valid.size() - 12));
        bad[idx] ^= 0x80;
        expect_throw(bad, 4);
    }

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
        hdr[4] = MinBitCodec::VERSION;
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
    std::cout << "ALL MINBIT UNIT & SECURITY TESTS PASSED!\n";
    return 0;
}
