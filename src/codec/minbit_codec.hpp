#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <istream>
#include <map>
#include <memory>
#include <mutex>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../core/arithmetic_coder.hpp"
#include "../core/hash.hpp"
#include "../core/simd.hpp"
#include "../core/stream_io.hpp"
#include "../models/fast_predictor.hpp"
#include "../models/predictor.hpp"
#include "../transforms/bcj_transform.hpp"
#include "../transforms/transform_registry.hpp"

namespace minbit {

struct CompressOptions {
    int level = 2;                    // 0 (fast-CM), 1 (balanced), 2 (default), 3 (max), 4 (ultra 64 MiB)
    int threads = 1;                  // 1 = single continuous stream; 0 = auto CPU cores; >1 = parallel blocks
    int format_version = 4;           // 4 = .mbit v4 (default, bijective pre-transforms); 3 = legacy v3
    size_t block_size = 0;            // 0 = auto (16 MiB for T=1; balanced chunk for T>1; 1-2 MiB for pipes)
    size_t min_block_bytes = 131072;  // Floor for auto block sizing when splitting across threads (128 KiB)
    uint64_t known_input_size = 0;    // Optional hint from regular file size for optimal auto block sizing
    uint64_t max_memory_bytes = 0;    // 0 = auto 60% physical RAM guard on -T0; >0 = explicit RAM budget cap
    bool auto_transform = true;       // Enable per-block auto-detected v4/BCJ pre-transforms
    bool allow_raw_fallback = true;
    bool collect_importance = false;
    bool emit_seek_table = false;     // Emit v4 Seek Table + MBX4 Tail Locator after Core Footer
    std::vector<TarIndexEntry> tar_index;  // Optional embedded TAR directory index (v4 only)
    std::function<void(uint64_t done_bytes, uint64_t total_hint)> on_progress;
};

struct DecompressOptions {
    int threads = 0;                  // 0 = auto CPU cores; 1 = single-threaded; >1 = worker count
    uint64_t max_output_bytes = 0;    // 0 = unlimited; >0 = strict anti-zip-bomb output limit
    uint64_t max_memory_bytes = 0;    // 0 = auto 60% physical RAM guard on -T0; >0 = explicit RAM budget cap
    bool reject_trailing_bytes = true;
    std::function<void(uint64_t done_bytes, uint64_t total_hint)> on_progress;
};

struct CompressStats {
    uint64_t original_size = 0;
    uint64_t compressed_size = 0;
    double elapsed_ms = 0.0;
    double bits_per_byte = 0.0;
    TransformId transform = TransformId::NONE;
    bool raw_fallback = false;
    uint32_t num_blocks = 0;
    uint32_t threads_used = 1;
    uint32_t block_size_used = 0;
    uint64_t stream_xxh64 = 0;
    std::vector<std::pair<std::string, double>> feature_importance;
};

struct DecompressStats {
    uint64_t compressed_size = 0;
    uint64_t restored_size = 0;
    double elapsed_ms = 0.0;
    uint32_t num_blocks = 0;
    uint32_t threads_used = 1;
    uint64_t stream_xxh64 = 0;
};

// Production-grade Streaming Parallel Codec (.mbit v3, backward-compatible with v1 & v2).
//
// Format v3 layout:
//   [Stream Header: 12B]  "MBIT" | ver=3 | flags(level) | max_block_size(u32) | header_crc16(u16)
//   [Data Block 0..N-1]   bflags(u8) | raw_size(u32) | comp_size(u32) | block_crc32(u32) | payload
//   [Stream Footer: 21B]  0x08(END) | total_raw_bytes(u64) | stream_xxh64(u64) | total_blocks(u32)
//
// Security & Reliability guarantees:
//   - Bounded RAM for arbitrarily large files (0 B to multi-TB streams/pipes)
//   - Hard protocol block ceiling (64 MiB) prevents malicious header OOM attacks
//   - Header CRC-16, per-block IEEE CRC-32, and whole-stream XXH64 + length/count verification
//   - Optional max_output_bytes anti-zip-bomb limit
//   - 100% deterministic output regardless of thread scheduling
class MinBitCodec {
public:
    static constexpr uint8_t MAGIC[4] = {'M', 'B', 'I', 'T'};
    static constexpr uint8_t VERSION_V1 = 1;
    static constexpr uint8_t VERSION_V2 = 2;
    static constexpr uint8_t VERSION_V3 = 3;
    static constexpr uint8_t VERSION = 4;

    static constexpr size_t HEADER_SIZE_V1 = 18;
    static constexpr size_t HEADER_SIZE_V2 = 20;
    static constexpr size_t BLOCK_ENTRY_SIZE_V2 = 9;

    static constexpr size_t HEADER_SIZE_V3 = 12;
    static constexpr size_t HEADER_SIZE_V4 = 16;
    static constexpr size_t BLOCK_HEADER_SIZE_V3 = 13;
    static constexpr size_t MAX_BLOCK_HEADER_SIZE_V4 = 17 + 1 + TransformChain::MAX_STEPS * 2;
    static constexpr size_t FOOTER_SIZE_V3 = 21;
    static constexpr uint8_t BLOCK_END_MARKER = 0x08u;

    static constexpr uint8_t HEADER_FLAG_SEEK_TABLE = 0x08u;
    static constexpr uint8_t HEADER_FLAG_TAR_INDEX = 0x10u;
    static constexpr uint8_t SEEK_TAIL_MAGIC[4] = {'M', 'B', 'X', '4'};
    static constexpr size_t SEEK_TAIL_SIZE = 16;
    static constexpr uint8_t SEEK_EXT_VERSION = 1;
    static constexpr size_t MAX_SEEK_EXT_BYTES = 64u * 1024u * 1024u;
    static constexpr uint32_t MAX_TAR_INDEX_ENTRIES = 1000000u;

    static constexpr int MAX_LEVEL = 4;
    static constexpr uint32_t HARD_MAX_BLOCK_SIZE = 64u * 1024u * 1024u;   // 64 MiB anti-OOM ceiling
    static constexpr uint32_t HARD_MAX_CODED_SIZE = 128u * 1024u * 1024u;  // 128 MiB transformed ceiling
    static constexpr uint32_t MIN_CONFIG_BLOCK_SIZE = 32u * 1024u;         // 32 KiB floor

    static uint32_t resolve_threads(int req) noexcept {
#if defined(__EMSCRIPTEN__)
        (void)req;
        return 1u;
#else
        if (req == 1) return 1u;
        uint32_t hw = std::thread::hardware_concurrency();
        if (hw == 0u) hw = 4u;
        if (req <= 0) return hw;
        return static_cast<uint32_t>(req);
#endif
    }

    static uint64_t estimated_ram_per_thread(int level) noexcept {
        switch (std::clamp(level, 0, MAX_LEVEL)) {
            case 0: return 16ULL * 1024ULL * 1024ULL;
            case 1: return 24ULL * 1024ULL * 1024ULL;
            case 2: return 68ULL * 1024ULL * 1024ULL;
            case 3: return 224ULL * 1024ULL * 1024ULL;
            default: return 740ULL * 1024ULL * 1024ULL;
        }
    }

    // Estimate peak working-set RAM including both per-worker predictor state and
    // bounded-window `(threads + 2)` in-flight raw + compressed block buffers.
    static uint64_t estimated_total_ram(uint32_t threads,
                                        int level,
                                        size_t block_size_hint = 0) noexcept {
        const int lvl = std::clamp(level, 0, MAX_LEVEL);
        const uint32_t t = std::max<uint32_t>(1u, threads);
        const uint64_t pred_ram = static_cast<uint64_t>(t) * estimated_ram_per_thread(lvl);
        uint64_t blk = block_size_hint;
        if (blk == 0u) {
            if (lvl >= 4) {
                blk = HARD_MAX_BLOCK_SIZE;
            } else if (t == 1u) {
                blk = (lvl >= 3) ? (32ULL * 1024ULL * 1024ULL) : (16ULL * 1024ULL * 1024ULL);
            } else {
                blk = (lvl == 0) ? (2ULL * 1024ULL * 1024ULL)
                                 : ((lvl >= 3) ? (8ULL * 1024ULL * 1024ULL) : (4ULL * 1024ULL * 1024ULL));
            }
        } else {
            blk = std::clamp<uint64_t>(blk, MIN_CONFIG_BLOCK_SIZE, HARD_MAX_BLOCK_SIZE);
        }
        // Each in-flight slot holds raw + compressed payload (~1.5x block_size).
        const uint64_t slots = (t <= 1u) ? 1ULL : (static_cast<uint64_t>(t) + 2ULL);
        const uint64_t inflight_ram = slots * (blk + blk / 2ULL);
        return pred_ram + inflight_ram;
    }

    static uint32_t resolve_safe_threads(int req,
                                         int level,
                                         uint64_t max_memory_bytes,
                                         size_t block_size_hint = 0) noexcept {
        uint32_t t = resolve_threads(req);
        if (t <= 1u) return 1u;
        uint64_t budget = max_memory_bytes;
        if (budget == 0u && req <= 0) {
            const uint64_t sys_ram = detect_system_ram_bytes();
            if (sys_ram > 0u) {
                budget = (sys_ram / 100u) * 60u;
            }
        }
        if (budget > 0u) {
            while (t > 1u && estimated_total_ram(t, level, block_size_hint) > budget) {
                --t;
            }
        }
        return t;
    }

    static uint32_t choose_block_size(const CompressOptions& opt, uint32_t threads) noexcept {
        if (opt.block_size > 0) {
            return static_cast<uint32_t>(
                std::clamp<size_t>(opt.block_size, MIN_CONFIG_BLOCK_SIZE, HARD_MAX_BLOCK_SIZE));
        }

        // Default single-thread continuous stream block ceiling:
        //   L0..L2: 16 MiB | L3: 32 MiB | L4 Ultra: 64 MiB (full enwik8/enwik9 archival window)
        const uint32_t single_cap =
            (opt.level >= 4) ? HARD_MAX_BLOCK_SIZE
                             : ((opt.level >= 3) ? (32u * 1024u * 1024u) : (16u * 1024u * 1024u));
        if (threads <= 1u) {
            return single_cap;
        }

        // For Level 4 Ultra, preserve huge 48-64 MiB context windows even under -T0 so
        // files <= 64 MiB stay single-block, 100 MB enwik8 splits into 2 balanced ~50 MB blocks,
        // and 1 GB enwik9 streams as parallel 64 MiB blocks with bounded active-worker RAM.
        if (opt.level >= 4) {
            if (opt.known_input_size > 0 && opt.known_input_size <= HARD_MAX_BLOCK_SIZE) {
                return HARD_MAX_BLOCK_SIZE;
            }
            if (opt.known_input_size > 0) {
                const uint64_t target = (opt.known_input_size + threads - 1u) / threads;
                return static_cast<uint32_t>(
                    std::clamp<uint64_t>(target, 48u * 1024u * 1024u, HARD_MAX_BLOCK_SIZE));
            }
            return HARD_MAX_BLOCK_SIZE;
        }

        const uint32_t mt_cap =
            (opt.level == 0) ? (2u * 1024u * 1024u)
                             : ((opt.level >= 3) ? (8u * 1024u * 1024u) : (4u * 1024u * 1024u));
        const size_t level_floor =
            (opt.level == 0) ? opt.min_block_bytes
                             : ((opt.level == 1) ? (512u * 1024u)
                                                 : ((opt.level == 2) ? (2u * 1024u * 1024u)
                                                                     : (4u * 1024u * 1024u)));
        const uint32_t floor_sz = static_cast<uint32_t>(
            std::clamp<size_t>(std::max<size_t>(opt.min_block_bytes, level_floor),
                               MIN_CONFIG_BLOCK_SIZE, mt_cap));

        if (opt.known_input_size > 0) {
            // Balance file size evenly across workers while respecting floor and ceiling
            const uint64_t target = (opt.known_input_size + threads - 1u) / threads;
            if (opt.known_input_size < static_cast<uint64_t>(floor_sz) * 2u) {
                return static_cast<uint32_t>(
                    std::clamp<uint64_t>(opt.known_input_size, MIN_CONFIG_BLOCK_SIZE, mt_cap));
            }
            return static_cast<uint32_t>(
                std::clamp<uint64_t>(target, floor_sz, mt_cap));
        }

        // Unknown-size streaming pipe with multi-threading: 1 MiB (L0/L1) or 2 MiB (L2/L3)
        return (opt.level <= 1) ? (1u * 1024u * 1024u) : (2u * 1024u * 1024u);
    }

    // -------------------------------------------------------------------------
    // Streaming Parallel Compression (.mbit v4 default; v3 optional via format_version=3)
    // -------------------------------------------------------------------------
    static void compress_stream(std::istream& in,
                                std::ostream& out,
                                CompressOptions opt = {},
                                CompressStats* stats = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        const int level = std::clamp(opt.level, 0, MAX_LEVEL);
        const uint8_t out_ver = (opt.format_version == VERSION_V3) ? VERSION_V3 : VERSION;
        const uint32_t threads = resolve_safe_threads(opt.threads, level, opt.max_memory_bytes, opt.block_size);
        const uint32_t block_size = choose_block_size(opt, threads);
        const uint32_t max_coded_size =
            (out_ver == VERSION && opt.auto_transform)
                ? static_cast<uint32_t>(std::min<uint64_t>(
                      HARD_MAX_CODED_SIZE,
                      std::max<uint64_t>(8ULL * 1024ULL * 1024ULL, static_cast<uint64_t>(block_size) * 4ULL)))
                : block_size;

        const bool want_tar_index = (out_ver == VERSION) && !opt.tar_index.empty();
        const bool want_seek_table = (out_ver == VERSION) && (opt.emit_seek_table || want_tar_index);
        std::vector<SeekBlockEntry> seek_blocks;
        uint64_t seek_raw_cursor = 0;

        uint64_t total_comp = 0;
        if (out_ver == VERSION_V3) {
            // Emit 12-byte v3 stream header (100% bit-exact with v3.0..v3.5)
            uint8_t hdr[HEADER_SIZE_V3];
            std::memcpy(hdr, MAGIC, 4);
            hdr[4] = VERSION_V3;
            hdr[5] = static_cast<uint8_t>(level & 0x07u);
            write_le32(hdr + 6, block_size);
            write_le16(hdr + 10, crc16_ccitt(hdr, 10));
            write_exact(out, hdr, HEADER_SIZE_V3);
            total_comp = HEADER_SIZE_V3;
        } else {
            // Emit 16-byte v4 stream header
            uint8_t hdr[HEADER_SIZE_V4];
            std::memcpy(hdr, MAGIC, 4);
            hdr[4] = VERSION;
            hdr[5] = static_cast<uint8_t>(
                (level & 0x07u) |
                (want_seek_table ? HEADER_FLAG_SEEK_TABLE : 0u) |
                (want_tar_index ? HEADER_FLAG_TAR_INDEX : 0u));
            write_le32(hdr + 6, block_size);
            write_le32(hdr + 10, max_coded_size);
            write_le16(hdr + 14, crc16_ccitt(hdr, 14));
            write_exact(out, hdr, HEADER_SIZE_V4);
            total_comp = HEADER_SIZE_V4;
        }

        uint64_t total_raw = 0;
        uint32_t total_blocks = 0;
        bool all_raw = true;
        TransformId first_tid = TransformId::NONE;
        Xxh64 xxh;
        std::vector<std::pair<std::string, double>> first_importance;
        std::atomic<uint64_t> progress_done{0};
        const bool has_progress = static_cast<bool>(opt.on_progress);
        static constexpr size_t PROG_STEP = 262144u;  // report every 256 KiB

        struct EncJob {
            uint64_t seq = 0;
            std::vector<uint8_t> raw;
        };
        struct EncResult {
            std::vector<uint8_t> payload;
            uint32_t raw_size = 0;
            uint32_t coded_size = 0;
            uint32_t block_crc = 0;
            TransformChain chain{};
            bool is_raw = false;
            std::vector<std::pair<std::string, double>> importance;
        };

        // Reusable per-worker predictor cache (avoids repeated mmap/munmap page-fault storms across blocks).
        struct WorkerState {
            std::unique_ptr<FastPredictor> fast_pred;
            std::unique_ptr<Predictor> full_pred;

            FastPredictor& acquire_fast() {
                if (!fast_pred) {
                    fast_pred = std::make_unique<FastPredictor>();
                } else {
                    fast_pred->reset();
                }
                return *fast_pred;
            }

            Predictor& acquire_full(int lvl) {
                if (!full_pred) {
                    full_pred = std::make_unique<Predictor>(PredictorConfig::from_level(lvl));
                } else {
                    full_pred->reset();
                }
                return *full_pred;
            }
        };

        auto process_block = [&](EncJob&& job, WorkerState& ws) -> EncResult {
            EncResult res;
            const uint8_t* bsrc = job.raw.data();
            const size_t bsz = job.raw.size();
            res.raw_size = static_cast<uint32_t>(bsz);
            res.block_crc = crc32(bsrc, bsz);

            TransformChain chain{};
            std::vector<uint8_t> transformed;
            const uint8_t* src = bsrc;
            size_t csz = bsz;
            if (opt.auto_transform) {
                if (out_ver == VERSION_V3) {
                    TransformId tid = BcjTransform::detect(bsrc, bsz);
                    if (tid == TransformId::BCJ_ARM64 || tid == TransformId::BCJ_X86) {
                        transformed.assign(bsrc, bsrc + bsz);
                        BcjTransform::forward(tid, transformed.data(), transformed.size());
                        src = transformed.data();
                        csz = transformed.size();
                        chain.push(tid);
                    }
                } else {
                    if (TransformPipeline::apply_forward_v4(bsrc, bsz, max_coded_size, chain, transformed)) {
                        src = transformed.data();
                        csz = transformed.size();
                    }
                }
            }
            res.coded_size = static_cast<uint32_t>(csz);

            std::vector<uint8_t> payload;
            payload.reserve(csz / 2 + 64);

            size_t reported = 0;
            auto bump_progress = [&](size_t cur_coded) {
                if (has_progress) {
                    // Scale progress smoothly to original raw block bytes `bsz`
                    const size_t cur_raw = (csz > 0)
                        ? static_cast<size_t>((static_cast<uint64_t>(cur_coded) * bsz) / csz)
                        : bsz;
                    if (cur_raw > reported) {
                        const size_t delta = cur_raw - reported;
                        reported = cur_raw;
                        const uint64_t total_d = progress_done.fetch_add(delta, std::memory_order_relaxed) + delta;
                        opt.on_progress(total_d, opt.known_input_size);
                    }
                }
            };

            if (level == 0) {
                FastPredictor& pred = ws.acquire_fast();
                ArithmeticEncoder enc(payload);
                size_t i = 0;
                while (i < csz) {
                    const size_t end = has_progress ? std::min(csz, i + PROG_STEP) : csz;
                    for (; i < end; ++i) {
                        const uint8_t b = src[i];
                        for (int bit = 7; bit >= 0; --bit) {
                            const uint16_t p = pred.predict();
                            const int y = (b >> bit) & 1;
                            enc.encode_bit(y, p);
                            pred.update(y);
                        }
                    }
                    if (has_progress) bump_progress(i);
                }
                enc.finish();
            } else {
                Predictor& pred = ws.acquire_full(level);
                ArithmeticEncoder enc(payload);
                size_t i = 0;
                while (i < csz) {
                    const size_t end = has_progress ? std::min(csz, i + PROG_STEP) : csz;
                    for (; i < end; ++i) {
                        const uint8_t b = src[i];
                        for (int bit = 7; bit >= 0; --bit) {
                            const uint16_t p = pred.predict();
                            const int y = (b >> bit) & 1;
                            enc.encode_bit(y, p);
                            pred.update(y);
                        }
                    }
                    if (has_progress) bump_progress(i);
                }
                enc.finish();
                if (job.seq == 0 && opt.collect_importance) {
                    res.importance = pred.feature_importance();
                }
            }
            if (has_progress && reported < bsz) {
                bump_progress(csz);
            }

            if (opt.allow_raw_fallback && payload.size() >= bsz) {
                res.is_raw = true;
                res.chain.count = 0u;
                res.coded_size = static_cast<uint32_t>(bsz);
                res.payload = std::move(job.raw);
            } else {
                res.is_raw = false;
                res.chain = chain;
                res.payload = std::move(payload);
            }
            return res;
        };

        auto emit_block = [&](const EncResult& res, uint64_t seq) {
            if (want_seek_table) {
                seek_blocks.push_back(SeekBlockEntry{total_comp, seek_raw_cursor, res.raw_size});
                seek_raw_cursor += res.raw_size;
            }
            if (out_ver == VERSION_V3) {
                uint8_t bhdr[BLOCK_HEADER_SIZE_V3];
                bhdr[0] = static_cast<uint8_t>(
                    (res.is_raw ? 1u : 0u) |
                    ((static_cast<uint32_t>(res.chain.primary_id()) & 0x03u) << 1));
                write_le32(bhdr + 1, res.raw_size);
                write_le32(bhdr + 5, static_cast<uint32_t>(res.payload.size()));
                write_le32(bhdr + 9, res.block_crc);
                write_exact(out, bhdr, BLOCK_HEADER_SIZE_V3);
                total_comp += BLOCK_HEADER_SIZE_V3;
            } else {
                const bool has_t = (!res.is_raw && !res.chain.empty());
                uint8_t bhdr[MAX_BLOCK_HEADER_SIZE_V4];
                size_t hlen = 0;
                bhdr[hlen++] = static_cast<uint8_t>((res.is_raw ? 1u : 0u) | (has_t ? 2u : 0u));
                write_le32(bhdr + hlen, res.raw_size); hlen += 4;
                if (has_t) {
                    write_le32(bhdr + hlen, res.coded_size); hlen += 4;
                }
                write_le32(bhdr + hlen, static_cast<uint32_t>(res.payload.size())); hlen += 4;
                write_le32(bhdr + hlen, res.block_crc); hlen += 4;
                if (has_t) {
                    bhdr[hlen++] = res.chain.count;
                    for (uint8_t k = 0; k < res.chain.count; ++k) {
                        bhdr[hlen++] = static_cast<uint8_t>(res.chain.steps[k].id);
                        bhdr[hlen++] = res.chain.steps[k].flags;
                    }
                }
                write_exact(out, bhdr, hlen);
                total_comp += hlen;
            }
            write_exact(out, res.payload.data(), res.payload.size());

            total_comp += res.payload.size();
            ++total_blocks;
            if (!res.is_raw) all_raw = false;
            if (first_tid == TransformId::NONE && !res.chain.empty()) {
                first_tid = res.chain.primary_id();
            }
            if (seq == 0 && !res.importance.empty()) {
                first_importance = res.importance;
            }
        };

        uint32_t actual_workers = 1u;
#if defined(__EMSCRIPTEN__)
        {
#else
        if (threads <= 1u) {
#endif
            std::vector<uint8_t> buf(block_size);
            WorkerState ws;
            uint64_t seq = 0;
            while (true) {
                const size_t got = read_up_to(in, buf.data(), block_size);
                if (got == 0) break;
                xxh.update(buf.data(), got);
                total_raw += got;

                EncJob job;
                job.seq = seq;
                job.raw.assign(buf.data(), buf.data() + got);
                EncResult res = process_block(std::move(job), ws);
                emit_block(res, seq);
                ++seq;
            }
#if !defined(__EMSCRIPTEN__)
        } else {
            // Bounded-RAM pipelined parallel worker pool (at most `threads + 2` blocks in flight)
            std::mutex mtx;
            std::condition_variable cv_work;
            std::condition_variable cv_done;
            std::deque<EncJob> ready_q;
            std::map<uint64_t, EncResult> done_map;
            bool stop = false;
            std::exception_ptr worker_exc = nullptr;

            std::vector<std::thread> pool;
            pool.reserve(threads);
            actual_workers = threads;

            struct JoinGuard {
                std::mutex& m;
                std::condition_variable& cv;
                bool& s;
                std::vector<std::thread>& p;
                ~JoinGuard() {
                    {
                        std::lock_guard<std::mutex> lk(m);
                        s = true;
                    }
                    cv.notify_all();
                    for (auto& th : p) {
                        if (th.joinable()) th.join();
                    }
                }
            } guard{mtx, cv_work, stop, pool};

            for (uint32_t t = 0; t < threads; ++t) {
                pool.emplace_back([&]() {
                    try {
                        WorkerState ws;
                        while (true) {
                            EncJob job;
                            {
                                std::unique_lock<std::mutex> lk(mtx);
                                cv_work.wait(lk, [&]() { return stop || !ready_q.empty(); });
                                if (stop || worker_exc) return;
                                job = std::move(ready_q.front());
                                ready_q.pop_front();
                            }
                            const uint64_t seq = job.seq;
                            EncResult res = process_block(std::move(job), ws);
                            {
                                std::lock_guard<std::mutex> lk(mtx);
                                done_map.emplace(seq, std::move(res));
                            }
                            cv_done.notify_one();
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (!worker_exc) worker_exc = std::current_exception();
                        stop = true;
                        cv_work.notify_all();
                        cv_done.notify_all();
                    }
                });
            }

            const size_t max_in_flight = static_cast<size_t>(threads) + 2u;
            uint64_t next_read_seq = 0;
            uint64_t next_write_seq = 0;
            size_t in_flight = 0;
            bool eof = false;

            while (!eof || in_flight > 0) {
                // 1. Drain any ready completed blocks in strict sequence order
                while (true) {
                    EncResult ready_res;
                    bool has_next = false;
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (worker_exc) std::rethrow_exception(worker_exc);
                        auto it = done_map.find(next_write_seq);
                        if (it != done_map.end()) {
                            ready_res = std::move(it->second);
                            done_map.erase(it);
                            has_next = true;
                        }
                    }
                    if (!has_next) break;
                    emit_block(ready_res, next_write_seq);
                    ++next_write_seq;
                    --in_flight;
                }

                // 2. Read next block if window has room and input not exhausted
                if (!eof && in_flight < max_in_flight) {
                    std::vector<uint8_t> buf(block_size);
                    const size_t got = read_up_to(in, buf.data(), block_size);
                    if (got == 0) {
                        eof = true;
                        continue;
                    }
                    buf.resize(got);
                    xxh.update(buf.data(), got);
                    total_raw += got;

                    EncJob job;
                    job.seq = next_read_seq++;
                    job.raw = std::move(buf);
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (worker_exc) std::rethrow_exception(worker_exc);
                        ready_q.push_back(std::move(job));
                    }
                    ++in_flight;
                    cv_work.notify_one();
                    continue;
                }

                // 3. Window is full (or EOF reached): wait for `next_write_seq` to finish
                if (in_flight > 0) {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_done.wait(lk, [&]() {
                        return worker_exc != nullptr || done_map.find(next_write_seq) != done_map.end();
                    });
                    if (worker_exc) std::rethrow_exception(worker_exc);
                }
            }
        }
#else
        }
#endif

        // Emit 21-byte Stream Footer (END marker + total_raw + XXH64 + total_blocks)
        const uint64_t digest = xxh.digest();
        uint8_t ftr[FOOTER_SIZE_V3];
        ftr[0] = BLOCK_END_MARKER;
        write_le64(ftr + 1, total_raw);
        write_le64(ftr + 9, digest);
        write_le32(ftr + 17, total_blocks);
        write_exact(out, ftr, FOOTER_SIZE_V3);
        total_comp += FOOTER_SIZE_V3;

        // Emit optional v4 Seek Extension + 16-byte MBX4 Tail Locator
        if (want_seek_table) {
            std::vector<uint8_t> ext;
            ext.reserve(6u + seek_blocks.size() * 12u + (want_tar_index ? (4u + opt.tar_index.size() * 64u) : 0u));
            ext.push_back(SEEK_EXT_VERSION);
            ext.push_back(want_tar_index ? 0x01u : 0x00u);
            uint8_t tmp8[8];
            write_le32(tmp8, static_cast<uint32_t>(seek_blocks.size()));
            ext.insert(ext.end(), tmp8, tmp8 + 4);
            for (const auto& sb : seek_blocks) {
                write_le64(tmp8, sb.comp_offset);
                ext.insert(ext.end(), tmp8, tmp8 + 8);
                write_le32(tmp8, sb.raw_size);
                ext.insert(ext.end(), tmp8, tmp8 + 4);
            }
            if (want_tar_index) {
                if (opt.tar_index.size() > MAX_TAR_INDEX_ENTRIES) {
                    throw std::runtime_error("minbit: TAR index entry count exceeds protocol limit");
                }
                write_le32(tmp8, static_cast<uint32_t>(opt.tar_index.size()));
                ext.insert(ext.end(), tmp8, tmp8 + 4);
                for (const auto& te : opt.tar_index) {
                    if (te.path.size() > 65535u || te.link_target.size() > 65535u) {
                        throw std::runtime_error("minbit: TAR index path/link length exceeds 65535 bytes");
                    }
                    ext.push_back(te.typeflag);
                    write_le32(tmp8, te.mode);
                    ext.insert(ext.end(), tmp8, tmp8 + 4);
                    write_le64(tmp8, te.data_raw_offset);
                    ext.insert(ext.end(), tmp8, tmp8 + 8);
                    write_le64(tmp8, te.file_size);
                    ext.insert(ext.end(), tmp8, tmp8 + 8);
                    write_le16(tmp8, static_cast<uint16_t>(te.path.size()));
                    ext.insert(ext.end(), tmp8, tmp8 + 2);
                    write_le16(tmp8, static_cast<uint16_t>(te.link_target.size()));
                    ext.insert(ext.end(), tmp8, tmp8 + 2);
                    ext.insert(ext.end(), te.path.begin(), te.path.end());
                    ext.insert(ext.end(), te.link_target.begin(), te.link_target.end());
                }
            }
            if (ext.size() > MAX_SEEK_EXT_BYTES) {
                throw std::runtime_error("minbit: v4 seek extension exceeds 64 MiB protocol limit");
            }
            const uint32_t ext_crc = crc32(ext.data(), ext.size());
            write_exact(out, ext.data(), ext.size());
            uint8_t tail[SEEK_TAIL_SIZE];
            write_le64(tail, static_cast<uint64_t>(ext.size()));
            write_le32(tail + 8, ext_crc);
            std::memcpy(tail + 12, SEEK_TAIL_MAGIC, 4);
            write_exact(out, tail, SEEK_TAIL_SIZE);
            total_comp += ext.size() + SEEK_TAIL_SIZE;
        }

        out.flush();
        if (!out) {
            throw std::runtime_error("minbit: output flush failed");
        }

        if (stats) {
            stats->original_size = total_raw;
            stats->compressed_size = total_comp;
            stats->elapsed_ms = elapsed_ms_since(t0);
            stats->bits_per_byte =
                total_raw > 0 ? (8.0 * static_cast<double>(total_comp) / static_cast<double>(total_raw)) : 0.0;
            stats->transform = first_tid;
            stats->raw_fallback = (total_blocks == 0) ? true : all_raw;
            stats->num_blocks = total_blocks;
            stats->threads_used = std::min<uint32_t>(actual_workers, std::max<uint32_t>(1u, total_blocks));
            stats->block_size_used = block_size;
            stats->stream_xxh64 = digest;
            if (opt.collect_importance) {
                stats->feature_importance = std::move(first_importance);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Streaming Parallel Decompression (.mbit v3 native; v1/v2 backward-compat)
    // -------------------------------------------------------------------------
    static void decompress_stream(std::istream& in,
                                  std::ostream& out,
                                  DecompressOptions dopt = {},
                                  DecompressStats* stats = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();

        uint8_t prefix[5];
        read_exact(in, prefix, 5, "stream magic/version");
        if (std::memcmp(prefix, MAGIC, 4) != 0) {
            throw std::runtime_error("minbit: invalid magic bytes (not a .mbit archive)");
        }

        const uint8_t version = prefix[4];
        if (version == VERSION_V1 || version == VERSION_V2) {
            decompress_legacy_stream(prefix, in, out, dopt, t0, stats);
            return;
        }
        if (version != VERSION_V3 && version != VERSION) {
            throw std::runtime_error("minbit: unsupported format version");
        }

        // Read & authenticate stream header (v3 = 12B, v4 = 16B) before any allocation!
        int level = 0;
        uint32_t max_block_size = 0;
        uint32_t max_coded_size = 0;
        uint64_t comp_bytes_read = 0;
        bool has_seek_table = false;
        bool has_tar_index = false;

        if (version == VERSION_V3) {
            uint8_t hdr[HEADER_SIZE_V3];
            std::memcpy(hdr, prefix, 5);
            read_exact(in, hdr + 5, HEADER_SIZE_V3 - 5, "v3 header");
            if (read_le16(hdr + 10) != crc16_ccitt(hdr, 10)) {
                throw std::runtime_error("minbit: stream header CRC-16 mismatch (corrupt header)");
            }
            const uint8_t flags = hdr[5];
            if ((flags & 0xF8u) != 0u) {
                throw std::runtime_error("minbit: unsupported reserved flags in v3 header");
            }
            level = static_cast<int>(flags & 0x07u);
            if (level < 0 || level > MAX_LEVEL) {
                throw std::runtime_error("minbit: invalid compression level in v3 header");
            }
            max_block_size = read_le32(hdr + 6);
            if (max_block_size == 0u || max_block_size > HARD_MAX_BLOCK_SIZE) {
                throw std::runtime_error("minbit: invalid max_block_size in header (anti-OOM guard)");
            }
            max_coded_size = max_block_size;
            comp_bytes_read = HEADER_SIZE_V3;
        } else {
            uint8_t hdr[HEADER_SIZE_V4];
            std::memcpy(hdr, prefix, 5);
            read_exact(in, hdr + 5, HEADER_SIZE_V4 - 5, "v4 header");
            if (read_le16(hdr + 14) != crc16_ccitt(hdr, 14)) {
                throw std::runtime_error("minbit: stream header CRC-16 mismatch (corrupt header)");
            }
            const uint8_t flags = hdr[5];
            if ((flags & 0xE0u) != 0u) {
                throw std::runtime_error("minbit: unsupported reserved flags in v4 header");
            }
            has_seek_table = (flags & HEADER_FLAG_SEEK_TABLE) != 0u;
            has_tar_index = (flags & HEADER_FLAG_TAR_INDEX) != 0u;
            if (has_tar_index && !has_seek_table) {
                throw std::runtime_error("minbit: invalid v4 header flags (TAR index requires seek table)");
            }
            level = static_cast<int>(flags & 0x07u);
            if (level < 0 || level > MAX_LEVEL) {
                throw std::runtime_error("minbit: invalid compression level in v4 header");
            }
            max_block_size = read_le32(hdr + 6);
            max_coded_size = read_le32(hdr + 10);
            if (max_block_size == 0u || max_block_size > HARD_MAX_BLOCK_SIZE ||
                max_coded_size == 0u || max_coded_size > HARD_MAX_CODED_SIZE) {
                throw std::runtime_error("minbit: invalid max_block_size/max_coded_size in v4 header (anti-OOM guard)");
            }
            comp_bytes_read = HEADER_SIZE_V4;
        }

        const uint32_t threads = resolve_safe_threads(dopt.threads, level, dopt.max_memory_bytes, max_block_size);
        uint64_t emitted_raw = 0;
        uint64_t scheduled_raw = 0;
        uint32_t emitted_blocks = 0;
        Xxh64 xxh;
        std::atomic<uint64_t> dec_progress_done{0};
        const bool has_dec_progress = static_cast<bool>(dopt.on_progress);
        static constexpr size_t DEC_PROG_STEP = 262144u;

        struct DecJob {
            uint64_t seq = 0;
            bool is_raw = false;
            TransformChain chain{};
            uint32_t raw_size = 0;
            uint32_t coded_size = 0;
            uint32_t expected_crc = 0;
            std::vector<uint8_t> payload;
        };

        // Reusable per-worker decoder predictor cache (eliminates per-block mmap/munmap overhead).
        struct DecWorkerState {
            std::unique_ptr<FastPredictor> fast_pred;
            std::unique_ptr<Predictor> full_pred;

            FastPredictor& acquire_fast() {
                if (!fast_pred) {
                    fast_pred = std::make_unique<FastPredictor>();
                } else {
                    fast_pred->reset();
                }
                return *fast_pred;
            }

            Predictor& acquire_full(int lvl) {
                if (!full_pred) {
                    full_pred = std::make_unique<Predictor>(PredictorConfig::from_level(lvl));
                } else {
                    full_pred->reset();
                }
                return *full_pred;
            }
        };

        auto decode_block = [&](const DecJob& job, DecWorkerState& ws) -> std::vector<uint8_t> {
            std::vector<uint8_t> decoded(job.is_raw ? job.raw_size : job.coded_size);
            size_t reported = 0;
            auto bump_dec_progress = [&](size_t cur_coded) {
                if (has_dec_progress) {
                    const size_t denom = job.is_raw ? job.raw_size : job.coded_size;
                    const size_t cur_raw = (denom > 0)
                        ? static_cast<size_t>((static_cast<uint64_t>(cur_coded) * job.raw_size) / denom)
                        : job.raw_size;
                    if (cur_raw > reported) {
                        const size_t delta = cur_raw - reported;
                        reported = cur_raw;
                        const uint64_t td = dec_progress_done.fetch_add(delta, std::memory_order_relaxed) + delta;
                        dopt.on_progress(td, 0);
                    }
                }
            };
            if (job.is_raw) {
                std::memcpy(decoded.data(), job.payload.data(), job.raw_size);
                if (has_dec_progress) bump_dec_progress(job.raw_size);
            } else {
                const size_t csz = job.coded_size;
                if (level == 0) {
                    FastPredictor& pred = ws.acquire_fast();
                    ArithmeticDecoder dec(job.payload.data(), job.payload.size());
                    size_t i = 0;
                    while (i < csz) {
                        const size_t end = has_dec_progress ? std::min<size_t>(csz, i + DEC_PROG_STEP) : csz;
                        for (; i < end; ++i) {
                            uint8_t b = 0;
                            for (int bit = 7; bit >= 0; --bit) {
                                const uint16_t p = pred.predict();
                                const int y = dec.decode_bit(p);
                                pred.update(y);
                                b = static_cast<uint8_t>((b << 1) | y);
                            }
                            decoded[i] = b;
                        }
                        if (has_dec_progress) bump_dec_progress(i);
                    }
                } else {
                    Predictor& pred = ws.acquire_full(level);
                    ArithmeticDecoder dec(job.payload.data(), job.payload.size());
                    size_t i = 0;
                    while (i < csz) {
                        const size_t end = has_dec_progress ? std::min<size_t>(csz, i + DEC_PROG_STEP) : csz;
                        for (; i < end; ++i) {
                            uint8_t b = 0;
                            for (int bit = 7; bit >= 0; --bit) {
                                const uint16_t p = pred.predict();
                                const int y = dec.decode_bit(p);
                                pred.update(y);
                                b = static_cast<uint8_t>((b << 1) | y);
                            }
                            decoded[i] = b;
                        }
                        if (has_dec_progress) bump_dec_progress(i);
                    }
                }
                if (has_dec_progress && reported < job.raw_size) {
                    bump_dec_progress(csz);
                }
                if (!job.chain.empty()) {
                    TransformPipeline::apply_inverse_v4(job.chain, decoded, job.raw_size, max_coded_size);
                }
            }

            if (decoded.size() != job.raw_size || crc32(decoded.data(), decoded.size()) != job.expected_crc) {
                throw std::runtime_error("minbit: per-block CRC-32 mismatch (corrupt block data)");
            }
            return decoded;
        };

        // Helper: read next block header or END footer from stream with strict security checks.
        // Returns true if a data block was populated in `job`; false if END_MARKER footer was read.
        uint64_t footer_total_raw = 0;
        uint64_t footer_xxh64 = 0;
        uint32_t footer_total_blocks = 0;

        auto read_next_job = [&](uint64_t seq, DecJob& job) -> bool {
            uint8_t bflag = 0;
            read_exact(in, &bflag, 1, "block flags");
            if (bflag == BLOCK_END_MARKER) {
                uint8_t ftr_rest[FOOTER_SIZE_V3 - 1];
                read_exact(in, ftr_rest, FOOTER_SIZE_V3 - 1, "stream footer");
                comp_bytes_read += FOOTER_SIZE_V3;
                footer_total_raw = read_le64(ftr_rest);
                footer_xxh64 = read_le64(ftr_rest + 8);
                footer_total_blocks = read_le32(ftr_rest + 16);
                return false;
            }

            job.chain.count = 0u;
            bool is_raw = false;
            uint32_t rsz = 0;
            uint32_t coded_sz = 0;
            uint32_t csz = 0;
            uint32_t bcrc = 0;
            size_t bhdr_bytes = 0;

            if (version == VERSION_V3) {
                if ((bflag & 0xF8u) != 0u) {
                    throw std::runtime_error("minbit: invalid reserved bits in block header");
                }
                is_raw = (bflag & 0x01u) != 0;
                const uint8_t tid_raw = (bflag >> 1) & 0x03u;
                if (tid_raw > 2u) {
                    throw std::runtime_error("minbit: unknown transform ID in block header");
                }
                if (is_raw && tid_raw != 0u) {
                    throw std::runtime_error("minbit: invalid transform flag on RAW block");
                }
                if (tid_raw != 0u) {
                    job.chain.push(static_cast<TransformId>(tid_raw));
                }

                uint8_t brest[BLOCK_HEADER_SIZE_V3 - 1];
                read_exact(in, brest, BLOCK_HEADER_SIZE_V3 - 1, "block header");
                rsz = read_le32(brest);
                csz = read_le32(brest + 4);
                bcrc = read_le32(brest + 8);
                coded_sz = rsz;
                bhdr_bytes = BLOCK_HEADER_SIZE_V3;
            } else {
                if ((bflag & 0xFCu) != 0u) {
                    throw std::runtime_error("minbit: invalid reserved bits in v4 block header");
                }
                is_raw = (bflag & 0x01u) != 0;
                const bool has_t = (bflag & 0x02u) != 0;
                if (is_raw && has_t) {
                    throw std::runtime_error("minbit: invalid transform flag on v4 RAW block");
                }

                if (has_t) {
                    uint8_t brest[16];
                    read_exact(in, brest, 16, "v4 transformed block header");
                    rsz = read_le32(brest);
                    coded_sz = read_le32(brest + 4);
                    csz = read_le32(brest + 8);
                    bcrc = read_le32(brest + 12);

                    uint8_t nsteps = 0;
                    read_exact(in, &nsteps, 1, "v4 transform count");
                    if (nsteps == 0u || nsteps > TransformChain::MAX_STEPS) {
                        throw std::runtime_error("minbit: invalid v4 transform chain length");
                    }
                    uint8_t tbytes[TransformChain::MAX_STEPS * 2];
                    read_exact(in, tbytes, static_cast<size_t>(nsteps) * 2u, "v4 transform descriptors");
                    for (uint8_t k = 0; k < nsteps; ++k) {
                        job.chain.push(static_cast<TransformId>(tbytes[k * 2u]), tbytes[k * 2u + 1u]);
                    }
                    bhdr_bytes = 18u + static_cast<size_t>(nsteps) * 2u;
                } else {
                    uint8_t brest[12];
                    read_exact(in, brest, 12, "v4 block header");
                    rsz = read_le32(brest);
                    csz = read_le32(brest + 4);
                    bcrc = read_le32(brest + 8);
                    coded_sz = rsz;
                    bhdr_bytes = 13u;
                }
            }

            if (rsz == 0u || rsz > max_block_size) {
                throw std::runtime_error("minbit: block raw_size out of bounds (anti-OOM guard)");
            }
            if (coded_sz == 0u || coded_sz > max_coded_size) {
                throw std::runtime_error("minbit: block coded_size out of bounds (anti-OOM guard)");
            }
            if (is_raw) {
                if (csz != rsz) {
                    throw std::runtime_error("minbit: RAW block comp_size != raw_size");
                }
            } else {
                if (csz < 4u || csz > max_coded_size + 4096u) {
                    throw std::runtime_error("minbit: block comp_size out of bounds");
                }
            }

            if (dopt.max_output_bytes > 0u) {
                if (rsz > dopt.max_output_bytes || scheduled_raw > dopt.max_output_bytes - rsz) {
                    throw std::runtime_error("minbit: output size exceeds configured max_output_bytes limit");
                }
            }
            scheduled_raw += rsz;

            job.seq = seq;
            job.is_raw = is_raw;
            job.raw_size = rsz;
            job.coded_size = coded_sz;
            job.expected_crc = bcrc;
            job.payload.resize(csz);
            read_exact(in, job.payload.data(), csz, "block payload");
            comp_bytes_read += bhdr_bytes + csz;
            return true;
        };

        uint32_t actual_workers = 1u;
#if defined(__EMSCRIPTEN__)
        {
#else
        if (threads <= 1u) {
#endif
            DecWorkerState ws;
            uint64_t seq = 0;
            while (true) {
                DecJob job;
                if (!read_next_job(seq, job)) break;
                auto raw = decode_block(job, ws);
                write_exact(out, raw.data(), raw.size());
                xxh.update(raw.data(), raw.size());
                emitted_raw += raw.size();
                ++emitted_blocks;
                ++seq;
            }
#if !defined(__EMSCRIPTEN__)
        } else {
            // Bounded-RAM pipelined parallel decoder (peek first block before spawning threads
            // so 0-block or 1-block streams pay zero thread-spawn overhead!)
            DecJob first_job;
            const bool has_first = read_next_job(0, first_job);
            if (has_first) {
                DecJob second_job;
                const bool has_second = read_next_job(1, second_job);
                if (!has_second) {
                    // Single-block archive: decode directly on calling thread
                    DecWorkerState ws;
                    auto raw = decode_block(first_job, ws);
                    write_exact(out, raw.data(), raw.size());
                    xxh.update(raw.data(), raw.size());
                    emitted_raw += raw.size();
                    ++emitted_blocks;
                } else {
                    // Multi-block archive: run bounded-RAM parallel worker pool
                    std::mutex mtx;
                    std::condition_variable cv_work;
                    std::condition_variable cv_done;
                    std::deque<DecJob> ready_q;
                    std::map<uint64_t, std::vector<uint8_t>> done_map;
                    bool stop = false;
                    std::exception_ptr worker_exc = nullptr;

                    ready_q.push_back(std::move(first_job));
                    ready_q.push_back(std::move(second_job));

                    std::vector<std::thread> pool;
                    pool.reserve(threads);
                    actual_workers = threads;

                    struct JoinGuard {
                        std::mutex& m;
                        std::condition_variable& cv;
                        bool& s;
                        std::vector<std::thread>& p;
                        ~JoinGuard() {
                            {
                                std::lock_guard<std::mutex> lk(m);
                                s = true;
                            }
                            cv.notify_all();
                            for (auto& th : p) {
                                if (th.joinable()) th.join();
                            }
                        }
                    } guard{mtx, cv_work, stop, pool};

                    for (uint32_t t = 0; t < threads; ++t) {
                        pool.emplace_back([&]() {
                            try {
                                DecWorkerState ws;
                                while (true) {
                                    DecJob job;
                                    {
                                        std::unique_lock<std::mutex> lk(mtx);
                                        cv_work.wait(lk, [&]() { return stop || !ready_q.empty(); });
                                        if (stop || worker_exc) return;
                                        job = std::move(ready_q.front());
                                        ready_q.pop_front();
                                    }
                                    const uint64_t seq = job.seq;
                                    auto raw = decode_block(job, ws);
                                    {
                                        std::lock_guard<std::mutex> lk(mtx);
                                        done_map.emplace(seq, std::move(raw));
                                    }
                                    cv_done.notify_one();
                                }
                            } catch (...) {
                                std::lock_guard<std::mutex> lk(mtx);
                                if (!worker_exc) worker_exc = std::current_exception();
                                stop = true;
                                cv_work.notify_all();
                                cv_done.notify_all();
                            }
                        });
                    }
                    cv_work.notify_all();

                    const size_t max_in_flight = static_cast<size_t>(threads) + 2u;
                    uint64_t next_read_seq = 2;
                    uint64_t next_write_seq = 0;
                    size_t in_flight = 2;
                    bool reached_end = false;

                    while (!reached_end || in_flight > 0) {
                        // 1. Drain completed blocks strictly in sequence order
                        while (true) {
                            std::vector<uint8_t> raw;
                            bool has_next = false;
                            {
                                std::lock_guard<std::mutex> lk(mtx);
                                if (worker_exc) std::rethrow_exception(worker_exc);
                                auto it = done_map.find(next_write_seq);
                                if (it != done_map.end()) {
                                    raw = std::move(it->second);
                                    done_map.erase(it);
                                    has_next = true;
                                }
                            }
                            if (!has_next) break;
                            write_exact(out, raw.data(), raw.size());
                            xxh.update(raw.data(), raw.size());
                            emitted_raw += raw.size();
                            ++emitted_blocks;
                            ++next_write_seq;
                            --in_flight;
                        }

                        // 2. Read next block if window has room
                        if (!reached_end && in_flight < max_in_flight) {
                            DecJob job;
                            if (!read_next_job(next_read_seq, job)) {
                                reached_end = true;
                                continue;
                            }
                            ++next_read_seq;
                            {
                                std::lock_guard<std::mutex> lk(mtx);
                                if (worker_exc) std::rethrow_exception(worker_exc);
                                ready_q.push_back(std::move(job));
                            }
                            ++in_flight;
                            cv_work.notify_one();
                            continue;
                        }

                        // 3. Wait for `next_write_seq`
                        if (in_flight > 0) {
                            std::unique_lock<std::mutex> lk(mtx);
                            cv_done.wait(lk, [&]() {
                                return worker_exc != nullptr ||
                                       done_map.find(next_write_seq) != done_map.end();
                            });
                            if (worker_exc) std::rethrow_exception(worker_exc);
                        }
                    }
                }
            }
        }
#else
        }
#endif

        // Verify whole-stream footer invariants (exact size, exact block count, 64-bit XXH64)
        if (emitted_raw != footer_total_raw) {
            throw std::runtime_error("minbit: stream footer total_raw_bytes mismatch");
        }
        if (emitted_blocks != footer_total_blocks) {
            throw std::runtime_error("minbit: stream footer total_blocks mismatch");
        }
        const uint64_t actual_xxh64 = xxh.digest();
        if (actual_xxh64 != footer_xxh64) {
            throw std::runtime_error("minbit: stream footer XXH64 integrity check failed");
        }

        // Sequentially verify optional v4 Seek Extension + MBX4 Tail Locator (pipe-safe, 0 seeks!)
        if (has_seek_table) {
            consume_and_verify_seek_extension_streaming(
                in, has_tar_index, emitted_blocks, emitted_raw, max_block_size, comp_bytes_read);
        }

        if (dopt.reject_trailing_bytes) {
            if (in.peek() != std::char_traits<char>::eof()) {
                throw std::runtime_error("minbit: unexpected trailing bytes after stream footer");
            }
        }

        out.flush();
        if (!out) {
            throw std::runtime_error("minbit: output flush failed");
        }

        if (stats) {
            stats->compressed_size = comp_bytes_read;
            stats->restored_size = emitted_raw;
            stats->elapsed_ms = elapsed_ms_since(t0);
            stats->num_blocks = emitted_blocks;
            stats->threads_used = std::min<uint32_t>(actual_workers, std::max<uint32_t>(1u, emitted_blocks));
            stats->stream_xxh64 = actual_xxh64;
        }
    }

    // -------------------------------------------------------------------------
    // .mbit v4 Seek Table & Embedded TAR Index Reader (< 1 ms, O(1) seeks)
    // -------------------------------------------------------------------------
    static void read_seek_index(std::istream& in, SeekIndex& out) {
        out = SeekIndex{};
        in.clear();
        in.seekg(0, std::ios::beg);
        if (!in) {
            throw std::runtime_error("minbit: input stream is not seekable");
        }

        uint8_t hdr[HEADER_SIZE_V4];
        read_exact(in, hdr, HEADER_SIZE_V4, "v4 header");
        if (std::memcmp(hdr, MAGIC, 4) != 0) {
            throw std::runtime_error("minbit: invalid magic bytes (not a .mbit archive)");
        }
        if (hdr[4] != VERSION) {
            throw std::runtime_error("minbit: seek index requires .mbit v4 format");
        }
        if (read_le16(hdr + 14) != crc16_ccitt(hdr, 14)) {
            throw std::runtime_error("minbit: v4 header CRC-16 mismatch");
        }
        const uint8_t flags = hdr[5];
        if ((flags & 0xE0u) != 0u) {
            throw std::runtime_error("minbit: unsupported reserved flags in v4 header");
        }
        const bool has_seek = (flags & HEADER_FLAG_SEEK_TABLE) != 0u;
        const bool has_tar = (flags & HEADER_FLAG_TAR_INDEX) != 0u;
        if (!has_seek) {
            throw std::runtime_error("minbit: archive does not contain a v4 seek table (re-compress with --seekable or directory mode)");
        }
        const int level = static_cast<int>(flags & 0x07u);
        if (level < 0 || level > MAX_LEVEL) {
            throw std::runtime_error("minbit: invalid compression level in v4 header");
        }
        const uint32_t max_block_size = read_le32(hdr + 6);
        const uint32_t max_coded_size = read_le32(hdr + 10);
        if (max_block_size == 0u || max_block_size > HARD_MAX_BLOCK_SIZE ||
            max_coded_size == 0u || max_coded_size > HARD_MAX_CODED_SIZE) {
            throw std::runtime_error("minbit: invalid v4 block ceilings in header");
        }

        in.seekg(0, std::ios::end);
        const std::streampos end_pos = in.tellg();
        if (end_pos < 0) {
            throw std::runtime_error("minbit: cannot determine seekable stream length");
        }
        const uint64_t file_size = static_cast<uint64_t>(end_pos);
        const uint64_t min_size = HEADER_SIZE_V4 + FOOTER_SIZE_V3 + 6u + SEEK_TAIL_SIZE;
        if (file_size < min_size) {
            throw std::runtime_error("minbit: truncated v4 seekable archive");
        }

        // Read 16-byte MBX4 Tail Locator
        in.seekg(static_cast<std::streamoff>(file_size - SEEK_TAIL_SIZE), std::ios::beg);
        uint8_t tail[SEEK_TAIL_SIZE];
        read_exact(in, tail, SEEK_TAIL_SIZE, "MBX4 tail locator");
        if (std::memcmp(tail + 12, SEEK_TAIL_MAGIC, 4) != 0) {
            throw std::runtime_error("minbit: missing or corrupt MBX4 tail locator magic");
        }
        const uint64_t ext_len = read_le64(tail);
        const uint32_t ext_crc = read_le32(tail + 8);
        const uint64_t max_allowed = file_size - HEADER_SIZE_V4 - FOOTER_SIZE_V3 - SEEK_TAIL_SIZE;
        if (ext_len < 6u || ext_len > MAX_SEEK_EXT_BYTES || ext_len > max_allowed) {
            throw std::runtime_error("minbit: v4 seek extension length out of bounds");
        }

        // Read 21-byte Core Footer immediately preceding Seek Extension
        const uint64_t footer_offset = file_size - SEEK_TAIL_SIZE - ext_len - FOOTER_SIZE_V3;
        in.seekg(static_cast<std::streamoff>(footer_offset), std::ios::beg);
        uint8_t ftr[FOOTER_SIZE_V3];
        read_exact(in, ftr, FOOTER_SIZE_V3, "v4 core footer");
        if (ftr[0] != BLOCK_END_MARKER) {
            throw std::runtime_error("minbit: corrupt core footer marker before seek extension");
        }
        const uint64_t total_raw = read_le64(ftr + 1);
        const uint64_t xxh64 = read_le64(ftr + 9);
        const uint32_t total_blocks = read_le32(ftr + 17);

        // Read & verify Seek Extension Payload CRC-32
        std::vector<uint8_t> ext(static_cast<size_t>(ext_len));
        read_exact(in, ext.data(), ext.size(), "v4 seek extension payload");
        if (crc32(ext.data(), ext.size()) != ext_crc) {
            throw std::runtime_error("minbit: v4 seek extension CRC-32 mismatch (corrupt index)");
        }

        out.format_version = VERSION;
        out.level = level;
        out.max_block_size = max_block_size;
        out.max_coded_size = max_coded_size;
        out.total_raw_bytes = total_raw;
        out.stream_xxh64 = xxh64;
        out.has_tar_index = has_tar;

        parse_seek_extension_buffer(
            ext.data(), ext.size(), has_tar, total_blocks, total_raw, max_block_size, footer_offset, out);
    }

    // -------------------------------------------------------------------------
    // .mbit v4 Random-Access Range Decompression (decodes ONLY overlapping blocks!)
    // -------------------------------------------------------------------------
    static void decompress_range(std::istream& in,
                                 uint64_t raw_offset,
                                 uint64_t raw_length,
                                 std::ostream& out,
                                 DecompressOptions dopt = {},
                                 uint32_t* blocks_decoded_out = nullptr) {
        if (blocks_decoded_out) *blocks_decoded_out = 0u;

        SeekIndex idx;
        read_seek_index(in, idx);

        if (raw_offset > idx.total_raw_bytes || raw_length > idx.total_raw_bytes - raw_offset) {
            throw std::runtime_error("minbit: requested byte range exceeds archive uncompressed size");
        }
        if (dopt.max_output_bytes > 0u && raw_length > dopt.max_output_bytes) {
            throw std::runtime_error("minbit: requested range exceeds configured max_output_bytes limit");
        }
        if (raw_length == 0u) {
            out.flush();
            if (!out) throw std::runtime_error("minbit: output flush failed");
            return;
        }
        if (idx.blocks.empty()) {
            throw std::runtime_error("minbit: seek index contains zero blocks for non-empty range");
        }

        const uint64_t range_end = raw_offset + raw_length;
        // Binary search first block with (block.raw_offset + block.raw_size) > raw_offset
        size_t lo = 0;
        size_t hi = idx.blocks.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2u;
            const auto& b = idx.blocks[mid];
            if (b.raw_offset + b.raw_size <= raw_offset) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        const size_t b_start = lo;
        if (b_start >= idx.blocks.size()) {
            throw std::runtime_error("minbit: corrupt seek index (range start not covered)");
        }

        size_t b_end = b_start;
        while (b_end + 1u < idx.blocks.size() && idx.blocks[b_end + 1u].raw_offset < range_end) {
            ++b_end;
        }

        std::unique_ptr<FastPredictor> fast_pred;
        std::unique_ptr<Predictor> full_pred;
        uint64_t emitted = 0;
        uint32_t decoded_blocks = 0;

        in.clear();
        in.seekg(static_cast<std::streamoff>(idx.blocks[b_start].comp_offset), std::ios::beg);
        if (!in) {
            throw std::runtime_error("minbit: seek failed for block in decompress_range");
        }

        for (size_t bi = b_start; bi <= b_end; ++bi) {
            const auto& sb = idx.blocks[bi];
            // Read v4 block header
            uint8_t bflag = 0;
            read_exact(in, &bflag, 1, "v4 block flags");
            if (bflag == BLOCK_END_MARKER || (bflag & 0xFCu) != 0u) {
                throw std::runtime_error("minbit: corrupt v4 block header at seek offset");
            }
            const bool is_raw = (bflag & 0x01u) != 0u;
            const bool has_t = (bflag & 0x02u) != 0u;
            if (is_raw && has_t) {
                throw std::runtime_error("minbit: invalid transform flag on v4 RAW block");
            }

            uint32_t rsz = 0;
            uint32_t coded_sz = 0;
            uint32_t csz = 0;
            uint32_t bcrc = 0;
            TransformChain chain{};

            if (has_t) {
                uint8_t brest[16];
                read_exact(in, brest, 16, "v4 transformed block header");
                rsz = read_le32(brest);
                coded_sz = read_le32(brest + 4);
                csz = read_le32(brest + 8);
                bcrc = read_le32(brest + 12);

                uint8_t nsteps = 0;
                read_exact(in, &nsteps, 1, "v4 transform count");
                if (nsteps == 0u || nsteps > TransformChain::MAX_STEPS) {
                    throw std::runtime_error("minbit: invalid v4 transform chain length");
                }
                uint8_t tbytes[TransformChain::MAX_STEPS * 2];
                read_exact(in, tbytes, static_cast<size_t>(nsteps) * 2u, "v4 transform descriptors");
                for (uint8_t k = 0; k < nsteps; ++k) {
                    chain.push(static_cast<TransformId>(tbytes[k * 2u]), tbytes[k * 2u + 1u]);
                }
            } else {
                uint8_t brest[12];
                read_exact(in, brest, 12, "v4 block header");
                rsz = read_le32(brest);
                csz = read_le32(brest + 4);
                bcrc = read_le32(brest + 8);
                coded_sz = rsz;
            }

            if (rsz != sb.raw_size || rsz == 0u || rsz > idx.max_block_size ||
                coded_sz == 0u || coded_sz > idx.max_coded_size) {
                throw std::runtime_error("minbit: seek block metadata mismatch (corrupt archive)");
            }
            if (is_raw) {
                if (csz != rsz) throw std::runtime_error("minbit: RAW block comp_size != raw_size");
            } else if (csz < 4u || csz > idx.max_coded_size + 4096u) {
                throw std::runtime_error("minbit: block comp_size out of bounds");
            }

            std::vector<uint8_t> payload(csz);
            read_exact(in, payload.data(), csz, "v4 block payload");

            std::vector<uint8_t> decoded(is_raw ? rsz : coded_sz);
            if (is_raw) {
                std::memcpy(decoded.data(), payload.data(), rsz);
            } else {
                if (idx.level == 0) {
                    if (!fast_pred) fast_pred = std::make_unique<FastPredictor>();
                    else fast_pred->reset();
                    ArithmeticDecoder dec(payload.data(), payload.size());
                    for (size_t i = 0; i < coded_sz; ++i) {
                        uint8_t b = 0;
                        for (int bit = 7; bit >= 0; --bit) {
                            const uint16_t p = fast_pred->predict();
                            const int y = dec.decode_bit(p);
                            fast_pred->update(y);
                            b = static_cast<uint8_t>((b << 1) | y);
                        }
                        decoded[i] = b;
                    }
                } else {
                    if (!full_pred) full_pred = std::make_unique<Predictor>(PredictorConfig::from_level(idx.level));
                    else full_pred->reset();
                    ArithmeticDecoder dec(payload.data(), payload.size());
                    for (size_t i = 0; i < coded_sz; ++i) {
                        uint8_t b = 0;
                        for (int bit = 7; bit >= 0; --bit) {
                            const uint16_t p = full_pred->predict();
                            const int y = dec.decode_bit(p);
                            full_pred->update(y);
                            b = static_cast<uint8_t>((b << 1) | y);
                        }
                        decoded[i] = b;
                    }
                }
                if (!chain.empty()) {
                    TransformPipeline::apply_inverse_v4(chain, decoded, rsz, idx.max_coded_size);
                }
            }

            if (decoded.size() != rsz || crc32(decoded.data(), decoded.size()) != bcrc) {
                throw std::runtime_error("minbit: per-block CRC-32 mismatch during range extraction");
            }

            const uint64_t blk_start = sb.raw_offset;
            const uint64_t blk_end = sb.raw_offset + rsz;
            const uint64_t slice_lo = std::max<uint64_t>(raw_offset, blk_start) - blk_start;
            const uint64_t slice_hi = std::min<uint64_t>(range_end, blk_end) - blk_start;
            if (slice_hi > slice_lo) {
                const size_t take = static_cast<size_t>(slice_hi - slice_lo);
                write_exact(out, decoded.data() + slice_lo, take);
                emitted += take;
            }
            ++decoded_blocks;
            if (dopt.on_progress) {
                dopt.on_progress(emitted, raw_length);
            }
        }

        if (emitted != raw_length) {
            throw std::runtime_error("minbit: range extraction byte count mismatch");
        }
        out.flush();
        if (!out) {
            throw std::runtime_error("minbit: output flush failed");
        }
        if (blocks_decoded_out) *blocks_decoded_out = decoded_blocks;
    }

    // -------------------------------------------------------------------------
    // In-Memory Convenience Wrappers (backward-compatible API)
    // -------------------------------------------------------------------------
    static std::vector<uint8_t> compress(const uint8_t* input,
                                         size_t len,
                                         CompressOptions opt = {},
                                         CompressStats* stats = nullptr) {
        opt.known_input_size = len;
        std::string in_str(reinterpret_cast<const char*>(input), len);
        std::istringstream iss(in_str, std::ios::binary);
        std::ostringstream oss(std::ios::binary);
        compress_stream(iss, oss, opt, stats);
        const std::string& out_str = oss.str();
        return std::vector<uint8_t>(out_str.begin(), out_str.end());
    }

    static std::vector<uint8_t> decompress(const uint8_t* input,
                                           size_t len,
                                           double* elapsed_ms_out = nullptr,
                                           int req_threads = 0,
                                           uint64_t max_output_bytes = 0) {
        std::string in_str(reinterpret_cast<const char*>(input), len);
        std::istringstream iss(in_str, std::ios::binary);
        std::ostringstream oss(std::ios::binary);
        DecompressOptions dopt;
        dopt.threads = req_threads;
        dopt.max_output_bytes = max_output_bytes;
        DecompressStats dst;
        decompress_stream(iss, oss, dopt, &dst);
        if (elapsed_ms_out) *elapsed_ms_out = dst.elapsed_ms;
        const std::string& out_str = oss.str();
        return std::vector<uint8_t>(out_str.begin(), out_str.end());
    }

private:
    static void parse_seek_extension_buffer(const uint8_t* data,
                                            size_t len,
                                            bool expect_tar_index,
                                            uint32_t expected_blocks,
                                            uint64_t expected_total_raw,
                                            uint32_t max_block_size,
                                            uint64_t footer_offset,
                                            SeekIndex& out) {
        if (len < 6u) {
            throw std::runtime_error("minbit: truncated v4 seek extension header");
        }
        size_t pos = 0;
        const uint8_t ext_ver = data[pos++];
        const uint8_t ext_flags = data[pos++];
        if (ext_ver != SEEK_EXT_VERSION) {
            throw std::runtime_error("minbit: unsupported v4 seek extension version");
        }
        const uint8_t want_flags = expect_tar_index ? 0x01u : 0x00u;
        if (ext_flags != want_flags) {
            throw std::runtime_error("minbit: v4 seek extension flags mismatch with stream header");
        }
        const uint32_t num_blocks = read_le32(data + pos);
        pos += 4;
        if (num_blocks != expected_blocks) {
            throw std::runtime_error("minbit: v4 seek table block count mismatch with footer");
        }
        const uint64_t blk_table_bytes = static_cast<uint64_t>(num_blocks) * 12ULL;
        if (blk_table_bytes > len - pos) {
            throw std::runtime_error("minbit: truncated v4 seek block table");
        }

        out.blocks.clear();
        out.blocks.reserve(num_blocks);
        uint64_t raw_cursor = 0;
        uint64_t prev_comp_off = 0;
        for (uint32_t i = 0; i < num_blocks; ++i) {
            const uint64_t comp_off = read_le64(data + pos);
            const uint32_t rsz = read_le32(data + pos + 8);
            pos += 12;
            if (comp_off < HEADER_SIZE_V4 || comp_off >= footer_offset) {
                throw std::runtime_error("minbit: v4 seek block offset out of bounds");
            }
            if (i > 0 && comp_off <= prev_comp_off) {
                throw std::runtime_error("minbit: non-monotonic block offset in v4 seek table");
            }
            if (rsz == 0u || rsz > max_block_size || raw_cursor > expected_total_raw - rsz) {
                throw std::runtime_error("minbit: invalid block raw_size in v4 seek table");
            }
            out.blocks.push_back(SeekBlockEntry{comp_off, raw_cursor, rsz});
            raw_cursor += rsz;
            prev_comp_off = comp_off;
        }
        if (raw_cursor != expected_total_raw) {
            throw std::runtime_error("minbit: v4 seek table total_raw_bytes mismatch");
        }

        out.tar_entries.clear();
        if (expect_tar_index) {
            if (len - pos < 4u) {
                throw std::runtime_error("minbit: truncated v4 TAR index count");
            }
            const uint32_t num_entries = read_le32(data + pos);
            pos += 4;
            if (num_entries > MAX_TAR_INDEX_ENTRIES) {
                throw std::runtime_error("minbit: v4 TAR index entry count exceeds protocol limit");
            }
            out.tar_entries.reserve(num_entries);
            for (uint32_t i = 0; i < num_entries; ++i) {
                if (len - pos < 25u) {
                    throw std::runtime_error("minbit: truncated v4 TAR index entry");
                }
                TarIndexEntry te;
                te.typeflag = data[pos];
                te.mode = read_le32(data + pos + 1);
                te.data_raw_offset = read_le64(data + pos + 5);
                te.file_size = read_le64(data + pos + 13);
                const uint16_t path_len = read_le16(data + pos + 21);
                const uint16_t link_len = read_le16(data + pos + 23);
                pos += 25;
                if (static_cast<size_t>(path_len) + static_cast<size_t>(link_len) > len - pos) {
                    throw std::runtime_error("minbit: truncated v4 TAR index path/link bytes");
                }
                if (te.data_raw_offset > expected_total_raw ||
                    te.file_size > expected_total_raw - te.data_raw_offset) {
                    throw std::runtime_error("minbit: v4 TAR index entry byte range out of bounds");
                }
                te.path.assign(reinterpret_cast<const char*>(data + pos), path_len);
                pos += path_len;
                te.link_target.assign(reinterpret_cast<const char*>(data + pos), link_len);
                pos += link_len;
                out.tar_entries.push_back(std::move(te));
            }
        }
        if (pos != len) {
            throw std::runtime_error("minbit: trailing garbage inside v4 seek extension payload");
        }
    }

    static void consume_and_verify_seek_extension_streaming(std::istream& in,
                                                            bool expect_tar_index,
                                                            uint32_t expected_blocks,
                                                            uint64_t expected_total_raw,
                                                            uint32_t max_block_size,
                                                            uint64_t& comp_bytes_read) {
        const uint64_t footer_offset = comp_bytes_read - FOOTER_SIZE_V3;
        uint32_t running_crc = 0;
        uint64_t ext_bytes = 0;

        auto read_ext = [&](uint8_t* dst, size_t n, const char* what) {
            if (n > MAX_SEEK_EXT_BYTES - ext_bytes) {
                throw std::runtime_error("minbit: v4 seek extension exceeds 64 MiB protocol limit");
            }
            read_exact(in, dst, n, what);
            running_crc = crc32(dst, n, running_crc);
            ext_bytes += n;
        };

        uint8_t ehdr[6];
        read_ext(ehdr, 6, "v4 seek extension header");
        if (ehdr[0] != SEEK_EXT_VERSION) {
            throw std::runtime_error("minbit: unsupported v4 seek extension version");
        }
        const uint8_t want_flags = expect_tar_index ? 0x01u : 0x00u;
        if (ehdr[1] != want_flags) {
            throw std::runtime_error("minbit: v4 seek extension flags mismatch with stream header");
        }
        const uint32_t num_blocks = read_le32(ehdr + 2);
        if (num_blocks != expected_blocks) {
            throw std::runtime_error("minbit: v4 seek table block count mismatch with footer");
        }

        uint64_t raw_cursor = 0;
        uint64_t prev_comp_off = 0;
        uint8_t blk_entry[12];
        for (uint32_t i = 0; i < num_blocks; ++i) {
            read_ext(blk_entry, 12, "v4 seek block entry");
            const uint64_t comp_off = read_le64(blk_entry);
            const uint32_t rsz = read_le32(blk_entry + 8);
            if (comp_off < HEADER_SIZE_V4 || comp_off >= footer_offset) {
                throw std::runtime_error("minbit: v4 seek block offset out of bounds");
            }
            if (i > 0 && comp_off <= prev_comp_off) {
                throw std::runtime_error("minbit: non-monotonic block offset in v4 seek table");
            }
            if (rsz == 0u || rsz > max_block_size || raw_cursor > expected_total_raw - rsz) {
                throw std::runtime_error("minbit: invalid block raw_size in v4 seek table");
            }
            raw_cursor += rsz;
            prev_comp_off = comp_off;
        }
        if (raw_cursor != expected_total_raw) {
            throw std::runtime_error("minbit: v4 seek table total_raw_bytes mismatch");
        }

        if (expect_tar_index) {
            uint8_t cnt_buf[4];
            read_ext(cnt_buf, 4, "v4 TAR index entry count");
            const uint32_t num_entries = read_le32(cnt_buf);
            if (num_entries > MAX_TAR_INDEX_ENTRIES) {
                throw std::runtime_error("minbit: v4 TAR index entry count exceeds protocol limit");
            }
            std::vector<uint8_t> str_scratch;
            uint8_t ebuf[25];
            for (uint32_t i = 0; i < num_entries; ++i) {
                read_ext(ebuf, 25, "v4 TAR index entry");
                const uint64_t data_off = read_le64(ebuf + 5);
                const uint64_t fsz = read_le64(ebuf + 13);
                const uint16_t path_len = read_le16(ebuf + 21);
                const uint16_t link_len = read_le16(ebuf + 23);
                if (data_off > expected_total_raw || fsz > expected_total_raw - data_off) {
                    throw std::runtime_error("minbit: v4 TAR index entry byte range out of bounds");
                }
                const size_t slen = static_cast<size_t>(path_len) + static_cast<size_t>(link_len);
                if (slen > 0) {
                    if (str_scratch.size() < slen) str_scratch.resize(slen);
                    read_ext(str_scratch.data(), slen, "v4 TAR index entry strings");
                }
            }
        }

        uint8_t tail[SEEK_TAIL_SIZE];
        read_exact(in, tail, SEEK_TAIL_SIZE, "MBX4 tail locator");
        if (std::memcmp(tail + 12, SEEK_TAIL_MAGIC, 4) != 0) {
            throw std::runtime_error("minbit: missing or corrupt MBX4 tail locator magic");
        }
        if (read_le64(tail) != ext_bytes) {
            throw std::runtime_error("minbit: MBX4 tail locator ext_len mismatch");
        }
        if (read_le32(tail + 8) != running_crc) {
            throw std::runtime_error("minbit: MBX4 tail locator CRC-32 mismatch (corrupt seek index)");
        }
        comp_bytes_read += ext_bytes + SEEK_TAIL_SIZE;
    }

    static void decompress_legacy_stream(const uint8_t prefix[5],
                                         std::istream& in,
                                         std::ostream& out,
                                         const DecompressOptions& dopt,
                                         std::chrono::steady_clock::time_point t0,
                                         DecompressStats* stats) {
        // Legacy v1/v2 archives are bounded to 512 MiB to prevent OOM on corrupt legacy streams
        static constexpr size_t MAX_LEGACY_BYTES = 512u * 1024u * 1024u;
        std::vector<uint8_t> buf(prefix, prefix + 5);
        uint8_t tmp[65536];
        while (true) {
            const size_t got = read_up_to(in, tmp, sizeof(tmp));
            if (got == 0) break;
            if (buf.size() + got > MAX_LEGACY_BYTES) {
                throw std::runtime_error("minbit: legacy v1/v2 stream exceeds 512 MiB safety limit");
            }
            buf.insert(buf.end(), tmp, tmp + got);
        }

        const uint8_t version = buf[4];
        std::vector<uint8_t> restored;
        uint32_t blocks = 1;

        if (version == VERSION_V1) {
            if (buf.size() < HEADER_SIZE_V1) throw std::runtime_error("minbit: truncated v1 header");
            const uint8_t flags = buf[5];
            const bool is_raw = (flags & 0x01u) != 0;
            const int level = static_cast<int>((flags >> 1) & 0x07u);
            const auto tid = static_cast<TransformId>((flags >> 4) & 0x03u);
            const uint64_t orig_size = read_le64(buf.data() + 6);
            const uint32_t expected_crc = read_le32(buf.data() + 14);

            if (orig_size > MAX_LEGACY_BYTES ||
                (dopt.max_output_bytes > 0 && orig_size > dopt.max_output_bytes)) {
                throw std::runtime_error("minbit: legacy v1 orig_size exceeds safety limit");
            }
            restored.resize(static_cast<size_t>(orig_size));
            const uint8_t* payload = buf.data() + HEADER_SIZE_V1;
            const size_t plen = buf.size() - HEADER_SIZE_V1;
            if (orig_size > 0) {
                if (is_raw) {
                    if (plen != orig_size) throw std::runtime_error("minbit: v1 raw length mismatch");
                    std::memcpy(restored.data(), payload, static_cast<size_t>(orig_size));
                } else {
                    if (level < 1 || level > 3) throw std::runtime_error("minbit: invalid v1 level");
                    Predictor pred(PredictorConfig::from_level(level));
                    ArithmeticDecoder dec(payload, plen);
                    for (size_t i = 0; i < orig_size; ++i) {
                        uint8_t b = 0;
                        for (int bit = 7; bit >= 0; --bit) {
                            const uint16_t p = pred.predict();
                            const int y = dec.decode_bit(p);
                            pred.update(y);
                            b = static_cast<uint8_t>((b << 1) | y);
                        }
                        restored[i] = b;
                    }
                    if (tid != TransformId::NONE) {
                        BcjTransform::inverse(tid, restored.data(), restored.size());
                    }
                }
            }
            if (crc32(restored.data(), restored.size()) != expected_crc) {
                throw std::runtime_error("minbit: v1 CRC-32 mismatch");
            }
        } else {
            // VERSION_V2
            if (buf.size() < HEADER_SIZE_V2) throw std::runtime_error("minbit: truncated v2 header");
            const int level = static_cast<int>(buf[5] & 0x07u);
            if (level < 0 || level > 3) throw std::runtime_error("minbit: invalid v2 level");
            const uint64_t orig_size = read_le64(buf.data() + 6);
            const uint32_t expected_crc = read_le32(buf.data() + 14);
            const uint16_t num_blocks = read_le16(buf.data() + 18);
            blocks = num_blocks;

            if (orig_size > MAX_LEGACY_BYTES ||
                (dopt.max_output_bytes > 0 && orig_size > dopt.max_output_bytes)) {
                throw std::runtime_error("minbit: legacy v2 orig_size exceeds safety limit");
            }
            restored.resize(static_cast<size_t>(orig_size));
            if (orig_size > 0) {
                const size_t dir_bytes = static_cast<size_t>(num_blocks) * BLOCK_ENTRY_SIZE_V2;
                if (num_blocks == 0 || HEADER_SIZE_V2 + dir_bytes > buf.size()) {
                    throw std::runtime_error("minbit: truncated v2 block directory");
                }
                size_t raw_cur = 0;
                size_t comp_cur = HEADER_SIZE_V2 + dir_bytes;
                const uint8_t* dp = buf.data() + HEADER_SIZE_V2;
                for (uint16_t bi = 0; bi < num_blocks; ++bi) {
                    const bool is_raw = (dp[0] & 0x01u) != 0;
                    const auto tid = static_cast<TransformId>((dp[0] >> 1) & 0x03u);
                    const uint32_t rsz = read_le32(dp + 1);
                    const uint32_t csz = read_le32(dp + 5);
                    dp += BLOCK_ENTRY_SIZE_V2;
                    if (raw_cur + rsz > orig_size || comp_cur + csz > buf.size()) {
                        throw std::runtime_error("minbit: corrupt v2 block bounds");
                    }
                    uint8_t* dst = restored.data() + raw_cur;
                    const uint8_t* pl = buf.data() + comp_cur;
                    if (is_raw) {
                        if (csz != rsz) throw std::runtime_error("minbit: v2 raw block mismatch");
                        std::memcpy(dst, pl, rsz);
                    } else if (level == 0) {
                        FastPredictor pred;
                        ArithmeticDecoder dec(pl, csz);
                        for (size_t i = 0; i < rsz; ++i) {
                            uint8_t b = 0;
                            for (int bit = 7; bit >= 0; --bit) {
                                const uint16_t p = pred.predict();
                                const int y = dec.decode_bit(p);
                                pred.update(y);
                                b = static_cast<uint8_t>((b << 1) | y);
                            }
                            dst[i] = b;
                        }
                    } else {
                        Predictor pred(PredictorConfig::from_level(level));
                        ArithmeticDecoder dec(pl, csz);
                        for (size_t i = 0; i < rsz; ++i) {
                            uint8_t b = 0;
                            for (int bit = 7; bit >= 0; --bit) {
                                const uint16_t p = pred.predict();
                                const int y = dec.decode_bit(p);
                                pred.update(y);
                                b = static_cast<uint8_t>((b << 1) | y);
                            }
                            dst[i] = b;
                        }
                    }
                    if (!is_raw && tid != TransformId::NONE) {
                        BcjTransform::inverse(tid, dst, rsz);
                    }
                    raw_cur += rsz;
                    comp_cur += csz;
                }
                if (raw_cur != orig_size) throw std::runtime_error("minbit: v2 size mismatch");
            }
            if (crc32(restored.data(), restored.size()) != expected_crc) {
                throw std::runtime_error("minbit: v2 CRC-32 mismatch");
            }
        }

        write_exact(out, restored.data(), restored.size());
        out.flush();
        if (stats) {
            stats->compressed_size = buf.size();
            stats->restored_size = restored.size();
            stats->elapsed_ms = elapsed_ms_since(t0);
            stats->num_blocks = blocks;
            stats->threads_used = 1;
            stats->stream_xxh64 = Xxh64::hash(restored.data(), restored.size());
        }
    }

    static double elapsed_ms_since(std::chrono::steady_clock::time_point t0) noexcept {
        auto dt = std::chrono::steady_clock::now() - t0;
        return std::chrono::duration<double, std::milli>(dt).count();
    }
};

}  // namespace minbit
