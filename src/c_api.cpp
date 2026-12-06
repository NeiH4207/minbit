#include "minbit.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <istream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <ostream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <vector>

#include "codec/minbit_codec.hpp"
#include "core/tar_stream.hpp"

namespace {

thread_local std::string g_last_error;

void set_error(const char* msg) noexcept {
    try {
        g_last_error = msg ? msg : "";
    } catch (...) {
        // Never allow error recording itself to throw across C ABI
    }
}

void clear_error() noexcept {
    g_last_error.clear();
}

// Classify C++ exception messages thrown by MinBitCodec into structured C error codes.
minbit_status_t classify_exception(const std::exception& ex) noexcept {
    const char* msg = ex.what();
    set_error(msg);
    if (!msg) return MINBIT_ERR_INTERNAL;
    const std::string s(msg);
    if (s.find("max_output_bytes") != std::string::npos) {
        return MINBIT_ERR_OUTPUT_LIMIT;
    }
    if (s.find("buffer too small") != std::string::npos) {
        return MINBIT_ERR_BUFFER_TOO_SMALL;
    }
    if (s.find("callback") != std::string::npos ||
        s.find("output write failed") != std::string::npos ||
        s.find("output flush failed") != std::string::npos ||
        s.find("input stream read error") != std::string::npos ||
        s.find("cannot open") != std::string::npos) {
        return MINBIT_ERR_IO;
    }
    return MINBIT_ERR_CORRUPT_DATA;
}

minbit::CompressOptions to_cpp_compress_opt(const minbit_compress_options_t* opt,
                                            uint64_t known_size = 0) noexcept {
    minbit::CompressOptions out;
    out.known_input_size = known_size;
    if (!opt) return out;
    out.level = std::clamp(opt->level, 0, minbit::MinBitCodec::MAX_LEVEL);
    out.threads = opt->threads;
    out.block_size = opt->block_size;
    out.auto_transform = (opt->auto_transform != 0);
    out.allow_raw_fallback = (opt->allow_raw_fallback != 0);
    return out;
}

minbit::DecompressOptions to_cpp_decompress_opt(const minbit_decompress_options_t* opt) noexcept {
    minbit::DecompressOptions out;
    if (!opt) return out;
    out.threads = opt->threads;
    out.max_output_bytes = opt->max_output_bytes;
    out.reject_trailing_bytes = (opt->reject_trailing_bytes != 0);
    return out;
}

// Serializes multi-threaded C/Python progress callbacks and guarantees strictly monotonic `done_bytes`.
struct ProgressBridge {
    minbit_progress_fn fn;
    void* ctx;
    std::mutex mtx;
    uint64_t max_done = 0;

    ProgressBridge(minbit_progress_fn f, void* c) : fn(f), ctx(c) {}

    void report(uint64_t done, uint64_t total_hint) {
        std::lock_guard<std::mutex> lk(mtx);
        if (done < max_done) done = max_done;
        else max_done = done;
        fn(ctx, done, total_hint);
    }
};

bool to_cpp_compress_opt_ex(const minbit_compress_options_ex_t* opt,
                            uint64_t known_size,
                            minbit::CompressOptions& out,
                            std::shared_ptr<ProgressBridge>& bridge) {
    out = minbit::CompressOptions{};
    out.known_input_size = known_size;
    if (!opt) return true;
    if (opt->struct_size != sizeof(minbit_compress_options_ex_t)) {
        set_error("invalid minbit_compress_options_ex_t::struct_size (call minbit_compress_options_ex_init)");
        return false;
    }
    out.level = std::clamp(opt->level, 0, minbit::MinBitCodec::MAX_LEVEL);
    out.threads = opt->threads;
    out.block_size = opt->block_size;
    out.auto_transform = (opt->auto_transform != 0);
    out.allow_raw_fallback = (opt->allow_raw_fallback != 0);
    out.max_memory_bytes = opt->max_memory_bytes;
    if (opt->progress_fn) {
        bridge = std::make_shared<ProgressBridge>(opt->progress_fn, opt->progress_ctx);
        out.on_progress = [bridge](uint64_t done, uint64_t tot) { bridge->report(done, tot); };
    }
    return true;
}

bool to_cpp_decompress_opt_ex(const minbit_decompress_options_ex_t* opt,
                              minbit::DecompressOptions& out,
                              std::shared_ptr<ProgressBridge>& bridge) {
    out = minbit::DecompressOptions{};
    if (!opt) return true;
    if (opt->struct_size != sizeof(minbit_decompress_options_ex_t)) {
        set_error("invalid minbit_decompress_options_ex_t::struct_size (call minbit_decompress_options_ex_init)");
        return false;
    }
    out.threads = opt->threads;
    out.max_output_bytes = opt->max_output_bytes;
    out.reject_trailing_bytes = (opt->reject_trailing_bytes != 0);
    out.max_memory_bytes = opt->max_memory_bytes;
    if (opt->progress_fn) {
        bridge = std::make_shared<ProgressBridge>(opt->progress_fn, opt->progress_ctx);
        out.on_progress = [bridge](uint64_t done, uint64_t tot) { bridge->report(done, tot); };
    }
    return true;
}

void fill_c_stats(minbit_stats_t* dst, const minbit::CompressStats& s) noexcept {
    if (!dst) return;
    dst->original_size = s.original_size;
    dst->compressed_size = s.compressed_size;
    dst->elapsed_ms = s.elapsed_ms;
    dst->bits_per_byte = s.bits_per_byte;
    dst->stream_xxh64 = s.stream_xxh64;
    dst->num_blocks = s.num_blocks;
    dst->threads_used = s.threads_used;
    dst->block_size_used = s.block_size_used;
    dst->transform = static_cast<int>(s.transform);
    dst->raw_fallback = s.raw_fallback ? 1 : 0;
}

void fill_c_stats(minbit_stats_t* dst, const minbit::DecompressStats& s) noexcept {
    if (!dst) return;
    dst->original_size = s.restored_size;
    dst->compressed_size = s.compressed_size;
    dst->elapsed_ms = s.elapsed_ms;
    dst->bits_per_byte =
        s.restored_size > 0
            ? (8.0 * static_cast<double>(s.compressed_size) / static_cast<double>(s.restored_size))
            : 0.0;
    dst->stream_xxh64 = s.stream_xxh64;
    dst->num_blocks = s.num_blocks;
    dst->threads_used = s.threads_used;
    dst->block_size_used = 0;
    dst->transform = MINBIT_TRANSFORM_NONE;
    dst->raw_fallback = 0;
}

// Zero-copy read-only streambuf over caller memory buffer
class MemInBuf final : public std::streambuf {
public:
    MemInBuf(const uint8_t* data, size_t size) {
        char* p = const_cast<char*>(reinterpret_cast<const char*>(data));
        setg(p, p, p + size);
    }
};

// Fixed-capacity write streambuf over caller memory buffer (detects overflow cleanly)
class FixedOutBuf final : public std::streambuf {
public:
    FixedOutBuf(uint8_t* data, size_t cap) : data_(data), cap_(cap), written_(0), overflowed_(false) {}

    size_t written() const noexcept { return written_; }
    bool overflowed() const noexcept { return overflowed_; }

protected:
    int_type overflow(int_type ch) override {
        if (traits_type::eq_int_type(ch, traits_type::eof())) {
            return traits_type::not_eof(ch);
        }
        if (written_ >= cap_) {
            overflowed_ = true;
            return traits_type::eof();
        }
        data_[written_++] = static_cast<uint8_t>(traits_type::to_char_type(ch));
        return ch;
    }

    std::streamsize xsputn(const char* s, std::streamsize n) override {
        if (n <= 0) return 0;
        const size_t req = static_cast<size_t>(n);
        if (req > cap_ - written_) {
            overflowed_ = true;
            return 0;
        }
        std::memcpy(data_ + written_, s, req);
        written_ += req;
        return n;
    }

private:
    uint8_t* data_;
    size_t cap_;
    size_t written_;
    bool overflowed_;
};

// Growing vector streambuf for allocating variants (avoids std::ostringstream string copies)
class VecOutBuf final : public std::streambuf {
public:
    explicit VecOutBuf(std::vector<uint8_t>& vec) : vec_(vec) {}

protected:
    int_type overflow(int_type ch) override {
        if (traits_type::eq_int_type(ch, traits_type::eof())) {
            return traits_type::not_eof(ch);
        }
        vec_.push_back(static_cast<uint8_t>(traits_type::to_char_type(ch)));
        return ch;
    }

    std::streamsize xsputn(const char* s, std::streamsize n) override {
        if (n <= 0) return 0;
        const auto* p = reinterpret_cast<const uint8_t*>(s);
        vec_.insert(vec_.end(), p, p + static_cast<size_t>(n));
        return n;
    }

private:
    std::vector<uint8_t>& vec_;
};

// Null sink streambuf for verify_file
class NullOutBuf final : public std::streambuf {
protected:
    int_type overflow(int_type ch) override {
        return traits_type::eq_int_type(ch, traits_type::eof()) ? traits_type::not_eof(ch) : ch;
    }
    std::streamsize xsputn(const char*, std::streamsize n) override { return n; }
};

// Buffered input streambuf backed by C read callback
class CallbackInBuf final : public std::streambuf {
public:
    CallbackInBuf(minbit_read_fn fn, void* ctx)
        : fn_(fn), ctx_(ctx), buf_(65536), io_error_(false) {
        setg(buf_.data(), buf_.data(), buf_.data());
    }

    bool io_error() const noexcept { return io_error_; }

protected:
    int_type underflow() override {
        if (gptr() < egptr()) {
            return traits_type::to_int_type(*gptr());
        }
        if (io_error_) return traits_type::eof();
        const int64_t got = fn_(ctx_, buf_.data(), buf_.size());
        if (got < 0) {
            io_error_ = true;
            return traits_type::eof();
        }
        if (got == 0) {
            return traits_type::eof();
        }
        const size_t n = std::min<size_t>(static_cast<size_t>(got), buf_.size());
        setg(buf_.data(), buf_.data(), buf_.data() + n);
        return traits_type::to_int_type(*gptr());
    }

private:
    minbit_read_fn fn_;
    void* ctx_;
    std::vector<char> buf_;
    bool io_error_;
};

// Buffered output streambuf backed by C write callback
class CallbackOutBuf final : public std::streambuf {
public:
    CallbackOutBuf(minbit_write_fn fn, void* ctx)
        : fn_(fn), ctx_(ctx), buf_(65536), io_error_(false) {
        setp(buf_.data(), buf_.data() + buf_.size());
    }

    bool io_error() const noexcept { return io_error_; }

protected:
    int_type overflow(int_type ch) override {
        if (!flush_buf()) return traits_type::eof();
        if (!traits_type::eq_int_type(ch, traits_type::eof())) {
            *pptr() = traits_type::to_char_type(ch);
            pbump(1);
        }
        return traits_type::not_eof(ch);
    }

    int sync() override {
        return flush_buf() ? 0 : -1;
    }

private:
    bool flush_buf() {
        if (io_error_) return false;
        const std::ptrdiff_t n = pptr() - pbase();
        if (n <= 0) return true;
        const int64_t w = fn_(ctx_, pbase(), static_cast<size_t>(n));
        if (w != static_cast<int64_t>(n)) {
            io_error_ = true;
            return false;
        }
        setp(buf_.data(), buf_.data() + buf_.size());
        return true;
    }

    minbit_write_fn fn_;
    void* ctx_;
    std::vector<char> buf_;
    bool io_error_;
};

uint8_t* alloc_copy(const std::vector<uint8_t>& v) noexcept {
    const size_t alloc_sz = v.empty() ? 1u : v.size();
    uint8_t* p = static_cast<uint8_t*>(std::malloc(alloc_sz));
    if (!p) return nullptr;
    if (!v.empty()) {
        std::memcpy(p, v.data(), v.size());
    }
    return p;
}

}  // namespace

extern "C" {

MINBIT_API const char* minbit_version_string(void) {
    return "4.0.0";
}

MINBIT_API uint32_t minbit_format_version(void) {
    return MINBIT_FORMAT_VERSION;
}

MINBIT_API const char* minbit_simd_backend(void) {
    return minbit::active_simd_name();
}

MINBIT_API const char* minbit_status_string(minbit_status_t status) {
    switch (status) {
        case MINBIT_OK:                   return "OK";
        case MINBIT_ERR_INVALID_ARG:      return "Invalid argument";
        case MINBIT_ERR_BUFFER_TOO_SMALL: return "Destination buffer too small";
        case MINBIT_ERR_CORRUPT_DATA:     return "Corrupt or invalid .mbit stream";
        case MINBIT_ERR_OUTPUT_LIMIT:     return "Decompressed output exceeds max_output_bytes limit";
        case MINBIT_ERR_IO:               return "I/O error";
        case MINBIT_ERR_OUT_OF_MEMORY:    return "Out of memory";
        case MINBIT_ERR_INTERNAL:         return "Internal error";
        default:                          return "Unknown error";
    }
}

MINBIT_API const char* minbit_last_error(void) {
    return g_last_error.c_str();
}

MINBIT_API uint64_t minbit_system_ram_bytes(void) {
    return minbit::detect_system_ram_bytes();
}

MINBIT_API uint32_t minbit_safe_threads(int req_threads,
                                        int level,
                                        uint64_t max_memory_bytes,
                                        uint32_t block_size_hint) {
    return minbit::MinBitCodec::resolve_safe_threads(
        req_threads, level, max_memory_bytes, block_size_hint);
}

MINBIT_API void minbit_compress_options_init(minbit_compress_options_t* opt) {
    if (!opt) return;
    opt->level = 2;
    opt->threads = 1;
    opt->block_size = 0;
    opt->auto_transform = 1;
    opt->allow_raw_fallback = 1;
}

MINBIT_API void minbit_decompress_options_init(minbit_decompress_options_t* opt) {
    if (!opt) return;
    opt->threads = 0;
    opt->max_output_bytes = 0;
    opt->reject_trailing_bytes = 1;
}

MINBIT_API void minbit_compress_options_ex_init(minbit_compress_options_ex_t* opt) {
    if (!opt) return;
    std::memset(opt, 0, sizeof(*opt));
    opt->struct_size = sizeof(*opt);
    opt->level = 2;
    opt->threads = 1;
    opt->block_size = 0;
    opt->auto_transform = 1;
    opt->allow_raw_fallback = 1;
    opt->max_memory_bytes = 0;
    opt->progress_fn = nullptr;
    opt->progress_ctx = nullptr;
}

MINBIT_API void minbit_decompress_options_ex_init(minbit_decompress_options_ex_t* opt) {
    if (!opt) return;
    std::memset(opt, 0, sizeof(*opt));
    opt->struct_size = sizeof(*opt);
    opt->threads = 0;
    opt->max_output_bytes = 0;
    opt->reject_trailing_bytes = 1;
    opt->max_memory_bytes = 0;
    opt->progress_fn = nullptr;
    opt->progress_ctx = nullptr;
}

MINBIT_API minbit_status_t minbit_inspect_header(const void* data,
                                                 size_t size,
                                                 minbit_header_info_t* out_info) {
    clear_error();
    if (!data || !out_info) {
        set_error("minbit_inspect_header: NULL pointer argument");
        return MINBIT_ERR_INVALID_ARG;
    }
    if (size < 12u) {
        set_error("minbit_inspect_header: input shorter than 12-byte header");
        return MINBIT_ERR_CORRUPT_DATA;
    }

    const auto* p = static_cast<const uint8_t*>(data);
    if (std::memcmp(p, minbit::MinBitCodec::MAGIC, 4) != 0) {
        set_error("minbit_inspect_header: invalid magic bytes");
        return MINBIT_ERR_CORRUPT_DATA;
    }

    const uint8_t ver = p[4];
    std::memset(out_info, 0, sizeof(*out_info));
    out_info->format_version = ver;

    if (ver == minbit::MinBitCodec::VERSION_V3) {
        const uint16_t stored_crc = minbit::read_le16(p + 10);
        const uint16_t calc_crc = minbit::crc16_ccitt(p, 10);
        if (stored_crc != calc_crc) {
            set_error("minbit_inspect_header: v3 header CRC-16 mismatch");
            return MINBIT_ERR_CORRUPT_DATA;
        }
        const uint8_t flags = p[5];
        if ((flags & 0xF8u) != 0u) {
            set_error("minbit_inspect_header: unsupported reserved header flags");
            return MINBIT_ERR_CORRUPT_DATA;
        }
        const int level = static_cast<int>(flags & 0x07u);
        const uint32_t max_blk = minbit::read_le32(p + 6);
        if (level > minbit::MinBitCodec::MAX_LEVEL || max_blk == 0u || max_blk > minbit::MinBitCodec::HARD_MAX_BLOCK_SIZE) {
            set_error("minbit_inspect_header: invalid v3 level or max_block_size");
            return MINBIT_ERR_CORRUPT_DATA;
        }
        out_info->level = level;
        out_info->max_block_size = max_blk;
        out_info->original_size_hint = 0;
        return MINBIT_OK;
    }

    if (ver == minbit::MinBitCodec::VERSION) {
        if (size < minbit::MinBitCodec::HEADER_SIZE_V4) {
            set_error("minbit_inspect_header: truncated v4 header");
            return MINBIT_ERR_CORRUPT_DATA;
        }
        if (minbit::read_le16(p + 14) != minbit::crc16_ccitt(p, 14)) {
            set_error("minbit_inspect_header: v4 header CRC-16 mismatch");
            return MINBIT_ERR_CORRUPT_DATA;
        }
        const uint8_t flags = p[5];
        if ((flags & 0xE0u) != 0u ||
            ((flags & minbit::MinBitCodec::HEADER_FLAG_TAR_INDEX) != 0u &&
             (flags & minbit::MinBitCodec::HEADER_FLAG_SEEK_TABLE) == 0u)) {
            set_error("minbit_inspect_header: unsupported or invalid v4 header flags");
            return MINBIT_ERR_CORRUPT_DATA;
        }
        const int level = static_cast<int>(flags & 0x07u);
        const uint32_t max_blk = minbit::read_le32(p + 6);
        const uint32_t max_coded = minbit::read_le32(p + 10);
        if (level > minbit::MinBitCodec::MAX_LEVEL ||
            max_blk == 0u || max_blk > minbit::MinBitCodec::HARD_MAX_BLOCK_SIZE ||
            max_coded == 0u || max_coded > minbit::MinBitCodec::HARD_MAX_CODED_SIZE) {
            set_error("minbit_inspect_header: invalid v4 level or block ceiling");
            return MINBIT_ERR_CORRUPT_DATA;
        }
        out_info->level = level;
        out_info->max_block_size = max_blk;
        out_info->original_size_hint = 0;
        return MINBIT_OK;
    }

    if (ver == minbit::MinBitCodec::VERSION_V1) {
        if (size < minbit::MinBitCodec::HEADER_SIZE_V1) {
            set_error("minbit_inspect_header: truncated v1 header");
            return MINBIT_ERR_CORRUPT_DATA;
        }
        out_info->level = static_cast<int>(p[5] & 0x07u);
        out_info->original_size_hint = minbit::read_le64(p + 6);
        return MINBIT_OK;
    }

    if (ver == minbit::MinBitCodec::VERSION_V2) {
        if (size < minbit::MinBitCodec::HEADER_SIZE_V2) {
            set_error("minbit_inspect_header: truncated v2 header");
            return MINBIT_ERR_CORRUPT_DATA;
        }
        out_info->level = static_cast<int>(p[5] & 0x07u);
        out_info->original_size_hint = minbit::read_le64(p + 6);
        return MINBIT_OK;
    }

    set_error("minbit_inspect_header: unsupported format version");
    return MINBIT_ERR_CORRUPT_DATA;
}

MINBIT_API size_t minbit_compress_bound(size_t src_size, uint32_t block_size) {
    const size_t eff_blk =
        (block_size == 0u)
            ? static_cast<size_t>(MINBIT_MIN_BLOCK_SIZE)
            : static_cast<size_t>(
                  std::clamp<uint32_t>(block_size, MINBIT_MIN_BLOCK_SIZE, MINBIT_MAX_BLOCK_SIZE));
    const size_t num_blocks = (src_size == 0u) ? 0u : ((src_size - 1u) / eff_blk + 1u);
    const size_t overhead = minbit::MinBitCodec::HEADER_SIZE_V4 +
                            minbit::MinBitCodec::FOOTER_SIZE_V3 +
                            num_blocks * minbit::MinBitCodec::MAX_BLOCK_HEADER_SIZE_V4 + 64u;
    if (src_size > std::numeric_limits<size_t>::max() - overhead) {
        return std::numeric_limits<size_t>::max();
    }
    return src_size + overhead;
}

MINBIT_API minbit_status_t minbit_compress_buffer(const void* src,
                                                  size_t src_size,
                                                  void* dst,
                                                  size_t dst_capacity,
                                                  size_t* out_size,
                                                  const minbit_compress_options_t* opt) {
    clear_error();
    if ((!src && src_size > 0) || (!dst && dst_capacity > 0) || !out_size) {
        set_error("minbit_compress_buffer: invalid NULL argument");
        return MINBIT_ERR_INVALID_ARG;
    }
    *out_size = 0;

    try {
        const uint8_t dummy = 0;
        const uint8_t* sp = (src_size > 0) ? static_cast<const uint8_t*>(src) : &dummy;
        MemInBuf ibuf(sp, src_size);
        std::istream is(&ibuf);

        uint8_t dummy_out = 0;
        uint8_t* dp = (dst_capacity > 0) ? static_cast<uint8_t*>(dst) : &dummy_out;
        FixedOutBuf obuf(dp, dst_capacity);
        std::ostream os(&obuf);

        const auto copt = to_cpp_compress_opt(opt, src_size);
        try {
            minbit::MinBitCodec::compress_stream(is, os, copt, nullptr);
        } catch (const std::exception& ex) {
            if (obuf.overflowed()) {
                set_error("minbit_compress_buffer: destination buffer too small");
                return MINBIT_ERR_BUFFER_TOO_SMALL;
            }
            return classify_exception(ex);
        }
        if (obuf.overflowed()) {
            set_error("minbit_compress_buffer: destination buffer too small");
            return MINBIT_ERR_BUFFER_TOO_SMALL;
        }
        *out_size = obuf.written();
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_compress_buffer: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_compress_buffer: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API minbit_status_t minbit_decompress_buffer(const void* src,
                                                    size_t src_size,
                                                    void* dst,
                                                    size_t dst_capacity,
                                                    size_t* out_size,
                                                    const minbit_decompress_options_t* opt) {
    clear_error();
    if (!src || src_size == 0 || (!dst && dst_capacity > 0) || !out_size) {
        set_error("minbit_decompress_buffer: invalid argument");
        return MINBIT_ERR_INVALID_ARG;
    }
    *out_size = 0;

    try {
        MemInBuf ibuf(static_cast<const uint8_t*>(src), src_size);
        std::istream is(&ibuf);

        uint8_t dummy_out = 0;
        uint8_t* dp = (dst_capacity > 0) ? static_cast<uint8_t*>(dst) : &dummy_out;
        FixedOutBuf obuf(dp, dst_capacity);
        std::ostream os(&obuf);

        const auto dopt = to_cpp_decompress_opt(opt);
        try {
            minbit::MinBitCodec::decompress_stream(is, os, dopt, nullptr);
        } catch (const std::exception& ex) {
            if (obuf.overflowed()) {
                set_error("minbit_decompress_buffer: destination buffer too small");
                return MINBIT_ERR_BUFFER_TOO_SMALL;
            }
            return classify_exception(ex);
        }
        if (obuf.overflowed()) {
            set_error("minbit_decompress_buffer: destination buffer too small");
            return MINBIT_ERR_BUFFER_TOO_SMALL;
        }
        *out_size = obuf.written();
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_decompress_buffer: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_decompress_buffer: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API minbit_status_t minbit_compress_alloc(const void* src,
                                                 size_t src_size,
                                                 uint8_t** out_buf,
                                                 size_t* out_size,
                                                 const minbit_compress_options_t* opt) {
    clear_error();
    if ((!src && src_size > 0) || !out_buf || !out_size) {
        set_error("minbit_compress_alloc: invalid NULL argument");
        return MINBIT_ERR_INVALID_ARG;
    }
    *out_buf = nullptr;
    *out_size = 0;

    try {
        const uint8_t dummy = 0;
        const uint8_t* sp = (src_size > 0) ? static_cast<const uint8_t*>(src) : &dummy;
        MemInBuf ibuf(sp, src_size);
        std::istream is(&ibuf);

        std::vector<uint8_t> vec;
        vec.reserve(src_size / 2 + 64u);
        VecOutBuf obuf(vec);
        std::ostream os(&obuf);

        const auto copt = to_cpp_compress_opt(opt, src_size);
        minbit::MinBitCodec::compress_stream(is, os, copt, nullptr);

        uint8_t* raw = alloc_copy(vec);
        if (!raw) {
            set_error("minbit_compress_alloc: malloc failed");
            return MINBIT_ERR_OUT_OF_MEMORY;
        }
        *out_buf = raw;
        *out_size = vec.size();
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_compress_alloc: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_compress_alloc: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API minbit_status_t minbit_decompress_alloc(const void* src,
                                                   size_t src_size,
                                                   uint8_t** out_buf,
                                                   size_t* out_size,
                                                   const minbit_decompress_options_t* opt) {
    clear_error();
    if (!src || src_size == 0 || !out_buf || !out_size) {
        set_error("minbit_decompress_alloc: invalid argument");
        return MINBIT_ERR_INVALID_ARG;
    }
    *out_buf = nullptr;
    *out_size = 0;

    try {
        MemInBuf ibuf(static_cast<const uint8_t*>(src), src_size);
        std::istream is(&ibuf);

        std::vector<uint8_t> vec;
        VecOutBuf obuf(vec);
        std::ostream os(&obuf);

        const auto dopt = to_cpp_decompress_opt(opt);
        minbit::MinBitCodec::decompress_stream(is, os, dopt, nullptr);

        uint8_t* raw = alloc_copy(vec);
        if (!raw) {
            set_error("minbit_decompress_alloc: malloc failed");
            return MINBIT_ERR_OUT_OF_MEMORY;
        }
        *out_buf = raw;
        *out_size = vec.size();
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_decompress_alloc: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_decompress_alloc: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API void minbit_free(void* ptr) {
    std::free(ptr);
}

MINBIT_API minbit_status_t minbit_compress_file(const char* src_path,
                                                const char* dst_path,
                                                const minbit_compress_options_t* opt,
                                                minbit_stats_t* out_stats) {
    clear_error();
    if (!src_path || !dst_path) {
        set_error("minbit_compress_file: NULL path argument");
        return MINBIT_ERR_INVALID_ARG;
    }
    try {
        std::ifstream fin(src_path, std::ios::binary);
        if (!fin) {
            set_error("minbit_compress_file: cannot open source file");
            return MINBIT_ERR_IO;
        }
        uint64_t fsz = 0;
        fin.seekg(0, std::ios::end);
        const auto endp = fin.tellg();
        if (endp >= 0) fsz = static_cast<uint64_t>(endp);
        fin.seekg(0, std::ios::beg);

        std::ofstream fout(dst_path, std::ios::binary | std::ios::trunc);
        if (!fout) {
            set_error("minbit_compress_file: cannot open destination file");
            return MINBIT_ERR_IO;
        }

        minbit::CompressStats st;
        const auto copt = to_cpp_compress_opt(opt, fsz);
        minbit::MinBitCodec::compress_stream(fin, fout, copt, &st);
        fill_c_stats(out_stats, st);
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_compress_file: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_compress_file: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API minbit_status_t minbit_decompress_file(const char* src_path,
                                                  const char* dst_path,
                                                  const minbit_decompress_options_t* opt,
                                                  minbit_stats_t* out_stats) {
    clear_error();
    if (!src_path || !dst_path) {
        set_error("minbit_decompress_file: NULL path argument");
        return MINBIT_ERR_INVALID_ARG;
    }
    try {
        std::ifstream fin(src_path, std::ios::binary);
        if (!fin) {
            set_error("minbit_decompress_file: cannot open source archive");
            return MINBIT_ERR_IO;
        }
        std::ofstream fout(dst_path, std::ios::binary | std::ios::trunc);
        if (!fout) {
            set_error("minbit_decompress_file: cannot open destination file");
            return MINBIT_ERR_IO;
        }

        minbit::DecompressStats st;
        const auto dopt = to_cpp_decompress_opt(opt);
        minbit::MinBitCodec::decompress_stream(fin, fout, dopt, &st);
        fill_c_stats(out_stats, st);
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_decompress_file: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_decompress_file: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API minbit_status_t minbit_verify_file(const char* src_path,
                                              const minbit_decompress_options_t* opt,
                                              minbit_stats_t* out_stats) {
    clear_error();
    if (!src_path) {
        set_error("minbit_verify_file: NULL path argument");
        return MINBIT_ERR_INVALID_ARG;
    }
    try {
        std::ifstream fin(src_path, std::ios::binary);
        if (!fin) {
            set_error("minbit_verify_file: cannot open source archive");
            return MINBIT_ERR_IO;
        }
        NullOutBuf nbuf;
        std::ostream nout(&nbuf);
        minbit::DecompressStats st;
        const auto dopt = to_cpp_decompress_opt(opt);
        minbit::MinBitCodec::decompress_stream(fin, nout, dopt, &st);
        fill_c_stats(out_stats, st);
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_verify_file: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_verify_file: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API minbit_status_t minbit_compress_stream_cb(minbit_read_fn read_fn,
                                                     void* read_ctx,
                                                     minbit_write_fn write_fn,
                                                     void* write_ctx,
                                                     const minbit_compress_options_t* opt,
                                                     minbit_stats_t* out_stats) {
    clear_error();
    if (!read_fn || !write_fn) {
        set_error("minbit_compress_stream_cb: NULL callback");
        return MINBIT_ERR_INVALID_ARG;
    }
    try {
        CallbackInBuf ibuf(read_fn, read_ctx);
        std::istream is(&ibuf);
        CallbackOutBuf obuf(write_fn, write_ctx);
        std::ostream os(&obuf);

        minbit::CompressStats st;
        const auto copt = to_cpp_compress_opt(opt, 0);
        try {
            minbit::MinBitCodec::compress_stream(is, os, copt, &st);
        } catch (const std::exception& ex) {
            if (ibuf.io_error() || obuf.io_error()) {
                set_error("minbit_compress_stream_cb: I/O callback failed");
                return MINBIT_ERR_IO;
            }
            return classify_exception(ex);
        }
        if (ibuf.io_error() || obuf.io_error()) {
            set_error("minbit_compress_stream_cb: I/O callback failed");
            return MINBIT_ERR_IO;
        }
        fill_c_stats(out_stats, st);
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_compress_stream_cb: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_compress_stream_cb: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API minbit_status_t minbit_decompress_stream_cb(minbit_read_fn read_fn,
                                                       void* read_ctx,
                                                       minbit_write_fn write_fn,
                                                       void* write_ctx,
                                                       const minbit_decompress_options_t* opt,
                                                       minbit_stats_t* out_stats) {
    clear_error();
    if (!read_fn || !write_fn) {
        set_error("minbit_decompress_stream_cb: NULL callback");
        return MINBIT_ERR_INVALID_ARG;
    }
    try {
        CallbackInBuf ibuf(read_fn, read_ctx);
        std::istream is(&ibuf);
        CallbackOutBuf obuf(write_fn, write_ctx);
        std::ostream os(&obuf);

        minbit::DecompressStats st;
        const auto dopt = to_cpp_decompress_opt(opt);
        try {
            minbit::MinBitCodec::decompress_stream(is, os, dopt, &st);
        } catch (const std::exception& ex) {
            if (ibuf.io_error() || obuf.io_error()) {
                set_error("minbit_decompress_stream_cb: I/O callback failed");
                return MINBIT_ERR_IO;
            }
            return classify_exception(ex);
        }
        if (ibuf.io_error() || obuf.io_error()) {
            set_error("minbit_decompress_stream_cb: I/O callback failed");
            return MINBIT_ERR_IO;
        }
        fill_c_stats(out_stats, st);
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_decompress_stream_cb: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_decompress_stream_cb: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API minbit_status_t minbit_compress_file_ex(const char* src_path,
                                                   const char* dst_path,
                                                   const minbit_compress_options_ex_t* opt,
                                                   minbit_stats_t* out_stats) {
    clear_error();
    if (!src_path || !dst_path) {
        set_error("minbit_compress_file_ex: NULL path argument");
        return MINBIT_ERR_INVALID_ARG;
    }
    try {
        minbit::CompressOptions copt;
        std::shared_ptr<ProgressBridge> bridge;
        if (!to_cpp_compress_opt_ex(opt, 0, copt, bridge)) {
            return MINBIT_ERR_INVALID_ARG;
        }
        std::ifstream fin(src_path, std::ios::binary);
        if (!fin) {
            set_error("minbit_compress_file_ex: cannot open source file");
            return MINBIT_ERR_IO;
        }
        uint64_t fsz = 0;
        fin.seekg(0, std::ios::end);
        const auto endp = fin.tellg();
        if (endp >= 0) fsz = static_cast<uint64_t>(endp);
        fin.seekg(0, std::ios::beg);
        copt.known_input_size = fsz;

        std::ofstream fout(dst_path, std::ios::binary | std::ios::trunc);
        if (!fout) {
            set_error("minbit_compress_file_ex: cannot open destination file");
            return MINBIT_ERR_IO;
        }

        minbit::CompressStats st;
        minbit::MinBitCodec::compress_stream(fin, fout, copt, &st);
        fill_c_stats(out_stats, st);
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_compress_file_ex: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_compress_file_ex: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API minbit_status_t minbit_decompress_file_ex(const char* src_path,
                                                     const char* dst_path,
                                                     const minbit_decompress_options_ex_t* opt,
                                                     minbit_stats_t* out_stats) {
    clear_error();
    if (!src_path || !dst_path) {
        set_error("minbit_decompress_file_ex: NULL path argument");
        return MINBIT_ERR_INVALID_ARG;
    }
    try {
        minbit::DecompressOptions dopt;
        std::shared_ptr<ProgressBridge> bridge;
        if (!to_cpp_decompress_opt_ex(opt, dopt, bridge)) {
            return MINBIT_ERR_INVALID_ARG;
        }
        std::ifstream fin(src_path, std::ios::binary);
        if (!fin) {
            set_error("minbit_decompress_file_ex: cannot open source archive");
            return MINBIT_ERR_IO;
        }
        std::ofstream fout(dst_path, std::ios::binary | std::ios::trunc);
        if (!fout) {
            set_error("minbit_decompress_file_ex: cannot open destination file");
            return MINBIT_ERR_IO;
        }

        minbit::DecompressStats st;
        minbit::MinBitCodec::decompress_stream(fin, fout, dopt, &st);
        fill_c_stats(out_stats, st);
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_decompress_file_ex: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_decompress_file_ex: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API minbit_status_t minbit_verify_file_ex(const char* src_path,
                                                 const minbit_decompress_options_ex_t* opt,
                                                 minbit_stats_t* out_stats) {
    clear_error();
    if (!src_path) {
        set_error("minbit_verify_file_ex: NULL path argument");
        return MINBIT_ERR_INVALID_ARG;
    }
    try {
        minbit::DecompressOptions dopt;
        std::shared_ptr<ProgressBridge> bridge;
        if (!to_cpp_decompress_opt_ex(opt, dopt, bridge)) {
            return MINBIT_ERR_INVALID_ARG;
        }
        std::ifstream fin(src_path, std::ios::binary);
        if (!fin) {
            set_error("minbit_verify_file_ex: cannot open source archive");
            return MINBIT_ERR_IO;
        }
        NullOutBuf nbuf;
        std::ostream nout(&nbuf);
        minbit::DecompressStats st;
        minbit::MinBitCodec::decompress_stream(fin, nout, dopt, &st);
        fill_c_stats(out_stats, st);
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_verify_file_ex: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_verify_file_ex: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API minbit_status_t minbit_compress_stream_cb_ex(minbit_read_fn read_fn,
                                                        void* read_ctx,
                                                        minbit_write_fn write_fn,
                                                        void* write_ctx,
                                                        const minbit_compress_options_ex_t* opt,
                                                        minbit_stats_t* out_stats) {
    clear_error();
    if (!read_fn || !write_fn) {
        set_error("minbit_compress_stream_cb_ex: NULL callback");
        return MINBIT_ERR_INVALID_ARG;
    }
    try {
        minbit::CompressOptions copt;
        std::shared_ptr<ProgressBridge> bridge;
        if (!to_cpp_compress_opt_ex(opt, 0, copt, bridge)) {
            return MINBIT_ERR_INVALID_ARG;
        }
        CallbackInBuf ibuf(read_fn, read_ctx);
        std::istream is(&ibuf);
        CallbackOutBuf obuf(write_fn, write_ctx);
        std::ostream os(&obuf);

        minbit::CompressStats st;
        try {
            minbit::MinBitCodec::compress_stream(is, os, copt, &st);
        } catch (const std::exception& ex) {
            if (ibuf.io_error() || obuf.io_error()) {
                set_error("minbit_compress_stream_cb_ex: I/O callback failed");
                return MINBIT_ERR_IO;
            }
            return classify_exception(ex);
        }
        if (ibuf.io_error() || obuf.io_error()) {
            set_error("minbit_compress_stream_cb_ex: I/O callback failed");
            return MINBIT_ERR_IO;
        }
        fill_c_stats(out_stats, st);
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_compress_stream_cb_ex: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_compress_stream_cb_ex: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API minbit_status_t minbit_decompress_stream_cb_ex(minbit_read_fn read_fn,
                                                          void* read_ctx,
                                                          minbit_write_fn write_fn,
                                                          void* write_ctx,
                                                          const minbit_decompress_options_ex_t* opt,
                                                          minbit_stats_t* out_stats) {
    clear_error();
    if (!read_fn || !write_fn) {
        set_error("minbit_decompress_stream_cb_ex: NULL callback");
        return MINBIT_ERR_INVALID_ARG;
    }
    try {
        minbit::DecompressOptions dopt;
        std::shared_ptr<ProgressBridge> bridge;
        if (!to_cpp_decompress_opt_ex(opt, dopt, bridge)) {
            return MINBIT_ERR_INVALID_ARG;
        }
        CallbackInBuf ibuf(read_fn, read_ctx);
        std::istream is(&ibuf);
        CallbackOutBuf obuf(write_fn, write_ctx);
        std::ostream os(&obuf);

        minbit::DecompressStats st;
        try {
            minbit::MinBitCodec::decompress_stream(is, os, dopt, &st);
        } catch (const std::exception& ex) {
            if (ibuf.io_error() || obuf.io_error()) {
                set_error("minbit_decompress_stream_cb_ex: I/O callback failed");
                return MINBIT_ERR_IO;
            }
            return classify_exception(ex);
        }
        if (ibuf.io_error() || obuf.io_error()) {
            set_error("minbit_decompress_stream_cb_ex: I/O callback failed");
            return MINBIT_ERR_IO;
        }
        fill_c_stats(out_stats, st);
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_decompress_stream_cb_ex: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_decompress_stream_cb_ex: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API minbit_status_t minbit_compress_dir_file_ex(const char* src_dir,
                                                       const char* dst_path,
                                                       const minbit_compress_options_ex_t* opt,
                                                       minbit_stats_t* out_stats) {
    clear_error();
    if (!src_dir || !dst_path) {
        set_error("minbit_compress_dir_file_ex: NULL path argument");
        return MINBIT_ERR_INVALID_ARG;
    }
    try {
        minbit::CompressOptions copt;
        std::shared_ptr<ProgressBridge> bridge;
        if (!to_cpp_compress_opt_ex(opt, 0, copt, bridge)) {
            return MINBIT_ERR_INVALID_ARG;
        }
        minbit::TarInputStreamBuf tar_buf(minbit::tar_detail::utf8_to_path(src_dir));
        copt.known_input_size = tar_buf.total_bytes();
        copt.emit_seek_table = true;
        copt.tar_index = tar_buf.index_entries();
        std::istream tar_in(&tar_buf);

        std::ofstream fout(dst_path, std::ios::binary | std::ios::trunc);
        if (!fout) {
            set_error("minbit_compress_dir_file_ex: cannot open destination file");
            return MINBIT_ERR_IO;
        }

        minbit::CompressStats st;
        minbit::MinBitCodec::compress_stream(tar_in, fout, copt, &st);
        fill_c_stats(out_stats, st);
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_compress_dir_file_ex: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_compress_dir_file_ex: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API minbit_status_t minbit_decompress_range_file(const char* src_path,
                                                        uint64_t raw_offset,
                                                        uint64_t raw_length,
                                                        const char* dst_path,
                                                        const minbit_decompress_options_ex_t* opt,
                                                        uint32_t* out_blocks_decoded) {
    clear_error();
    if (out_blocks_decoded) *out_blocks_decoded = 0u;
    if (!src_path || !dst_path) {
        set_error("minbit_decompress_range_file: NULL path argument");
        return MINBIT_ERR_INVALID_ARG;
    }
    try {
        minbit::DecompressOptions dopt;
        std::shared_ptr<ProgressBridge> bridge;
        if (!to_cpp_decompress_opt_ex(opt, dopt, bridge)) {
            return MINBIT_ERR_INVALID_ARG;
        }
        std::ifstream fin(src_path, std::ios::binary);
        if (!fin) {
            set_error("minbit_decompress_range_file: cannot open source archive");
            return MINBIT_ERR_IO;
        }
        std::ofstream fout(dst_path, std::ios::binary | std::ios::trunc);
        if (!fout) {
            set_error("minbit_decompress_range_file: cannot open destination file");
            return MINBIT_ERR_IO;
        }

        uint32_t blocks_dec = 0u;
        minbit::MinBitCodec::decompress_range(fin, raw_offset, raw_length, fout, dopt, &blocks_dec);
        if (out_blocks_decoded) *out_blocks_decoded = blocks_dec;
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_decompress_range_file: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_decompress_range_file: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

MINBIT_API minbit_status_t minbit_decompress_range_alloc(const char* src_path,
                                                         uint64_t raw_offset,
                                                         uint64_t raw_length,
                                                         uint8_t** out_buf,
                                                         size_t* out_size,
                                                         const minbit_decompress_options_ex_t* opt,
                                                         uint32_t* out_blocks_decoded) {
    clear_error();
    if (out_blocks_decoded) *out_blocks_decoded = 0u;
    if (!src_path || !out_buf || !out_size) {
        set_error("minbit_decompress_range_alloc: NULL pointer argument");
        return MINBIT_ERR_INVALID_ARG;
    }
    *out_buf = nullptr;
    *out_size = 0;
    try {
        minbit::DecompressOptions dopt;
        std::shared_ptr<ProgressBridge> bridge;
        if (!to_cpp_decompress_opt_ex(opt, dopt, bridge)) {
            return MINBIT_ERR_INVALID_ARG;
        }
        std::ifstream fin(src_path, std::ios::binary);
        if (!fin) {
            set_error("minbit_decompress_range_alloc: cannot open source archive");
            return MINBIT_ERR_IO;
        }
        std::vector<uint8_t> vec;
        if (raw_length > 0 && raw_length <= (64ULL * 1024ULL * 1024ULL)) {
            vec.reserve(static_cast<size_t>(raw_length));
        }
        VecOutBuf obuf(vec);
        std::ostream os(&obuf);

        uint32_t blocks_dec = 0u;
        minbit::MinBitCodec::decompress_range(fin, raw_offset, raw_length, os, dopt, &blocks_dec);
        uint8_t* raw = alloc_copy(vec);
        if (!raw) {
            set_error("minbit_decompress_range_alloc: malloc failed");
            return MINBIT_ERR_OUT_OF_MEMORY;
        }
        *out_buf = raw;
        *out_size = vec.size();
        if (out_blocks_decoded) *out_blocks_decoded = blocks_dec;
        return MINBIT_OK;
    } catch (const std::bad_alloc&) {
        set_error("minbit_decompress_range_alloc: out of memory");
        return MINBIT_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        return classify_exception(ex);
    } catch (...) {
        set_error("minbit_decompress_range_alloc: unknown internal exception");
        return MINBIT_ERR_INTERNAL;
    }
}

}  // extern "C"
