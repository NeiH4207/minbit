#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#define MINBIT_WASM_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define MINBIT_WASM_EXPORT
#endif

#include "codec/minbit_codec.hpp"

namespace {

std::string g_last_error;
std::string g_last_transform = "none";
uint32_t g_last_blocks = 0;
size_t g_last_out_size = 0;

uint8_t* alloc_out(const std::vector<uint8_t>& v) noexcept {
    const size_t n = v.empty() ? 1u : v.size();
    auto* p = static_cast<uint8_t*>(std::malloc(n));
    if (!p) return nullptr;
    if (!v.empty()) {
        std::memcpy(p, v.data(), v.size());
    }
    return p;
}

}  // namespace

extern "C" {

MINBIT_WASM_EXPORT const char* minbit_wasm_version(void) {
    return "4.0.1";
}

MINBIT_WASM_EXPORT uint32_t minbit_wasm_format_version(void) {
    return minbit::MinBitCodec::VERSION;
}

MINBIT_WASM_EXPORT const char* minbit_wasm_simd(void) {
    return minbit::active_simd_name();
}

MINBIT_WASM_EXPORT uint8_t* minbit_wasm_alloc(size_t n) {
    return static_cast<uint8_t*>(std::malloc(n ? n : 1u));
}

MINBIT_WASM_EXPORT void minbit_wasm_free(void* p) {
    std::free(p);
}

MINBIT_WASM_EXPORT const char* minbit_wasm_last_error(void) {
    return g_last_error.c_str();
}

MINBIT_WASM_EXPORT const char* minbit_wasm_last_transform(void) {
    return g_last_transform.c_str();
}

MINBIT_WASM_EXPORT uint32_t minbit_wasm_last_blocks(void) {
    return g_last_blocks;
}

MINBIT_WASM_EXPORT size_t minbit_wasm_out_size(void) {
    return g_last_out_size;
}

MINBIT_WASM_EXPORT uint8_t* minbit_wasm_compress(const uint8_t* src,
                                                 size_t src_len,
                                                 int level,
                                                 int auto_transform) {
    g_last_error.clear();
    g_last_transform = "none";
    g_last_blocks = 0;
    g_last_out_size = 0;

    if (!src && src_len > 0) {
        g_last_error = "minbit_wasm_compress: NULL input pointer";
        return nullptr;
    }

    try {
        minbit::CompressOptions opt;
        opt.level = (level < 0) ? 0 : ((level > 3) ? 3 : level);
        opt.threads = 1;
        opt.format_version = 4;
        opt.auto_transform = (auto_transform != 0);
        opt.allow_raw_fallback = true;

        minbit::CompressStats st;
        const uint8_t dummy = 0;
        auto out = minbit::MinBitCodec::compress(src_len ? src : &dummy, src_len, opt, &st);

        g_last_transform = minbit::TransformPipeline::name(st.transform);
        g_last_blocks = st.num_blocks;
        g_last_out_size = out.size();

        uint8_t* buf = alloc_out(out);
        if (!buf) {
            g_last_error = "minbit_wasm_compress: out of WebAssembly memory";
            g_last_out_size = 0;
            return nullptr;
        }
        return buf;
    } catch (const std::exception& ex) {
        g_last_error = ex.what();
        return nullptr;
    } catch (...) {
        g_last_error = "minbit_wasm_compress: unknown internal exception";
        return nullptr;
    }
}

MINBIT_WASM_EXPORT uint8_t* minbit_wasm_decompress(const uint8_t* src,
                                                   size_t src_len,
                                                   uint32_t max_output_bytes) {
    g_last_error.clear();
    g_last_blocks = 0;
    g_last_out_size = 0;

    if (!src || src_len == 0) {
        g_last_error = "minbit_wasm_decompress: empty or NULL input";
        return nullptr;
    }

    try {
        std::string in_str(reinterpret_cast<const char*>(src), src_len);
        std::istringstream iss(in_str, std::ios::binary);
        std::ostringstream oss(std::ios::binary);

        minbit::DecompressOptions dopt;
        dopt.threads = 1;
        dopt.max_output_bytes = static_cast<uint64_t>(max_output_bytes);
        dopt.reject_trailing_bytes = true;

        minbit::DecompressStats dst;
        minbit::MinBitCodec::decompress_stream(iss, oss, dopt, &dst);

        const std::string& out_str = oss.str();
        std::vector<uint8_t> out(out_str.begin(), out_str.end());
        g_last_blocks = dst.num_blocks;
        g_last_out_size = out.size();

        uint8_t* buf = alloc_out(out);
        if (!buf) {
            g_last_error = "minbit_wasm_decompress: out of WebAssembly memory";
            g_last_out_size = 0;
            return nullptr;
        }
        return buf;
    } catch (const std::exception& ex) {
        g_last_error = ex.what();
        return nullptr;
    } catch (...) {
        g_last_error = "minbit_wasm_decompress: unknown internal exception";
        return nullptr;
    }
}

}  // extern "C"
