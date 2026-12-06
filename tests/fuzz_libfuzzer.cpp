// Coverage-guided libFuzzer harness for MinBit (.mbit v1/v2/v3 decoder + POSIX TAR extractor).
//
// Build & run with Clang + libFuzzer + ASan + UBSan:
//   clang++ -std=c++20 -O1 -g -fsanitize=fuzzer,address,undefined \
//     -fno-omit-frame-pointer -pthread -Wall -Wextra -Wpedantic \
//     -Iinclude -Isrc tests/fuzz_libfuzzer.cpp src/c_api.cpp -o build/fuzz_libfuzzer
//   ./build/fuzz_libfuzzer -max_total_time=30 -max_len=16384

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <ostream>
#include <string>

#include "minbit.h"
#include "core/tar_stream.hpp"
#include "transforms/container_transform.hpp"
#include "transforms/wrt_transform.hpp"

namespace {

namespace fs = std::filesystem;

struct FuzzSandbox {
    fs::path root;
    FuzzSandbox() {
        root = fs::temp_directory_path() / "minbit_libfuzzer_tar_sandbox";
        std::error_code ec;
        fs::remove_all(root, ec);
        fs::create_directories(root, ec);
    }
    ~FuzzSandbox() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    void clean_contents() const noexcept {
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(root, ec)) {
            fs::remove_all(entry.path(), ec);
        }
    }
};

const FuzzSandbox& sandbox() {
    static FuzzSandbox sb;
    return sb;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (!data || size == 0) {
        return 0;
    }

    // 1. Fuzz zero-allocation stream header inspector
    minbit_header_info info{};
    (void)minbit_inspect_header(data, size, &info);

    // 2. Fuzz full .mbit v1/v2/v3 decoder (bounded anti-zip-bomb ceiling + EOF-overrun guard)
    minbit_decompress_options dopt{};
    minbit_decompress_options_init(&dopt);
    dopt.threads = 1;
    dopt.max_output_bytes = 64u * 1024u;
    dopt.reject_trailing_bytes = 1;

    uint8_t* restored = nullptr;
    size_t restored_size = 0;
    const minbit_status rc = minbit_decompress_alloc(
        data, size, &restored, &restored_size, &dopt);
    if (rc == MINBIT_OK && restored) {
        minbit_free(restored);
    }

    // 3. Fuzz v4 WRT-lite & Preflate RFC1951 / Container decoders directly under ASan + UBSan
    {
        std::vector<uint8_t> tmp_out;
        try {
            minbit::WrtTransform::inverse(data, size, 64u * 1024u, tmp_out);
        } catch (...) {}
        try {
            minbit::ContainerTransform::inverse(data, size, 64u * 1024u, tmp_out);
        } catch (...) {}
        minbit::ParsedDeflate pd;
        (void)minbit::DeflateCodec::parse(data, size, 64u * 1024u, pd);
    }

    // 4. Fuzz streaming POSIX USTAR/PAX TAR extractor on >=512B inputs
    const bool looks_like_tar =
        (size >= 512u) &&
        ((std::memcmp(data + 257, "ustar", 5) == 0) || ((data[0] & 0x0Fu) == 0x0Fu));
    if (looks_like_tar) {
        const auto& sb = sandbox();
        try {
            minbit::TarExtractStreamBuf tar_buf(
                sb.root, /*force=*/true, /*max_entries=*/16u, /*max_depth=*/8u);
            std::ostream tar_out(&tar_buf);
            tar_out.exceptions(std::ios::badbit);
            tar_out.write(reinterpret_cast<const char*>(data),
                          static_cast<std::streamsize>(size));
            tar_buf.finish();
        } catch (...) {
            // Expected on malformed / adversarial TAR archives
        }
        sb.clean_contents();
    }

    return 0;
}
