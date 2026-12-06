#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#elif !defined(__EMSCRIPTEN__)
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

namespace minbit {

// Ensure stdin/stdout operate in raw binary mode on Windows (no CR/LF translation or Ctrl-Z EOF).
inline void setup_binary_stdio() noexcept {
#if defined(_WIN32)
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
}

// Return true if stdout is connected to an interactive terminal.
inline bool stdout_is_tty() noexcept {
#if defined(__EMSCRIPTEN__)
    return false;
#elif defined(_WIN32)
    return _isatty(_fileno(stdout)) != 0;
#else
    return isatty(fileno(stdout)) != 0;
#endif
}

// Return true if stderr is connected to an interactive terminal (for live progress bars).
inline bool stderr_is_tty() noexcept {
#if defined(__EMSCRIPTEN__)
    return false;
#elif defined(_WIN32)
    return _isatty(_fileno(stderr)) != 0;
#else
    return isatty(fileno(stderr)) != 0;
#endif
}

// Parse a Linux cgroup v2 (`memory.max`) or cgroup v1 (`memory.limit_in_bytes`) limit string.
// Returns a valid byte limit < host_ram (or 0 if "max", unlimited sentinel, invalid, or >= host_ram).
inline uint64_t parse_cgroup_memory_limit(const std::string& raw, uint64_t host_ram) noexcept {
    size_t start = 0;
    while (start < raw.size() &&
           (raw[start] == ' ' || raw[start] == '\t' || raw[start] == '\r' || raw[start] == '\n')) {
        ++start;
    }
    if (start >= raw.size() || raw[start] < '0' || raw[start] > '9') {
        return 0;  // "max" or non-numeric
    }
    uint64_t val = 0;
    size_t pos = start;
    while (pos < raw.size() && raw[pos] >= '0' && raw[pos] <= '9') {
        const uint64_t digit = static_cast<uint64_t>(raw[pos] - '0');
        if (val > (UINT64_MAX - digit) / 10ULL) {
            return 0;  // overflow -> treat as unlimited
        }
        val = val * 10ULL + digit;
        ++pos;
    }
    // Reject trailing non-whitespace garbage, zero, or cgroup v1 ~2^63 unlimited sentinels
    while (pos < raw.size()) {
        if (raw[pos] != ' ' && raw[pos] != '\t' && raw[pos] != '\r' && raw[pos] != '\n') {
            return 0;
        }
        ++pos;
    }
    static constexpr uint64_t UNLIMITED_SENTINEL = 1ULL << 60;
    if (val == 0u || val >= UNLIMITED_SENTINEL) {
        return 0;
    }
    if (host_ram > 0u && val >= host_ram) {
        return 0;
    }
    return val;
}

// Detect effective available RAM in bytes (0 if unavailable).
// On Linux containers (Docker/Kubernetes), honors cgroup v2 (`memory.max`) and cgroup v1
// (`memory.limit_in_bytes`) so auto-threading (-T0) never triggers container OOM-kill.
inline uint64_t detect_system_ram_bytes() noexcept {
#if defined(__EMSCRIPTEN__)
    return 256ULL * 1024ULL * 1024ULL;
#elif defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return static_cast<uint64_t>(ms.ullTotalPhys);
    }
    return 0;
#elif defined(__APPLE__)
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) {
        return mem;
    }
    return 0;
#elif defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
    uint64_t phys = 0;
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page_sz = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_sz > 0) {
        phys = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_sz);
    }
#if defined(__linux__)
    static constexpr const char* kCgroupPaths[2] = {
        "/sys/fs/cgroup/memory.max",                  // cgroup v2
        "/sys/fs/cgroup/memory/memory.limit_in_bytes" // cgroup v1
    };
    uint64_t eff = phys;
    for (const char* path : kCgroupPaths) {
        std::ifstream f(path);
        if (!f) continue;
        std::string line;
        if (std::getline(f, line)) {
            const uint64_t lim = parse_cgroup_memory_limit(line, phys);
            if (lim > 0u) {
                eff = (eff == 0u) ? lim : std::min(eff, lim);
                break;
            }
        }
    }
    return eff;
#else
    return phys;
#endif
#else
    return 0;
#endif
}

// Read up to `max_bytes` from `in`, looping across partial reads (important for Unix/Windows pipes!).
inline size_t read_up_to(std::istream& in, uint8_t* dst, size_t max_bytes) {
    size_t total = 0;
    while (total < max_bytes) {
        in.read(reinterpret_cast<char*>(dst + total),
                static_cast<std::streamsize>(max_bytes - total));
        const std::streamsize got = in.gcount();
        if (got > 0) {
            total += static_cast<size_t>(got);
        }
        if (got == 0 || in.eof()) {
            break;
        }
        if (in.bad()) {
            throw std::runtime_error("minbit: I/O read error on input stream");
        }
    }
    return total;
}

// Read exactly `n` bytes from `in`, throwing a clear error on premature EOF or I/O failure.
inline void read_exact(std::istream& in, uint8_t* dst, size_t n, const char* what) {
    const size_t got = read_up_to(in, dst, n);
    if (got != n) {
        throw std::runtime_error(std::string("minbit: truncated stream while reading ") + what);
    }
}

// Write exactly `n` bytes to `out`, verifying no write/disk-full/broken-pipe errors occurred.
inline void write_exact(std::ostream& out, const uint8_t* src, size_t n) {
    if (n == 0) return;
    out.write(reinterpret_cast<const char*>(src), static_cast<std::streamsize>(n));
    if (!out) {
        throw std::runtime_error("minbit: I/O write error on output stream");
    }
}

// Little-endian serialization helpers.
inline uint16_t read_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(read_le32(p)) |
           (static_cast<uint64_t>(read_le32(p + 4)) << 32);
}

inline void write_le16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void write_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void write_le64(uint8_t* p, uint64_t v) noexcept {
    write_le32(p, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    write_le32(p + 4, static_cast<uint32_t>(v >> 32));
}

// ============================================================================
// .mbit v4 Seek Table & Embedded TAR Directory Index Structures
// ============================================================================

struct TarIndexEntry {
    uint8_t typeflag = '0';        // '0' = regular file, '5' = directory, '2' = symlink
    uint32_t mode = 0644u;         // POSIX permissions
    uint64_t data_raw_offset = 0;  // Exact byte offset of file payload inside uncompressed TAR stream
    uint64_t file_size = 0;        // File payload byte length (0 for dirs/symlinks)
    std::string path;              // POSIX '/'-separated UTF-8 archive path
    std::string link_target;       // Symlink target (empty unless typeflag == '2')
};

struct SeekBlockEntry {
    uint64_t comp_offset = 0;      // Byte offset of block header inside .mbit file
    uint64_t raw_offset = 0;       // Cumulative uncompressed byte offset of this block
    uint32_t raw_size = 0;         // Uncompressed byte length of this block
};

struct SeekIndex {
    uint8_t format_version = 4;
    int level = 0;
    uint32_t max_block_size = 0;
    uint32_t max_coded_size = 0;
    uint64_t total_raw_bytes = 0;
    uint64_t stream_xxh64 = 0;
    bool has_tar_index = false;
    std::vector<SeekBlockEntry> blocks;
    std::vector<TarIndexEntry> tar_entries;
};

}  // namespace minbit
