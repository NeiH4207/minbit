#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>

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
#else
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

// Return true if stderr is connected to an interactive terminal (for live progress bars).
inline bool stderr_is_tty() noexcept {
#if defined(_WIN32)
    return _isatty(_fileno(stderr)) != 0;
#else
    return isatty(fileno(stderr)) != 0;
#endif
}

// Detect installed physical RAM in bytes (0 if unavailable). Used to cap auto-threads (-T0)
// so high-memory archival presets (e.g., -4 @ ~740 MiB/thread) never OOM smaller machines.
inline uint64_t detect_system_ram_bytes() noexcept {
#if defined(_WIN32)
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
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page_sz = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_sz > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_sz);
    }
    return 0;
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

}  // namespace minbit
