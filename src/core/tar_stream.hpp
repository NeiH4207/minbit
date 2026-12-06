#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <vector>

#include "stream_io.hpp"

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace minbit {

namespace tar_detail {

inline std::string path_to_utf8(const std::filesystem::path& p) {
    const auto u8 = p.generic_u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

inline std::filesystem::path utf8_to_path(const std::string& s) {
    return std::filesystem::path(
        std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

inline bool has_windows_drive_prefix(const std::string& p) noexcept {
    return p.size() >= 2 &&
           std::isalpha(static_cast<unsigned char>(p[0])) != 0 &&
           p[1] == ':';
}

inline std::string lower_ext(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    const size_t dot = path.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) {
        return {};
    }
    std::string ext = path.substr(dot);
    for (char& c : ext) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return ext;
}

inline void write_octal(char* dst, size_t width, uint64_t val) noexcept {
    // Standard USTAR NUL-terminated octal field (width - 1 octal digits + NUL).
    std::memset(dst, '0', width);
    dst[width - 1] = '\0';
    size_t i = width - 1;
    while (i > 0 && val > 0) {
        --i;
        dst[i] = static_cast<char>('0' + (val & 7u));
        val >>= 3;
    }
}

inline uint64_t parse_octal_or_base256(const uint8_t* p, size_t len) {
    if (len == 0) return 0;
    // GNU/PAX base-256 binary extension (high bit set on first byte)
    if ((p[0] & 0x80u) != 0u) {
        if ((p[0] & 0x40u) != 0u) {
            throw std::runtime_error("minbit tar: negative base-256 numeric field");
        }
        uint64_t val = static_cast<uint64_t>(p[0] & 0x3Fu);
        for (size_t i = 1; i < len; ++i) {
            if (val > (UINT64_MAX >> 8)) {
                throw std::runtime_error("minbit tar: base-256 field overflow");
            }
            val = (val << 8) | p[i];
        }
        return val;
    }
    size_t i = 0;
    while (i < len && (p[i] == ' ' || p[i] == '\0')) ++i;
    uint64_t val = 0;
    while (i < len && p[i] != '\0' && p[i] != ' ') {
        if (p[i] < '0' || p[i] > '7') {
            throw std::runtime_error("minbit tar: invalid octal digit in header");
        }
        if (val > (UINT64_MAX >> 3)) {
            throw std::runtime_error("minbit tar: octal field overflow");
        }
        val = (val << 3) | static_cast<uint64_t>(p[i] - '0');
        ++i;
    }
    return val;
}

inline bool is_zero_block(const uint8_t blk[512]) noexcept {
    for (size_t i = 0; i < 512; ++i) {
        if (blk[i] != 0u) return false;
    }
    return true;
}

inline bool verify_tar_checksum(const uint8_t blk[512]) noexcept {
    uint64_t stored = 0;
    try {
        stored = parse_octal_or_base256(blk + 148, 8);
    } catch (...) {
        return false;
    }
    uint64_t unsigned_sum = 0;
    int64_t signed_sum = 0;
    for (size_t i = 0; i < 512; ++i) {
        const uint8_t b = (i >= 148 && i < 156) ? static_cast<uint8_t>(' ') : blk[i];
        unsigned_sum += b;
        signed_sum += static_cast<int8_t>(b);
    }
    return (unsigned_sum == stored) || (signed_sum >= 0 && static_cast<uint64_t>(signed_sum) == stored);
}

inline std::string pax_record(const std::string& key, const std::string& val) {
    // Format: "<total_len> <key>=<val>\n"
    const std::string body = " " + key + "=" + val + "\n";
    size_t len = body.size() + 1;
    while (true) {
        std::string num = std::to_string(len);
        if (num.size() + body.size() == len) {
            return num + body;
        }
        len = num.size() + body.size();
    }
}

inline bool needs_pax_string(const std::string& s, size_t max_ustar) noexcept {
    if (s.size() > max_ustar) return true;
    for (unsigned char c : s) {
        if (c >= 0x80u || c < 0x20u) return true;
    }
    return false;
}

inline std::array<uint8_t, 512> make_ustar_header(const std::string& name,
                                                  uint32_t mode,
                                                  uint64_t size,
                                                  uint64_t mtime,
                                                  char typeflag,
                                                  const std::string& linkname = {}) {
    std::array<uint8_t, 512> h{};
    std::memset(h.data(), 0, 512);

    // Truncate only for USTAR fallback field when PAX extended header already carries full string.
    const size_t nlen = std::min<size_t>(name.size(), 100);
    std::memcpy(h.data() + 0, name.data(), nlen);
    write_octal(reinterpret_cast<char*>(h.data() + 100), 8, mode & 07777u);
    write_octal(reinterpret_cast<char*>(h.data() + 108), 8, 0);  // deterministic uid=0
    write_octal(reinterpret_cast<char*>(h.data() + 116), 8, 0);  // deterministic gid=0
    write_octal(reinterpret_cast<char*>(h.data() + 124), 12,
                (size <= 077777777777ULL) ? size : 0ULL);
    write_octal(reinterpret_cast<char*>(h.data() + 136), 12, mtime);
    std::memset(h.data() + 148, ' ', 8);
    h[156] = static_cast<uint8_t>(typeflag);
    if (!linkname.empty()) {
        const size_t llen = std::min<size_t>(linkname.size(), 100);
        std::memcpy(h.data() + 157, linkname.data(), llen);
    }
    std::memcpy(h.data() + 257, "ustar", 6);  // "ustar\0"
    h[263] = '0';
    h[264] = '0';

    uint32_t sum = 0;
    for (size_t i = 0; i < 512; ++i) sum += h[i];
    // Standard 6-digit octal + NUL + space checksum
    write_octal(reinterpret_cast<char*>(h.data() + 148), 7, sum);
    h[155] = ' ';
    return h;
}

inline uint64_t file_mtime_seconds(const std::filesystem::path& p) noexcept {
#if !defined(_WIN32)
    struct stat st{};
    if (::lstat(p.c_str(), &st) == 0 && st.st_mtime > 0) {
        return static_cast<uint64_t>(st.st_mtime);
    }
    return 0;
#else
    std::error_code ec;
    auto ft = std::filesystem::last_write_time(p, ec);
    if (ec) return 0;
    const auto sctp = std::chrono::time_point_cast<std::chrono::seconds>(
        ft - std::filesystem::file_time_type::clock::now() + std::chrono::system_clock::now());
    const auto secs = sctp.time_since_epoch().count();
    return secs > 0 ? static_cast<uint64_t>(secs) : 0ULL;
#endif
}

inline uint32_t file_posix_mode(const std::filesystem::path& p, bool is_dir) noexcept {
    std::error_code ec;
    auto st = std::filesystem::symlink_status(p, ec);
    if (ec) return is_dir ? 0755u : 0644u;
    const auto prm = st.permissions();
    if (prm == std::filesystem::perms::unknown) return is_dir ? 0755u : 0644u;
    const uint32_t bits = static_cast<uint32_t>(prm) & 0777u;
    return bits ? bits : (is_dir ? 0755u : 0644u);
}

}  // namespace tar_detail

// Strict Zip-Slip / path-traversal / depth sanitizer for TAR archive entry paths.
// Normalizes a relative POSIX path and rejects absolute paths, Windows drive letters,
// NUL bytes, excessive path length/depth, and any ".." parent-directory escape component.
inline std::string validate_tar_relpath(const std::string& raw,
                                        bool allow_empty = false,
                                        size_t max_depth = 64u,
                                        size_t max_path_bytes = 4096u) {
    if (raw.size() > max_path_bytes) {
        throw std::runtime_error("minbit tar: entry path exceeds maximum allowed byte length");
    }
    if (raw.find('\0') != std::string::npos) {
        throw std::runtime_error("minbit tar: rejected entry path containing NUL byte");
    }
    if (raw.empty()) {
        if (allow_empty) return {};
        throw std::runtime_error("minbit tar: empty archive entry path");
    }
    if (raw[0] == '/' || raw[0] == '\\' || tar_detail::has_windows_drive_prefix(raw)) {
        throw std::runtime_error("minbit tar: rejected absolute or drive-prefixed path: " + raw);
    }

    std::vector<std::string> parts;
    size_t i = 0;
    while (i < raw.size()) {
        while (i < raw.size() && (raw[i] == '/' || raw[i] == '\\')) ++i;
        if (i >= raw.size()) break;
        size_t j = i;
        while (j < raw.size() && raw[j] != '/' && raw[j] != '\\') ++j;
        std::string comp = raw.substr(i, j - i);
        i = j;
        if (comp == ".") continue;
        if (comp == "..") {
            throw std::runtime_error("minbit tar: rejected path traversal ('..') entry: " + raw);
        }
        if (tar_detail::has_windows_drive_prefix(comp)) {
            throw std::runtime_error("minbit tar: rejected Windows drive component in path: " + raw);
        }
        parts.push_back(std::move(comp));
        if (max_depth > 0u && parts.size() > max_depth) {
            throw std::runtime_error("minbit tar: entry path exceeds maximum directory depth (" +
                                     std::to_string(max_depth) + ")");
        }
    }

    if (parts.empty()) {
        if (allow_empty) return {};
        throw std::runtime_error("minbit tar: entry path resolves to empty root: " + raw);
    }

    std::string norm;
    for (size_t k = 0; k < parts.size(); ++k) {
        if (k > 0) norm.push_back('/');
        norm += parts[k];
    }
    return norm;
}

// Validate a symlink target so resolving `link_target` relative to `entry_relpath`'s parent
// stays strictly inside the extraction root (blocks absolute and `../` symlink escapes).
inline void validate_tar_symlink_target(const std::string& entry_relpath,
                                        const std::string& link_target) {
    if (link_target.empty() || link_target.find('\0') != std::string::npos) {
        throw std::runtime_error("minbit tar: invalid empty/NUL symlink target");
    }
    if (link_target[0] == '/' || link_target[0] == '\\' ||
        tar_detail::has_windows_drive_prefix(link_target)) {
        throw std::runtime_error("minbit tar: rejected absolute symlink target: " + link_target);
    }

    // Build parent component stack of `entry_relpath`
    std::vector<std::string> stack;
    size_t pos = 0;
    while (pos < entry_relpath.size()) {
        size_t slash = entry_relpath.find('/', pos);
        if (slash == std::string::npos) break;  // stop before filename itself
        stack.push_back(entry_relpath.substr(pos, slash - pos));
        pos = slash + 1;
    }

    // Walk `link_target` components; popping past depth 0 means escaping dest_root!
    size_t i = 0;
    while (i < link_target.size()) {
        while (i < link_target.size() && (link_target[i] == '/' || link_target[i] == '\\')) ++i;
        if (i >= link_target.size()) break;
        size_t j = i;
        while (j < link_target.size() && link_target[j] != '/' && link_target[j] != '\\') ++j;
        std::string comp = link_target.substr(i, j - i);
        i = j;
        if (comp == ".") continue;
        if (comp == "..") {
            if (stack.empty()) {
                throw std::runtime_error("minbit tar: rejected escaping symlink target: " + link_target);
            }
            stack.pop_back();
        } else {
            stack.push_back(std::move(comp));
        }
    }
}

// -----------------------------------------------------------------------------
// Bounded-RAM Streaming POSIX USTAR/PAX TAR Generator (Directory -> std::istream)
// -----------------------------------------------------------------------------
// Walks a directory deterministically (directories lexicographically first, then
// regular files grouped by lowercase extension + path for optimal Context Mixing
// locality, then symlinks), emitting standard POSIX USTAR/PAX headers on the fly
// without ever writing a temporary .tar file to disk.
class TarInputStreamBuf final : public std::streambuf {
public:
    struct Entry {
        std::filesystem::path disk_path;
        std::string archive_path;  // POSIX '/' separated, trailing '/' for dirs
        std::string link_target;
        uint64_t size = 0;
        uint64_t mtime = 0;
        uint32_t mode = 0644u;
        char typeflag = '0';  // '0' file, '5' dir, '2' symlink
    };

    explicit TarInputStreamBuf(const std::filesystem::path& root_dir)
        : out_buf_(65536) {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (!fs::is_directory(root_dir, ec)) {
            throw std::runtime_error("minbit tar: input is not a directory: " + root_dir.string());
        }

        // Normalize root folder display name (handles trailing slashes and ".")
        fs::path clean_root = root_dir.lexically_normal();
        if (clean_root.filename().empty() && clean_root.has_parent_path()) {
            clean_root = clean_root.parent_path();
        }
        std::string root_name = tar_detail::path_to_utf8(clean_root.filename());
        if (root_name.empty() || root_name == "." || root_name == "..") {
            fs::path abs_root = fs::weakly_canonical(root_dir, ec);
            root_name = (!ec && !abs_root.filename().empty())
                            ? tar_detail::path_to_utf8(abs_root.filename())
                            : "archive";
        }

        std::vector<Entry> dirs;
        std::vector<Entry> files;
        std::vector<Entry> links;

        Entry root_entry;
        root_entry.disk_path = root_dir;
        root_entry.archive_path = root_name + "/";
        root_entry.mode = tar_detail::file_posix_mode(root_dir, true);
        root_entry.mtime = tar_detail::file_mtime_seconds(root_dir);
        root_entry.typeflag = '5';
        dirs.push_back(std::move(root_entry));

        for (auto it = fs::recursive_directory_iterator(
                 root_dir, fs::directory_options::skip_permission_denied, ec);
             !ec && it != fs::recursive_directory_iterator();
             it.increment(ec)) {
            const fs::path p = it->path();
            const fs::path rel = fs::relative(p, root_dir, ec);
            if (ec) continue;
            std::string rel_posix = tar_detail::path_to_utf8(rel);
            if (rel_posix.empty() || rel_posix == ".") continue;

            const fs::file_status st = it->symlink_status(ec);
            if (ec) continue;

            Entry e;
            e.disk_path = p;
            e.mtime = tar_detail::file_mtime_seconds(p);

            if (fs::is_symlink(st)) {
                fs::path target = fs::read_symlink(p, ec);
                if (ec) continue;
                e.archive_path = root_name + "/" + rel_posix;
                e.link_target = tar_detail::path_to_utf8(target);
                e.mode = 0777u;
                e.size = 0;
                e.typeflag = '2';
                links.push_back(std::move(e));
            } else if (fs::is_directory(st)) {
                e.archive_path = root_name + "/" + rel_posix + "/";
                e.mode = tar_detail::file_posix_mode(p, true);
                e.size = 0;
                e.typeflag = '5';
                dirs.push_back(std::move(e));
            } else if (fs::is_regular_file(st)) {
                const uint64_t fsz = fs::file_size(p, ec);
                if (ec) continue;
                e.archive_path = root_name + "/" + rel_posix;
                e.mode = tar_detail::file_posix_mode(p, false);
                e.size = fsz;
                e.typeflag = '0';
                files.push_back(std::move(e));
            }
        }

        // Deterministic sort: directories shallow-to-deep, regular files grouped by
        // lowercase extension + path (solid-archive locality!), symlinks last.
        std::sort(dirs.begin(), dirs.end(), [](const Entry& a, const Entry& b) {
            return a.archive_path < b.archive_path;
        });
        std::sort(files.begin(), files.end(), [](const Entry& a, const Entry& b) {
            const std::string ea = tar_detail::lower_ext(a.archive_path);
            const std::string eb = tar_detail::lower_ext(b.archive_path);
            if (ea != eb) return ea < eb;
            return a.archive_path < b.archive_path;
        });
        std::sort(links.begin(), links.end(), [](const Entry& a, const Entry& b) {
            return a.archive_path < b.archive_path;
        });

        entries_.reserve(dirs.size() + files.size() + links.size());
        for (auto& d : dirs) entries_.push_back(std::move(d));
        for (auto& f : files) entries_.push_back(std::move(f));
        for (auto& l : links) entries_.push_back(std::move(l));

        uint64_t cursor = 0;
        index_entries_.clear();
        index_entries_.reserve(entries_.size());
        for (const auto& e : entries_) {
            uint64_t hdr_bytes = 512ULL;  // USTAR header
            const std::string pax = build_pax_payload(e);
            if (!pax.empty()) {
                hdr_bytes += 512ULL + ((pax.size() + 511ULL) & ~511ULL);
            }
            TarIndexEntry ie;
            ie.typeflag = static_cast<uint8_t>(e.typeflag);
            ie.mode = e.mode;
            ie.data_raw_offset = (e.typeflag == '0') ? (cursor + hdr_bytes) : cursor;
            ie.file_size = (e.typeflag == '0') ? e.size : 0ULL;
            ie.path = e.archive_path;
            ie.link_target = (e.typeflag == '2') ? e.link_target : std::string{};
            index_entries_.push_back(std::move(ie));

            uint64_t entry_total = hdr_bytes;
            if (e.typeflag == '0' && e.size > 0) {
                entry_total += (e.size + 511ULL) & ~511ULL;
            }
            cursor += entry_total;
        }
        total_bytes_ = cursor + 1024ULL;  // two 512-byte zero EOF blocks
        setg(out_buf_.data(), out_buf_.data(), out_buf_.data());
    }

    uint64_t total_bytes() const noexcept { return total_bytes_; }
    size_t entry_count() const noexcept { return entries_.size(); }
    const std::vector<TarIndexEntry>& index_entries() const noexcept { return index_entries_; }

protected:
    int_type underflow() override {
        if (gptr() < egptr()) {
            return traits_type::to_int_type(*gptr());
        }
        const size_t n = fill_buffer(reinterpret_cast<uint8_t*>(out_buf_.data()), out_buf_.size());
        if (n == 0) return traits_type::eof();
        setg(out_buf_.data(), out_buf_.data(), out_buf_.data() + n);
        return traits_type::to_int_type(*gptr());
    }

private:
    static std::string build_pax_payload(const Entry& e) {
        std::string pax;
        if (tar_detail::needs_pax_string(e.archive_path, 100)) {
            pax += tar_detail::pax_record("path", e.archive_path);
        }
        if (e.typeflag == '2' && tar_detail::needs_pax_string(e.link_target, 100)) {
            pax += tar_detail::pax_record("linkpath", e.link_target);
        }
        if (e.size > 077777777777ULL) {
            pax += tar_detail::pax_record("size", std::to_string(e.size));
        }
        return pax;
    }

    void stage_entry_headers(const Entry& e) {
        hdr_queue_.clear();
        hdr_pos_ = 0;

        const std::string pax = build_pax_payload(e);
        if (!pax.empty()) {
            std::string pax_name = "PaxHeader/" + std::to_string(entry_idx_);
            auto ph = tar_detail::make_ustar_header(pax_name, 0644u, pax.size(), e.mtime, 'x');
            hdr_queue_.insert(hdr_queue_.end(), ph.begin(), ph.end());
            hdr_queue_.insert(hdr_queue_.end(), pax.begin(), pax.end());
            const size_t pad = (512u - (pax.size() & 511u)) & 511u;
            hdr_queue_.insert(hdr_queue_.end(), pad, 0u);
        }

        auto uh = tar_detail::make_ustar_header(
            e.archive_path, e.mode, e.size, e.mtime, e.typeflag, e.link_target);
        hdr_queue_.insert(hdr_queue_.end(), uh.begin(), uh.end());
    }

    size_t fill_buffer(uint8_t* dst, size_t cap) {
        size_t written = 0;
        while (written < cap) {
            // 1. Drain queued header bytes
            if (hdr_pos_ < hdr_queue_.size()) {
                const size_t take = std::min(cap - written, hdr_queue_.size() - hdr_pos_);
                std::memcpy(dst + written, hdr_queue_.data() + hdr_pos_, take);
                hdr_pos_ += take;
                written += take;
                continue;
            }

            // 2. Drain active regular file data
            if (cur_file_rem_ > 0) {
                const size_t want = static_cast<size_t>(
                    std::min<uint64_t>(cap - written, cur_file_rem_));
                cur_file_.read(reinterpret_cast<char*>(dst + written),
                               static_cast<std::streamsize>(want));
                const std::streamsize got = cur_file_.gcount();
                if (got <= 0) {
                    throw std::runtime_error("minbit tar: unexpected EOF while reading file during archive creation");
                }
                written += static_cast<size_t>(got);
                cur_file_rem_ -= static_cast<uint64_t>(got);
                if (cur_file_rem_ == 0) {
                    cur_file_.close();
                }
                continue;
            }

            // 3. Emit 512-byte zero padding after file data (or EOF zero blocks)
            if (zero_rem_ > 0) {
                const size_t take = std::min(cap - written, zero_rem_);
                std::memset(dst + written, 0, take);
                written += take;
                zero_rem_ -= take;
                continue;
            }

            // 4. Advance to next entry or emit trailing 1024-byte EOF trailer
            if (entry_idx_ < entries_.size()) {
                const Entry& e = entries_[entry_idx_];
                stage_entry_headers(e);
                if (e.typeflag == '0' && e.size > 0) {
                    cur_file_.open(e.disk_path, std::ios::binary);
                    if (!cur_file_) {
                        throw std::runtime_error("minbit tar: cannot open file: " + e.disk_path.string());
                    }
                    cur_file_rem_ = e.size;
                    zero_rem_ = static_cast<size_t>((512ULL - (e.size & 511ULL)) & 511ULL);
                }
                ++entry_idx_;
                continue;
            }

            if (!eof_emitted_) {
                eof_emitted_ = true;
                zero_rem_ = 1024u;
                continue;
            }
            break;
        }
        return written;
    }

    std::vector<Entry> entries_;
    std::vector<TarIndexEntry> index_entries_;
    size_t entry_idx_ = 0;
    uint64_t total_bytes_ = 0;
    std::vector<uint8_t> hdr_queue_;
    size_t hdr_pos_ = 0;
    std::ifstream cur_file_;
    uint64_t cur_file_rem_ = 0;
    size_t zero_rem_ = 0;
    bool eof_emitted_ = false;
    std::vector<char> out_buf_;
};

// -----------------------------------------------------------------------------
// Security-Hardened Streaming POSIX USTAR/PAX/GNU TAR Extractor (std::ostream)
// -----------------------------------------------------------------------------
// Hardened against Zip-Slip ('..'), absolute/drive paths, symlink escapes,
// TOCTOU symlink races (kernel-level O_NOFOLLOW on POSIX), inode-exhaustion
// bombs (`max_entries`), path-depth bombs (`max_depth`), and unintended overwrites.
class TarExtractStreamBuf final : public std::streambuf {
public:
    static constexpr size_t DEFAULT_MAX_ENTRIES = 100000u;
    static constexpr size_t DEFAULT_MAX_DEPTH = 64u;
    static constexpr size_t DEFAULT_MAX_PATH_BYTES = 4096u;

    TarExtractStreamBuf(const std::filesystem::path& dest_dir,
                        bool force_overwrite,
                        size_t max_entries = DEFAULT_MAX_ENTRIES,
                        size_t max_depth = DEFAULT_MAX_DEPTH)
        : dest_root_(dest_dir.empty() ? std::filesystem::path(".") : dest_dir),
          force_(force_overwrite),
          max_entries_(max_entries),
          max_depth_(max_depth) {
        std::filesystem::create_directories(dest_root_);
    }

    ~TarExtractStreamBuf() override {
        close_cur_file_noexcept();
    }

    size_t files_extracted() const noexcept { return files_extracted_; }
    size_t dirs_extracted() const noexcept { return dirs_extracted_; }
    size_t links_extracted() const noexcept { return links_extracted_; }

    // Must be called after decompress_stream completes to verify clean TAR termination.
    void finish() {
        close_cur_file_noexcept();
        if (state_ == State::FILE_DATA || state_ == State::FILE_PAD ||
            state_ == State::META_DATA || state_ == State::META_PAD || hdr_fill_ != 0) {
            throw std::runtime_error("minbit tar: truncated TAR archive inside .mbit stream");
        }
    }

protected:
    int_type overflow(int_type ch) override {
        if (traits_type::eq_int_type(ch, traits_type::eof())) {
            return traits_type::not_eof(ch);
        }
        const uint8_t b = static_cast<uint8_t>(traits_type::to_char_type(ch));
        consume(&b, 1);
        return ch;
    }

    std::streamsize xsputn(const char* s, std::streamsize n) override {
        if (n <= 0) return 0;
        consume(reinterpret_cast<const uint8_t*>(s), static_cast<size_t>(n));
        return n;
    }

private:
    enum class State { HEADER, FILE_DATA, FILE_PAD, META_DATA, META_PAD, DONE };

    static constexpr size_t MAX_META_BYTES = 1024u * 1024u;  // 1 MiB anti-OOM PAX/GNU metadata cap

    void ensure_no_symlink_components(const std::filesystem::path& rel_path) const {
        namespace fs = std::filesystem;
        fs::path cur = dest_root_;
        for (const auto& part : rel_path) {
            cur /= part;
            std::error_code ec;
            auto st = fs::symlink_status(cur, ec);
            if (!ec && fs::is_symlink(st)) {
                throw std::runtime_error(
                    "minbit tar: refused to traverse or overwrite symlink component: " + cur.string());
            }
        }
    }

    void parse_pax_records(const std::string& data) {
        size_t pos = 0;
        while (pos < data.size()) {
            size_t sp = data.find(' ', pos);
            if (sp == std::string::npos) {
                throw std::runtime_error("minbit tar: malformed PAX record (missing length space)");
            }
            size_t rec_len = 0;
            for (size_t i = pos; i < sp; ++i) {
                if (data[i] < '0' || data[i] > '9') {
                    throw std::runtime_error("minbit tar: invalid PAX record length");
                }
                rec_len = rec_len * 10u + static_cast<size_t>(data[i] - '0');
                if (rec_len > data.size() - pos) {
                    throw std::runtime_error("minbit tar: PAX record length exceeds header size");
                }
            }
            if (rec_len < (sp - pos) + 3 || pos + rec_len > data.size() ||
                data[pos + rec_len - 1] != '\n') {
                throw std::runtime_error("minbit tar: truncated or malformed PAX record");
            }
            std::string kv = data.substr(sp + 1, (pos + rec_len - 1) - (sp + 1));
            size_t eq = kv.find('=');
            if (eq != std::string::npos) {
                std::string k = kv.substr(0, eq);
                std::string v = kv.substr(eq + 1);
                if (k == "path") {
                    pax_path_ = std::move(v);
                    has_pax_path_ = true;
                } else if (k == "linkpath") {
                    pax_link_ = std::move(v);
                    has_pax_link_ = true;
                } else if (k == "size") {
                    uint64_t sz = 0;
                    for (char c : v) {
                        if (c < '0' || c > '9') {
                            throw std::runtime_error("minbit tar: invalid PAX size field");
                        }
                        sz = sz * 10ULL + static_cast<uint64_t>(c - '0');
                    }
                    pax_size_ = sz;
                    has_pax_size_ = true;
                }
            }
            pos += rec_len;
        }
    }

    void process_header(const uint8_t blk[512]) {
        if (tar_detail::is_zero_block(blk)) {
            ++zero_blocks_;
            if (zero_blocks_ >= 2u) {
                state_ = State::DONE;
            }
            return;
        }
        zero_blocks_ = 0;

        if (!tar_detail::verify_tar_checksum(blk)) {
            throw std::runtime_error("minbit tar: invalid TAR header checksum (not a valid TAR stream)");
        }

        const char typeflag = static_cast<char>(blk[156]);
        const uint64_t raw_size = tar_detail::parse_octal_or_base256(blk + 124, 12);
        const uint32_t mode = static_cast<uint32_t>(tar_detail::parse_octal_or_base256(blk + 100, 8));

        auto read_cstr = [](const uint8_t* p, size_t max_len) -> std::string {
            size_t len = 0;
            while (len < max_len && p[len] != 0u) ++len;
            return std::string(reinterpret_cast<const char*>(p), len);
        };

        // Metadata headers (PAX 'x'/'g', GNU LongName 'L'/LongLink 'K')
        if (typeflag == 'x' || typeflag == 'g' || typeflag == 'L' || typeflag == 'K') {
            if (raw_size > MAX_META_BYTES) {
                throw std::runtime_error("minbit tar: PAX/GNU metadata header exceeds 1 MiB limit");
            }
            meta_type_ = typeflag;
            meta_buf_.clear();
            meta_buf_.reserve(static_cast<size_t>(raw_size));
            rem_bytes_ = raw_size;
            pad_bytes_ = static_cast<size_t>((512ULL - (raw_size & 511ULL)) & 511ULL);
            state_ = (rem_bytes_ > 0) ? State::META_DATA
                                      : (pad_bytes_ > 0 ? State::META_PAD : State::HEADER);
            return;
        }

        // Compose effective entry name, linkname, and size (PAX/GNU overrides USTAR)
        std::string name;
        if (has_pax_path_) {
            name = std::move(pax_path_);
            has_pax_path_ = false;
        } else {
            const std::string base = read_cstr(blk + 0, 100);
            const std::string prefix = read_cstr(blk + 345, 155);
            name = prefix.empty() ? base : (prefix + "/" + base);
        }

        std::string linkname;
        if (has_pax_link_) {
            linkname = std::move(pax_link_);
            has_pax_link_ = false;
        } else {
            linkname = read_cstr(blk + 157, 100);
        }

        uint64_t size = raw_size;
        if (has_pax_size_) {
            size = pax_size_;
            has_pax_size_ = false;
        }

        const bool is_dir = (typeflag == '5') || (!name.empty() && name.back() == '/');
        const std::string clean_rel =
            validate_tar_relpath(name, is_dir, max_depth_, DEFAULT_MAX_PATH_BYTES);
        if (clean_rel.empty() && is_dir) {
            // Root "." directory entry — harmless no-op
            return;
        }

        if (max_entries_ > 0u && total_entries_ >= max_entries_) {
            throw std::runtime_error("minbit tar: archive exceeds max_entries limit (" +
                                     std::to_string(max_entries_) + ", anti-inode-bomb guard)");
        }
        ++total_entries_;

        namespace fs = std::filesystem;
        const fs::path rel_p = tar_detail::utf8_to_path(clean_rel);
        const fs::path full_p = dest_root_ / rel_p;

        if (typeflag == '5' || (typeflag == '\0' && !name.empty() && name.back() == '/')) {
            if (rel_p.has_parent_path()) ensure_no_symlink_components(rel_p.parent_path());
            ensure_no_symlink_components(rel_p);
            fs::create_directories(full_p);
            ++dirs_extracted_;
            return;
        }

        if (typeflag == '0' || typeflag == '\0') {
            if (rel_p.has_parent_path()) {
                ensure_no_symlink_components(rel_p.parent_path());
                fs::create_directories(full_p.parent_path());
            }
            cur_file_path_ = full_p;
            cur_file_mode_ = mode;
            open_cur_file(full_p, mode);
            rem_bytes_ = size;
            pad_bytes_ = static_cast<size_t>((512ULL - (size & 511ULL)) & 511ULL);
            if (rem_bytes_ == 0) {
                finish_current_file();
                state_ = (pad_bytes_ > 0) ? State::FILE_PAD : State::HEADER;
            } else {
                state_ = State::FILE_DATA;
            }
            return;
        }

        if (typeflag == '2') {
            validate_tar_symlink_target(clean_rel, linkname);
            if (rel_p.has_parent_path()) {
                ensure_no_symlink_components(rel_p.parent_path());
                fs::create_directories(full_p.parent_path());
            }
            std::error_code ec;
            if (fs::exists(fs::symlink_status(full_p, ec))) {
                if (!force_) {
                    throw std::runtime_error(
                        "Refusing to overwrite existing path '" + full_p.string() +
                        "' (pass -f/--force to overwrite)");
                }
                fs::remove(full_p, ec);
            }
            fs::create_symlink(tar_detail::utf8_to_path(linkname), full_p, ec);
            if (ec) {
                throw std::runtime_error("minbit tar: cannot create symlink '" + full_p.string() +
                                         "': " + ec.message());
            }
            ++links_extracted_;
            return;
        }

        // Reject device nodes, FIFOs, hardlinks, and unknown dangerous entry types
        throw std::runtime_error(
            std::string("minbit tar: unsupported or unsafe TAR entry type '") + typeflag +
            "' for '" + clean_rel + "'");
    }

    void open_cur_file(const std::filesystem::path& full_p, uint32_t mode) {
#if !defined(_WIN32)
        int flags = O_WRONLY | O_CREAT | O_NOFOLLOW | (force_ ? O_TRUNC : O_EXCL);
        const mode_t perms = static_cast<mode_t>((mode & 0777u) ? (mode & 0777u) : 0644u);
        cur_fd_ = ::open(full_p.c_str(), flags, perms);
        if (cur_fd_ < 0) {
            const int err = errno;
            if (err == EEXIST) {
                throw std::runtime_error(
                    "Refusing to overwrite existing file '" + full_p.string() +
                    "' (pass -f/--force to overwrite)");
            }
            if (err == ELOOP) {
                throw std::runtime_error(
                    "minbit tar: refused to overwrite existing symlink (O_NOFOLLOW): " + full_p.string());
            }
            throw std::runtime_error("minbit tar: cannot create output file: " + full_p.string());
        }
#else
        namespace fs = std::filesystem;
        std::error_code ec;
        auto existing = fs::symlink_status(full_p, ec);
        if (!ec && fs::exists(existing)) {
            if (fs::is_symlink(existing)) {
                throw std::runtime_error(
                    "minbit tar: refused to overwrite existing symlink: " + full_p.string());
            }
            if (!force_) {
                throw std::runtime_error(
                    "Refusing to overwrite existing file '" + full_p.string() +
                    "' (pass -f/--force to overwrite)");
            }
        }
        cur_file_.open(full_p, std::ios::binary | std::ios::trunc);
        if (!cur_file_) {
            throw std::runtime_error("minbit tar: cannot create output file: " + full_p.string());
        }
        (void)mode;
#endif
    }

    void write_cur_file(const uint8_t* data, size_t len) {
#if !defined(_WIN32)
        size_t off = 0;
        while (off < len) {
            const ssize_t w = ::write(cur_fd_, data + off, len - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("minbit tar: disk write error: " + cur_file_path_.string());
            }
            off += static_cast<size_t>(w);
        }
#else
        cur_file_.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
        if (!cur_file_) {
            throw std::runtime_error("minbit tar: disk write error: " + cur_file_path_.string());
        }
#endif
    }

    void close_cur_file_noexcept() noexcept {
#if !defined(_WIN32)
        if (cur_fd_ >= 0) {
            ::close(cur_fd_);
            cur_fd_ = -1;
        }
#else
        if (cur_file_.is_open()) {
            cur_file_.close();
        }
#endif
    }

    void finish_current_file() {
#if !defined(_WIN32)
        if ((cur_file_mode_ & 0777u) != 0u && cur_fd_ >= 0) {
            (void)::fchmod(cur_fd_, static_cast<mode_t>(cur_file_mode_ & 0777u));
        }
        if (cur_fd_ >= 0) {
            const int rc = ::close(cur_fd_);
            cur_fd_ = -1;
            if (rc != 0) {
                throw std::runtime_error("minbit tar: error closing file: " + cur_file_path_.string());
            }
        }
#else
        cur_file_.flush();
        if (!cur_file_) {
            throw std::runtime_error("minbit tar: write error closing file: " + cur_file_path_.string());
        }
        cur_file_.close();
#endif
        ++files_extracted_;
    }

    void finish_meta() {
        if (meta_type_ == 'x') {
            parse_pax_records(meta_buf_);
        } else if (meta_type_ == 'L') {
            while (!meta_buf_.empty() && meta_buf_.back() == '\0') meta_buf_.pop_back();
            pax_path_ = std::move(meta_buf_);
            has_pax_path_ = true;
        } else if (meta_type_ == 'K') {
            while (!meta_buf_.empty() && meta_buf_.back() == '\0') meta_buf_.pop_back();
            pax_link_ = std::move(meta_buf_);
            has_pax_link_ = true;
        }
        meta_buf_.clear();
    }

    void consume(const uint8_t* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            if (state_ == State::DONE) {
                // Ignore any extra trailing zero padding blocks after double-zero EOF
                return;
            }
            if (state_ == State::HEADER) {
                const size_t need = 512u - hdr_fill_;
                const size_t take = std::min(need, len - off);
                std::memcpy(hdr_buf_ + hdr_fill_, data + off, take);
                hdr_fill_ += take;
                off += take;
                if (hdr_fill_ == 512u) {
                    hdr_fill_ = 0;
                    process_header(hdr_buf_);
                }
            } else if (state_ == State::FILE_DATA) {
                const size_t take = static_cast<size_t>(
                    std::min<uint64_t>(rem_bytes_, len - off));
                write_cur_file(data + off, take);
                off += take;
                rem_bytes_ -= take;
                if (rem_bytes_ == 0) {
                    finish_current_file();
                    state_ = (pad_bytes_ > 0) ? State::FILE_PAD : State::HEADER;
                }
            } else if (state_ == State::FILE_PAD) {
                const size_t take = std::min(pad_bytes_, len - off);
                off += take;
                pad_bytes_ -= take;
                if (pad_bytes_ == 0) state_ = State::HEADER;
            } else if (state_ == State::META_DATA) {
                const size_t take = static_cast<size_t>(
                    std::min<uint64_t>(rem_bytes_, len - off));
                meta_buf_.append(reinterpret_cast<const char*>(data + off), take);
                off += take;
                rem_bytes_ -= take;
                if (rem_bytes_ == 0) {
                    finish_meta();
                    state_ = (pad_bytes_ > 0) ? State::META_PAD : State::HEADER;
                }
            } else if (state_ == State::META_PAD) {
                const size_t take = std::min(pad_bytes_, len - off);
                off += take;
                pad_bytes_ -= take;
                if (pad_bytes_ == 0) state_ = State::HEADER;
            }
        }
    }

    std::filesystem::path dest_root_;
    bool force_ = false;
    size_t max_entries_ = DEFAULT_MAX_ENTRIES;
    size_t max_depth_ = DEFAULT_MAX_DEPTH;
    size_t total_entries_ = 0;
    State state_ = State::HEADER;
    uint8_t hdr_buf_[512]{};
    size_t hdr_fill_ = 0;
    uint32_t zero_blocks_ = 0;

#if !defined(_WIN32)
    int cur_fd_ = -1;
#else
    std::ofstream cur_file_;
#endif
    std::filesystem::path cur_file_path_;
    uint32_t cur_file_mode_ = 0644u;
    uint64_t rem_bytes_ = 0;
    size_t pad_bytes_ = 0;

    char meta_type_ = 0;
    std::string meta_buf_;
    std::string pax_path_;
    std::string pax_link_;
    uint64_t pax_size_ = 0;
    bool has_pax_path_ = false;
    bool has_pax_link_ = false;
    bool has_pax_size_ = false;

    size_t files_extracted_ = 0;
    size_t dirs_extracted_ = 0;
    size_t links_extracted_ = 0;
};

}  // namespace minbit
