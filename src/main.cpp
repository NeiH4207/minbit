#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

#include "codec/minbit_codec.hpp"
#include "core/tar_stream.hpp"

namespace {

uint64_t current_pid() noexcept {
#if defined(_WIN32)
    return static_cast<uint64_t>(_getpid());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

// Atomic output file writer: writes to a sibling temporary file and atomically renames
// to final_path ONLY after full compression/decompression + XXH64 verification succeeds.
// Automatically removes the partial temp file on any exception or failure!
class AtomicOutputFile {
public:
    explicit AtomicOutputFile(const std::string& final_path) : final_path_(final_path) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const bool is_special =
            (final_path == "/dev/null" || final_path == "NUL") ||
            (fs::exists(final_path, ec) && !fs::is_regular_file(final_path, ec));
        if (is_special) {
            use_atomic_ = false;
            out_.open(final_path, std::ios::binary | std::ios::trunc);
        } else {
            use_atomic_ = true;
            tmp_path_ = final_path + ".minbit.tmp." + std::to_string(current_pid());
            out_.open(tmp_path_, std::ios::binary | std::ios::trunc);
        }
        if (!out_) {
            throw std::runtime_error("Cannot open output file: " + final_path);
        }
    }

    ~AtomicOutputFile() {
        if (out_.is_open()) out_.close();
        if (use_atomic_ && !committed_ && !tmp_path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(tmp_path_, ec);
        }
    }

    std::ostream& stream() { return out_; }

    void commit() {
        out_.flush();
        if (!out_) {
            throw std::runtime_error("I/O error flushing output file: " + final_path_);
        }
        out_.close();
        if (use_atomic_) {
            std::error_code ec;
            std::filesystem::rename(tmp_path_, final_path_, ec);
            if (ec) {
                throw std::runtime_error("Cannot commit output file '" + final_path_ + "': " +
                                         ec.message());
            }
            committed_ = true;
        }
    }

private:
    std::string final_path_;
    std::string tmp_path_;
    std::ofstream out_;
    bool use_atomic_ = false;
    bool committed_ = false;
};

// Null output stream buffer for `minbit t` (integrity verification without disk write).
class NullStreamBuf final : public std::streambuf {
protected:
    std::streamsize xsputn(const char*, std::streamsize n) override { return n; }
    int_type overflow(int_type c) override { return traits_type::not_eof(c); }
};

bool ends_with_ci(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    const size_t off = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    return true;
}

std::string strip_trailing_slashes(std::string p) {
    while (p.size() > 1 && (p.back() == '/' || p.back() == '\\')) {
        p.pop_back();
    }
    return p;
}

std::string default_compress_out(const std::string& in_path, bool is_dir) {
    if (!is_dir) {
        return in_path + ".mbit";
    }
    std::string base = strip_trailing_slashes(in_path);
    if (base.empty() || base == "." || base == "..") {
        std::error_code ec;
        auto canon = std::filesystem::weakly_canonical(in_path, ec);
        std::string nm = (!ec && !canon.filename().empty())
                             ? minbit::tar_detail::path_to_utf8(canon.filename())
                             : "archive";
        return nm + ".tar.mbit";
    }
    return base + ".tar.mbit";
}

std::string default_decompress_out(const std::string& in_path) {
    if (ends_with_ci(in_path, ".mbit") && in_path.size() > 5u) {
        return in_path.substr(0, in_path.size() - 5u);
    }
    throw std::runtime_error(
        "Cannot infer output filename for '" + in_path +
        "' (does not end with .mbit); specify explicit output path or '-'");
}

void check_no_overwrite(const std::string& path, bool force) {
    if (force || path == "-") return;
    std::error_code ec;
    if (std::filesystem::exists(path, ec)) {
        throw std::runtime_error(
            "Refusing to overwrite existing file '" + path + "' (pass -f/--force to overwrite)");
    }
}

std::string format_eta(double sec) {
    if (sec < 0.0) sec = 0.0;
    const uint64_t total = static_cast<uint64_t>(sec + 0.5);
    const uint64_t h = total / 3600u;
    const uint64_t m = (total % 3600u) / 60u;
    const uint64_t s = total % 60u;
    std::ostringstream oss;
    if (h > 0) {
        oss << h << "h" << std::setw(2) << std::setfill('0') << m << "m"
            << std::setw(2) << std::setfill('0') << s << "s";
    } else if (m > 0) {
        oss << m << "m" << std::setw(2) << std::setfill('0') << s << "s";
    } else {
        oss << s << "s";
    }
    return oss.str();
}

// Thread-safe, throttled live progress reporter on stderr.
// Uses pure carriage-return + space padding so it works cleanly on macOS, Linux, and Windows.
class CliProgress {
public:
    explicit CliProgress(const char* verb, bool enabled)
        : verb_(verb),
          enabled_(enabled),
          t0_(std::chrono::steady_clock::now()),
          last_print_(t0_) {}

    ~CliProgress() { finish(); }

    void update(uint64_t done_bytes, uint64_t total_hint) {
        if (!enabled_) return;
        std::lock_guard<std::mutex> lk(mtx_);
        if (done_bytes > max_done_) max_done_ = done_bytes;
        const auto now = std::chrono::steady_clock::now();
        const auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - last_print_).count();
        if (ms < 200) return;
        last_print_ = now;

        const double elapsed_s = std::chrono::duration<double>(now - t0_).count();
        const double done_mib = static_cast<double>(max_done_) / 1048576.0;
        const double mbps = (elapsed_s > 0.001) ? (done_mib / elapsed_s) : 0.0;

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1) << "[" << verb_ << "] ";
        if (total_hint > 0) {
            const double tot_mib = static_cast<double>(total_hint) / 1048576.0;
            const double pct = std::min(100.0, 100.0 * static_cast<double>(max_done_) /
                                                   static_cast<double>(total_hint));
            oss << pct << "% (" << done_mib << "/" << tot_mib << " MiB) | "
                << std::setprecision(2) << mbps << " MB/s";
            if (max_done_ > 0 && max_done_ < total_hint && elapsed_s > 0.25) {
                const double rem_s =
                    elapsed_s * static_cast<double>(total_hint - max_done_) /
                    static_cast<double>(max_done_);
                oss << " | ETA " << format_eta(rem_s);
            }
        } else {
            oss << done_mib << " MiB | " << std::setprecision(2) << mbps << " MB/s | "
                << format_eta(elapsed_s);
        }

        const std::string line = oss.str();
        std::cerr << '\r' << line;
        if (line.size() < last_len_) {
            std::cerr << std::string(last_len_ - line.size(), ' ');
        }
        std::cerr << std::flush;
        last_len_ = std::max(last_len_, line.size());
        printed_ = true;
    }

    void finish() {
        if (!enabled_) return;
        std::lock_guard<std::mutex> lk(mtx_);
        if (printed_) {
            std::cerr << '\r' << std::string(last_len_, ' ') << '\r' << std::flush;
            printed_ = false;
            last_len_ = 0;
        }
    }

private:
    const char* verb_;
    bool enabled_;
    std::chrono::steady_clock::time_point t0_;
    std::chrono::steady_clock::time_point last_print_;
    std::mutex mtx_;
    uint64_t max_done_ = 0;
    size_t last_len_ = 0;
    bool printed_ = false;
};

const char* transform_name(minbit::TransformId tid) {
    return minbit::TransformPipeline::name(tid);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string sanitize_member_rel_path(const std::string& raw_path) {
    if (raw_path.empty() || raw_path.find('\0') != std::string::npos) {
        throw std::runtime_error("minbit x: unsafe empty/NUL archive member path");
    }
    if (raw_path[0] == '/' || raw_path[0] == '\\' ||
        minbit::tar_detail::has_windows_drive_prefix(raw_path)) {
        throw std::runtime_error("minbit x: refusing absolute archive member path: " + raw_path);
    }
    std::string norm;
    size_t i = 0;
    while (i < raw_path.size()) {
        size_t j = raw_path.find_first_of("/\\", i);
        if (j == std::string::npos) j = raw_path.size();
        const std::string seg = raw_path.substr(i, j - i);
        if (seg == "..") {
            throw std::runtime_error("minbit x: refusing path traversal ('..') member: " + raw_path);
        }
        if (!seg.empty() && seg != ".") {
            if (!norm.empty()) norm.push_back('/');
            norm += seg;
        }
        i = (j < raw_path.size()) ? (j + 1u) : j;
    }
    if (norm.empty()) {
        throw std::runtime_error("minbit x: invalid member path: " + raw_path);
    }
    return norm;
}

void print_usage() {
    std::cerr
        << "MinBit v4.0.0 — Cross-Platform Streaming Minimum-Bit Lossless Compressor ["
        << minbit::active_simd_name() << ", " << minbit::MinBitCodec::resolve_threads(0)
        << " HW threads]\n"
        << "Usage:\n"
        << "  minbit [options] <file|dir>              Auto-compress to <file>.mbit or <dir>.tar.mbit\n"
        << "  minbit [options] <file.mbit|.tar.mbit>   Auto-decompress file or safely extract .tar.mbit\n"
        << "  minbit c [-0..-4] [-T <N>] [--mem-mb <N>] [--seekable] [-f] [input|dir|-] [output|-]\n"
        << "  minbit d [-T <N>] [--max-out-mb <N>] [-C <dir>] [--untar] [-f] [input|-] [output|-]\n"
        << "  minbit ls [--json] <archive.tar.mbit>    Instant <1 ms listing of seekable v4 index\n"
        << "  minbit x <archive.tar.mbit> <member> [-o <dst>|-] [-C <dir>] [-f]  Random-access extract\n"
        << "  minbit t [-T <N>] [--max-out-mb <N>] [--mem-mb <N>] <input.mbit|->\n"
        << "  minbit bench [-0..-4] [-T <N>] [--block-kb <N>] [--mem-mb <N>] [--json] <input>\n"
        << "  minbit analyze [-1..-4] [--no-transform] <input>\n"
        << "  minbit --version\n"
        << "\n"
        << "Examples:\n"
        << "  minbit report.pdf                        -> creates report.pdf.mbit (keeps original)\n"
        << "  minbit -0 -T0 my_folder/                 -> seekable POSIX TAR -> my_folder.tar.mbit\n"
        << "  minbit ls my_folder.tar.mbit             -> instant <1 ms directory listing\n"
        << "  minbit x my_folder.tar.mbit my_folder/a.txt -o a.txt  -> random-access single file\n"
        << "  minbit my_folder.tar.mbit -C restored/   -> safely extracts into restored/\n"
        << "  tar cf - dir | minbit c -0 -T0 > dir.tar.mbit\n"
        << "  minbit d dir.tar.mbit - | tar xf -\n"
        << "\n"
        << "Levels:\n"
        << "  -0   Fast-CM (~16 MB RAM/thread, ~3x faster single-core)\n"
        << "  -1   Balanced (~24 MB RAM/thread)\n"
        << "  -2   Default High (~68 MB RAM/thread)\n"
        << "  -3   Maximum Minimum-Bit (~224 MB RAM/thread, 32 MiB block)\n"
        << "  -4   Ultra 64 MiB Archival (~740 MB RAM/thread, 64 MiB block for enwik8/enwik9)\n"
        << "Options:\n"
        << "  -T 1             Single continuous stream (absolute best ratio, default for c)\n"
        << "  -T 0 / -T <N>    Parallel streaming across all / N CPU cores (cgroup RAM-safe on -T0)\n"
        << "  -f / --force     Allow overwriting existing files on auto-output or TAR extraction\n"
        << "  -o / --output P  Explicit output path (shorthand / extract mode)\n"
        << "  -C / --out-dir D Destination directory for .tar.mbit extraction (default '.')\n"
        << "  -d / --decompress Force decompression in shorthand mode\n"
        << "  -x / --untar     Extract decompressed TAR stream into -C <dir>\n"
        << "  --seekable       Embed v4 Seek Table + MBX4 tail locator (automatic for directories)\n"
        << "  --mem-mb <N>     Cap total worker RAM budget in MiB (auto-scales thread count)\n"
        << "  --block-kb <N>   Explicit streaming block size in KiB (32..65536)\n"
        << "  --max-out-mb <N> Anti-zip-bomb maximum decoded output limit in MiB\n"
        << "  --max-entries N  Anti-inode-bomb max TAR entries on extract (default 100000)\n"
        << "  --format 3|4     Bitstream format version on compress (default 4; 3 = v3 compat)\n"
        << "  --progress       Force live progress/ETA on stderr (auto on interactive TTY)\n"
        << "  --no-progress    Disable live progress output\n"
        << "  -q / --quiet     Suppress summary and progress status output\n";
}

bool is_known_subcommand(const std::string& s) {
    return s == "c" || s == "compress" ||
           s == "d" || s == "decompress" ||
           s == "ls" || s == "list" ||
           s == "x" || s == "extract" ||
           s == "t" || s == "test" ||
           s == "bench" || s == "analyze";
}

}  // namespace

int main(int argc, char** argv) {
    minbit::setup_binary_stdio();

    if (argc < 2) {
        print_usage();
        return 1;
    }

    const std::string first = argv[1];
    if (first == "-V" || first == "--version" || first == "version") {
        std::cout << "minbit 4.0.0 (format v" << static_cast<int>(minbit::MinBitCodec::VERSION)
                  << ", simd=" << minbit::active_simd_name() << ")\n";
        return 0;
    }
    if (first == "-h" || first == "--help") {
        print_usage();
        return 0;
    }

    bool shorthand = false;
    std::string cmd;
    int arg_start = 2;
    if (is_known_subcommand(first)) {
        cmd = first;
    } else {
        shorthand = true;
        arg_start = 1;
    }

    minbit::CompressOptions opt;
    minbit::DecompressOptions dopt;
    bool json_out = false;
    bool quiet = false;
    bool force_progress = false;
    bool no_progress = false;
    bool force = false;
    bool want_decompress = false;
    bool want_untar = false;
    size_t max_entries = minbit::TarExtractStreamBuf::DEFAULT_MAX_ENTRIES;
    std::string out_dir;
    std::string explicit_out;
    std::vector<std::string> pos;

    for (int i = arg_start; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-0") opt.level = 0;
        else if (a == "-1") opt.level = 1;
        else if (a == "-2") opt.level = 2;
        else if (a == "-3") opt.level = 3;
        else if (a == "-4") opt.level = 4;
        else if (a == "-T" && i + 1 < argc) {
            int t = std::atoi(argv[++i]);
            opt.threads = t;
            dopt.threads = t;
        } else if (a.rfind("-T", 0) == 0 && a.size() > 2) {
            int t = std::atoi(a.c_str() + 2);
            opt.threads = t;
            dopt.threads = t;
        } else if (a == "--block-kb" && i + 1 < argc) {
            long long kb = std::atoll(argv[++i]);
            if (kb >= 32) opt.block_size = static_cast<size_t>(kb) * 1024u;
        } else if (a == "--mem-mb" && i + 1 < argc) {
            long long mb = std::atoll(argv[++i]);
            if (mb > 0) {
                const uint64_t bytes = static_cast<uint64_t>(mb) * 1024ULL * 1024ULL;
                opt.max_memory_bytes = bytes;
                dopt.max_memory_bytes = bytes;
            }
        } else if (a == "--max-out-mb" && i + 1 < argc) {
            long long mb = std::atoll(argv[++i]);
            if (mb > 0) dopt.max_output_bytes = static_cast<uint64_t>(mb) * 1024ULL * 1024ULL;
        } else if (a == "--max-entries" && i + 1 < argc) {
            long long me = std::atoll(argv[++i]);
            if (me >= 0) max_entries = static_cast<size_t>(me);
        } else if (a == "--format" && i + 1 < argc) {
            std::string fv = argv[++i];
            if (fv == "3" || fv == "v3") opt.format_version = 3;
            else if (fv == "4" || fv == "v4") opt.format_version = 4;
            else {
                std::cerr << "Error: --format must be 3 or 4\n";
                return 1;
            }
        } else if ((a == "-C" || a == "--out-dir") && i + 1 < argc) {
            out_dir = argv[++i];
        } else if ((a == "-o" || a == "--output") && i + 1 < argc) {
            explicit_out = argv[++i];
        } else if (a == "-f" || a == "--force") force = true;
        else if (a == "--seekable") opt.emit_seek_table = true;
        else if (a == "-d" || a == "--decompress") want_decompress = true;
        else if (a == "-x" || a == "--untar") want_untar = true;
        else if (a == "--no-transform") opt.auto_transform = false;
        else if (a == "--no-raw") opt.allow_raw_fallback = false;
        else if (a == "--json") json_out = true;
        else if (a == "--progress") {
            force_progress = true;
            no_progress = false;
        } else if (a == "--no-progress") {
            no_progress = true;
            force_progress = false;
        } else if (a == "-q" || a == "--quiet") quiet = true;
        else if (a == "-V" || a == "--version") {
            std::cout << "minbit 4.0.0 (format v" << static_cast<int>(minbit::MinBitCodec::VERSION)
                      << ", simd=" << minbit::active_simd_name() << ")\n";
            return 0;
        } else if (a == "-h" || a == "--help") {
            print_usage();
            return 0;
        } else {
            pos.push_back(a);
        }
    }

    if (shorthand) {
        if (pos.empty()) {
            print_usage();
            return 1;
        }
        if (want_decompress || want_untar || !out_dir.empty() || ends_with_ci(pos[0], ".mbit")) {
            cmd = "d";
        } else {
            cmd = "c";
        }
    }

    if (!explicit_out.empty() && cmd != "x" && cmd != "extract") {
        if (pos.size() == 1) {
            pos.push_back(explicit_out);
        } else {
            std::cerr << "Error: -o/--output requires exactly one input path\n";
            return 1;
        }
    }

    const bool show_progress =
        !quiet && !json_out && (force_progress || (!no_progress && minbit::stderr_is_tty()));

    try {
        if (cmd == "c" || cmd == "compress") {
            if (pos.size() > 2) {
                print_usage();
                return 1;
            }
            const std::string in_path = (pos.size() >= 1) ? pos[0] : "-";
            const bool use_stdin = (in_path == "-");

            std::error_code dir_ec;
            const bool is_dir = !use_stdin && std::filesystem::is_directory(in_path, dir_ec);

            std::string out_path;
            bool auto_derived = false;
            if (pos.size() == 2) {
                out_path = pos[1];
            } else if (use_stdin) {
                out_path = "-";
            } else if (shorthand || minbit::stdout_is_tty()) {
                out_path = default_compress_out(in_path, is_dir);
                auto_derived = true;
            } else {
                // Non-TTY stdout with explicit `minbit c file` preserves `minbit c file > out.mbit`
                out_path = "-";
            }
            const bool use_stdout = (out_path == "-");
            if (auto_derived) {
                check_no_overwrite(out_path, force);
            }

            std::ifstream fin;
            std::unique_ptr<minbit::TarInputStreamBuf> tar_in_buf;
            std::unique_ptr<std::istream> tar_in_stream;
            size_t tar_entries = 0;

            if (is_dir) {
                tar_in_buf = std::make_unique<minbit::TarInputStreamBuf>(in_path);
                opt.known_input_size = tar_in_buf->total_bytes();
                tar_entries = tar_in_buf->entry_count();
                if (opt.format_version == 4) {
                    opt.emit_seek_table = true;
                    opt.tar_index = tar_in_buf->index_entries();
                }
                tar_in_stream = std::make_unique<std::istream>(tar_in_buf.get());
            } else if (!use_stdin) {
                fin.open(in_path, std::ios::binary);
                if (!fin) throw std::runtime_error("Cannot open input file: " + in_path);
                std::error_code ec;
                auto fsz = std::filesystem::file_size(in_path, ec);
                if (!ec) opt.known_input_size = static_cast<uint64_t>(fsz);
            }

            std::unique_ptr<AtomicOutputFile> atomic_out;
            if (!use_stdout) {
                atomic_out = std::make_unique<AtomicOutputFile>(out_path);
            }

            std::istream& in_s = is_dir ? *tar_in_stream
                                        : (use_stdin ? std::cin : static_cast<std::istream&>(fin));
            std::ostream& out_s = use_stdout ? std::cout : atomic_out->stream();

            CliProgress prog("compress", show_progress);
            if (show_progress) {
                opt.on_progress = [&](uint64_t done, uint64_t tot) { prog.update(done, tot); };
            }
            minbit::CompressStats stats;
            minbit::MinBitCodec::compress_stream(in_s, out_s, opt, &stats);
            if (atomic_out) atomic_out->commit();
            prog.finish();

            if (!quiet) {
                std::ostream& log = use_stdout ? std::cerr : std::cout;
                double ratio = stats.original_size > 0
                                   ? (100.0 * static_cast<double>(stats.compressed_size) /
                                      static_cast<double>(stats.original_size))
                                   : 0.0;
                double mbps = stats.elapsed_ms > 0.0
                                  ? (static_cast<double>(stats.original_size) / 1048576.0) /
                                        (stats.elapsed_ms / 1000.0)
                                  : 0.0;
                log << std::fixed << std::setprecision(2)
                    << "Compressed " << stats.original_size << " -> " << stats.compressed_size
                    << " bytes (" << ratio << "%, " << std::setprecision(4) << stats.bits_per_byte
                    << " bpb) in " << std::setprecision(1) << stats.elapsed_ms << " ms ("
                    << std::setprecision(2) << mbps << " MB/s, L" << opt.level
                    << ", blocks=" << stats.num_blocks << ", T=" << stats.threads_used
                    << ", simd=" << minbit::active_simd_name()
                    << ", transform=" << transform_name(stats.transform);
                if (is_dir) log << ", tar_entries=" << tar_entries;
                if (stats.raw_fallback) log << ", RAW";
                log << ")";
                if (auto_derived) log << " -> " << out_path;
                log << "\n";
            }
        } else if (cmd == "d" || cmd == "decompress") {
            if (pos.size() > 2) {
                print_usage();
                return 1;
            }
            const std::string in_path = (pos.size() >= 1) ? pos[0] : "-";
            const bool use_stdin = (in_path == "-");

            bool extract_tar = false;
            std::string out_path;
            bool auto_derived = false;

            if (pos.size() == 2) {
                if (want_untar || !out_dir.empty()) {
                    throw std::runtime_error(
                        "Cannot combine explicit output file with --untar/-C (use -C <dir>)");
                }
                out_path = pos[1];
            } else if (want_untar || !out_dir.empty()) {
                extract_tar = true;
            } else if (use_stdin) {
                out_path = "-";
            } else if (shorthand || minbit::stdout_is_tty()) {
                if (ends_with_ci(in_path, ".tar.mbit")) {
                    extract_tar = true;
                } else {
                    out_path = default_decompress_out(in_path);
                    auto_derived = true;
                }
            } else {
                // Non-TTY stdout with explicit `minbit d file.mbit` preserves `minbit d x | tar xf -`
                out_path = "-";
            }

            if (auto_derived) {
                check_no_overwrite(out_path, force);
            }

            std::ifstream fin;
            if (!use_stdin) {
                fin.open(in_path, std::ios::binary);
                if (!fin) throw std::runtime_error("Cannot open input file: " + in_path);
            }
            std::istream& in_s = use_stdin ? std::cin : static_cast<std::istream&>(fin);

            if (extract_tar) {
                const std::string dest = out_dir.empty() ? "." : out_dir;
                minbit::TarExtractStreamBuf tar_out_buf(dest, force, max_entries);
                std::ostream tar_out(&tar_out_buf);
                tar_out.exceptions(std::ios::badbit);

                CliProgress prog("extract", show_progress);
                if (show_progress) {
                    dopt.on_progress = [&](uint64_t done, uint64_t tot) { prog.update(done, tot); };
                }
                minbit::DecompressStats dstats;
                minbit::MinBitCodec::decompress_stream(in_s, tar_out, dopt, &dstats);
                tar_out_buf.finish();
                prog.finish();

                if (!quiet) {
                    double mbps = dstats.elapsed_ms > 0.0
                                      ? (static_cast<double>(dstats.restored_size) / 1048576.0) /
                                            (dstats.elapsed_ms / 1000.0)
                                      : 0.0;
                    std::cout << std::fixed << std::setprecision(1)
                              << "Extracted " << tar_out_buf.files_extracted() << " files, "
                              << tar_out_buf.dirs_extracted() << " dirs into " << dest
                              << " (" << dstats.compressed_size << " -> " << dstats.restored_size
                              << " bytes in " << dstats.elapsed_ms << " ms, "
                              << std::setprecision(2) << mbps << " MB/s, T=" << dstats.threads_used
                              << ", XXH64=0x" << std::hex << std::uppercase << std::setw(16)
                              << std::setfill('0') << dstats.stream_xxh64 << std::dec << " OK)\n";
                }
            } else {
                const bool use_stdout = (out_path == "-");
                std::unique_ptr<AtomicOutputFile> atomic_out;
                if (!use_stdout) {
                    atomic_out = std::make_unique<AtomicOutputFile>(out_path);
                }
                std::ostream& out_s = use_stdout ? std::cout : atomic_out->stream();

                CliProgress prog("decompress", show_progress);
                if (show_progress) {
                    dopt.on_progress = [&](uint64_t done, uint64_t tot) { prog.update(done, tot); };
                }
                minbit::DecompressStats dstats;
                minbit::MinBitCodec::decompress_stream(in_s, out_s, dopt, &dstats);
                if (atomic_out) atomic_out->commit();
                prog.finish();

                if (!quiet) {
                    std::ostream& log = use_stdout ? std::cerr : std::cout;
                    double mbps = dstats.elapsed_ms > 0.0
                                      ? (static_cast<double>(dstats.restored_size) / 1048576.0) /
                                            (dstats.elapsed_ms / 1000.0)
                                      : 0.0;
                    log << std::fixed << std::setprecision(1)
                        << "Decompressed " << dstats.compressed_size << " -> "
                        << dstats.restored_size << " bytes in " << dstats.elapsed_ms << " ms ("
                        << std::setprecision(2) << mbps << " MB/s, blocks=" << dstats.num_blocks
                        << ", T=" << dstats.threads_used << ", XXH64=0x" << std::hex
                        << std::uppercase << std::setw(16) << std::setfill('0')
                        << dstats.stream_xxh64 << std::dec << " OK)";
                    if (auto_derived) log << " -> " << out_path;
                    log << "\n";
                }
            }
        } else if (cmd == "ls" || cmd == "list") {
            if (pos.size() != 1) {
                print_usage();
                return 1;
            }
            std::ifstream fin(pos[0], std::ios::binary);
            if (!fin) throw std::runtime_error("Cannot open archive: " + pos[0]);

            minbit::SeekIndex idx;
            minbit::MinBitCodec::read_seek_index(fin, idx);

            if (json_out) {
                std::ostringstream xxh_hex;
                xxh_hex << std::hex << std::uppercase << std::setw(16) << std::setfill('0')
                        << idx.stream_xxh64;
                std::cout << "{\"archive\":\"" << json_escape(pos[0]) << "\""
                          << ",\"format_version\":" << static_cast<int>(idx.format_version)
                          << ",\"level\":" << idx.level
                          << ",\"blocks\":" << idx.blocks.size()
                          << ",\"total_raw_bytes\":" << idx.total_raw_bytes
                          << ",\"stream_xxh64\":\"0x" << xxh_hex.str() << "\""
                          << ",\"has_tar_index\":" << (idx.has_tar_index ? "true" : "false")
                          << ",\"entries\":[";
                for (size_t i = 0; i < idx.tar_entries.size(); ++i) {
                    const auto& e = idx.tar_entries[i];
                    const char* tstr = (e.typeflag == '5') ? "dir"
                                     : (e.typeflag == '2') ? "symlink"
                                                           : "file";
                    if (i > 0) std::cout << ",";
                    std::cout << "{\"path\":\"" << json_escape(e.path) << "\""
                              << ",\"type\":\"" << tstr << "\""
                              << ",\"size\":" << e.file_size
                              << ",\"mode\":" << e.mode
                              << ",\"offset\":" << e.data_raw_offset;
                    if (!e.link_target.empty()) {
                        std::cout << ",\"link_target\":\"" << json_escape(e.link_target) << "\"";
                    }
                    std::cout << "}";
                }
                std::cout << "]}\n";
            } else if (idx.has_tar_index) {
                size_t n_files = 0, n_dirs = 0, n_links = 0;
                for (const auto& e : idx.tar_entries) {
                    char tc = (e.typeflag == '5') ? 'd' : ((e.typeflag == '2') ? 'l' : '-');
                    if (tc == 'd') ++n_dirs;
                    else if (tc == 'l') ++n_links;
                    else ++n_files;
                    std::cout << tc << std::oct << std::setw(4) << std::setfill('0')
                              << (e.mode & 07777u) << std::dec << std::setfill(' ')
                              << " " << std::setw(12) << e.file_size << "  " << e.path;
                    if (e.typeflag == '2' && !e.link_target.empty()) {
                        std::cout << " -> " << e.link_target;
                    }
                    std::cout << "\n";
                }
                if (!quiet) {
                    std::cout << idx.tar_entries.size() << " entries (" << n_files << " files, "
                              << n_dirs << " dirs, " << n_links << " symlinks), "
                              << idx.total_raw_bytes << " bytes across " << idx.blocks.size()
                              << " blocks (L" << idx.level << ")\n";
                }
            } else {
                std::cout << pos[0] << ": seekable .mbit v"
                          << static_cast<int>(idx.format_version) << " (L" << idx.level
                          << ", " << idx.blocks.size() << " blocks, "
                          << idx.total_raw_bytes << " raw bytes, XXH64=0x"
                          << std::hex << std::uppercase << std::setw(16) << std::setfill('0')
                          << idx.stream_xxh64 << std::dec << ")\n";
            }
        } else if (cmd == "x" || cmd == "extract") {
            if (pos.size() != 2) {
                print_usage();
                return 1;
            }
            const std::string& arc_path = pos[0];
            std::string member_req = pos[1];
            while (member_req.rfind("./", 0) == 0) member_req.erase(0, 2);

            std::ifstream fin(arc_path, std::ios::binary);
            if (!fin) throw std::runtime_error("Cannot open archive: " + arc_path);

            minbit::SeekIndex idx;
            minbit::MinBitCodec::read_seek_index(fin, idx);
            if (!idx.has_tar_index) {
                throw std::runtime_error("Archive does not contain an embedded TAR index");
            }

            const minbit::TarIndexEntry* found = nullptr;
            for (const auto& e : idx.tar_entries) {
                if (e.path == member_req) {
                    found = &e;
                    break;
                }
            }
            if (!found) {
                // Fallback: match relative path after stripping the root folder prefix if unambiguous
                size_t matches = 0;
                for (const auto& e : idx.tar_entries) {
                    const size_t slash = e.path.find('/');
                    if (slash != std::string::npos && e.path.substr(slash + 1u) == member_req) {
                        found = &e;
                        ++matches;
                    }
                }
                if (matches != 1u) found = nullptr;
            }
            if (!found) {
                throw std::runtime_error("Member not found in archive index: " + member_req);
            }
            if (found->typeflag != '0') {
                throw std::runtime_error("Member is not a regular file (use full extract for dirs/symlinks): " + found->path);
            }

            const bool use_stdout = (explicit_out == "-");
            std::string dst_path;
            if (!use_stdout) {
                if (!explicit_out.empty()) {
                    dst_path = explicit_out;
                } else {
                    const std::string safe_rel = sanitize_member_rel_path(found->path);
                    const std::filesystem::path root = out_dir.empty()
                        ? std::filesystem::path(".")
                        : minbit::tar_detail::utf8_to_path(out_dir);
                    const std::filesystem::path full = root / minbit::tar_detail::utf8_to_path(safe_rel);
                    if (full.has_parent_path()) {
                        std::filesystem::create_directories(full.parent_path());
                    }
                    dst_path = minbit::tar_detail::path_to_utf8(full);
                }
                check_no_overwrite(dst_path, force);
            }

            const auto t0 = std::chrono::steady_clock::now();
            std::unique_ptr<AtomicOutputFile> atomic_out;
            if (!use_stdout) {
                atomic_out = std::make_unique<AtomicOutputFile>(dst_path);
            }
            std::ostream& out_s = use_stdout ? std::cout : atomic_out->stream();
            uint32_t blocks_dec = 0;
            minbit::MinBitCodec::decompress_range(
                fin, found->data_raw_offset, found->file_size, out_s, dopt, &blocks_dec);
            if (atomic_out) atomic_out->commit();
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();

            if (!quiet) {
                std::ostream& log = use_stdout ? std::cerr : std::cout;
                log << std::fixed << std::setprecision(1)
                    << "Extracted " << found->path << " (" << found->file_size
                    << " bytes, decoded " << blocks_dec << "/" << idx.blocks.size()
                    << " blocks in " << ms << " ms)";
                if (!use_stdout) log << " -> " << dst_path;
                log << "\n";
            }
        } else if (cmd == "t" || cmd == "test") {
            if (pos.size() > 1) {
                print_usage();
                return 1;
            }
            const std::string in_path = (pos.size() == 1) ? pos[0] : "-";
            const bool use_stdin = (in_path == "-");
            std::ifstream fin;
            if (!use_stdin) {
                fin.open(in_path, std::ios::binary);
                if (!fin) throw std::runtime_error("Cannot open input file: " + in_path);
            }
            NullStreamBuf null_buf;
            std::ostream null_out(&null_buf);
            std::istream& in_s = use_stdin ? std::cin : static_cast<std::istream&>(fin);

            CliProgress prog("verify", show_progress);
            if (show_progress) {
                dopt.on_progress = [&](uint64_t done, uint64_t tot) { prog.update(done, tot); };
            }
            minbit::DecompressStats dstats;
            minbit::MinBitCodec::decompress_stream(in_s, null_out, dopt, &dstats);
            prog.finish();

            if (!quiet) {
                std::cout << std::fixed << std::setprecision(1)
                          << "OK: " << in_path << " (" << dstats.compressed_size << " -> "
                          << dstats.restored_size << " bytes, " << dstats.num_blocks
                          << " blocks, " << dstats.elapsed_ms << " ms, XXH64=0x"
                          << std::hex << std::uppercase << std::setw(16) << std::setfill('0')
                          << dstats.stream_xxh64 << std::dec << ")\n";
            }
        } else if (cmd == "bench") {
            if (pos.size() != 1) {
                print_usage();
                return 1;
            }
            std::ifstream fin(pos[0], std::ios::binary);
            if (!fin) throw std::runtime_error("Cannot open input file: " + pos[0]);
            std::error_code ec;
            auto fsz = std::filesystem::file_size(pos[0], ec);
            if (!ec) opt.known_input_size = static_cast<uint64_t>(fsz);

            std::ostringstream comp_oss(std::ios::binary);
            minbit::CompressStats stats;
            minbit::MinBitCodec::compress_stream(fin, comp_oss, opt, &stats);
            const std::string& comp_str = comp_oss.str();

            std::istringstream comp_iss(comp_str, std::ios::binary);
            NullStreamBuf null_buf;
            std::ostream null_out(&null_buf);
            minbit::DecompressStats dstats;
            dopt.threads = opt.threads;
            minbit::MinBitCodec::decompress_stream(comp_iss, null_out, dopt, &dstats);

            if (dstats.restored_size != stats.original_size ||
                dstats.stream_xxh64 != stats.stream_xxh64) {
                throw std::runtime_error("FATAL: Round-trip XXH64 verification FAILED!");
            }

            if (json_out) {
                std::cout << std::fixed << std::setprecision(4)
                          << "{\"file\":\"" << pos[0] << "\""
                          << ",\"level\":" << opt.level
                          << ",\"threads\":" << stats.threads_used
                          << ",\"blocks\":" << stats.num_blocks
                          << ",\"simd\":\"" << minbit::active_simd_name() << "\""
                          << ",\"orig_bytes\":" << stats.original_size
                          << ",\"comp_bytes\":" << stats.compressed_size
                          << ",\"bpb\":" << stats.bits_per_byte
                          << ",\"enc_ms\":" << std::setprecision(2) << stats.elapsed_ms
                          << ",\"dec_ms\":" << dstats.elapsed_ms
                          << ",\"transform\":\"" << transform_name(stats.transform) << "\""
                          << ",\"raw_fallback\":" << (stats.raw_fallback ? "true" : "false")
                          << ",\"verified\":true}\n";
            } else {
                double ratio = stats.original_size > 0
                                   ? (100.0 * static_cast<double>(stats.compressed_size) /
                                      static_cast<double>(stats.original_size))
                                   : 0.0;
                double enc_mbps = stats.elapsed_ms > 0.0
                                      ? (static_cast<double>(stats.original_size) / 1048576.0) /
                                            (stats.elapsed_ms / 1000.0)
                                      : 0.0;
                double dec_mbps = dstats.elapsed_ms > 0.0
                                      ? (static_cast<double>(stats.original_size) / 1048576.0) /
                                            (dstats.elapsed_ms / 1000.0)
                                      : 0.0;
                std::cout << std::fixed << std::setprecision(2)
                          << pos[0] << ": " << stats.original_size << " -> " << stats.compressed_size
                          << " B (" << ratio << "%, " << std::setprecision(4)
                          << stats.bits_per_byte << " bpb) | enc " << std::setprecision(1)
                          << stats.elapsed_ms << " ms (" << std::setprecision(2) << enc_mbps
                          << " MB/s) | dec " << std::setprecision(1) << dstats.elapsed_ms
                          << " ms (" << std::setprecision(2) << dec_mbps << " MB/s) | B="
                          << stats.num_blocks << " T=" << stats.threads_used << " | "
                          << transform_name(stats.transform) << " | OK\n";
            }
        } else if (cmd == "analyze") {
            if (pos.size() != 1) {
                print_usage();
                return 1;
            }
            if (opt.level == 0) opt.level = 2;
            opt.threads = 1;
            opt.collect_importance = true;

            std::ifstream fin(pos[0], std::ios::binary);
            if (!fin) throw std::runtime_error("Cannot open input file: " + pos[0]);
            std::ostringstream comp_oss(std::ios::binary);
            minbit::CompressStats stats;
            minbit::MinBitCodec::compress_stream(fin, comp_oss, opt, &stats);

            std::istringstream comp_iss(comp_oss.str(), std::ios::binary);
            NullStreamBuf null_buf;
            std::ostream null_out(&null_buf);
            minbit::DecompressStats dstats;
            dopt.threads = 1;
            minbit::MinBitCodec::decompress_stream(comp_iss, null_out, dopt, &dstats);
            if (dstats.stream_xxh64 != stats.stream_xxh64) {
                throw std::runtime_error("FATAL: Round-trip verification FAILED!");
            }

            std::cout << std::fixed << std::setprecision(4)
                      << "File: " << pos[0] << " (" << stats.original_size << " -> "
                      << stats.compressed_size << " bytes, " << stats.bits_per_byte
                      << " bpb, transform=" << transform_name(stats.transform) << ")\n";
            std::sort(stats.feature_importance.begin(), stats.feature_importance.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });
            std::cout << "Top learned Stage-1 mixer feature weights:\n";
            for (size_t i = 0; i < std::min<size_t>(20, stats.feature_importance.size()); ++i) {
                std::cout << "  " << std::setw(12) << std::left << stats.feature_importance[i].first
                          << " : " << std::setprecision(4) << stats.feature_importance[i].second << "\n";
            }
        } else {
            print_usage();
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 2;
    }

    return 0;
}
