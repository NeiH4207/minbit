#include <algorithm>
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

#include "codec/minbit_codec.hpp"

namespace {

// Null output stream buffer for `minbit t` (integrity verification without disk write).
class NullStreamBuf final : public std::streambuf {
protected:
    std::streamsize xsputn(const char*, std::streamsize n) override { return n; }
    int_type overflow(int_type c) override { return traits_type::not_eof(c); }
};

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
    switch (tid) {
        case minbit::TransformId::BCJ_ARM64: return "bcj-arm64";
        case minbit::TransformId::BCJ_X86: return "bcj-x86";
        default: return "none";
    }
}

void print_usage() {
    std::cerr
        << "MinBit v3.2.0 — Cross-Platform Streaming Minimum-Bit Lossless Compressor ["
        << minbit::active_simd_name() << ", " << minbit::MinBitCodec::resolve_threads(0)
        << " HW threads]\n"
        << "Usage:\n"
        << "  minbit c [-0|-1|-2|-3|-4] [-T <N>] [--block-kb <N>] [--mem-mb <N>] [-q] [input|-] [output|-]\n"
        << "  minbit d [-T <N>] [--max-out-mb <N>] [--mem-mb <N>] [-q] [input|-] [output|-]\n"
        << "  minbit t [-T <N>] [--max-out-mb <N>] [--mem-mb <N>] <input.mbit|->\n"
        << "  minbit bench [-0|-1|-2|-3|-4] [-T <N>] [--block-kb <N>] [--mem-mb <N>] [--json] <input>\n"
        << "  minbit analyze [-1|-2|-3|-4] [--no-transform] <input>\n"
        << "  minbit --version\n"
        << "\n"
        << "Streaming pipes:\n"
        << "  tar cf - dir | minbit c -0 -T0 > dir.tar.mbit\n"
        << "  minbit d < dir.tar.mbit | tar xf -\n"
        << "\n"
        << "Levels:\n"
        << "  -0   Fast-CM (~16 MB RAM/thread, ~3x faster single-core)\n"
        << "  -1   Balanced (~24 MB RAM/thread)\n"
        << "  -2   Default High (~68 MB RAM/thread)\n"
        << "  -3   Maximum Minimum-Bit (~224 MB RAM/thread, 32 MiB block)\n"
        << "  -4   Ultra 64 MiB Archival (~740 MB RAM/thread, 64 MiB block for enwik8/enwik9)\n"
        << "Options:\n"
        << "  -T 1             Single continuous stream (absolute best ratio, default)\n"
        << "  -T 0 / -T <N>    Parallel streaming across all / N CPU cores (auto RAM-safe on -T0)\n"
        << "  --mem-mb <N>     Cap total worker RAM budget in MiB (auto-scales thread count)\n"
        << "  --block-kb <N>   Explicit streaming block size in KiB (32..65536)\n"
        << "  --max-out-mb <N> Anti-zip-bomb maximum decoded output limit in MiB\n"
        << "  --progress       Force live progress/ETA on stderr (auto on interactive TTY)\n"
        << "  --no-progress    Disable live progress output\n"
        << "  -q / --quiet     Suppress summary and progress status output\n";
}

}  // namespace

int main(int argc, char** argv) {
    minbit::setup_binary_stdio();

    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string cmd = argv[1];
    if (cmd == "-V" || cmd == "--version" || cmd == "version") {
        std::cout << "minbit 3.2.0 (format v" << static_cast<int>(minbit::MinBitCodec::VERSION)
                  << ", simd=" << minbit::active_simd_name() << ")\n";
        return 0;
    }
    if (cmd == "-h" || cmd == "--help") {
        print_usage();
        return 0;
    }
    minbit::CompressOptions opt;
    minbit::DecompressOptions dopt;
    bool json_out = false;
    bool quiet = false;
    bool force_progress = false;
    bool no_progress = false;
    std::vector<std::string> pos;

    for (int i = 2; i < argc; ++i) {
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
        } else if (a == "--no-transform") opt.auto_transform = false;
        else if (a == "--no-raw") opt.allow_raw_fallback = false;
        else if (a == "--json") json_out = true;
        else if (a == "--progress") {
            force_progress = true;
            no_progress = false;
        } else if (a == "--no-progress") {
            no_progress = true;
            force_progress = false;
        } else if (a == "-q" || a == "--quiet") quiet = true;
        else if (a == "-h" || a == "--help") {
            print_usage();
            return 0;
        } else {
            pos.push_back(a);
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
            const std::string out_path = (pos.size() == 2) ? pos[1] : "-";
            const bool use_stdin = (in_path == "-");
            const bool use_stdout = (out_path == "-");

            std::ifstream fin;
            if (!use_stdin) {
                fin.open(in_path, std::ios::binary);
                if (!fin) throw std::runtime_error("Cannot open input file: " + in_path);
                std::error_code ec;
                auto fsz = std::filesystem::file_size(in_path, ec);
                if (!ec) opt.known_input_size = static_cast<uint64_t>(fsz);
            }
            std::ofstream fout;
            if (!use_stdout) {
                fout.open(out_path, std::ios::binary | std::ios::trunc);
                if (!fout) throw std::runtime_error("Cannot open output file: " + out_path);
            }

            std::istream& in_s = use_stdin ? std::cin : static_cast<std::istream&>(fin);
            std::ostream& out_s = use_stdout ? std::cout : static_cast<std::ostream&>(fout);

            CliProgress prog("compress", show_progress);
            if (show_progress) {
                opt.on_progress = [&](uint64_t done, uint64_t tot) { prog.update(done, tot); };
            }
            minbit::CompressStats stats;
            minbit::MinBitCodec::compress_stream(in_s, out_s, opt, &stats);
            prog.finish();

            if (!quiet) {
                // Never pollute stdout when writing compressed binary bytes to stdout!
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
                    << ", transform=" << transform_name(stats.transform)
                    << (stats.raw_fallback ? ", RAW" : "") << ")\n";
            }
        } else if (cmd == "d" || cmd == "decompress") {
            if (pos.size() > 2) {
                print_usage();
                return 1;
            }
            const std::string in_path = (pos.size() >= 1) ? pos[0] : "-";
            const std::string out_path = (pos.size() == 2) ? pos[1] : "-";
            const bool use_stdin = (in_path == "-");
            const bool use_stdout = (out_path == "-");

            std::ifstream fin;
            if (!use_stdin) {
                fin.open(in_path, std::ios::binary);
                if (!fin) throw std::runtime_error("Cannot open input file: " + in_path);
            }
            std::ofstream fout;
            if (!use_stdout) {
                fout.open(out_path, std::ios::binary | std::ios::trunc);
                if (!fout) throw std::runtime_error("Cannot open output file: " + out_path);
            }

            std::istream& in_s = use_stdin ? std::cin : static_cast<std::istream&>(fin);
            std::ostream& out_s = use_stdout ? std::cout : static_cast<std::ostream&>(fout);

            CliProgress prog("decompress", show_progress);
            if (show_progress) {
                dopt.on_progress = [&](uint64_t done, uint64_t tot) { prog.update(done, tot); };
            }
            minbit::DecompressStats dstats;
            minbit::MinBitCodec::decompress_stream(in_s, out_s, dopt, &dstats);
            prog.finish();

            if (!quiet) {
                std::ostream& log = use_stdout ? std::cerr : std::cout;
                double mbps = dstats.elapsed_ms > 0.0
                                  ? (static_cast<double>(dstats.restored_size) / 1048576.0) /
                                        (dstats.elapsed_ms / 1000.0)
                                  : 0.0;
                log << std::fixed << std::setprecision(1)
                    << "Decompressed " << dstats.compressed_size << " -> " << dstats.restored_size
                    << " bytes in " << dstats.elapsed_ms << " ms (" << std::setprecision(2)
                    << mbps << " MB/s, blocks=" << dstats.num_blocks
                    << ", T=" << dstats.threads_used << ", XXH64=0x" << std::hex << std::uppercase
                    << std::setw(16) << std::setfill('0') << dstats.stream_xxh64
                    << std::dec << " OK)\n";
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
