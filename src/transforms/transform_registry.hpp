#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "bcj_transform.hpp"
#include "container_transform.hpp"
#include "media_transform.hpp"
#include "wrt_transform.hpp"

namespace minbit {

// Unified v4 Block Transform Pipeline (supports up to 4 chained bijective transforms).
struct TransformStep {
    TransformId id = TransformId::NONE;
    uint8_t flags = 0u;
};

struct TransformChain {
    static constexpr size_t MAX_STEPS = 4u;
    uint8_t count = 0u;
    std::array<TransformStep, MAX_STEPS> steps{};

    inline bool empty() const noexcept { return count == 0u; }
    inline void push(TransformId id, uint8_t flags = 0u) noexcept {
        if (count < MAX_STEPS) {
            steps[count++] = {id, flags};
        }
    }
    inline TransformId primary_id() const noexcept {
        return count > 0u ? steps[0].id : TransformId::NONE;
    }
};

class TransformPipeline {
public:
    static const char* name(TransformId id) noexcept {
        switch (id) {
            case TransformId::NONE:               return "none";
            case TransformId::BCJ_ARM64:          return "bcj-arm64";
            case TransformId::BCJ_X86:            return "bcj-x86";
            case TransformId::BCJ_RISCV:          return "bcj-riscv";
            case TransformId::WRT_LITE:           return "wrt-lite";
            case TransformId::COLOR_YCOCG:        return "color-ycocg";
            case TransformId::AUDIO_MIDSIDE:      return "audio-midside";
            case TransformId::PREFLATE_CONTAINER: return "preflate";
            default:                              return "unknown";
        }
    }

    // Run automatic v4 forward transform detection & application on a block.
    // Populates `chain` and writes transformed bytes to `out` if any transform applied
    // (returns true if `out` should be coded instead of original `src`).
    static bool apply_forward_v4(const uint8_t* src,
                                 size_t len,
                                 size_t max_coded_size,
                                 TransformChain& chain,
                                 std::vector<uint8_t>& out) {
        chain.count = 0u;
        if (len < 32u) return false;

        // 1. Lossless Container & DEFLATE Re-Compression (PNG / ZIP / DOCX / PDF / GZIP / Zlib)
        if (ContainerTransform::forward(src, len, max_coded_size, out)) {
            chain.push(TransformId::PREFLATE_CONTAINER);
            // Opportunistically chain WRT-lite when unpacked container is predominantly text/XML/JS!
            std::vector<uint8_t> wrt_out;
            if (WrtTransform::forward(out.data(), out.size(), wrt_out)) {
                out = std::move(wrt_out);
                chain.push(TransformId::WRT_LITE);
            }
            return true;
        }

        if (len < 64u) return false;

        // 2. Executable BCJ filter (Mach-O / ELF / PE / RISC-V)
        const TransformId bcj = BcjTransform::detect(src, len);
        if (bcj != TransformId::NONE) {
            out.assign(src, src + len);
            BcjTransform::forward(bcj, out.data(), out.size());
            chain.push(bcj);
            return true;
        }

        // 2. Uncompressed Color Image (BMP 24/32-bit, PPM P6)
        if (MediaTransform::detect_color_image(src, len).valid) {
            out.assign(src, src + len);
            if (MediaTransform::forward_color(out.data(), out.size())) {
                chain.push(TransformId::COLOR_YCOCG);
                return true;
            }
            out.clear();
        }

        // 3. Uncompressed Stereo 16-bit LE PCM Audio (WAV)
        if (MediaTransform::detect_wav_stereo16(src, len).valid) {
            out.assign(src, src + len);
            if (MediaTransform::forward_audio(out.data(), out.size())) {
                chain.push(TransformId::AUDIO_MIDSIDE);
                return true;
            }
            out.clear();
        }

        // 4. Dynamic Reversible Word Replacement Transform (WRT-lite for text/XML/code)
        if (WrtTransform::forward(src, len, out)) {
            chain.push(TransformId::WRT_LITE);
            return true;
        }

        return false;
    }

    // Apply the exact inverse transform chain in reverse order, producing `expected_raw_size` bytes.
    static void apply_inverse_v4(const TransformChain& chain,
                                 std::vector<uint8_t>& buf,
                                 size_t expected_raw_size,
                                 size_t max_coded_size) {
        if (chain.count == 0u) {
            if (buf.size() != expected_raw_size) {
                throw std::runtime_error("minbit: untransformed block size mismatch");
            }
            return;
        }
        if (chain.count > TransformChain::MAX_STEPS) {
            throw std::runtime_error("minbit: transform chain exceeds maximum depth");
        }

        for (int idx = static_cast<int>(chain.count) - 1; idx >= 0; --idx) {
            const TransformStep& st = chain.steps[static_cast<size_t>(idx)];
            const bool is_final = (idx == 0);
            const size_t target_cap = is_final ? expected_raw_size : max_coded_size;
            switch (st.id) {
                case TransformId::BCJ_ARM64:
                case TransformId::BCJ_X86:
                case TransformId::BCJ_RISCV:
                    BcjTransform::inverse(st.id, buf.data(), buf.size());
                    break;
                case TransformId::COLOR_YCOCG:
                    MediaTransform::inverse_color(buf.data(), buf.size());
                    break;
                case TransformId::AUDIO_MIDSIDE:
                    MediaTransform::inverse_audio(buf.data(), buf.size());
                    break;
                case TransformId::WRT_LITE: {
                    std::vector<uint8_t> restored;
                    WrtTransform::inverse(buf.data(), buf.size(), target_cap, restored);
                    buf = std::move(restored);
                    break;
                }
                case TransformId::PREFLATE_CONTAINER: {
                    std::vector<uint8_t> restored;
                    ContainerTransform::inverse(buf.data(), buf.size(), expected_raw_size, restored);
                    buf = std::move(restored);
                    break;
                }
                default:
                    throw std::runtime_error("minbit: unknown or unsupported v4 transform ID");
            }
        }

        if (buf.size() != expected_raw_size) {
            throw std::runtime_error("minbit: inverse transform chain final raw_size mismatch");
        }
    }
};

}  // namespace minbit
