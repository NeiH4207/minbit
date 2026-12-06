#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace minbit {

// Strictly bijective, zero-overhead in-place media decorrelation transforms:
//   1. COLOR_YCOCG (SubGreen modulo-256 decorrelation):
//      Handles uncompressed 24-bit/32-bit BMP (BGR/BGRA) and binary PPM P6 (RGB).
//      Because Green is channel index 1 in both BGR and RGB, transforming
//      (c0' = (c0 - c1) & 0xFF, c2' = (c2 - c1) & 0xFF) is 100% in-place, lossless,
//      and leaves the image header untouched so encoder and decoder locate identical spans.
//   2. AUDIO_MIDSIDE (Modulo-2^16 exact lifting Mid-Side decorrelation):
//      Handles standard PCM 16-bit LE Stereo WAV ("RIFF"..."WAVE"..."data").
//      Lifting over Z_65536 is strictly bijective for all 2^32 possible sample pairs
//      including -32768 without expanding bit depth!
class MediaTransform {
public:
    struct ImageSpan {
        size_t offset = 0;
        size_t width = 0;
        size_t height = 0;
        size_t bpp = 0;         // 3 (RGB/BGR) or 4 (RGBA/BGRA)
        size_t row_stride = 0;  // bytes per row (including BMP 4-byte row padding)
        bool valid = false;
    };

    struct AudioSpan {
        size_t offset = 0;
        size_t bytes = 0;  // multiple of 4 (2 channels x 16-bit LE)
        bool valid = false;
    };

    // Detect uncompressed 24-bit/32-bit BMP or P6 PPM image in [data, data+len).
    static ImageSpan detect_color_image(const uint8_t* data, size_t len) noexcept {
        ImageSpan sp;
        if (!data || len < 64u) return sp;

        // 1. Windows/OS2 BMP ("BM", BITMAPINFOHEADER compression==0, bpp 24 or 32)
        if (data[0] == 'B' && data[1] == 'M' && len >= 54u) {
            const uint32_t data_off = read_le32(data + 10);
            const uint32_t dib_size = read_le32(data + 14);
            if (dib_size >= 40u && data_off >= 14u + dib_size && data_off < len) {
                const int32_t w_raw = static_cast<int32_t>(read_le32(data + 18));
                const int32_t h_raw = static_cast<int32_t>(read_le32(data + 22));
                const uint16_t planes = read_le16(data + 26);
                const uint16_t bits = read_le16(data + 28);
                const uint32_t comp = read_le32(data + 30);
                if (planes == 1u && comp == 0u && (bits == 24u || bits == 32u) &&
                    w_raw > 0 && w_raw <= 32768 && h_raw != 0 && h_raw > -32768 && h_raw <= 32768) {
                    const size_t w = static_cast<size_t>(w_raw);
                    const size_t h = static_cast<size_t>(h_raw < 0 ? -h_raw : h_raw);
                    const size_t bpp = bits / 8u;
                    const size_t stride = ((w * bpp) + 3u) & ~size_t{3};
                    if (w * h >= 256u && stride <= len && h <= (len - data_off) / stride) {
                        sp.offset = data_off;
                        sp.width = w;
                        sp.height = h;
                        sp.bpp = bpp;
                        sp.row_stride = stride;
                        sp.valid = true;
                        return sp;
                    }
                }
            }
        }

        // 2. Binary PPM ("P6" + whitespace + width + height + 255 + single whitespace byte)
        if (data[0] == 'P' && data[1] == '6' && is_ws(data[2])) {
            size_t p = 2u;
            uint64_t vals[3] = {0, 0, 0};
            bool ok = true;
            for (int k = 0; k < 3; ++k) {
                while (p < len && p < 256u) {
                    if (is_ws(data[p])) {
                        ++p;
                    } else if (data[p] == '#') {
                        while (p < len && p < 256u && data[p] != '\n') ++p;
                    } else {
                        break;
                    }
                }
                if (p >= len || p >= 256u || data[p] < '0' || data[p] > '9') {
                    ok = false;
                    break;
                }
                uint64_t v = 0;
                while (p < len && p < 256u && data[p] >= '0' && data[p] <= '9') {
                    v = v * 10u + static_cast<uint64_t>(data[p++] - '0');
                    if (v > 65535u) { ok = false; break; }
                }
                if (!ok) break;
                vals[k] = v;
            }
            if (ok && p < len && is_ws(data[p]) && vals[2] == 255u &&
                vals[0] > 0 && vals[0] <= 32768u && vals[1] > 0 && vals[1] <= 32768u) {
                ++p;  // consume single mandatory whitespace after maxval
                const size_t w = static_cast<size_t>(vals[0]);
                const size_t h = static_cast<size_t>(vals[1]);
                const size_t stride = w * 3u;
                if (w * h >= 256u && stride <= len && h <= (len - p) / stride) {
                    sp.offset = p;
                    sp.width = w;
                    sp.height = h;
                    sp.bpp = 3u;
                    sp.row_stride = stride;
                    sp.valid = true;
                    return sp;
                }
            }
        }

        return sp;
    }

    // Apply in-place SubGreen decorrelation to an arbitrary raw RGB/RGBA pixel grid.
    static void transform_pixels_subgreen(uint8_t* pixels, size_t width, size_t height,
                                          size_t bpp, size_t row_stride, bool is_encode) noexcept {
        if (bpp != 3u && bpp != 4u) return;
        for (size_t y = 0; y < height; ++y) {
            uint8_t* row = pixels + y * row_stride;
            if (is_encode) {
                for (size_t x = 0; x < width; ++x) {
                    uint8_t* px = row + x * bpp;
                    const uint8_t g = px[1];
                    px[0] = static_cast<uint8_t>(px[0] - g);
                    px[2] = static_cast<uint8_t>(px[2] - g);
                }
            } else {
                for (size_t x = 0; x < width; ++x) {
                    uint8_t* px = row + x * bpp;
                    const uint8_t g = px[1];
                    px[0] = static_cast<uint8_t>(px[0] + g);
                    px[2] = static_cast<uint8_t>(px[2] + g);
                }
            }
        }
    }

    static bool forward_color(uint8_t* data, size_t len) noexcept {
        const ImageSpan sp = detect_color_image(data, len);
        if (!sp.valid) return false;
        transform_pixels_subgreen(data + sp.offset, sp.width, sp.height, sp.bpp, sp.row_stride, true);
        return true;
    }

    static void inverse_color(uint8_t* data, size_t len) noexcept {
        const ImageSpan sp = detect_color_image(data, len);
        if (!sp.valid) return;
        transform_pixels_subgreen(data + sp.offset, sp.width, sp.height, sp.bpp, sp.row_stride, false);
    }

    // Detect standard PCM 16-bit LE Stereo WAV ("RIFF"..."WAVE"..."fmt "..."data").
    static AudioSpan detect_wav_stereo16(const uint8_t* data, size_t len) noexcept {
        AudioSpan sp;
        if (!data || len < 44u) return sp;
        if (std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) {
            return sp;
        }

        bool found_fmt = false;
        size_t pos = 12u;
        size_t chunks_checked = 0;
        while (pos + 8u <= len && chunks_checked < 32u) {
            ++chunks_checked;
            const uint32_t csz = read_le32(data + pos + 4u);
            const size_t body = pos + 8u;
            if (std::memcmp(data + pos, "fmt ", 4) == 0 && csz >= 16u && body + 16u <= len) {
                const uint16_t fmt_tag = read_le16(data + body);
                const uint16_t channels = read_le16(data + body + 2u);
                const uint16_t bps = read_le16(data + body + 14u);
                if (fmt_tag == 1u && channels == 2u && bps == 16u) {
                    found_fmt = true;
                } else {
                    return sp;  // non-PCM or non-16-bit-stereo WAV
                }
            } else if (std::memcmp(data + pos, "data", 4) == 0 && found_fmt) {
                const size_t avail = len - body;
                const size_t use_bytes = (csz < avail ? static_cast<size_t>(csz) : avail) & ~size_t{3};
                if (use_bytes >= 1024u) {
                    sp.offset = body;
                    sp.bytes = use_bytes;
                    sp.valid = true;
                }
                return sp;
            }
            const size_t step = static_cast<size_t>(csz) + (csz & 1u);
            if (step > len - body) break;
            pos = body + step;
        }
        return sp;
    }

    // Strictly bijective modulo-2^16 Mid-Side lifting transform on 16-bit LE stereo PCM.
    static void transform_audio_midside(uint8_t* pcm, size_t bytes, bool is_encode) noexcept {
        const size_t frames = bytes / 4u;
        for (size_t i = 0; i < frames; ++i) {
            uint8_t* p = pcm + i * 4u;
            const uint16_t a = read_le16(p);
            const uint16_t b = read_le16(p + 2u);
            if (is_encode) {
                const uint16_t d = static_cast<uint16_t>(a - b);
                const int16_t ds = static_cast<int16_t>(d);
                const uint16_t m = static_cast<uint16_t>(b + static_cast<uint16_t>(ds >> 1));
                write_le16(p, m);
                write_le16(p + 2u, d);
            } else {
                const int16_t ds = static_cast<int16_t>(b);
                const uint16_t r = static_cast<uint16_t>(a - static_cast<uint16_t>(ds >> 1));
                const uint16_t l = static_cast<uint16_t>(r + b);
                write_le16(p, l);
                write_le16(p + 2u, r);
            }
        }
    }

    static bool forward_audio(uint8_t* data, size_t len) noexcept {
        const AudioSpan sp = detect_wav_stereo16(data, len);
        if (!sp.valid) return false;
        transform_audio_midside(data + sp.offset, sp.bytes, true);
        return true;
    }

    static void inverse_audio(uint8_t* data, size_t len) noexcept {
        const AudioSpan sp = detect_wav_stereo16(data, len);
        if (!sp.valid) return;
        transform_audio_midside(data + sp.offset, sp.bytes, false);
    }

private:
    static inline bool is_ws(uint8_t b) noexcept {
        return b == ' ' || b == '\n' || b == '\r' || b == '\t';
    }

    static inline uint16_t read_le16(const uint8_t* p) noexcept {
        return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    }

    static inline uint32_t read_le32(const uint8_t* p) noexcept {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    }

    static inline void write_le16(uint8_t* p, uint16_t v) noexcept {
        p[0] = static_cast<uint8_t>(v & 0xFFu);
        p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    }
};

}  // namespace minbit
