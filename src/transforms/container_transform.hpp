#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/hash.hpp"
#include "deflate_codec.hpp"
#include "media_transform.hpp"
#include "preflate_engine.hpp"

namespace minbit {

// Zero-Dependency Bit-Exact Container & DEFLATE Re-Compression Transform (PREFLATE_CONTAINER).
//
// Scans any input block for embedded or top-level DEFLATE containers and unpacks them
// losslessly with 100% SHA-256 bit-exact reconstruction:
//   1. PNG (\x89PNG\r\n\x1a\n):
//      - Concatenates contiguous IDAT chunks -> unwraps zlib -> Preflates DEFLATE ->
//      - On 8-bit non-interlaced PNG (gray/RGB/GA/RGBA), extracts scanline filter bytes,
//        applies exact inverse PNG scanline filters (Sub/Up/Average/Paeth) + SubGreen color
//        decorrelation (for RGB/RGBA) so MinBit's 2D RecordModel + LinearPredictorModel
//        compress raw pixels directly!
//      - Preserves exact original IDAT chunk split sizes, PNG chunk CRCs, filter bytes,
//        and all ancillary chunks (iCCP/tEXt/pHYs/gAMA) -> 100% identical PNG SHA-256!
//   2. ZIP / DOCX / XLSX / PPTX / JAR / APK / EPUB / WHL (PK\x03\x04):
//      - Detects method=8 (DEFLATE) entries, verifies CRC-32 & uncompressed size, Preflates
//        raw DEFLATE, and groups extracted plaintexts by lowercase file extension for
//        cross-file solid Context Mixing!
//   3. GZIP (\x1F\x8B\x08):
//      - Parses RFC 1952 header, Preflates raw DEFLATE, verifies CRC-32 & ISIZE!
//   4. Standalone Zlib / PDF /FlateDecode (\x78\x01|\x5E|\x9C|\xDA):
//      - Preflates DEFLATE and verifies trailing big-endian Adler-32 checksum!
//
// Mandatory Security & Correctness Invariants:
//   - Every individual DEFLATE stream MUST pass PreflateEngine's Verify-Before-Commit check.
//   - Every PNG unfilter/refilter round-trip is deterministic and exact.
//   - Total expanded output is strictly bounded by `max_coded_size` (anti-zip-bomb guard).
//   - Any container or entry failing verification is left as untouched literal bytes in Skeleton.
class ContainerTransform {
public:
    static constexpr uint8_t CONTAINER_VER = 1u;
    static constexpr uint8_t KIND_RAW_DEFLATE = 0u;   // ZIP / GZIP / Zlib raw DEFLATE span
    static constexpr uint8_t KIND_PNG_IDAT    = 1u;   // Contiguous PNG IDAT chunk span (with optional unfilter+SubGreen)

    // Fast signature scan to skip pure text/binary blocks in < 0.05 ms.
    static bool has_container_signatures(const uint8_t* data, size_t len) noexcept {
        if (!data || len < 32u) return false;
        // Check common headers at offset 0 first
        if (data[0] == 0x89u && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') return true;
        if (data[0] == 'P' && data[1] == 'K' && data[2] == 0x03u && data[3] == 0x04u) return true;
        if (data[0] == 0x1Fu && data[1] == 0x8Bu && data[2] == 0x08u) return true;
        if (data[0] == 0x78u && (data[1] == 0x01u || data[1] == 0x5Eu ||
                                 data[1] == 0x9Cu || data[1] == 0xDAu)) return true;

        // Scan block for embedded PNG, ZIP, GZIP, or Zlib markers
        for (size_t i = 0; i + 8u <= len; ++i) {
            const uint8_t b = data[i];
            if (b == 'P' && data[i + 1u] == 'K' && data[i + 2u] == 0x03u && data[i + 3u] == 0x04u) {
                return true;
            }
            if (b == 0x89u && data[i + 1u] == 'P' && data[i + 2u] == 'N' && data[i + 3u] == 'G' &&
                data[i + 4u] == 0x0Du && data[i + 5u] == 0x0Au && data[i + 6u] == 0x1Au && data[i + 7u] == 0x0Au) {
                return true;
            }
            if (b == 0x1Fu && data[i + 1u] == 0x8Bu && data[i + 2u] == 0x08u && (data[i + 3u] & 0xE0u) == 0u) {
                return true;
            }
            if (b == 0x78u && (data[i + 1u] == 0x9Cu || data[i + 1u] == 0xDAu ||
                               data[i + 1u] == 0x5Eu || data[i + 1u] == 0x01u)) {
                return true;
            }
        }
        return false;
    }

    // Attempt forward PREFLATE_CONTAINER transform over [src, src+len).
    // Returns true and writes packed container stream to `out` ONLY if at least one valid
    // DEFLATE stream was unpacked with net benefit and within `max_coded_size`.
    static bool forward(const uint8_t* src, size_t len, size_t max_coded_size,
                        std::vector<uint8_t>& out) {
        if (!has_container_signatures(src, len)) return false;

        struct ExtractedEntry {
            uint8_t kind = KIND_RAW_DEFLATE;
            uint8_t png_flags = 0u;  // bit 0: unfiltered, bit 1: subgreen
            uint8_t png_bpp = 0u;
            uint32_t png_w = 0u;
            uint32_t png_h = 0u;
            uint8_t zlib_hdr[2] = {0, 0};
            std::vector<uint32_t> idat_chunk_lens;  // original IDAT chunk payload lengths
            std::vector<uint8_t> png_filter_bytes;  // original scanline filter byte per row

            size_t orig_span_off = 0;   // start byte in `src` replaced by this entry
            size_t orig_span_len = 0;   // total bytes in `src` replaced by this entry
            uint32_t skel_gap = 0;      // literal skeleton bytes BEFORE this entry
            std::string group_key;      // extension/media group for solid plaintext clustering
            std::vector<uint8_t> plaintext;
            std::vector<uint8_t> residual;
        };

        std::vector<ExtractedEntry> entries;
        std::vector<uint8_t> skeleton;
        skeleton.reserve(len / 2u + 256u);

        // Leave generous room for metadata/skeleton/residuals inside max_coded_size
        const size_t budget_total = (max_coded_size > len + 65536u) ? (max_coded_size - 32768u) : max_coded_size;
        size_t total_plain_bytes = 0;
        size_t total_resid_bytes = 0;
        size_t total_comp_replaced = 0;

        size_t last_lit = 0;
        size_t pos = 0;

        auto remaining_budget = [&]() -> size_t {
            const size_t used = skeleton.size() + (len - last_lit) + total_plain_bytes + total_resid_bytes +
                                entries.size() * 48u + 4096u;
            return (used < budget_total) ? (budget_total - used) : 0u;
        };

        auto emit_entry = [&](ExtractedEntry&& e) {
            const size_t lit_len = e.orig_span_off - last_lit;
            skeleton.insert(skeleton.end(), src + last_lit, src + e.orig_span_off);
            e.skel_gap = static_cast<uint32_t>(lit_len);
            last_lit = e.orig_span_off + e.orig_span_len;
            pos = last_lit;

            total_plain_bytes += e.plaintext.size();
            total_resid_bytes += e.residual.size();
            total_comp_replaced += e.orig_span_len;
            entries.push_back(std::move(e));
        };

        while (pos + 12u <= len && entries.size() < 16384u) {
            const uint8_t b = src[pos];

            // -----------------------------------------------------------------
            // 1. PNG Container (\x89PNG\r\n\x1a\n)
            // -----------------------------------------------------------------
            if (b == 0x89u && pos + 33u <= len &&
                src[pos + 1u] == 'P' && src[pos + 2u] == 'N' && src[pos + 3u] == 'G' &&
                src[pos + 4u] == 0x0Du && src[pos + 5u] == 0x0Au &&
                src[pos + 6u] == 0x1Au && src[pos + 7u] == 0x0Au) {
                size_t cur = pos + 8u;
                uint32_t png_w = 0, png_h = 0;
                uint8_t bit_depth = 0, color_type = 0, interlace = 0;
                bool ihdr_ok = false;

                // Scan PNG chunks until first IDAT run
                size_t idat_start = 0;
                size_t idat_end = 0;
                std::vector<uint32_t> chunk_lens;
                std::vector<uint8_t> zlib_stream;

                while (cur + 12u <= len) {
                    const uint32_t clen = read_be32(src + cur);
                    if (clen > len - cur - 12u) break;
                    const uint8_t* ctype = src + cur + 4u;
                    const uint8_t* cdata = src + cur + 8u;
                    const uint32_t ccrc = read_be32(src + cur + 8u + clen);
                    if (crc32(ctype, 4u + clen) != ccrc) break;

                    if (std::memcmp(ctype, "IHDR", 4) == 0 && clen == 13u) {
                        png_w = read_be32(cdata);
                        png_h = read_be32(cdata + 4u);
                        bit_depth = cdata[8];
                        color_type = cdata[9];
                        interlace = cdata[12];
                        ihdr_ok = (png_w > 0 && png_w <= 16384u && png_h > 0 && png_h <= 16384u);
                    } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
                        if (idat_start == 0) idat_start = cur;
                        chunk_lens.push_back(clen);
                        zlib_stream.insert(zlib_stream.end(), cdata, cdata + clen);
                        idat_end = cur + 12u + clen;
                    } else if (idat_start != 0) {
                        // End of contiguous IDAT sequence!
                        break;
                    }
                    if (std::memcmp(ctype, "IEND", 4) == 0) {
                        cur += 12u + clen;
                        break;
                    }
                    cur += 12u + clen;
                }

                if (ihdr_ok && idat_start > 0 && zlib_stream.size() >= 12u) {
                    const uint8_t cmf = zlib_stream[0];
                    const uint8_t flg = zlib_stream[1];
                    const bool valid_z = ((cmf & 0x0Fu) == 8u) &&
                                         ((static_cast<uint32_t>(cmf) * 256u + flg) % 31u == 0u) &&
                                         ((flg & 0x20u) == 0u);  // no FDICT
                    const size_t max_p = std::min<size_t>(remaining_budget(), 32u * 1024u * 1024u);
                    if (valid_z && max_p >= 64u) {
                        std::vector<uint8_t> plain, resid;
                        size_t consumed = 0;
                        const size_t def_avail = zlib_stream.size() - 6u;
                        if (PreflateEngine::decompose(zlib_stream.data() + 2u, def_avail, max_p,
                                                      plain, resid, &consumed) &&
                            consumed == def_avail) {
                            const uint32_t stored_adler = read_be32(zlib_stream.data() + 2u + consumed);
                            const uint32_t calc_adler = deflate_detail::adler32(plain.data(), plain.size());
                            if (stored_adler == calc_adler &&
                                resid.size() * 100u < zlib_stream.size() * 35u) {
                                ExtractedEntry e;
                                e.kind = KIND_PNG_IDAT;
                                e.orig_span_off = idat_start;
                                e.orig_span_len = idat_end - idat_start;
                                e.zlib_hdr[0] = cmf;
                                e.zlib_hdr[1] = flg;
                                e.idat_chunk_lens = std::move(chunk_lens);
                                e.png_w = png_w;
                                e.png_h = png_h;
                                e.residual = std::move(resid);
                                e.group_key = "0_png";

                                // Undo PNG scanline filters + SubGreen on 8-bit non-interlaced images!
                                const uint8_t bpp = png_bpp_from_color(color_type);
                                const size_t row_bytes = static_cast<size_t>(png_w) * bpp;
                                if (bit_depth == 8u && interlace == 0u && bpp > 0u &&
                                    plain.size() == static_cast<size_t>(png_h) * (1u + row_bytes)) {
                                    std::vector<uint8_t> pixels, fbytes;
                                    if (png_unfilter(plain.data(), png_w, png_h, bpp, pixels, fbytes)) {
                                        e.png_bpp = bpp;
                                        e.png_flags = 1u;  // unfiltered
                                        if (bpp == 3u || bpp == 4u) {
                                            MediaTransform::transform_pixels_subgreen(
                                                pixels.data(), png_w, png_h, bpp, row_bytes, true);
                                            e.png_flags |= 2u;  // subgreen
                                        }
                                        e.png_filter_bytes = std::move(fbytes);
                                        e.plaintext = std::move(pixels);
                                    } else {
                                        e.plaintext = std::move(plain);
                                    }
                                } else {
                                    e.plaintext = std::move(plain);
                                }

                                emit_entry(std::move(e));
                                continue;
                            }
                        }
                    }
                }
                ++pos;
                continue;
            }

            // -----------------------------------------------------------------
            // 2. ZIP / DOCX / XLSX / PPTX / JAR / APK / WHL Local File Header (PK\x03\x04)
            // -----------------------------------------------------------------
            if (b == 'P' && pos + 30u <= len &&
                src[pos + 1u] == 'K' && src[pos + 2u] == 0x03u && src[pos + 3u] == 0x04u) {
                const uint16_t zflags = read_le16(src + pos + 6u);
                const uint16_t method = read_le16(src + pos + 8u);
                const uint32_t zcrc = read_le32(src + pos + 14u);
                const uint32_t zcsz = read_le32(src + pos + 18u);
                const uint32_t zusz = read_le32(src + pos + 22u);
                const uint16_t fnlen = read_le16(src + pos + 26u);
                const uint16_t exlen = read_le16(src + pos + 28u);
                const size_t data_off = pos + 30u + fnlen + exlen;

                if (method == 8u && (zflags & 0x01u) == 0u && data_off < len) {
                    const bool has_dd = (zflags & 0x08u) != 0u;
                    const size_t avail = len - data_off;
                    const size_t def_len = (!has_dd && zcsz > 0u && zcsz <= avail)
                                               ? static_cast<size_t>(zcsz)
                                               : avail;
                    const size_t max_p = std::min<size_t>(remaining_budget(), 16u * 1024u * 1024u);
                    if (def_len >= 32u && max_p >= 64u &&
                        (has_dd || (zusz >= 64u && zusz <= max_p))) {
                        std::vector<uint8_t> plain, resid;
                        size_t consumed = 0;
                        if (PreflateEngine::decompose(src + data_off, def_len, max_p,
                                                      plain, resid, &consumed)) {
                            bool verified = false;
                            if (!has_dd) {
                                verified = (consumed == def_len &&
                                            plain.size() == zusz &&
                                            crc32(plain.data(), plain.size()) == zcrc);
                            } else {
                                // Verify against trailing ZIP Data Descriptor (with or without PK\x07\x08 sig)
                                const uint32_t calc_c = crc32(plain.data(), plain.size());
                                const size_t dd_off = data_off + consumed;
                                if (dd_off + 16u <= len &&
                                    src[dd_off] == 'P' && src[dd_off + 1u] == 'K' &&
                                    src[dd_off + 2u] == 0x07u && src[dd_off + 3u] == 0x08u) {
                                    verified = (read_le32(src + dd_off + 4u) == calc_c &&
                                                read_le32(src + dd_off + 8u) == consumed &&
                                                read_le32(src + dd_off + 12u) == plain.size());
                                } else if (dd_off + 12u <= len) {
                                    verified = (read_le32(src + dd_off) == calc_c &&
                                                read_le32(src + dd_off + 4u) == consumed &&
                                                read_le32(src + dd_off + 8u) == plain.size());
                                }
                            }
                            if (verified && resid.size() * 100u < consumed * 45u) {
                                ExtractedEntry e;
                                e.kind = KIND_RAW_DEFLATE;
                                e.orig_span_off = data_off;
                                e.orig_span_len = consumed;
                                e.group_key = "1_" + extract_zip_ext(src + pos + 30u, fnlen);
                                e.plaintext = std::move(plain);
                                e.residual = std::move(resid);
                                emit_entry(std::move(e));
                                continue;
                            }
                        }
                    }
                }
                pos += 4u;
                continue;
            }

            // -----------------------------------------------------------------
            // 3. GZIP Stream (\x1F\x8B\x08)
            // -----------------------------------------------------------------
            if (b == 0x1Fu && pos + 18u <= len &&
                src[pos + 1u] == 0x8Bu && src[pos + 2u] == 0x08u && (src[pos + 3u] & 0xE0u) == 0u) {
                const uint8_t gflg = src[pos + 3u];
                size_t cur = pos + 10u;
                bool hdr_ok = true;
                if (gflg & 0x04u) {  // FEXTRA
                    if (cur + 2u > len) { hdr_ok = false; }
                    else {
                        const uint16_t xl = read_le16(src + cur);
                        cur += 2u + xl;
                        if (cur > len) hdr_ok = false;
                    }
                }
                if (hdr_ok && (gflg & 0x08u)) {  // FNAME
                    while (cur < len && src[cur] != 0u) ++cur;
                    if (cur < len) ++cur; else hdr_ok = false;
                }
                if (hdr_ok && (gflg & 0x10u)) {  // FCOMMENT
                    while (cur < len && src[cur] != 0u) ++cur;
                    if (cur < len) ++cur; else hdr_ok = false;
                }
                if (hdr_ok && (gflg & 0x02u)) {  // FHCRC
                    if (cur + 2u <= len) cur += 2u; else hdr_ok = false;
                }
                if (hdr_ok && cur + 10u <= len) {
                    const size_t max_p = std::min<size_t>(remaining_budget(), 16u * 1024u * 1024u);
                    std::vector<uint8_t> plain, resid;
                    size_t consumed = 0;
                    if (max_p >= 64u &&
                        PreflateEngine::decompose(src + cur, len - cur - 8u, max_p,
                                                  plain, resid, &consumed) &&
                        consumed >= 32u && cur + consumed + 8u <= len) {
                        const uint32_t gcrc = read_le32(src + cur + consumed);
                        const uint32_t gsz = read_le32(src + cur + consumed + 4u);
                        if (gcrc == crc32(plain.data(), plain.size()) &&
                            gsz == static_cast<uint32_t>(plain.size() & 0xFFFFFFFFu) &&
                            resid.size() * 100u < consumed * 45u) {
                            ExtractedEntry e;
                            e.kind = KIND_RAW_DEFLATE;
                            e.orig_span_off = cur;
                            e.orig_span_len = consumed;
                            e.group_key = "2_gzip";
                            e.plaintext = std::move(plain);
                            e.residual = std::move(resid);
                            emit_entry(std::move(e));
                            continue;
                        }
                    }
                }
                ++pos;
                continue;
            }

            // -----------------------------------------------------------------
            // 4. Standalone Zlib / PDF /FlateDecode (\x78\x01|\x5E|\x9C|\xDA)
            // -----------------------------------------------------------------
            if (b == 0x78u && pos + 16u <= len &&
                (src[pos + 1u] == 0x9Cu || src[pos + 1u] == 0xDAu ||
                 src[pos + 1u] == 0x5Eu || src[pos + 1u] == 0x01u)) {
                const size_t data_off = pos + 2u;
                const size_t max_p = std::min<size_t>(remaining_budget(), 8u * 1024u * 1024u);
                const size_t scan_lim = std::min<size_t>(len - data_off, 4u * 1024u * 1024u);
                if (scan_lim >= 48u && max_p >= 128u) {
                    std::vector<uint8_t> plain, resid;
                    size_t consumed = 0;
                    if (PreflateEngine::decompose(src + data_off, scan_lim - 4u, max_p,
                                                  plain, resid, &consumed) &&
                        consumed >= 40u && plain.size() >= 128u &&
                        data_off + consumed + 4u <= len) {
                        const uint32_t stored_a = read_be32(src + data_off + consumed);
                        const uint32_t calc_a = deflate_detail::adler32(plain.data(), plain.size());
                        if (stored_a == calc_a && resid.size() * 100u < consumed * 45u) {
                            ExtractedEntry e;
                            e.kind = KIND_RAW_DEFLATE;
                            e.orig_span_off = data_off;
                            e.orig_span_len = consumed;
                            e.group_key = "3_zlib";
                            e.plaintext = std::move(plain);
                            e.residual = std::move(resid);
                            emit_entry(std::move(e));
                            continue;
                        }
                    }
                }
                ++pos;
                continue;
            }

            ++pos;
        }

        if (entries.empty() || total_comp_replaced < 64u) {
            return false;
        }

        // Flush remaining trailing skeleton bytes
        skeleton.insert(skeleton.end(), src + last_lit, src + len);

        // Group extracted plaintexts by (group_key, original_index) so all .xml / .js / .png
        // streams sit contiguously back-to-back for maximum cross-file Context Mixing!
        std::vector<uint32_t> order(entries.size());
        for (uint32_t i = 0; i < entries.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return entries[a].group_key < entries[b].group_key;
        });

        // Compute plaintext offsets in the grouped plaintext blob
        std::vector<uint32_t> plain_off(entries.size(), 0u);
        size_t cur_poff = 0;
        for (uint32_t idx : order) {
            plain_off[idx] = static_cast<uint32_t>(cur_poff);
            cur_poff += entries[idx].plaintext.size();
        }

        // Serialize packed PREFLATE_CONTAINER stream:
        //   [21B header]: ver(1) | orig_len(4) | nentries(4) | skel_len(4) | resid_len(4) | plain_len(4)
        //   [entry descriptors in original order]
        //   [skeleton bytes]
        //   [concatenated residual bytes]
        //   [grouped plaintext bytes]
        out.clear();
        const size_t est_size = 21u + entries.size() * 32u + skeleton.size() + total_resid_bytes + cur_poff;
        if (est_size > max_coded_size) {
            return false;
        }
        out.reserve(est_size + 256u);

        auto push_u16 = [&](uint16_t v) {
            out.push_back(static_cast<uint8_t>(v & 0xFFu));
            out.push_back(static_cast<uint8_t>(v >> 8));
        };
        auto push_u32 = [&](uint32_t v) {
            out.push_back(static_cast<uint8_t>(v & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
        };

        out.push_back(CONTAINER_VER);
        push_u32(static_cast<uint32_t>(len));
        push_u32(static_cast<uint32_t>(entries.size()));
        push_u32(static_cast<uint32_t>(skeleton.size()));
        push_u32(static_cast<uint32_t>(total_resid_bytes));
        push_u32(static_cast<uint32_t>(cur_poff));

        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            out.push_back(e.kind);
            push_u32(e.skel_gap);
            push_u32(plain_off[i]);
            push_u32(static_cast<uint32_t>(e.plaintext.size()));
            push_u32(static_cast<uint32_t>(e.residual.size()));
            if (e.kind == KIND_PNG_IDAT) {
                out.push_back(e.png_flags);
                out.push_back(e.png_bpp);
                out.push_back(e.zlib_hdr[0]);
                out.push_back(e.zlib_hdr[1]);
                push_u32(e.png_w);
                push_u32(e.png_h);
                push_u16(static_cast<uint16_t>(e.idat_chunk_lens.size()));
                for (uint32_t cl : e.idat_chunk_lens) push_u32(cl);
                push_u32(static_cast<uint32_t>(e.png_filter_bytes.size()));
                out.insert(out.end(), e.png_filter_bytes.begin(), e.png_filter_bytes.end());
            }
        }

        out.insert(out.end(), skeleton.begin(), skeleton.end());
        for (const auto& e : entries) {
            out.insert(out.end(), e.residual.begin(), e.residual.end());
        }
        for (uint32_t idx : order) {
            out.insert(out.end(), entries[idx].plaintext.begin(), entries[idx].plaintext.end());
        }

        if (out.size() > max_coded_size) {
            out.clear();
            return false;
        }
        return true;
    }

    // Exact inverse reconstruction of original container bytes with strict bounds verification.
    static void inverse(const uint8_t* src, size_t src_len,
                        size_t expected_raw_len, std::vector<uint8_t>& out) {
        if (src_len < 21u || src[0] != CONTAINER_VER) {
            throw std::runtime_error("minbit: invalid or truncated PREFLATE_CONTAINER header");
        }
        const uint32_t orig_len = read_le32(src + 1u);
        const uint32_t nentries = read_le32(src + 5u);
        const uint32_t skel_len = read_le32(src + 9u);
        const uint32_t resid_len = read_le32(src + 13u);
        const uint32_t plain_len = read_le32(src + 17u);

        if (orig_len != expected_raw_len || nentries == 0u || nentries > 16384u) {
            throw std::runtime_error("minbit: PREFLATE_CONTAINER header bounds mismatch");
        }

        struct DecEntry {
            uint8_t kind = 0;
            uint32_t skel_gap = 0;
            uint32_t plain_off = 0;
            uint32_t plain_sz = 0;
            uint32_t resid_sz = 0;
            uint8_t png_flags = 0;
            uint8_t png_bpp = 0;
            uint8_t zlib_hdr[2] = {0, 0};
            uint32_t png_w = 0;
            uint32_t png_h = 0;
            std::vector<uint32_t> idat_chunk_lens;
            std::vector<uint8_t> png_filter_bytes;
        };

        size_t pos = 21u;
        auto need = [&](size_t n) {
            if (n > src_len - pos) {
                throw std::runtime_error("minbit: truncated PREFLATE_CONTAINER descriptor");
            }
        };

        std::vector<DecEntry> entries(nentries);
        for (uint32_t i = 0; i < nentries; ++i) {
            need(17u);
            auto& e = entries[i];
            e.kind = src[pos++];
            e.skel_gap = read_le32(src + pos); pos += 4u;
            e.plain_off = read_le32(src + pos); pos += 4u;
            e.plain_sz = read_le32(src + pos); pos += 4u;
            e.resid_sz = read_le32(src + pos); pos += 4u;
            if (e.kind == KIND_PNG_IDAT) {
                need(14u);
                e.png_flags = src[pos++];
                e.png_bpp = src[pos++];
                e.zlib_hdr[0] = src[pos++];
                e.zlib_hdr[1] = src[pos++];
                e.png_w = read_le32(src + pos); pos += 4u;
                e.png_h = read_le32(src + pos); pos += 4u;
                const uint16_t nchunks = read_le16(src + pos); pos += 2u;
                if (nchunks == 0u || nchunks > 8192u) {
                    throw std::runtime_error("minbit: invalid PNG IDAT chunk count");
                }
                need(static_cast<size_t>(nchunks) * 4u + 4u);
                e.idat_chunk_lens.resize(nchunks);
                for (uint16_t c = 0; c < nchunks; ++c) {
                    e.idat_chunk_lens[c] = read_le32(src + pos); pos += 4u;
                }
                const uint32_t fblen = read_le32(src + pos); pos += 4u;
                need(fblen);
                e.png_filter_bytes.assign(src + pos, src + pos + fblen);
                pos += fblen;
            } else if (e.kind != KIND_RAW_DEFLATE) {
                throw std::runtime_error("minbit: unknown PREFLATE_CONTAINER entry kind");
            }
        }

        const uint64_t body_total = static_cast<uint64_t>(skel_len) + resid_len + plain_len;
        if (pos + body_total != src_len) {
            throw std::runtime_error("minbit: PREFLATE_CONTAINER section length mismatch");
        }
        const uint8_t* skel_ptr = src + pos;
        const uint8_t* resid_ptr = skel_ptr + skel_len;
        const uint8_t* plain_ptr = resid_ptr + resid_len;

        out.clear();
        out.reserve(expected_raw_len);
        size_t skel_cur = 0;
        size_t resid_cur = 0;

        for (const auto& e : entries) {
            if (e.skel_gap > skel_len - skel_cur) {
                throw std::runtime_error("minbit: PREFLATE_CONTAINER skeleton overflow");
            }
            if (out.size() + e.skel_gap > expected_raw_len) {
                throw std::runtime_error("minbit: PREFLATE_CONTAINER output overflow");
            }
            out.insert(out.end(), skel_ptr + skel_cur, skel_ptr + skel_cur + e.skel_gap);
            skel_cur += e.skel_gap;

            if (e.plain_off > plain_len || e.plain_sz > plain_len - e.plain_off ||
                e.resid_sz > resid_len - resid_cur) {
                throw std::runtime_error("minbit: PREFLATE_CONTAINER entry slice out of bounds");
            }
            const uint8_t* ep = plain_ptr + e.plain_off;
            const uint8_t* er = resid_ptr + resid_cur;
            resid_cur += e.resid_sz;

            if (e.kind == KIND_RAW_DEFLATE) {
                std::vector<uint8_t> def_bytes;
                if (!PreflateEngine::reconstruct(ep, e.plain_sz, er, e.resid_sz, def_bytes)) {
                    throw std::runtime_error("minbit: Preflate DEFLATE reconstruction failed");
                }
                if (out.size() + def_bytes.size() > expected_raw_len) {
                    throw std::runtime_error("minbit: PREFLATE_CONTAINER output overflow");
                }
                out.insert(out.end(), def_bytes.begin(), def_bytes.end());
            } else {
                // Reconstruct PNG scanlines -> DEFLATE -> zlib -> exact IDAT chunks!
                std::vector<uint8_t> scanlines;
                const uint8_t* def_plain_ptr = ep;
                size_t def_plain_sz = e.plain_sz;
                if (e.png_flags & 1u) {
                    const size_t row_bytes = static_cast<size_t>(e.png_w) * e.png_bpp;
                    if (e.png_bpp == 0u || e.png_bpp > 4u || e.png_w > 16384u || e.png_h > 16384u ||
                        e.plain_sz != static_cast<size_t>(e.png_h) * row_bytes ||
                        e.png_filter_bytes.size() != e.png_h) {
                        throw std::runtime_error("minbit: corrupt PNG unfilter metadata");
                    }
                    std::vector<uint8_t> pixels(ep, ep + e.plain_sz);
                    if (e.png_flags & 2u) {
                        MediaTransform::transform_pixels_subgreen(
                            pixels.data(), e.png_w, e.png_h, e.png_bpp, row_bytes, false);
                    }
                    if (!png_refilter(pixels.data(), e.png_w, e.png_h, e.png_bpp,
                                      e.png_filter_bytes.data(), scanlines)) {
                        throw std::runtime_error("minbit: PNG refilter failed");
                    }
                    def_plain_ptr = scanlines.data();
                    def_plain_sz = scanlines.size();
                }

                std::vector<uint8_t> def_bytes;
                if (!PreflateEngine::reconstruct(def_plain_ptr, def_plain_sz, er, e.resid_sz, def_bytes)) {
                    throw std::runtime_error("minbit: Preflate PNG DEFLATE reconstruction failed");
                }

                // Wrap with 2-byte zlib header + 4-byte BE Adler-32
                std::vector<uint8_t> zstream;
                zstream.reserve(2u + def_bytes.size() + 4u);
                zstream.push_back(e.zlib_hdr[0]);
                zstream.push_back(e.zlib_hdr[1]);
                zstream.insert(zstream.end(), def_bytes.begin(), def_bytes.end());
                const uint32_t adl = deflate_detail::adler32(def_plain_ptr, def_plain_sz);
                zstream.push_back(static_cast<uint8_t>((adl >> 24) & 0xFFu));
                zstream.push_back(static_cast<uint8_t>((adl >> 16) & 0xFFu));
                zstream.push_back(static_cast<uint8_t>((adl >> 8) & 0xFFu));
                zstream.push_back(static_cast<uint8_t>(adl & 0xFFu));

                // Split back into exact original IDAT chunks with exact IEEE CRC-32s!
                size_t zpos = 0;
                for (uint32_t cl : e.idat_chunk_lens) {
                    if (cl > zstream.size() - zpos) {
                        throw std::runtime_error("minbit: PNG IDAT chunk split overflow");
                    }
                    if (out.size() + 12u + cl > expected_raw_len) {
                        throw std::runtime_error("minbit: PREFLATE_CONTAINER PNG output overflow");
                    }
                    const size_t chunk_start = out.size();
                    out.push_back(static_cast<uint8_t>((cl >> 24) & 0xFFu));
                    out.push_back(static_cast<uint8_t>((cl >> 16) & 0xFFu));
                    out.push_back(static_cast<uint8_t>((cl >> 8) & 0xFFu));
                    out.push_back(static_cast<uint8_t>(cl & 0xFFu));
                    out.insert(out.end(), {'I', 'D', 'A', 'T'});
                    out.insert(out.end(), zstream.data() + zpos, zstream.data() + zpos + cl);
                    const uint32_t ccrc = crc32(out.data() + chunk_start + 4u, 4u + cl);
                    out.push_back(static_cast<uint8_t>((ccrc >> 24) & 0xFFu));
                    out.push_back(static_cast<uint8_t>((ccrc >> 16) & 0xFFu));
                    out.push_back(static_cast<uint8_t>((ccrc >> 8) & 0xFFu));
                    out.push_back(static_cast<uint8_t>(ccrc & 0xFFu));
                    zpos += cl;
                }
                if (zpos != zstream.size()) {
                    throw std::runtime_error("minbit: PNG IDAT chunk total length mismatch");
                }
            }
        }

        const size_t rem_skel = skel_len - skel_cur;
        if (out.size() + rem_skel != expected_raw_len) {
            throw std::runtime_error("minbit: PREFLATE_CONTAINER restored length mismatch");
        }
        out.insert(out.end(), skel_ptr + skel_cur, skel_ptr + skel_len);
    }

private:
    static inline uint16_t read_le16(const uint8_t* p) noexcept {
        return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    }
    static inline uint32_t read_le32(const uint8_t* p) noexcept {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    }
    static inline uint32_t read_be32(const uint8_t* p) noexcept {
        return (static_cast<uint32_t>(p[0]) << 24) |
               (static_cast<uint32_t>(p[1]) << 16) |
               (static_cast<uint32_t>(p[2]) << 8) |
               static_cast<uint32_t>(p[3]);
    }

    static std::string extract_zip_ext(const uint8_t* fn, size_t fnlen) {
        size_t dot = fnlen;
        for (size_t i = fnlen; i > 0; --i) {
            const uint8_t c = fn[i - 1u];
            if (c == '/' || c == '\\') break;
            if (c == '.') { dot = i - 1u; break; }
        }
        if (dot >= fnlen || fnlen - dot > 12u) return "none";
        std::string ext;
        for (size_t i = dot + 1u; i < fnlen; ++i) {
            uint8_t c = fn[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<uint8_t>(c + 32u);
            ext.push_back(static_cast<char>(c));
        }
        return ext.empty() ? "none" : ext;
    }

    static inline uint8_t png_bpp_from_color(uint8_t color_type) noexcept {
        switch (color_type) {
            case 0u: return 1u;  // Grayscale
            case 2u: return 3u;  // RGB
            case 4u: return 2u;  // Grayscale + Alpha
            case 6u: return 4u;  // RGBA
            default: return 0u;  // Indexed palette (skip unfiltering)
        }
    }

    static inline uint8_t paeth_predictor(int a, int b, int c) noexcept {
        const int p = a + b - c;
        const int pa = std::abs(p - a);
        const int pb = std::abs(p - b);
        const int pc = std::abs(p - c);
        if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
        if (pb <= pc) return static_cast<uint8_t>(b);
        return static_cast<uint8_t>(c);
    }

    // Undo PNG scanline filters (0=None, 1=Sub, 2=Up, 3=Average, 4=Paeth).
    static bool png_unfilter(const uint8_t* scanlines, uint32_t w, uint32_t h, uint8_t bpp,
                             std::vector<uint8_t>& pixels_out,
                             std::vector<uint8_t>& fbytes_out) {
        const size_t row_bytes = static_cast<size_t>(w) * bpp;
        pixels_out.resize(static_cast<size_t>(h) * row_bytes);
        fbytes_out.resize(h);

        for (uint32_t y = 0; y < h; ++y) {
            const uint8_t* src_row = scanlines + static_cast<size_t>(y) * (1u + row_bytes);
            const uint8_t f = src_row[0];
            if (f > 4u) return false;
            fbytes_out[y] = f;
            const uint8_t* in = src_row + 1u;
            uint8_t* cur = pixels_out.data() + static_cast<size_t>(y) * row_bytes;
            const uint8_t* prev = (y > 0) ? (cur - row_bytes) : nullptr;

            for (size_t x = 0; x < row_bytes; ++x) {
                const int a = (x >= bpp) ? cur[x - bpp] : 0;
                const int b = prev ? prev[x] : 0;
                const int c = (prev && x >= bpp) ? prev[x - bpp] : 0;
                uint8_t pred = 0;
                if (f == 1u) pred = static_cast<uint8_t>(a);
                else if (f == 2u) pred = static_cast<uint8_t>(b);
                else if (f == 3u) pred = static_cast<uint8_t>((a + b) >> 1);
                else if (f == 4u) pred = paeth_predictor(a, b, c);
                cur[x] = static_cast<uint8_t>(in[x] + pred);
            }
        }
        return true;
    }

    // Re-apply exact PNG scanline filters using stored `fbytes`.
    static bool png_refilter(const uint8_t* pixels, uint32_t w, uint32_t h, uint8_t bpp,
                             const uint8_t* fbytes, std::vector<uint8_t>& scanlines_out) {
        const size_t row_bytes = static_cast<size_t>(w) * bpp;
        scanlines_out.resize(static_cast<size_t>(h) * (1u + row_bytes));

        for (uint32_t y = 0; y < h; ++y) {
            const uint8_t f = fbytes[y];
            if (f > 4u) return false;
            uint8_t* dst_row = scanlines_out.data() + static_cast<size_t>(y) * (1u + row_bytes);
            dst_row[0] = f;
            uint8_t* out = dst_row + 1u;
            const uint8_t* cur = pixels + static_cast<size_t>(y) * row_bytes;
            const uint8_t* prev = (y > 0) ? (cur - row_bytes) : nullptr;

            for (size_t x = 0; x < row_bytes; ++x) {
                const int a = (x >= bpp) ? cur[x - bpp] : 0;
                const int b = prev ? prev[x] : 0;
                const int c = (prev && x >= bpp) ? prev[x - bpp] : 0;
                uint8_t pred = 0;
                if (f == 1u) pred = static_cast<uint8_t>(a);
                else if (f == 2u) pred = static_cast<uint8_t>(b);
                else if (f == 3u) pred = static_cast<uint8_t>((a + b) >> 1);
                else if (f == 4u) pred = paeth_predictor(a, b, c);
                out[x] = static_cast<uint8_t>(cur[x] - pred);
            }
        }
        return true;
    }
};

}  // namespace minbit
