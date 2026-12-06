#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace minbit {

enum class TransformId : uint8_t {
    NONE = 0,
    BCJ_ARM64 = 1,
    BCJ_X86 = 2,
    BCJ_RISCV = 3,
    WRT_LITE = 4,
    COLOR_YCOCG = 5,
    AUDIO_MIDSIDE = 6,
    PREFLATE_CONTAINER = 7,
};

// Strictly bijective (100% lossless for any byte array) executable branch filters.
class BcjTransform {
public:
    // Automatically detect whether the input stream is an ARM64 or x86 executable binary.
    static TransformId detect(const uint8_t* data, size_t len) noexcept {
        if (len < 64) return TransformId::NONE;

        // 1. Check standard executable magic headers (Mach-O, ELF, PE)
        uint32_t m0 = read_le32(data);
        // Mach-O 64-bit little-endian (MH_MAGIC_64 = 0xFEEDFACF)
        if (m0 == 0xFEEDFACFu && len >= 16) {
            uint32_t cputype = read_le32(data + 4);
            if (cputype == 0x0100000Cu) return TransformId::BCJ_ARM64;  // CPU_TYPE_ARM64
            if (cputype == 0x01000007u) return TransformId::BCJ_X86;    // CPU_TYPE_X86_64
        }
        // Mach-O Fat Universal binary (0xBEBAFECA in LE) — check if arm64 slice dominates
        if (m0 == 0xBEBAFECAu && len >= 32) {
            // Fall through to opcode density scan below
        }
        // ELF header (\x7FELF)
        if (data[0] == 0x7Fu && data[1] == 'E' && data[2] == 'L' && data[3] == 'F' && len >= 20) {
            uint16_t e_machine = static_cast<uint16_t>(data[18] | (data[19] << 8));
            if (e_machine == 183u) return TransformId::BCJ_ARM64;  // EM_AARCH64
            if (e_machine == 3u || e_machine == 62u) return TransformId::BCJ_X86;
            if (e_machine == 243u) return TransformId::BCJ_RISCV;  // EM_RISCV
        }
        // PE / DOS MZ header
        if (data[0] == 'M' && data[1] == 'Z' && len >= 64) {
            uint32_t pe_off = read_le32(data + 60);
            if (pe_off + 6 <= len && data[pe_off] == 'P' && data[pe_off + 1] == 'E' &&
                data[pe_off + 2] == 0 && data[pe_off + 3] == 0) {
                uint16_t machine = static_cast<uint16_t>(data[pe_off + 4] | (data[pe_off + 5] << 8));
                if (machine == 0xAA64u) return TransformId::BCJ_ARM64;
                if (machine == 0x014Cu || machine == 0x8664u) return TransformId::BCJ_X86;
            }
        }

        // 2. Fallback heuristic scan (handles raw code blobs, archives containing code, fat binaries)
        const size_t scan_len = (len < 262144u) ? len : 262144u;
        size_t arm64_hits = 0;
        size_t arm64_rets = 0;
        for (size_t i = 0; i + 4 <= scan_len; i += 4) {
            uint32_t inst = read_le32(data + i);
            if ((inst & 0xFC000000u) == 0x94000000u || (inst & 0x9F000000u) == 0x90000000u) {
                ++arm64_hits;
            }
            if (inst == 0xD65F03C0u) {  // ARM64 RET
                ++arm64_rets;
            }
        }
        if (arm64_rets >= 8 && arm64_hits * 40u >= (scan_len / 4u)) {
            return TransformId::BCJ_ARM64;
        }

        return TransformId::NONE;
    }

    // Apply forward transform in-place.
    static void forward(TransformId id, uint8_t* data, size_t len) noexcept {
        if (id == TransformId::BCJ_ARM64) {
            transform_arm64(data, len, true);
        } else if (id == TransformId::BCJ_X86) {
            transform_x86(data, len, true);
        } else if (id == TransformId::BCJ_RISCV) {
            transform_riscv(data, len, true);
        }
    }

    // Apply exact inverse transform in-place.
    static void inverse(TransformId id, uint8_t* data, size_t len) noexcept {
        if (id == TransformId::BCJ_ARM64) {
            transform_arm64(data, len, false);
        } else if (id == TransformId::BCJ_X86) {
            transform_x86(data, len, false);
        } else if (id == TransformId::BCJ_RISCV) {
            transform_riscv(data, len, false);
        }
    }

private:
    static inline uint32_t read_le32(const uint8_t* p) noexcept {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    }

    static inline void write_le32(uint8_t* p, uint32_t v) noexcept {
        p[0] = static_cast<uint8_t>(v & 0xFFu);
        p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    }

    // Strictly bijective ARM64 BL + ADRP relative-to-absolute converter.
    static void transform_arm64(uint8_t* data, size_t len, bool is_encode) noexcept {
        for (size_t i = 0; i + 4 <= len; i += 4) {
            uint32_t inst = read_le32(data + i);
            const uint32_t pc = static_cast<uint32_t>(i);

            // BL (opcode bits [31:26] == 100101): 26-bit signed word offset
            if ((inst & 0xFC000000u) == 0x94000000u) {
                uint32_t imm = inst & 0x03FFFFFFu;
                uint32_t delta = pc >> 2;
                imm = is_encode ? ((imm + delta) & 0x03FFFFFFu)
                                : ((imm - delta) & 0x03FFFFFFu);
                inst = 0x94000000u | imm;
                write_le32(data + i, inst);
            }
            // ADRP (bit 31 == 1, bits [28:24] == 10000): 21-bit signed page offset
            else if ((inst & 0x9F000000u) == 0x90000000u) {
                uint32_t imm = ((inst >> 29) & 3u) | (((inst >> 5) & 0x7FFFFu) << 2);
                uint32_t delta = pc >> 12;
                imm = is_encode ? ((imm + delta) & 0x1FFFFFu)
                                : ((imm - delta) & 0x1FFFFFu);
                inst = (inst & 0x9F00001Fu) | ((imm & 3u) << 29) | ((imm >> 2) << 5);
                write_le32(data + i, inst);
            }
        }
    }

    // Strictly bijective x86 CALL (0xE8) / JMP (0xE9) 24-bit relative-to-absolute converter.
    //
    // Bijectivity invariant:
    //   Whenever data[i] is 0xE8 or 0xE9, we ALWAYS advance i += 5 regardless of whether
    //   data[i + 4] is 0x00/0xFF. Because modified bytes [i+1..i+3] are strictly inside the
    //   skipped 5-byte window and never overlap any visited trigger byte data[j] or sign byte
    //   data[j+4], encode and decode visit the exact same positions i_0 < i_1 < ... < i_m with
    //   identical data[i_k] and data[i_k + 4], guaranteeing inverse(forward(x)) == x for ALL x.
    static void transform_x86(uint8_t* data, size_t len, bool is_encode) noexcept {
        size_t i = 0;
        while (i + 5 <= len) {
            if (data[i] == 0xE8u || data[i] == 0xE9u) {
                if (data[i + 4] == 0x00u || data[i + 4] == 0xFFu) {
                    uint32_t lo24 = static_cast<uint32_t>(data[i + 1]) |
                                    (static_cast<uint32_t>(data[i + 2]) << 8) |
                                    (static_cast<uint32_t>(data[i + 3]) << 16);
                    uint32_t delta = static_cast<uint32_t>(i);
                    lo24 = is_encode ? ((lo24 + delta) & 0x00FFFFFFu)
                                     : ((lo24 - delta) & 0x00FFFFFFu);
                    data[i + 1] = static_cast<uint8_t>(lo24 & 0xFFu);
                    data[i + 2] = static_cast<uint8_t>((lo24 >> 8) & 0xFFu);
                    data[i + 3] = static_cast<uint8_t>((lo24 >> 16) & 0xFFu);
                }
                i += 5;
            } else {
                ++i;
            }
        }
    }

    // Strictly bijective RISC-V 32-bit JAL (opcode 0x6F) relative-to-absolute converter.
    // Modifies only bits [31:12] of 4-byte aligned instructions whose bits [6:0] == 0x6F.
    static void transform_riscv(uint8_t* data, size_t len, bool is_encode) noexcept {
        for (size_t i = 0; i + 4 <= len; i += 4) {
            uint32_t inst = read_le32(data + i);
            if ((inst & 0x7Fu) == 0x6Fu) {
                uint32_t imm20 = ((inst >> 21) & 0x3FFu) |
                                 (((inst >> 20) & 0x1u) << 10) |
                                 (((inst >> 12) & 0xFFu) << 11) |
                                 (((inst >> 31) & 0x1u) << 19);
                const uint32_t delta = static_cast<uint32_t>(i >> 1) & 0xFFFFFu;
                imm20 = is_encode ? ((imm20 + delta) & 0xFFFFFu)
                                  : ((imm20 - delta) & 0xFFFFFu);
                uint32_t enc = (inst & 0x00000FFFu) |
                               ((imm20 & 0x3FFu) << 21) |
                               (((imm20 >> 10) & 0x1u) << 20) |
                               (((imm20 >> 11) & 0xFFu) << 12) |
                               (((imm20 >> 19) & 0x1u) << 31);
                write_le32(data + i, enc);
            }
        }
    }
};

}  // namespace minbit
