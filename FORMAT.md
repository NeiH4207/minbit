# MinBit `.mbit` Bitstream Format Specification (Version 4 & Legacy v3/v2/v1)

**Status**: Frozen for v4.0.0+.  
**Backward Compatibility Guarantee**: MinBit v4.0.0+ natively decodes **all** valid `.mbit` v1, v2, v3, and v4 streams bit-for-bit identically, and supports emitting legacy `.mbit` v3 streams (`--format 3`) bit-exact with `v3.0.0`–`v3.5.0`.

All multi-byte integer fields in `.mbit` are stored in **little-endian** byte order.

---

## 1. High-Level Stream Layout (`.mbit` v4)

A `.mbit` v4 stream consists of a fixed **16-byte Stream Header**, followed by **zero or more independent Data Blocks**, terminated by a fixed **21-byte Core Stream Footer**, and optionally followed by a **Seek Extension + 16-byte `MBX4` Tail Locator** when `HEADER_FLAG_SEEK_TABLE` (`0x08`) is set:

```text
+-----------------------------------+
| Stream Header (16 B, v4)          |
+-----------------------------------+
| Data Block 0                      |
| Data Block 1                      |
| ...                               |
| Data Block N-1                    |
+-----------------------------------+
| Core Stream Footer (21 B)         |
+-----------------------------------+
| [Optional Seek Extension Payload] |  (only if header flags & 0x08)
| [Optional MBX4 Tail Locator 16 B] |  (only if header flags & 0x08)
+-----------------------------------+
```

Empty inputs (`0` bytes) without a seek table encode as `0` Data Blocks (`16 + 21 = 37` bytes total in v4; `12 + 21 = 33` bytes total in v3).

Because every Data Block is self-contained (independent predictor state, arithmetic coder, chained bijective pre-transforms, and per-block CRC-32), encoders and decoders execute in **bounded RAM** for arbitrarily large streams (`stdin`/`stdout` pipes, multi-GB archives), parallelize cleanly across CPU cores with **100% deterministic output**, and support **O(1) random-access single-file extraction** when the v4 Seek Table & Embedded TAR Index are present.

---

## 2. Stream Header

### 2.1 Version 4 Stream Header (16 Bytes)

| Offset | Size | Field | Description |
|---:|---:|---|---|
| `0` | 4 B | `magic` | ASCII literal `"MBIT"` (`0x4D, 0x42, 0x49, 0x54`) |
| `4` | 1 B | `version` | Format version: `4` (`1`, `2`, and `3` accepted by decoder) |
| `5` | 1 B | `flags` | Bits `[2:0]`: compression level `0..4`. Bit `3` (`0x08`): `HEADER_FLAG_SEEK_TABLE` (Seek Extension + `MBX4` Tail Locator follow Core Footer). Bit `4` (`0x10`): `HEADER_FLAG_TAR_INDEX` (Seek Extension embeds TAR directory index; requires bit `3` set). Bits `[7:5]` (`0xE0`): reserved, MUST be `0`. |
| `6` | 4 B | `max_block_size` | Upper bound (in bytes) on `raw_size` of every block in this stream. MUST satisfy `1 <= max_block_size <= 67,108,864` (`64 MiB`). |
| `10` | 4 B | `max_coded_size` | Upper bound (in bytes) on transformed `coded_size` fed into the arithmetic coder per block. MUST satisfy `1 <= max_coded_size <= 134,217,728` (`128 MiB`). |
| `14` | 2 B | `header_crc16` | CRC-16/CCITT-FALSE (polynomial `0x1021`, init `0xFFFF`, unreflected, final XOR `0x0000`) over bytes `0..13`. |

### 2.2 Version 3 Legacy Stream Header (12 Bytes, `--format 3`)

| Offset | Size | Field | Description |
|---:|---:|---|---|
| `0` | 4 B | `magic` | `"MBIT"` |
| `4` | 1 B | `version` | `3` |
| `5` | 1 B | `flags` | Bits `[2:0]`: level `0..4`. Bits `[7:3]`: reserved, MUST be `0`. |
| `6` | 4 B | `max_block_size` | `1 <= max_block_size <= 64 MiB` (`max_coded_size == max_block_size`). |
| `10` | 2 B | `header_crc16` | CRC-16/CCITT-FALSE over bytes `0..9`. |

### Decoder Security Invariants (Header)
- Decoders MUST validate `magic`, `version`, `header_crc16`, reserved `flags == 0`, `(flags & 0x10) => (flags & 0x08)`, `level <= 4`, `1 <= max_block_size <= 64 MiB`, and `1 <= max_coded_size <= 128 MiB` **before** allocating any block buffers.

---

## 3. Data Block Framing

Each block begins with a **1-byte flag field (`bflags`)**.  
If `bflags == 0x08` (`BLOCK_END_MARKER`), there are no more blocks and the remaining 20 bytes constitute the **Core Stream Footer** (Section 4).

### 3.1 Version 4 Block Header

- **`bflags`**:
  - Bit `0` (`0x01`): `is_raw` (`1` = uncompressed raw bytes stored verbatim, `0` = arithmetic-coded).
  - Bit `1` (`0x02`): `has_transforms` (`1` = block uses a variable-length v4 transform chain; MUST be `0` when `is_raw == 1`).
  - Bits `[7:2]` (`0xFC`): reserved, MUST be `0`.

When `has_transforms == 0` (**13-byte Block Header**, identical footprint to v3):

| Offset | Size | Field | Description |
|---:|---:|---|---|
| `0` | 1 B | `bflags` | `0x00` (compressed) or `0x01` (raw) |
| `1` | 4 B | `raw_size` | Original uncompressed byte length (`1 <= raw_size <= max_block_size`); `coded_size = raw_size`. |
| `5` | 4 B | `comp_size` | Payload byte length (`== raw_size` if raw; else `4 <= comp_size <= max_coded_size + 4096`). |
| `9` | 4 B | `block_crc32` | IEEE 802.3 CRC-32 over the **original untransformed** `raw_size` bytes. |
| `13` | `comp_size` B | `payload` | Raw bytes or arithmetic-coded bitstream. |

When `has_transforms == 1` (**`18 + 2 * num_steps`-byte Block Header**):

| Offset | Size | Field | Description |
|---:|---:|---|---|
| `0` | 1 B | `bflags` | `0x02` |
| `1` | 4 B | `raw_size` | Original uncompressed byte length (`1 <= raw_size <= max_block_size`). |
| `5` | 4 B | `coded_size` | Transformed byte length fed to the Context-Mixing coder (`1 <= coded_size <= max_coded_size`). |
| `9` | 4 B | `comp_size` | Payload byte length (`4 <= comp_size <= max_coded_size + 4096`). |
| `13` | 4 B | `block_crc32` | IEEE 802.3 CRC-32 over the **original untransformed** `raw_size` bytes. |
| `17` | 1 B | `num_steps` | Number of chained forward transforms (`1 <= num_steps <= 4`). |
| `18` | `2 * num_steps` B | `steps[]` | Array of `(transform_id: u8, step_flags: u8)` pairs applied forward in order `0..num_steps-1` and inverted in reverse order `num_steps-1..0`. |
| `18 + 2*N` | `comp_size` B | `payload` | Arithmetic-coded bitstream of the `coded_size` transformed bytes. |

### 3.2 Block Decoding Pipeline (`is_raw == 0`)
1. Initialize (or `reset()`) the predictor for `level`:
   - `level == 0`: `FastPredictor` (32 features, 8 ContextMap contexts, 6 Direct, 4 Match, 2 ICM, 3 Linear, 1 Bias; 3 Stage-1 Mixers + 2 APMs).
   - `level == 1`: `Predictor` (`cmap_bits=17`, `match_buf_bits=21`, `match_hash_bits=16`).
   - `level == 2`: `Predictor` (`cmap_bits=19`, `match_buf_bits=23`, `match_hash_bits=18`).
   - `level == 3`: `Predictor` (`cmap_bits=21`, `match_buf_bits=25`, `match_hash_bits=20`, `icm_h3_bits=18`, `icm_h4_bits=19`).
   - `level == 4`: `Predictor` (`cmap_bits=23`, `match_buf_bits=26`, `match_hash_bits=21`, `icm_h3_bits=21`, `icm_h4_bits=23`).
2. Decode `coded_size` bytes MSB-first (bits `7` down to `0`) using the 32-bit carryless binary arithmetic decoder (`p in [1..65535]`, `xmid = x1 + ((uint64_t)(x2 - x1) * p) >> 16`, `bit = (x <= xmid) ? 1 : 0`, renormalize while `((x1 ^ x2) & 0xFF000000) == 0`, with `MAX_EOF_OVERRUN = 64` anti-CPU-bomb guard).
3. If `has_transforms == 1`, apply the exact inverse transforms in **reverse chain order** (`num_steps - 1` down to `0`), enforcing `max_coded_size` / `raw_size` bounds at every step.
4. Verify final restored length `== raw_size` and IEEE CRC-32 `== block_crc32`. Any mismatch MUST fail decompression immediately.

---

## 4. Core Stream Footer (21 Bytes)

| Offset | Size | Field | Description |
|---:|---:|---|---|
| `0` | 1 B | `end_marker` | Constant `0x08` (`BLOCK_END_MARKER`) |
| `1` | 8 B | `total_raw_bytes` | Exact sum of `raw_size` across all blocks (`0` for empty stream) |
| `9` | 8 B | `stream_xxh64` | Official **XXH64** (seed `0`) computed continuously over the entire original uncompressed byte stream across all blocks in order |
| `17` | 4 B | `total_blocks` | Exact number of data blocks preceding the footer |

### Decoder Security Invariants (Footer & Stream)
- After all blocks are emitted in sequence order, the decoder MUST verify:
  1. `emitted_raw_bytes == total_raw_bytes`
  2. `emitted_blocks == total_blocks`
  3. `computed_xxh64 == stream_xxh64` (detects block reordering, swapping, deletion, or duplication across valid CRC-32-checked blocks!)
- If `max_output_bytes > 0` is configured, the decoder MUST reject any stream whose cumulative scheduled `raw_size` exceeds `max_output_bytes` **before** decompressing the offending block.
- When `HEADER_FLAG_SEEK_TABLE` is set, streaming decoders read and authenticate the Seek Extension + `MBX4` Tail Locator sequentially (zero seeks required, 100% pipe-safe).
- In strict mode (default), any unread trailing bytes after the Core Footer (or after the `MBX4` Tail Locator when seekable) MUST be rejected.

---

## 5. `.mbit` v4 Seek Table & Embedded TAR Index (`MBX4`)

Present when `HEADER_FLAG_SEEK_TABLE` (`0x08`) is set in the v4 Stream Header. Appended immediately after the 21-byte Core Stream Footer:

### 5.1 Seek Extension Payload (`ext_len` bytes, `6 <= ext_len <= 64 MiB`)

| Field | Size | Description |
|---|---:|---|
| `ext_version` | 1 B | Constant `1` |
| `ext_flags` | 1 B | Bit `0`: `1` iff `HEADER_FLAG_TAR_INDEX` is set; bits `[7:1]` MUST be `0` |
| `num_blocks` | 4 B | MUST equal `total_blocks` from Core Stream Footer |
| `blocks[num_blocks]` | `12 * num_blocks` B | Each entry: `comp_offset` (`u64 LE`, strictly increasing byte offset of block's `bflags` in file) + `raw_size` (`u32 LE`, sum MUST equal `total_raw_bytes`) |
| `num_tar_entries` *(if `ext_flags & 1`)* | 4 B | Entry count (`<= 1,000,000`) |
| `tar_entries[num_tar_entries]` *(if `ext_flags & 1`)* | variable | Per entry: `typeflag` (`u8`: `'0'` file, `'5'` dir, `'2'` symlink), `mode` (`u32 LE`), `data_raw_offset` (`u64 LE`: exact byte offset of file payload in uncompressed TAR stream), `file_size` (`u64 LE`), `path_len` (`u16 LE`), `link_len` (`u16 LE`), `path` (`path_len` UTF-8 bytes), `link_target` (`link_len` UTF-8 bytes) |

### 5.2 Tail Locator (16 Bytes — Always Final 16 Bytes of File)

| Offset (from end) | Size | Field | Description |
|---:|---:|---|---|
| `-16` | 8 B | `ext_len` | Exact byte length of Seek Extension Payload |
| `-8` | 4 B | `ext_crc32` | IEEE 802.3 CRC-32 over the Seek Extension Payload bytes |
| `-4` | 4 B | `tail_magic` | ASCII literal `"MBX4"` (`0x4D, 0x42, 0x58, 0x34`) |

This enables **< 1 ms** `minbit ls` directory listing (`O(1)` file seeks) and **random-access partial extraction** (`minbit x <archive.tar.mbit> <member>`) that seeks directly to and decodes **only** the blocks overlapping `[data_raw_offset, data_raw_offset + file_size)` while still enforcing per-block CRC-32 integrity.

---

## 6. Bijective v4 Pre-Transforms (`TransformId`)

All v4 transforms are strictly bijective (`inverse(forward(x)) == x`) and may be chained up to 4 steps per block (e.g. `PREFLATE_CONTAINER -> WRT_LITE`):

| ID | Name | Scope & Algorithm |
|---:|---|---|
| `0` | `NONE` | Raw identity (no pre-transform). |
| `1` | `BCJ_ARM64` | In-place bijective ARM64 `BL` (26-bit) + `ADRP` (21-bit) relative-to-absolute address filter. |
| `2` | `BCJ_X86` | In-place bijective x86/x86-64 `CALL`/`JMP` (`0xE8`/`0xE9` + `0x00`/`0xFF` sign) filter with fixed 5-byte stride. |
| `3` | `BCJ_RISCV` | In-place bijective RISC-V `JAL` (`0x6F`, 20-bit J-type immediate) filter on 2-byte aligned instructions. |
| `4` | `WRT_LITE` | Dynamic per-block ASCII-safe high-byte (`0x80..0xFF`) Zipf-tiered Word Replacement Transform with majority-case dictionary, front-coded lexicon, and `0x80..0xFC` trailing bytes preserving ASCII word/tag boundaries (`' '`, `'\n'`, `'<'`, `'>'`). |
| `5` | `COLOR_YCOCG` | In-place modulo-256 `SubGreen` RGB decorrelation (`R' = (R - G) & 0xFF`, `B' = (B - G) & 0xFF`) for 24/32-bit uncompressed BMP and P6 PPM imagery. |
| `6` | `AUDIO_MIDSIDE` | In-place modulo-$2^{16}$ lifting Mid/Side channel decorrelation for 16-bit LE Stereo PCM WAV audio (`D = (L - R) & 0xFFFF`, `M = (R + (int16_t)D / 2)` — exact bijective for all $2^{32}$ sample pairs). |
| `7` | `PREFLATE_CONTAINER` | Zero-dependency RFC 1951 bit-exact DEFLATE Preflate + container recompression for **PNG** (multi-IDAT concatenation, zlib unwrap, scanline unfilter `None/Sub/Up/Average/Paeth` + `SubGreen`), **ZIP / DOCX / XLSX / PPTX / JAR / APK / WHL** (incl. Data Descriptors & solid extension grouping), **GZIP**, and **Zlib / PDF `/FlateDecode`**. Enforces a mandatory **Verify-Before-Commit (`memcmp`)** gate guaranteeing 100% bit-exact container reconstruction. |

---

## 7. Cross-Platform Bit-Exactness Contract (6-Way Verified)

To guarantee bit-for-bit identical `.mbit` archives across **macOS (ARM64 NEON / x86-64)**, **Linux (GCC/Clang x86-64 AVX2/SSSE3/SSE2/ARM64)**, **Windows (MSVC AVX2/SSE2)**, **WebAssembly (`wasm32` + SIMD128)**, and **Portable Scalar C++20**:
- All lookup-table initialization (`ProbTables`, `BitHistoryTable`, `LinearPredictorModel`) uses self-contained IEEE-754 polynomial `det_exp`, `det_log`, and `det_round` (never host `libm`).
- All runtime probability updates, NLMS filters, and mixer SGD updates use fixed-width integer arithmetic with identical rounding:
  $$\Delta w_i = \left\lfloor \frac{x_i \cdot \text{err}_2 + 16384}{32768} \right\rfloor$$
  which maps bit-identically onto ARM64 NEON `vqrdmulhq_s16`, x86-64 AVX2 `_mm256_mulhrs_epi16`, x86-64 SSSE3 `_mm_mulhrs_epi16`, WebAssembly SIMD128 `wasm_i16x8_q15mulr_sat` (`i16x8.q15mulr_sat_s`), and C++20 scalar arithmetic.
