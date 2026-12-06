# MinBit `.mbit` Bitstream Format Specification (Version 3)

**Status**: Frozen for v3.0.0+.  
**Backward Compatibility Guarantee**: Future MinBit releases (`3.x`) will always decode valid `.mbit` v3 (and legacy v1/v2) streams bit-for-bit identically.

All multi-byte integer fields in `.mbit` are stored in **little-endian** byte order.

---

## 1. High-Level Stream Layout

A `.mbit` v3 stream consists of a fixed **12-byte Stream Header**, followed by **zero or more independent Data Blocks**, terminated by a fixed **21-byte Stream Footer**:

```text
+-----------------------+
| Stream Header (12 B)  |
+-----------------------+
| Data Block 0          |
| Data Block 1          |
| ...                   |
| Data Block N-1        |
+-----------------------+
| Stream Footer (21 B)  |
+-----------------------+
```

Empty inputs (`0` bytes) encode as `0` Data Blocks (`12 + 21 = 33` bytes total).

Because each block is self-contained (with an independent predictor instance, arithmetic coder, BCJ transform flag, and CRC-32), encoders and decoders execute in **bounded RAM** for arbitrarily large streams (`stdin`/`stdout` pipes, multi-GB archives) and parallelize cleanly across CPU cores with **100% deterministic output**.

---

## 2. Stream Header (12 Bytes)

| Offset | Size | Field | Description |
|---:|---:|---|---|
| `0` | 4 B | `magic` | ASCII literal `"MBIT"` (`0x4D, 0x42, 0x49, 0x54`) |
| `4` | 1 B | `version` | Format version: `3` (`1` and `2` accepted by legacy decoder) |
| `5` | 1 B | `flags` | Bits `[2:0]`: compression level `0..4` (`4` added in v3.1.0). Bits `[7:3]`: reserved, MUST be `0`. |
| `6` | 4 B | `max_block_size` | Upper bound (in bytes) on `raw_size` of every block in this stream. MUST satisfy `1 <= max_block_size <= 67,108,864` (`64 MiB`). |
| `10` | 2 B | `header_crc16` | CRC-16/CCITT-FALSE (polynomial `0x1021`, init `0xFFFF`, unreflected, final XOR `0x0000`) over bytes `0..9`. |

### Decoder Security Invariants (Header)
- Decoders MUST validate `magic`, `version`, `header_crc16`, reserved `flags == 0`, `level <= 4`, and `1 <= max_block_size <= 64 MiB` **before** allocating any block buffers.

---

## 3. Data Block Framing

Each block begins with a **1-byte flag field (`bflags`)**.  
If `bflags == 0x08` (`BLOCK_END_MARKER`), there are no more blocks and the remaining 20 bytes constitute the **Stream Footer** (Section 4).

Otherwise, `bflags` introduces a **13-byte Block Header** followed by `comp_size` payload bytes:

| Offset | Size | Field | Description |
|---:|---:|---|---|
| `0` | 1 B | `bflags` | Bit `0`: `is_raw` (`1` = uncompressed raw bytes, `0` = arithmetic-coded). Bits `[2:1]`: `transform_id` (`0` = `NONE`, `1` = `BCJ_ARM64`, `2` = `BCJ_X86`; `3` invalid). Bits `[7:3]`: reserved, MUST be `0`. If `is_raw == 1`, `transform_id` MUST be `0`. |
| `1` | 4 B | `raw_size` | Original uncompressed byte length of this block. MUST satisfy `1 <= raw_size <= max_block_size`. |
| `5` | 4 B | `comp_size` | Payload byte length immediately following the block header. If `is_raw == 1`: MUST equal `raw_size`. If `is_raw == 0`: MUST satisfy `4 <= comp_size <= max_block_size + 4096`. |
| `9` | 4 B | `block_crc32` | Standard IEEE 802.3 CRC-32 (polynomial `0xEDB88320`, init `0xFFFFFFFF`, final XOR `0xFFFFFFFF`) computed over the **original untransformed** `raw_size` bytes. |
| `13` | `comp_size` B | `payload` | Raw bytes (if `is_raw == 1`) or binary arithmetic-coded bitstream (if `is_raw == 0`). |

### Block Decoding Pipeline (`is_raw == 0`)
1. Initialize a fresh predictor for `level`:
   - `level == 0`: `FastPredictor` (32 features, 8 ContextMap contexts, 6 Direct, 4 Match, 2 ICM, 3 Linear, 1 Bias; 3 Stage-1 Mixers + 2 APMs).
   - `level == 1`: `Predictor` (`cmap_bits=17`, `match_buf_bits=21`, `match_hash_bits=16`).
   - `level == 2`: `Predictor` (`cmap_bits=19`, `match_buf_bits=23`, `match_hash_bits=18`).
   - `level == 3`: `Predictor` (`cmap_bits=21`, `match_buf_bits=25`, `match_hash_bits=20`, `icm_h3_bits=18`, `icm_h4_bits=19`).
   - `level == 4` *(v3.1.0 Ultra 64 MiB)*: `Predictor` (`cmap_bits=23`, `match_buf_bits=26`, `match_hash_bits=21`, `icm_h3_bits=21`, `icm_h4_bits=23`).
2. Decode `raw_size` bytes MSB-first (bits `7` down to `0`) using the 32-bit carryless binary arithmetic decoder (`p in [1..65535]`, `xmid = x1 + ((uint64_t)(x2 - x1) * p) >> 16`, `bit = (x <= xmid) ? 1 : 0`, renormalize while `((x1 ^ x2) & 0xFF000000) == 0`).
3. If `transform_id != NONE`, apply the exact inverse BCJ filter in-place (Section 5).
4. Compute IEEE CRC-32 over the restored bytes and verify equality with `block_crc32`. Any mismatch MUST fail decompression immediately.

---

## 4. Stream Footer (21 Bytes)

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
  3. `computed_xxh64 == stream_xxh64` (detects block reordering, swapping, deletion, or duplication across valid individually CRC-32-checked blocks!)
- If `max_output_bytes > 0` is configured, the decoder MUST reject any stream whose cumulative scheduled `raw_size` exceeds `max_output_bytes` **before** decompressing the offending block (anti-zip-bomb guarantee).
- In strict mode (default), any unread trailing bytes after the 21-byte footer MUST be rejected.

---

## 5. Strictly Bijective Executable Filters (BCJ)

Both filters operate in-place over `data[0..len)` and satisfy `inverse(forward(x)) == x` for **all** possible byte arrays `x`:

1. **`BCJ_ARM64` (`transform_id = 1`)**:
   - Visits 4-byte aligned little-endian words `i = 0, 4, 8, ...` (`i + 4 <= len`).
   - **`BL`** (`(inst & 0xFC000000) == 0x94000000`): transforms 26-bit immediate `imm = (imm ± (i >> 2)) & 0x03FFFFFF`.
   - **`ADRP`** (`(inst & 0x9F000000) == 0x90000000`): transforms 21-bit page immediate `imm = (imm ± (i >> 12)) & 0x1FFFFF`.
2. **`BCJ_X86` (`transform_id = 2`)**:
   - Scans `i = 0` while `i + 5 <= len`.
   - Whenever `data[i] == 0xE8 || data[i] == 0xE9`:
     - If `data[i + 4] == 0x00 || data[i + 4] == 0xFF`, transforms little-endian 24-bit `data[i+1..i+3]` by `lo24 = (lo24 ± (uint32_t)i) & 0x00FFFFFF`.
     - **Always** advances `i += 5` regardless of `data[i + 4]`, guaranteeing modified spans `[i+1..i+3]` are strictly disjoint from every visited trigger byte `data[j]` and sign byte `data[j+4]`.

---

## 6. Cross-Platform Bit-Exactness Contract

To guarantee bit-for-bit identical `.mbit` archives across **macOS (ARM64/x86-64)**, **Linux (GCC/Clang)**, and **Windows (MSVC/Clang/MinGW)**:
- All lookup-table initialization (`ProbTables`, `BitHistoryTable`, `LinearPredictorModel`) uses self-contained IEEE-754 polynomial `det_exp`, `det_log`, and `det_round` (never host `libm`).
- All runtime probability updates, NLMS filters, and mixer SGD updates use fixed-width integer arithmetic with identical rounding:
  $$\Delta w_i = \left\lfloor \frac{x_i \cdot \text{err}_2 + 16384}{32768} \right\rfloor$$
  which maps bit-identically onto ARM64 NEON `vqrdmulhq_s16`, x86-64 AVX2 `_mm256_mulhrs_epi16`, x86-64 SSSE3 `_mm_mulhrs_epi16`, and C++20 scalar arithmetic.
