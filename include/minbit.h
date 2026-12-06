#ifndef MINBIT_H
#define MINBIT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * MinBit Public C11 API (Format v4, backward-compatible with v1/v2/v3)
 * ============================================================================
 * Zero-dependency, cross-platform (macOS, Linux, Windows, WebAssembly) lossless
 * compression library with bit-for-bit identical archives across ARM64 NEON,
 * x86-64 AVX2, SSSE3, SSE2, WebAssembly SIMD128, and scalar backends.
 *
 * Thread safety:
 *   - All functions are reentrant and safe to call concurrently from multiple
 *     threads on independent inputs/outputs.
 *   - minbit_last_error() returns a thread-local null-terminated error string
 *     describing the most recent error on the calling thread.
 * ============================================================================
 */

#define MINBIT_VERSION_MAJOR 4
#define MINBIT_VERSION_MINOR 0
#define MINBIT_VERSION_PATCH 1

#define MINBIT_FORMAT_VERSION 4u
#define MINBIT_MAX_LEVEL 4
#define MINBIT_MIN_BLOCK_SIZE (32u * 1024u)
#define MINBIT_MAX_BLOCK_SIZE (64u * 1024u * 1024u)

#if defined(_WIN32) || defined(__CYGWIN__)
  #if defined(MINBIT_BUILDING_SHARED)
    #define MINBIT_API __declspec(dllexport)
  #elif defined(MINBIT_USE_SHARED)
    #define MINBIT_API __declspec(dllimport)
  #else
    #define MINBIT_API
  #endif
#elif defined(__GNUC__) && __GNUC__ >= 4
  #define MINBIT_API __attribute__((visibility("default")))
#else
  #define MINBIT_API
#endif

typedef enum minbit_status {
    MINBIT_OK                   =  0,
    MINBIT_ERR_INVALID_ARG      = -1,
    MINBIT_ERR_BUFFER_TOO_SMALL = -2,
    MINBIT_ERR_CORRUPT_DATA     = -3,
    MINBIT_ERR_OUTPUT_LIMIT     = -4,
    MINBIT_ERR_IO               = -5,
    MINBIT_ERR_OUT_OF_MEMORY    = -6,
    MINBIT_ERR_INTERNAL         = -7
} minbit_status_t;

typedef enum minbit_transform {
    MINBIT_TRANSFORM_NONE               = 0,
    MINBIT_TRANSFORM_BCJ_ARM64          = 1,
    MINBIT_TRANSFORM_BCJ_X86            = 2,
    MINBIT_TRANSFORM_BCJ_RISCV          = 3,
    MINBIT_TRANSFORM_WRT_LITE           = 4,
    MINBIT_TRANSFORM_COLOR_YCOCG        = 5,
    MINBIT_TRANSFORM_AUDIO_MIDSIDE      = 6,
    MINBIT_TRANSFORM_PREFLATE_CONTAINER = 7
} minbit_transform_t;

typedef struct minbit_compress_options {
    int      level;              /* 0 (fast-CM), 1 (balanced), 2 (default), 3 (max), 4 (ultra 64 MiB) */
    int      threads;            /* 1 = single stream; 0 = auto CPU cores; >1 = worker count */
    uint32_t block_size;         /* 0 = auto; else clamped to [32 KiB .. 64 MiB] */
    int      auto_transform;     /* non-zero = auto per-block BCJ ARM64/x86 filter (default 1) */
    int      allow_raw_fallback; /* non-zero = store incompressible blocks raw (default 1) */
} minbit_compress_options_t;

typedef struct minbit_decompress_options {
    int      threads;               /* 0 = auto CPU cores; 1 = single thread; >1 = worker count */
    uint64_t max_output_bytes;      /* 0 = unlimited; >0 = anti-zip-bomb strict output cap */
    int      reject_trailing_bytes; /* non-zero = fail if trailing bytes follow footer (default 1) */
} minbit_decompress_options_t;

typedef struct minbit_stats {
    uint64_t original_size;
    uint64_t compressed_size;
    double   elapsed_ms;
    double   bits_per_byte;
    uint64_t stream_xxh64;
    uint32_t num_blocks;
    uint32_t threads_used;
    uint32_t block_size_used;
    int      transform;          /* minbit_transform_t of first transformed block (compress only) */
    int      raw_fallback;       /* non-zero if all blocks stored raw (compress only) */
} minbit_stats_t;

typedef struct minbit_header_info {
    uint32_t format_version;     /* 1, 2, or 3 */
    int      level;              /* 0..4 */
    uint32_t max_block_size;     /* v3 max block size (0 for v1/v2) */
    uint64_t original_size_hint; /* populated for legacy v1/v2; 0 for streaming v3 */
} minbit_header_info_t;

/* Custom streaming I/O callbacks:
 *   minbit_read_fn : returns bytes read (>0), 0 on EOF, or <0 on I/O error.
 *   minbit_write_fn: returns bytes written (must equal num_bytes on success), or <0 on error.
 */
typedef int64_t (*minbit_read_fn)(void* user_ctx, void* buf, size_t max_bytes);
typedef int64_t (*minbit_write_fn)(void* user_ctx, const void* buf, size_t num_bytes);

/* Optional streaming progress callback (v3.3.0+):
 * Invoked monotonically (serialized across worker threads) with cumulative
 * processed bytes and optional total_hint (0 when unknown, e.g., pipes/decode).
 */
typedef void (*minbit_progress_fn)(void* user_ctx, uint64_t done_bytes, uint64_t total_hint);

/* Extended streaming options (v3.3.0+, forward-compatible via struct_size). */
typedef struct minbit_compress_options_ex {
    size_t             struct_size;        /* MUST equal sizeof(minbit_compress_options_ex_t) */
    int                level;              /* 0..4 */
    int                threads;            /* 1 = single stream; 0 = auto RAM-safe cores; >1 = workers */
    uint32_t           block_size;         /* 0 = auto; else clamped to [32 KiB .. 64 MiB] */
    int                auto_transform;     /* non-zero = auto per-block BCJ ARM64/x86 filter */
    int                allow_raw_fallback; /* non-zero = store incompressible blocks raw */
    uint64_t           max_memory_bytes;   /* 0 = auto 60% RAM guard on threads==0; >0 = explicit cap */
    minbit_progress_fn progress_fn;        /* optional progress callback (may be NULL) */
    void*              progress_ctx;       /* user context forwarded to progress_fn */
} minbit_compress_options_ex_t;

typedef struct minbit_decompress_options_ex {
    size_t             struct_size;           /* MUST equal sizeof(minbit_decompress_options_ex_t) */
    int                threads;               /* 0 = auto RAM-safe cores; 1 = single thread; >1 = workers */
    uint64_t           max_output_bytes;      /* 0 = unlimited; >0 = anti-zip-bomb strict output cap */
    int                reject_trailing_bytes; /* non-zero = fail if trailing bytes follow footer */
    uint64_t           max_memory_bytes;      /* 0 = auto 60% RAM guard on threads==0; >0 = explicit cap */
    minbit_progress_fn progress_fn;           /* optional progress callback (may be NULL) */
    void*              progress_ctx;          /* user context forwarded to progress_fn */
} minbit_decompress_options_ex_t;

/* ============================================================================
 * Version, Diagnostics & Option Initializers
 * ============================================================================
 */

MINBIT_API const char* minbit_version_string(void);
MINBIT_API uint32_t    minbit_format_version(void);
MINBIT_API const char* minbit_simd_backend(void);
MINBIT_API const char* minbit_status_string(minbit_status_t status);
MINBIT_API const char* minbit_last_error(void);
MINBIT_API uint64_t    minbit_system_ram_bytes(void);
MINBIT_API uint32_t    minbit_safe_threads(int req_threads,
                                           int level,
                                           uint64_t max_memory_bytes,
                                           uint32_t block_size_hint);

MINBIT_API void minbit_compress_options_init(minbit_compress_options_t* opt);
MINBIT_API void minbit_decompress_options_init(minbit_decompress_options_t* opt);
MINBIT_API void minbit_compress_options_ex_init(minbit_compress_options_ex_t* opt);
MINBIT_API void minbit_decompress_options_ex_init(minbit_decompress_options_ex_t* opt);

/* ============================================================================
 * Header Inspection
 * ============================================================================
 */

/* Inspect and validate the leading header bytes of a .mbit stream (>= 12 bytes
 * for v3; >= 18/20 bytes for legacy v1/v2) without decompressing any payload. */
MINBIT_API minbit_status_t minbit_inspect_header(const void* data,
                                                 size_t size,
                                                 minbit_header_info_t* out_info);

/* ============================================================================
 * Tier 1: One-Shot In-Memory Buffer API
 * ============================================================================
 */

/* Conservative worst-case compressed output size in bytes for src_size bytes
 * (with RAW fallback enabled). Pass block_size == 0 to use the safest minimum
 * block size assumption. */
MINBIT_API size_t minbit_compress_bound(size_t src_size, uint32_t block_size);

/* Compress src[0..src_size) into caller-supplied dst[0..dst_capacity).
 * Returns MINBIT_ERR_BUFFER_TOO_SMALL if dst_capacity is insufficient.
 * opt may be NULL to use defaults. */
MINBIT_API minbit_status_t minbit_compress_buffer(const void* src,
                                                  size_t src_size,
                                                  void* dst,
                                                  size_t dst_capacity,
                                                  size_t* out_size,
                                                  const minbit_compress_options_t* opt);

/* Decompress .mbit archive src[0..src_size) into caller-supplied dst[0..dst_capacity).
 * Returns MINBIT_ERR_BUFFER_TOO_SMALL if dst_capacity is insufficient.
 * opt may be NULL to use defaults. */
MINBIT_API minbit_status_t minbit_decompress_buffer(const void* src,
                                                    size_t src_size,
                                                    void* dst,
                                                    size_t dst_capacity,
                                                    size_t* out_size,
                                                    const minbit_decompress_options_t* opt);

/* Library-allocating variants (ideal for FFI / Python / unknown output sizes).
 * On MINBIT_OK, caller MUST release *out_buf via minbit_free(*out_buf).
 * On failure, *out_buf is set to NULL and *out_size to 0. */
MINBIT_API minbit_status_t minbit_compress_alloc(const void* src,
                                                 size_t src_size,
                                                 uint8_t** out_buf,
                                                 size_t* out_size,
                                                 const minbit_compress_options_t* opt);

MINBIT_API minbit_status_t minbit_decompress_alloc(const void* src,
                                                   size_t src_size,
                                                   uint8_t** out_buf,
                                                   size_t* out_size,
                                                   const minbit_decompress_options_t* opt);

/* Free a buffer allocated by minbit_compress_alloc / minbit_decompress_alloc.
 * Safe to call with NULL. */
MINBIT_API void minbit_free(void* ptr);

/* ============================================================================
 * Tier 2: Streaming File Path API (Bounded RAM for Arbitrarily Large Files)
 * ============================================================================
 */

MINBIT_API minbit_status_t minbit_compress_file(const char* src_path,
                                                const char* dst_path,
                                                const minbit_compress_options_t* opt,
                                                minbit_stats_t* out_stats);

MINBIT_API minbit_status_t minbit_decompress_file(const char* src_path,
                                                  const char* dst_path,
                                                  const minbit_decompress_options_t* opt,
                                                  minbit_stats_t* out_stats);

/* Verify full archive integrity (CRC-16 header, per-block CRC-32, whole-stream
 * XXH64 + length/block-count footer) without writing decompressed output. */
MINBIT_API minbit_status_t minbit_verify_file(const char* src_path,
                                              const minbit_decompress_options_t* opt,
                                              minbit_stats_t* out_stats);

/* ============================================================================
 * Tier 3: Custom Callback Streaming API (Sockets, S3, Python file-like, Pipes)
 * ============================================================================
 */

MINBIT_API minbit_status_t minbit_compress_stream_cb(minbit_read_fn read_fn,
                                                     void* read_ctx,
                                                     minbit_write_fn write_fn,
                                                     void* write_ctx,
                                                     const minbit_compress_options_t* opt,
                                                     minbit_stats_t* out_stats);

MINBIT_API minbit_status_t minbit_decompress_stream_cb(minbit_read_fn read_fn,
                                                       void* read_ctx,
                                                       minbit_write_fn write_fn,
                                                       void* write_ctx,
                                                       const minbit_decompress_options_t* opt,
                                                       minbit_stats_t* out_stats);

/* ============================================================================
 * Extended Streaming API (v3.3.0+: explicit RAM cap + progress callbacks)
 * ============================================================================
 */

MINBIT_API minbit_status_t minbit_compress_file_ex(const char* src_path,
                                                   const char* dst_path,
                                                   const minbit_compress_options_ex_t* opt,
                                                   minbit_stats_t* out_stats);

MINBIT_API minbit_status_t minbit_decompress_file_ex(const char* src_path,
                                                     const char* dst_path,
                                                     const minbit_decompress_options_ex_t* opt,
                                                     minbit_stats_t* out_stats);

MINBIT_API minbit_status_t minbit_verify_file_ex(const char* src_path,
                                                 const minbit_decompress_options_ex_t* opt,
                                                 minbit_stats_t* out_stats);

MINBIT_API minbit_status_t minbit_compress_stream_cb_ex(minbit_read_fn read_fn,
                                                        void* read_ctx,
                                                        minbit_write_fn write_fn,
                                                        void* write_ctx,
                                                        const minbit_compress_options_ex_t* opt,
                                                        minbit_stats_t* out_stats);

MINBIT_API minbit_status_t minbit_decompress_stream_cb_ex(minbit_read_fn read_fn,
                                                          void* read_ctx,
                                                          minbit_write_fn write_fn,
                                                          void* write_ctx,
                                                          const minbit_decompress_options_ex_t* opt,
                                                          minbit_stats_t* out_stats);

/* ============================================================================
 * Seekable Archive & Directory API (v4.0.0+: TAR Index + Random-Access Range)
 * ============================================================================
 */

/* Stream-archive a directory as deterministic POSIX USTAR/PAX TAR directly into
 * a seekable .tar.mbit v4 archive with an embedded TAR directory index (MBX4). */
MINBIT_API minbit_status_t minbit_compress_dir_file_ex(const char* src_dir,
                                                       const char* dst_path,
                                                       const minbit_compress_options_ex_t* opt,
                                                       minbit_stats_t* out_stats);

/* Random-access extraction of byte range [raw_offset, raw_offset + raw_length)
 * from a seekable .mbit v4 archive, decoding ONLY overlapping blocks.
 * out_blocks_decoded (optional, may be NULL) receives the number of blocks decoded. */
MINBIT_API minbit_status_t minbit_decompress_range_file(const char* src_path,
                                                        uint64_t raw_offset,
                                                        uint64_t raw_length,
                                                        const char* dst_path,
                                                        const minbit_decompress_options_ex_t* opt,
                                                        uint32_t* out_blocks_decoded);

/* Library-allocating variant of minbit_decompress_range_file (release *out_buf
 * via minbit_free). Ideal for FFI / Python single-member in-memory reads. */
MINBIT_API minbit_status_t minbit_decompress_range_alloc(const char* src_path,
                                                         uint64_t raw_offset,
                                                         uint64_t raw_length,
                                                         uint8_t** out_buf,
                                                         size_t* out_size,
                                                         const minbit_decompress_options_ex_t* opt,
                                                         uint32_t* out_blocks_decoded);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* MINBIT_H */
