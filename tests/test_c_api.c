#define _CRT_SECURE_NO_WARNINGS
#undef NDEBUG
#include "minbit.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <direct.h>
#define TEST_MKDIR(p) _mkdir(p)
#define TEST_RMDIR(p) _rmdir(p)
#else
#include <sys/stat.h>
#include <unistd.h>
#define TEST_MKDIR(p) mkdir((p), 0755)
#define TEST_RMDIR(p) rmdir(p)
#endif

/* Helper for custom fragmented streaming callbacks */
typedef struct mem_reader {
    const uint8_t* data;
    size_t         size;
    size_t         pos;
    size_t         chunk_limit;
    int            fail_after_bytes; /* >= 0 triggers I/O error once pos exceeds limit */
} mem_reader_t;

typedef struct mem_writer {
    uint8_t* data;
    size_t   size;
    size_t   cap;
    int      fail_after_bytes;
} mem_writer_t;

static int64_t test_read_cb(void* ctx, void* buf, size_t max_bytes) {
    mem_reader_t* r = (mem_reader_t*)ctx;
    if (r->fail_after_bytes >= 0 && r->pos >= (size_t)r->fail_after_bytes) {
        return -1;
    }
    if (r->pos >= r->size) return 0;
    size_t rem = r->size - r->pos;
    size_t n = rem < max_bytes ? rem : max_bytes;
    if (r->chunk_limit > 0 && n > r->chunk_limit) n = r->chunk_limit;
    memcpy(buf, r->data + r->pos, n);
    r->pos += n;
    return (int64_t)n;
}

static int64_t test_write_cb(void* ctx, const void* buf, size_t num_bytes) {
    mem_writer_t* w = (mem_writer_t*)ctx;
    if (w->fail_after_bytes >= 0 && w->size >= (size_t)w->fail_after_bytes) {
        return -1;
    }
    if (w->size + num_bytes > w->cap) {
        size_t ncap = w->cap ? w->cap * 2u : 4096u;
        while (ncap < w->size + num_bytes) ncap *= 2u;
        uint8_t* nb = (uint8_t*)realloc(w->data, ncap);
        if (!nb) return -1;
        w->data = nb;
        w->cap = ncap;
    }
    memcpy(w->data + w->size, buf, num_bytes);
    w->size += num_bytes;
    return (int64_t)num_bytes;
}

static void test_metadata_and_options(void) {
    assert(strcmp(minbit_version_string(), "4.0.1") == 0);
    assert(minbit_format_version() == 4u);
    assert(minbit_simd_backend() != NULL && strlen(minbit_simd_backend()) > 0);
    assert(strcmp(minbit_status_string(MINBIT_OK), "OK") == 0);
    assert(minbit_status_string(MINBIT_ERR_OUTPUT_LIMIT) != NULL);

    minbit_compress_options_t copt;
    minbit_compress_options_init(&copt);
    assert(copt.level == 2 && copt.threads == 1 && copt.block_size == 0);
    assert(copt.auto_transform == 1 && copt.allow_raw_fallback == 1);

    minbit_decompress_options_t dopt;
    minbit_decompress_options_init(&dopt);
    assert(dopt.threads == 0 && dopt.max_output_bytes == 0 && dopt.reject_trailing_bytes == 1);

    printf("[PASS] C11 metadata, version, SIMD backend (%s), option initializers\n",
           minbit_simd_backend());
}

static void test_buffer_and_alloc_api(void) {
    /* 1. Empty input round-trip */
    uint8_t comp_small[256];
    size_t comp_sz = 0;
    assert(minbit_compress_buffer(NULL, 0, comp_small, sizeof(comp_small), &comp_sz, NULL) == MINBIT_OK);
    assert(comp_sz == 37u);

    minbit_header_info_t hinfo;
    assert(minbit_inspect_header(comp_small, comp_sz, &hinfo) == MINBIT_OK);
    assert(hinfo.format_version == 4u && hinfo.level == 2);

    size_t dec_sz = 999u;
    assert(minbit_decompress_buffer(comp_small, comp_sz, NULL, 0, &dec_sz, NULL) == MINBIT_OK);
    assert(dec_sz == 0u);

    /* 2. Structured text payload across levels 0..3 & buffer-too-small check */
    const char* line = "MinBit C11 API test: cross-platform bit-exact lossless compression! 0123456789\n";
    const size_t line_len = strlen(line);
    const size_t n_rep = 2000;
    const size_t raw_sz = line_len * n_rep;
    uint8_t* raw = (uint8_t*)malloc(raw_sz);
    assert(raw != NULL);
    for (size_t i = 0; i < n_rep; ++i) {
        memcpy(raw + i * line_len, line, line_len);
    }

    size_t bound = minbit_compress_bound(raw_sz, 32768u);
    assert(bound > raw_sz);
    uint8_t* dst = (uint8_t*)malloc(bound);
    uint8_t* restored = (uint8_t*)malloc(raw_sz);
    assert(dst != NULL && restored != NULL);

    minbit_compress_options_t copt;
    minbit_compress_options_init(&copt);
    copt.level = 0;
    copt.threads = 1;
    copt.block_size = 32768u;

    /* Too-small destination buffer must return MINBIT_ERR_BUFFER_TOO_SMALL */
    assert(minbit_compress_buffer(raw, raw_sz, dst, 20u, &comp_sz, &copt) == MINBIT_ERR_BUFFER_TOO_SMALL);
    assert(strlen(minbit_last_error()) > 0);

    /* Normal buffer compress & decompress */
    assert(minbit_compress_buffer(raw, raw_sz, dst, bound, &comp_sz, &copt) == MINBIT_OK);
    assert(comp_sz < raw_sz / 20u);

    /* Too-small decompress buffer */
    assert(minbit_decompress_buffer(dst, comp_sz, restored, 100u, &dec_sz, NULL) == MINBIT_ERR_BUFFER_TOO_SMALL);

    /* Exact decompress */
    assert(minbit_decompress_buffer(dst, comp_sz, restored, raw_sz, &dec_sz, NULL) == MINBIT_OK);
    assert(dec_sz == raw_sz && memcmp(raw, restored, raw_sz) == 0);

    /* 3. Allocating API + T1 == T4 determinism */
    uint8_t* c_t1 = NULL;
    size_t   c_t1_sz = 0;
    uint8_t* c_t4 = NULL;
    size_t   c_t4_sz = 0;

    copt.level = 0;
    copt.threads = 1;
    copt.block_size = 32768u;
    assert(minbit_compress_alloc(raw, raw_sz, &c_t1, &c_t1_sz, &copt) == MINBIT_OK);

    copt.threads = 4;
    assert(minbit_compress_alloc(raw, raw_sz, &c_t4, &c_t4_sz, &copt) == MINBIT_OK);
    assert(c_t1_sz == c_t4_sz && memcmp(c_t1, c_t4, c_t1_sz) == 0);

    uint8_t* dec_alloc = NULL;
    size_t   dec_alloc_sz = 0;
    assert(minbit_decompress_alloc(c_t4, c_t4_sz, &dec_alloc, &dec_alloc_sz, NULL) == MINBIT_OK);
    assert(dec_alloc_sz == raw_sz && memcmp(raw, dec_alloc, raw_sz) == 0);

    /* 4. Security: anti-zip-bomb limit, corrupt bit-flip, trailing byte check */
    minbit_decompress_options_t dopt;
    minbit_decompress_options_init(&dopt);
    dopt.max_output_bytes = 1024u;
    uint8_t* bad_out = NULL;
    size_t   bad_sz = 0;
    assert(minbit_decompress_alloc(c_t4, c_t4_sz, &bad_out, &bad_sz, &dopt) == MINBIT_ERR_OUTPUT_LIMIT);
    assert(bad_out == NULL && bad_sz == 0);

    /* Corrupt header CRC-16 */
    c_t1[5] ^= 0x01u;
    assert(minbit_inspect_header(c_t1, c_t1_sz, &hinfo) == MINBIT_ERR_CORRUPT_DATA);
    assert(minbit_decompress_alloc(c_t1, c_t1_sz, &bad_out, &bad_sz, NULL) == MINBIT_ERR_CORRUPT_DATA);
    c_t1[5] ^= 0x01u;

    /* Corrupt payload bit */
    c_t1[c_t1_sz / 2u] ^= 0x80u;
    assert(minbit_decompress_alloc(c_t1, c_t1_sz, &bad_out, &bad_sz, NULL) == MINBIT_ERR_CORRUPT_DATA);
    c_t1[c_t1_sz / 2u] ^= 0x80u;

    /* Trailing byte rejection vs allowance */
    uint8_t* with_trail = (uint8_t*)malloc(c_t1_sz + 1u);
    assert(with_trail != NULL);
    memcpy(with_trail, c_t1, c_t1_sz);
    with_trail[c_t1_sz] = 0x55u;
    assert(minbit_decompress_alloc(with_trail, c_t1_sz + 1u, &bad_out, &bad_sz, NULL) == MINBIT_ERR_CORRUPT_DATA);
    dopt.max_output_bytes = 0;
    dopt.reject_trailing_bytes = 0;
    assert(minbit_decompress_alloc(with_trail, c_t1_sz + 1u, &bad_out, &bad_sz, &dopt) == MINBIT_OK);
    assert(bad_sz == raw_sz);

    minbit_free(bad_out);
    minbit_free(dec_alloc);
    minbit_free(c_t1);
    minbit_free(c_t4);
    minbit_free(NULL); /* safe NULL free */
    free(with_trail);
    free(raw);
    free(dst);
    free(restored);

    printf("[PASS] C11 buffer/alloc API, T1==T4 determinism, inspect_header, security guards\n");
}

static void test_file_and_callback_streaming_api(void) {
    /* Build 140 KB deterministic mixed buffer */
    const size_t n = 140000u;
    uint8_t* src = (uint8_t*)malloc(n);
    assert(src != NULL);
    for (size_t i = 0; i < n; ++i) {
        src[i] = (uint8_t)(((i * 7u) ^ (i >> 5)) & 0x3Fu) + 32u;
    }

    /* 1. File path API (portable across macOS, Linux, and Windows) */
    const char* f_raw = "minbit_capi_test_raw.bin";
    const char* f_arc = "minbit_capi_test.mbit";
    const char* f_out = "minbit_capi_test_out.bin";

    FILE* fp = fopen(f_raw, "wb");
    assert(fp != NULL);
    assert(fwrite(src, 1, n, fp) == n);
    fclose(fp);

    minbit_compress_options_t copt;
    minbit_compress_options_init(&copt);
    copt.level = 0;
    copt.threads = 2;
    copt.block_size = 32768u;

    minbit_stats_t cst;
    assert(minbit_compress_file(f_raw, f_arc, &copt, &cst) == MINBIT_OK);
    assert(cst.original_size == n && cst.compressed_size < n && cst.num_blocks == 5u);

    minbit_stats_t vst;
    assert(minbit_verify_file(f_arc, NULL, &vst) == MINBIT_OK);
    assert(vst.original_size == n && vst.stream_xxh64 == cst.stream_xxh64);

    minbit_stats_t dst_st;
    assert(minbit_decompress_file(f_arc, f_out, NULL, &dst_st) == MINBIT_OK);
    assert(dst_st.original_size == n && dst_st.stream_xxh64 == cst.stream_xxh64);

    uint8_t* check = (uint8_t*)malloc(n);
    assert(check != NULL);
    fp = fopen(f_out, "rb");
    assert(fp != NULL && fread(check, 1, n, fp) == n);
    fclose(fp);
    assert(memcmp(src, check, n) == 0);

    /* Missing file -> MINBIT_ERR_IO */
    assert(minbit_verify_file("minbit_nonexistent_xyz_999.mbit", NULL, NULL) == MINBIT_ERR_IO);

    remove(f_raw);
    remove(f_arc);
    remove(f_out);

    /* 2. Custom callback streaming API with 73-byte fragmented reads */
    mem_reader_t mr = {src, n, 0, 73u, -1};
    mem_writer_t mw = {NULL, 0, 0, -1};
    minbit_stats_t cb_cst;
    assert(minbit_compress_stream_cb(test_read_cb, &mr, test_write_cb, &mw, &copt, &cb_cst) == MINBIT_OK);
    assert(cb_cst.original_size == n && cb_cst.stream_xxh64 == cst.stream_xxh64);

    mem_reader_t dmr = {mw.data, mw.size, 0, 111u, -1};
    mem_writer_t dmw = {NULL, 0, 0, -1};
    minbit_stats_t cb_dst;
    assert(minbit_decompress_stream_cb(test_read_cb, &dmr, test_write_cb, &dmw, NULL, &cb_dst) == MINBIT_OK);
    assert(dmw.size == n && memcmp(src, dmw.data, n) == 0);
    assert(cb_dst.stream_xxh64 == cst.stream_xxh64);

    /* 3. Callback I/O error propagation */
    mem_reader_t bad_r = {src, n, 0, 1024u, 8192};
    mem_writer_t ok_w  = {NULL, 0, 0, -1};
    assert(minbit_compress_stream_cb(test_read_cb, &bad_r, test_write_cb, &ok_w, &copt, NULL) == MINBIT_ERR_IO);

    mem_reader_t ok_r  = {mw.data, mw.size, 0, 1024u, -1};
    mem_writer_t bad_w = {NULL, 0, 0, 4096};
    assert(minbit_decompress_stream_cb(test_read_cb, &ok_r, test_write_cb, &bad_w, NULL, NULL) == MINBIT_ERR_IO);

    free(mw.data);
    free(dmw.data);
    free(ok_w.data);
    free(bad_w.data);
    free(check);
    free(src);

    printf("[PASS] C11 file API (compress/verify/decompress) & callback streaming API\n");
}

typedef struct prog_rec {
    uint64_t calls;
    uint64_t last_done;
    uint64_t last_total;
} prog_rec_t;

static void test_prog_cb(void* ctx, uint64_t done_bytes, uint64_t total_hint) {
    prog_rec_t* r = (prog_rec_t*)ctx;
    assert(done_bytes >= r->last_done);
    r->calls++;
    r->last_done = done_bytes;
    r->last_total = total_hint;
}

static void test_v33_ex_api_and_ram_guard(void) {
    /* 1. RAM detection & safe thread scaling */
    uint64_t ram = minbit_system_ram_bytes();
    assert(ram >= 64ULL * 1024ULL * 1024ULL);
    assert(minbit_safe_threads(8, 4, 1500ULL * 1024ULL * 1024ULL, 0u) == 1u);
    assert(minbit_safe_threads(8, 4, 2000ULL * 1024ULL * 1024ULL, 0u) == 2u);

    /* 2. Extended file & stream API with progress callback & max_memory_bytes */
    const size_t n = 140000u;
    uint8_t* src = (uint8_t*)malloc(n);
    assert(src != NULL);
    for (size_t i = 0; i < n; ++i) {
        src[i] = (uint8_t)(((i * 11u) ^ (i >> 4)) & 0x3Fu) + 40u;
    }

    const char* f_raw = "minbit_capi_ex_raw.bin";
    const char* f_arc = "minbit_capi_ex.mbit";
    const char* f_out = "minbit_capi_ex_out.bin";
    FILE* fp = fopen(f_raw, "wb");
    assert(fp != NULL && fwrite(src, 1, n, fp) == n);
    fclose(fp);

    /* Invalid struct_size must be rejected cleanly */
    minbit_compress_options_ex_t bad_opt;
    minbit_compress_options_ex_init(&bad_opt);
    bad_opt.struct_size = 4u;
    assert(minbit_compress_file_ex(f_raw, f_arc, &bad_opt, NULL) == MINBIT_ERR_INVALID_ARG);

    minbit_compress_options_ex_t copt;
    minbit_compress_options_ex_init(&copt);
    copt.level = 0;
    copt.threads = 4;
    copt.block_size = 32768u;
    copt.max_memory_bytes = 512ULL * 1024ULL * 1024ULL;
    prog_rec_t enc_prog = {0, 0, 0};
    copt.progress_fn = test_prog_cb;
    copt.progress_ctx = &enc_prog;

    minbit_stats_t cst;
    assert(minbit_compress_file_ex(f_raw, f_arc, &copt, &cst) == MINBIT_OK);
    assert(cst.original_size == n && enc_prog.calls >= 1u);
    assert(enc_prog.last_done == n && enc_prog.last_total == n);

    minbit_decompress_options_ex_t dopt;
    minbit_decompress_options_ex_init(&dopt);
    dopt.threads = 4;
    dopt.max_memory_bytes = 512ULL * 1024ULL * 1024ULL;
    prog_rec_t ver_prog = {0, 0, 0};
    dopt.progress_fn = test_prog_cb;
    dopt.progress_ctx = &ver_prog;
    assert(minbit_verify_file_ex(f_arc, &dopt, NULL) == MINBIT_OK);
    assert(ver_prog.calls >= 1u && ver_prog.last_done == n);

    prog_rec_t dec_prog = {0, 0, 0};
    dopt.progress_ctx = &dec_prog;
    assert(minbit_decompress_file_ex(f_arc, f_out, &dopt, NULL) == MINBIT_OK);
    assert(dec_prog.calls >= 1u && dec_prog.last_done == n);

    /* Also exercise stream_cb_ex round-trip */
    mem_reader_t mr = {src, n, 0, 256u, -1};
    mem_writer_t mw = {NULL, 0, 0, -1};
    prog_rec_t cb_enc_p = {0, 0, 0};
    copt.progress_ctx = &cb_enc_p;
    assert(minbit_compress_stream_cb_ex(test_read_cb, &mr, test_write_cb, &mw, &copt, NULL) == MINBIT_OK);
    assert(cb_enc_p.calls >= 1u && cb_enc_p.last_done == n);

    mem_reader_t dmr = {mw.data, mw.size, 0, 256u, -1};
    mem_writer_t dmw = {NULL, 0, 0, -1};
    prog_rec_t cb_dec_p = {0, 0, 0};
    dopt.progress_ctx = &cb_dec_p;
    assert(minbit_decompress_stream_cb_ex(test_read_cb, &dmr, test_write_cb, &dmw, &dopt, NULL) == MINBIT_OK);
    assert(dmw.size == n && memcmp(src, dmw.data, n) == 0);
    assert(cb_dec_p.calls >= 1u && cb_dec_p.last_done == n);

    remove(f_raw);
    remove(f_arc);
    remove(f_out);
    free(mw.data);
    free(dmw.data);
    free(src);

    printf("[PASS] C11 v3.3 _ex API (max_memory_bytes, monotonic progress callbacks, struct_size guard)\n");
}

static void test_v4_seekable_dir_and_range_api(void) {
    const char* dir_path = "minbit_capi_v4_dir";
    const char* f1_path = "minbit_capi_v4_dir/alpha.txt";
    const char* f2_path = "minbit_capi_v4_dir/beta.bin";
    const char* arc_path = "minbit_capi_v4_dir.tar.mbit";
    const char* full_tar = "minbit_capi_v4_full.tar";
    const char* rng_file = "minbit_capi_v4_range.bin";

    (void)TEST_MKDIR(dir_path);

    /* Create two files spanning multiple 32 KiB blocks (~120 KiB total TAR) */
    const size_t n1 = 55000u;
    const size_t n2 = 60000u;
    uint8_t* b1 = (uint8_t*)malloc(n1);
    uint8_t* b2 = (uint8_t*)malloc(n2);
    assert(b1 != NULL && b2 != NULL);
    for (size_t i = 0; i < n1; ++i) b1[i] = (uint8_t)('a' + (i % 26u));
    for (size_t i = 0; i < n2; ++i) b2[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);

    FILE* fp = fopen(f1_path, "wb");
    assert(fp != NULL && fwrite(b1, 1, n1, fp) == n1);
    fclose(fp);
    fp = fopen(f2_path, "wb");
    assert(fp != NULL && fwrite(b2, 1, n2, fp) == n2);
    fclose(fp);

    /* NULL argument guards */
    assert(minbit_compress_dir_file_ex(NULL, arc_path, NULL, NULL) == MINBIT_ERR_INVALID_ARG);
    assert(minbit_decompress_range_file(NULL, 0, 10, rng_file, NULL, NULL) == MINBIT_ERR_INVALID_ARG);
    assert(minbit_decompress_range_alloc(arc_path, 0, 10, NULL, NULL, NULL, NULL) == MINBIT_ERR_INVALID_ARG);

    /* Compress directory into multi-block seekable .tar.mbit with embedded MBX4 TAR index */
    minbit_compress_options_ex_t copt;
    minbit_compress_options_ex_init(&copt);
    copt.level = 0;
    copt.threads = 2;
    copt.block_size = 32768u;

    minbit_stats_t cst;
    assert(minbit_compress_dir_file_ex(dir_path, arc_path, &copt, &cst) == MINBIT_OK);
    assert(cst.num_blocks >= 3u);
    assert(cst.original_size > n1 + n2);

    /* Verify trailing 4 bytes of archive equal "MBX4" tail locator magic */
    fp = fopen(arc_path, "rb");
    assert(fp != NULL);
    assert(fseek(fp, -4, SEEK_END) == 0);
    char magic4[4] = {0, 0, 0, 0};
    assert(fread(magic4, 1, 4, fp) == 4u);
    fclose(fp);
    assert(memcmp(magic4, "MBX4", 4) == 0);

    /* Full decompress to reference TAR buffer */
    assert(minbit_decompress_file(arc_path, full_tar, NULL, NULL) == MINBIT_OK);
    uint8_t* ref_tar = (uint8_t*)malloc((size_t)cst.original_size);
    assert(ref_tar != NULL);
    fp = fopen(full_tar, "rb");
    assert(fp != NULL && fread(ref_tar, 1, (size_t)cst.original_size, fp) == (size_t)cst.original_size);
    fclose(fp);

    /* Random-access range extract into file (decoding strictly fewer than total blocks!) */
    const uint64_t r_off = 40000u;
    const uint64_t r_len = 8192u;
    uint32_t blocks_dec_file = 999u;
    assert(minbit_decompress_range_file(arc_path, r_off, r_len, rng_file, NULL, &blocks_dec_file) == MINBIT_OK);
    assert(blocks_dec_file >= 1u && blocks_dec_file < cst.num_blocks);

    uint8_t* got_file = (uint8_t*)malloc((size_t)r_len);
    assert(got_file != NULL);
    fp = fopen(rng_file, "rb");
    assert(fp != NULL && fread(got_file, 1, (size_t)r_len, fp) == (size_t)r_len);
    fclose(fp);
    assert(memcmp(got_file, ref_tar + r_off, (size_t)r_len) == 0);

    /* Random-access range extract into library-allocated buffer */
    uint8_t* got_alloc = NULL;
    size_t got_alloc_sz = 0;
    uint32_t blocks_dec_alloc = 999u;
    assert(minbit_decompress_range_alloc(arc_path, r_off, r_len, &got_alloc, &got_alloc_sz, NULL, &blocks_dec_alloc) == MINBIT_OK);
    assert(got_alloc != NULL && got_alloc_sz == (size_t)r_len);
    assert(blocks_dec_alloc == blocks_dec_file);
    assert(memcmp(got_alloc, ref_tar + r_off, (size_t)r_len) == 0);
    minbit_free(got_alloc);

    /* Security limits on range extraction: out-of-bounds & max_output_bytes */
    minbit_decompress_options_ex_t dopt;
    minbit_decompress_options_ex_init(&dopt);
    dopt.max_output_bytes = 1024u;
    assert(minbit_decompress_range_alloc(arc_path, r_off, r_len, &got_alloc, &got_alloc_sz, &dopt, NULL) == MINBIT_ERR_OUTPUT_LIMIT);
    assert(minbit_decompress_range_alloc(arc_path, cst.original_size + 1u, 16u, &got_alloc, &got_alloc_sz, NULL, NULL) == MINBIT_ERR_CORRUPT_DATA);

    remove(rng_file);
    remove(full_tar);
    remove(arc_path);
    remove(f1_path);
    remove(f2_path);
    (void)TEST_RMDIR(dir_path);
    free(got_file);
    free(ref_tar);
    free(b1);
    free(b2);

    printf("[PASS] C11 v4.0 seekable dir & random-access range API (MBX4 tail, partial block decode=%u/%u)\n",
           blocks_dec_file, cst.num_blocks);
}

int main(void) {
    test_metadata_and_options();
    test_buffer_and_alloc_api();
    test_file_and_callback_streaming_api();
    test_v33_ex_api_and_ram_guard();
    test_v4_seekable_dir_and_range_api();
    printf("ALL MINBIT PURE C11 API TESTS PASSED!\n");
    return 0;
}
