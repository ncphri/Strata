// ncx_nemosand.cpp - NemoSand donor detection + mmap + prefetch (P2-1 skeleton).
//
// Card t_4c81aaf4.  See ncx_nemosand.hpp for the interface, the 3 donor paths and the measured
// constants.  Everything in this translation unit is host-only (no CUDA), so the whole file can
// be syntax-checked on the no-CUDA box (g++ -std=c++20 -fsyntax-only).  The Windows branch is
// guarded with _WIN32 and compiled on .216 in P3; the Linux branch is compiled here and checked.
//
// Provenance of the donor format facts (all measured, design doc section 2.1; the u32@8
//   field re-measured 2026-12-24 on the real l1 AND l14 bins, P4-2 card t_2206493c):
//   raw bin 96 B header: magic "DSV1EN41" (8 B), layer id u32@8 (l1 bin = 1, l14 bin = 14:
//   the design doc's "version u32@8 = 1" was measured on the l1 bin only, where layer 1
//   coincides with the assumed version), rows u64@24 (duplicated at
//   u64@32), row_bytes u64@40 = 264, bytes 48..95 zero.  Row data starts at byte 4096 (96 B
//   header + 4000 B zero pad).  Size identity: 4096 + rows * 264 == file size (l1: 4096 +
//   384006168 * 264 = 101377632448, l14: 4096 + 384016682 * 264 = 101380408144, both exact).
//   Row = 256 B E4M3 data + 8 B E8M0 scale (bias 127, one byte per 32-element block).
//   Row 0 ground truth (R-P0 t_621755c7): scale bytes [4352..4360] = 78 78 77 78 78 78 78 78
//   (0x78 = 2^-7, block 2 only 0x77 = 2^-8); first4 = [-0.3125, 0.625, -0.8125, 0.07031].
#include "ncx_nemosand.hpp"
#include "ncx_nemosand_cats.hpp"
#include "ns_inject_math.cuh"
#include "../nc_tekken.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <new>
#include <system_error>
#include <unordered_map>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace ncx {

// ---- logging ----

static void ns_log(const char* line) {
    std::fprintf(stderr, "%s\n", line);
}

// ---- little-endian readers (all donor boxes are x86_64 little-endian) ----

static uint32_t ns_rd_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

static uint64_t ns_rd_u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

// ---- E4M3FN lookup table (256 entries, f32-exact) ----
//
// E4M3FN (OCP MX finite variant): bit 7 sign, bits 6..3 exponent (bias 7), bits 2..0 mantissa.
// Exponent 0: subnormal, value = m * 2^-9 (m = mantissa).  Only 0x7F / 0xFF are NaN (R-P0
// t_621755c7 interpretation); exponent 15 with mantissa 0..6 encodes finite values up to 448.
// All other values: 2^(e - 7) * (1 + m / 8).
// Every decoded value is exactly representable in f32 (4 significant bits), which is the base
// for the max_err == 0.0 dequant parity (design doc section 3.3: the only f32 operation is the
// single multiply by the power-of-two scale, which is exact as well).
static const float* ns_e4m3_lut() {
    // Function-local static struct: thread-safe one-time init (magic static), f32-exact values.
    static struct NemosandE4M3Lut {
        float v[256];
        NemosandE4M3Lut() {
            for (int h = 0; h < 256; ++h) {
                const int e = (h / 8) % 16;   // bits 6..3
                const int m = h % 8;          // bits 2..0
                float x = 0.0f;
                if (e == 15 && m == 7) {
                    x = std::numeric_limits<float>::quiet_NaN();  // 0x7F / 0xFF only
                } else if (e == 0) {
                    x = std::ldexp((float)m, -9);
                } else {
                    x = std::ldexp(1.0f, e - 7) * (1.0f + (float)m / 8.0f);
                }
                if ((h & 0x80) != 0) x = -x;
                v[h] = x;
            }
        }
    } lut;
    return lut.v;
}

// ---- dequantizers ----

void ns_dequant_raw_bin_row(const uint8_t* row, float* out) {
    const float* lut = ns_e4m3_lut();
    for (int i = 0; i < NS_HEAD_DIM; ++i) {
        const uint8_t sc = row[NS_HEAD_DIM + (i / NS_Q8_0_BLOCK_SIZE)];
        out[i] = lut[row[i]] * strata::nemochonk::nc_dq::e8m0_to_f32(sc);
    }
}

void ns_dequant_q8_0_row(const uint8_t* row, float* out) {
    for (int b = 0; b < NS_HEAD_DIM / NS_Q8_0_BLOCK_SIZE; ++b) {
        strata::nemochonk::nc_dq::dequant_q8_0_block(row + b * NS_Q8_0_BLOCK_BYTES,
                                                     out + b * NS_Q8_0_BLOCK_SIZE);
    }
}

void ns_dequant_q6_k_row(const uint8_t* row, float* out) {
    strata::nemochonk::nc_dq::dequant_q6_k_block(row, out);
}

// ---- NemosandMmapTable ----

bool NemosandMmapTable::open(const std::filesystem::path& path, uint64_t data_offset,
                             uint64_t rows, uint64_t row_bytes, std::string& err) {
    close();
    data_offset_ = data_offset;
    rows_ = rows;
    row_bytes_ = row_bytes;
    std::error_code ec;
    const uint64_t fsize = (uint64_t)std::filesystem::file_size(path, ec);
    if (ec) {
        err = "[nemosand] cannot stat donor file: " + path.string();
        return false;
    }
    const uint64_t needed = data_offset + rows * row_bytes;
    if (fsize < needed) {
        err = "[nemosand] donor file too small: " + path.string() + " (size " +
              std::to_string(fsize) + ", need " + std::to_string(needed) + ")";
        return false;
    }
#if defined(_WIN32)
    HANDLE fh = CreateFileW(path.wstring().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
                            nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        err = "[nemosand] CreateFileW failed for " + path.string();
        return false;
    }
    HANDLE fmh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (fmh == nullptr) {
        CloseHandle(fh);
        err = "[nemosand] CreateFileMappingW failed for " + path.string();
        return false;
    }
    void* view = MapViewOfFile(fmh, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        CloseHandle(fmh);
        CloseHandle(fh);
        err = "[nemosand] MapViewOfFile failed for " + path.string();
        return false;
    }
    fh_ = fh;
    fmh_ = fmh;
    base_ = (uint8_t*)view;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "[nemosand] open failed for " + path.string();
        return false;
    }
    void* view = ::mmap(nullptr, (size_t)fsize, PROT_READ, MAP_SHARED, fd, (off_t)0);
    if (view == MAP_FAILED) {
        ::close(fd);
        err = "[nemosand] mmap failed for " + path.string();
        return false;
    }
    ::madvise(view, (size_t)fsize, MADV_RANDOM);
    fd_ = fd;
    base_ = (uint8_t*)view;
#endif
    map_len_ = fsize;
    return true;
}

void NemosandMmapTable::close() {
    if (base_ != nullptr) {
#if defined(_WIN32)
        UnmapViewOfFile(base_);
#else
        ::munmap(base_, (size_t)map_len_);
        if (-1 < fd_) ::close(fd_);
        fd_ = -1;
#endif
        base_ = nullptr;
        map_len_ = 0;
    }
#if defined(_WIN32)
    if (fmh_ != nullptr) { CloseHandle((HANDLE)fmh_); fmh_ = nullptr; }
    if (fh_ != nullptr) { CloseHandle((HANDLE)fh_); fh_ = nullptr; }
#endif
    data_offset_ = 0;
    rows_ = 0;
    row_bytes_ = 0;
}

const uint8_t* NemosandMmapTable::row_ptr(uint64_t row_id) const {
    if (base_ == nullptr || rows_ <= row_id) return nullptr;
    return base_ + data_offset_ + row_id * row_bytes_;
}

void NemosandMmapTable::prefetch_batch(const uint64_t* row_ids, int n) const {
    if (n <= 0 || base_ == nullptr) return;
#if defined(_WIN32)
    // Win32 primary path: PrefetchVirtualMemory (kernel32, Windows 8.1 or later), resolved
    // dynamically so the binary still runs on older boxes.  Batched by NS_PREFETCH_BATCH
    // entries per call (note section 4.2 item 2: 4096-entry parallel issue for prefill).
    struct NemosandPrefetchRange {
        void* ptr;
        size_t len;
        ULONG_PTR attr;
    };
    typedef BOOL(WINAPI* NemosandPrefetchFn)(HANDLE, ULONG_PTR, void*, ULONG);
    static NemosandPrefetchRange rg[NS_PREFETCH_BATCH];
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    NemosandPrefetchFn fn = nullptr;
    if (k32 != nullptr) {
        fn = (NemosandPrefetchFn)GetProcAddress(k32, "PrefetchVirtualMemory");
    }
    int b0 = 0;
    while (b0 < n) {
        int cnt = n - b0;
        if (NS_PREFETCH_BATCH < cnt) cnt = NS_PREFETCH_BATCH;
        int filled = 0;
        for (int i = 0; i < cnt; ++i) {
            const uint8_t* p = row_ptr(row_ids[b0 + i]);
            if (p == nullptr) continue;
            const uintptr_t a = (uintptr_t)p;
            const uintptr_t pg = a - (a % 4096u);
            const uintptr_t span = (uintptr_t)row_bytes_ + (a - pg);
            const uintptr_t pgl = (span + 4095u) / 4096u * 4096u;
            rg[filled].ptr = (void*)pg;
            rg[filled].len = (size_t)pgl;
            rg[filled].attr = 0;
            ++filled;
        }
        if (fn != nullptr && 0 < filled) {
            fn(GetCurrentProcess(), (ULONG_PTR)filled, rg, 0);
        }
        b0 += cnt;
    }
#else
    // POSIX fallback (design doc section 2.5, from the llama.cpp patch): collect the touched
    // 4096-byte pages, sort, unique, then issue MADV_WILLNEED per contiguous run.
    std::vector<uintptr_t> pages;
    pages.reserve((size_t)n);
    for (int i = 0; i < n; ++i) {
        const uint8_t* p = row_ptr(row_ids[i]);
        if (p == nullptr) continue;
        const uintptr_t a = (uintptr_t)p;
        pages.push_back(a - (a % 4096u));
    }
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    size_t i0 = 0;
    while (i0 < pages.size()) {
        uintptr_t end = pages[i0] + 4096u;
        size_t i1 = i0 + 1;
        while (i1 < pages.size() && pages[i1] == end) {
            end += 4096u;
            ++i1;
        }
        ::madvise((void*)pages[i0], (size_t)(end - pages[i0]), MADV_WILLNEED);
        i0 = i1;
    }
#endif
}

void NemosandMmapTable::decode_hint(const uint8_t* row) const {
#if defined(_MSC_VER) || defined(__SSE2__)
    if (row != nullptr) _mm_prefetch((const char*)row, _MM_HINT_T1);
#endif
}

// ---- Hot-Row cache ----

bool NemosandRowCache::init(int bits) {
    if (!enabled) return true;
    const int slots = 1 << bits;
    tags.assign((size_t)slots, (uint64_t)-1);
    vals.assign((size_t)slots * (size_t)NS_HEAD_DIM, 0.0f);
    return true;
}

void NemosandRowCache::shutdown() {
    tags.clear();
    tags.shrink_to_fit();
    vals.clear();
    vals.shrink_to_fit();
    hits = 0;
    misses = 0;
}

int NemosandRowCache::index(uint64_t row_id) const {
    // q8_mmap.py L77-78, bit-exact: division by 2^k == logical right shift for unsigned ints.
    const uint64_t h64 = (row_id * 2654435761ull) & 0xFFFFFFFFull;
    return (int)(h64 / (1ull << (32 - NS_CACHE_BITS)));
}

float* NemosandRowCache::probe(uint64_t row_id, bool& hit) {
    const int idx = index(row_id);
    const size_t off = (size_t)idx * (size_t)NS_HEAD_DIM;
    if ((size_t)idx < tags.size() && tags[(size_t)idx] == row_id) {
        hit = true;
        ++hits;
        return vals.data() + off;
    }
    hit = false;
    ++misses;
    return vals.data() + off;
}

void NemosandRowCache::store(uint64_t row_id, const float* row256) {
    const int idx = index(row_id);
    const size_t off = (size_t)idx * (size_t)NS_HEAD_DIM;
    if ((size_t)idx < tags.size()) {
        tags[(size_t)idx] = row_id;
        std::memcpy(vals.data() + off, row256, (size_t)NS_HEAD_DIM * sizeof(float));
    }
}

// ---- env parsing (design doc section 4.2) ----

static bool ns_env_flag(const char* k, bool def) {
    const char* v = std::getenv(k);
    if (v == nullptr || v[0] == '\0') return def;
    return v[0] != '0';
}

static int ns_env_int(const char* k, int def) {
    const char* v = std::getenv(k);
    if (v == nullptr || v[0] == '\0') return def;
    return (int)std::strtol(v, nullptr, 10);
}

static uint64_t ns_env_u64(const char* k, uint64_t def) {
    const char* v = std::getenv(k);
    if (v == nullptr || v[0] == '\0') return def;
    return (uint64_t)std::strtoull(v, nullptr, 10);
}

static float ns_env_f32(const char* k, float def) {
    const char* v = std::getenv(k);
    if (v == nullptr || v[0] == '\0') return def;
    const float val = (float)std::strtod(v, nullptr);
    if (std::isnan((double)val)) return def;
    return val;
}

static void ns_env_smask(const char* k, int* out3) {
    const char* v = std::getenv(k);
    if (v == nullptr || v[0] == '\0') return;
    int a = 0, b = 0, c = 0;
    if (std::sscanf(v, "%d , %d , %d", &a, &b, &c) == 3) {
        out3[0] = (a != 0) ? 1 : 0;
        out3[1] = (b != 0) ? 1 : 0;
        out3[2] = (c != 0) ? 1 : 0;
    }
}

void ns_apply_env(NemosandConfig& cfg) {
    cfg.auto_init = ns_env_flag("NEMOSAND_ENGRAM_AUTO", false);
    cfg.prefill_only = ns_env_flag("NEMOSAND_PREFILL_ONLY", false);
    cfg.phase_enable = ns_env_flag("NEMOSAND_PHASE_ENABLE", false);
    cfg.cache_disable = ns_env_flag("NEMOSAND_CACHE_DISABLE", false);
    cfg.env_override = ns_env_flag("NEMOSAND_ENV_OVERRIDE", false);
    cfg.wkv_q8 = ns_env_flag("NEMOSAND_WKV_Q8", false);
    cfg.donor_sha256 = ns_env_flag("NEMOSAND_DONOR_SHA256", false);
    cfg.mode = ns_env_int("NEMOSAND_MODE", 0);
    cfg.think_bridge = ns_env_int("NEMOSAND_THINK_BRIDGE", 0);
    cfg.window = ns_env_int("NEMOSAND_WINDOW", NS_WINDOW);
    cfg.shuffle_seed = ns_env_u64("NEMOSAND_SHUFFLE_SEED", 42);
    cfg.alpha0 = ns_env_f32("NEMOSAND_ALPHA0", 0.80f);
    cfg.alpha1 = ns_env_f32("NEMOSAND_ALPHA1", 0.00f);
    cfg.tau0 = ns_env_f32("NEMOSAND_TAU0", 0.05f);
    cfg.tau1 = ns_env_f32("NEMOSAND_TAU1", 0.00f);
    cfg.smooth_temp0 = ns_env_f32("NEMOSAND_SMOOTH_TEMP0", 0.0f);
    cfg.smooth_temp1 = ns_env_f32("NEMOSAND_SMOOTH_TEMP1", 0.0f);
    cfg.alpha_think = ns_env_f32("NEMOSAND_ALPHA_THINK", 0.30f);
    cfg.tau_think = ns_env_f32("NEMOSAND_TAU_THINK", 0.07f);
    cfg.alpha_ans = ns_env_f32("NEMOSAND_ALPHA_ANS", 0.80f);
    cfg.tau_ans = ns_env_f32("NEMOSAND_TAU_ANS", 0.05f);
    ns_env_smask("NEMOSAND_SMASK", cfg.smask);
    cfg.engram_dir = (std::getenv("NEMOSAND_ENGRAM_DIR") != nullptr) ? std::getenv("NEMOSAND_ENGRAM_DIR") : "";
    cfg.engram_file = (std::getenv("NEMOSAND_ENGRAM_FILE") != nullptr) ? std::getenv("NEMOSAND_ENGRAM_FILE") : "";
    cfg.donor_gguf = (std::getenv("NEMOSAND_DONOR_GGUF") != nullptr) ? std::getenv("NEMOSAND_DONOR_GGUF") : "";
    cfg.donor_tokjson = (std::getenv("NEMOSAND_DONOR_TOKJSON") != nullptr) ? std::getenv("NEMOSAND_DONOR_TOKJSON") : "";
    cfg.meta_json = (std::getenv("NEMOSAND_META_JSON") != nullptr) ? std::getenv("NEMOSAND_META_JSON") : "";
    cfg.token_map = (std::getenv("NEMOSAND_TOKEN_MAP") != nullptr) ? std::getenv("NEMOSAND_TOKEN_MAP") : "";
    cfg.adapter_dir = (std::getenv("NEMOSAND_ADAPTER_DIR") != nullptr) ? std::getenv("NEMOSAND_ADAPTER_DIR") : "";
    cfg.kv_bin = (std::getenv("NEMOSAND_KV_BIN") != nullptr) ? std::getenv("NEMOSAND_KV_BIN") : "";
    cfg.gate_bin = (std::getenv("NEMOSAND_GATE_BIN") != nullptr) ? std::getenv("NEMOSAND_GATE_BIN") : "";
    cfg.kv1_bin = (std::getenv("NEMOSAND_KV1_BIN") != nullptr) ? std::getenv("NEMOSAND_KV1_BIN") : "";
    cfg.gate1_bin = (std::getenv("NEMOSAND_GATE1_BIN") != nullptr) ? std::getenv("NEMOSAND_GATE1_BIN") : "";
}

// ---- donor detection: raw bin path ----

static bool ns_probe_rawbin(const std::filesystem::path& path, uint64_t& rows_out,
                            std::string& err) {
    std::FILE* f = std::fopen(path.string().c_str(), "rb");
    if (f == nullptr) {
        err = "[nemosand] cannot open raw bin: " + path.string();
        return false;
    }
    uint8_t head[NS_RAW_BIN_HEADER_BYTES];
    const size_t got = std::fread(head, 1, sizeof(head), f);
    std::fclose(f);
    if (got != sizeof(head)) {
        err = "[nemosand] raw bin header truncated: " + path.string();
        return false;
    }
    if (head[0] != 'D' || head[1] != 'S' || head[2] != 'V' || head[3] != '1' ||
        head[4] != 'E' || head[5] != 'N' || head[6] != '4' || head[7] != '1') {
        err = "[nemosand] raw bin magic mismatch (expect DSV1EN41): " + path.string();
        return false;
    }
    const uint32_t layer = ns_rd_u32(head + 8);
    const uint64_t rows = ns_rd_u64(head + 24);
    const uint64_t rows_dup = ns_rd_u64(head + 32);
    const uint64_t row_bytes = ns_rd_u64(head + 40);
    // u32@8 is the donor layer id (measured on the real bins, P4-2 t_2206493c): the l1 bin
    // carries 1, the l14 bin carries 14 - the slot's ple layer, not a format version (the
    // design doc's "version u32@8 = 1" generalised the l1 measurement by mistake).
    if (layer != NS_ACTIVE_LID0 && layer != NS_ACTIVE_LID1) {
        err = "[nemosand] raw bin layer id " + std::to_string(layer) +
              " is not a ple layer (expect " + std::to_string(NS_ACTIVE_LID0) + " or " +
              std::to_string(NS_ACTIVE_LID1) + "): " + path.string();
        return false;
    }
    if (row_bytes != NS_RAW_BIN_ROW_BYTES) {
        err = "[nemosand] raw bin row_bytes " + std::to_string(row_bytes) + " != 264: " +
              path.string();
        return false;
    }
    if (rows != rows_dup) {
        err = "[nemosand] raw bin rows field duplicated with mismatch: " + path.string();
        return false;
    }
    std::error_code ec;
    const uint64_t fsize = (uint64_t)std::filesystem::file_size(path, ec);
    const uint64_t expect = NS_RAW_BIN_DATA_OFFSET + rows * NS_RAW_BIN_ROW_BYTES;
    if (fsize != expect) {
        err = "[nemosand] raw bin size identity failed (size " + std::to_string(fsize) +
              ", expect 4096 + rows * 264 = " + std::to_string(expect) + "): " + path.string();
        return false;
    }
    rows_out = rows;
    return true;
}

bool ns_manifest_check(const std::filesystem::path& dir, std::string& err) {
    const std::filesystem::path mf = dir / "engram-manifest.json";
    std::FILE* f = std::fopen(mf.string().c_str(), "rb");
    if (f == nullptr) {
        err = "[nemosand] missing engram-manifest.json in " + dir.string();
        return false;
    }
    std::string buf;
    char chunk[1024];
    size_t nread = 0;
    while ((nread = std::fread(chunk, 1, sizeof(chunk), f)) != 0) {
        buf.append(chunk, nread);
    }
    std::fclose(f);
    if (buf.find("dsv41-engram-manifest") == std::string::npos) {
        err = "[nemosand] manifest format string dsv41-engram-manifest not found: " + mf.string();
        return false;
    }
    const size_t rb = buf.find("row_bytes");
    if (rb == std::string::npos) {
        err = "[nemosand] manifest row_bytes key not found: " + mf.string();
        return false;
    }
    const char* p = buf.c_str() + rb;
    while (*p != '\0' && (*p < '0' || '9' < *p)) ++p;
    if (*p == '\0' || std::atoi(p) != 264) {
        err = "[nemosand] manifest row_bytes != 264: " + mf.string();
        return false;
    }
    // NOTE (P3 decision point): full tables[] verification (file / size / sha256 per entry) is
    // env-gated (NEMOSAND_DONOR_SHA256) and deferred to P3; the O(1) size identity per file is
    // enforced by ns_probe_rawbin, which is the default per the design doc section 2.2.
    return true;
}

static bool ns_load_rawbin(const NemosandConfig& cfg, NemosandDonor& out, std::string& err) {
    const std::filesystem::path dir(cfg.engram_dir);
    const std::filesystem::path p1 = dir / "engram-l1-r0of1.bin";
    const std::filesystem::path p14 = dir / "engram-l14-r0of1.bin";
    uint64_t rows1 = 0, rows14 = 0;
    if (!ns_probe_rawbin(p1, rows1, err)) return false;
    if (!ns_probe_rawbin(p14, rows14, err)) return false;
    if (!ns_manifest_check(dir, err)) return false;
    if (rows1 != NS_ENGRAM_ROWS_L1 || rows14 != NS_ENGRAM_ROWS_L14) {
        err = "[nemosand] raw bin row counts differ from the meta layout (l1 " +
              std::to_string(rows1) + ", l14 " + std::to_string(rows14) + ")";
        return false;
    }
    NemosandMmapTable* t1 = new NemosandMmapTable();
    NemosandMmapTable* t14 = new NemosandMmapTable();
    if (!(*t1).open(p1, NS_RAW_BIN_DATA_OFFSET, rows1, NS_RAW_BIN_ROW_BYTES, err) ||
        !(*t14).open(p14, NS_RAW_BIN_DATA_OFFSET, rows14, NS_RAW_BIN_ROW_BYTES, err)) {
        delete t1;
        delete t14;
        return false;
    }
    out.kind = NemosandDonorKind::RawBin;
    out.format = NemosandRowFormat::RawBinE4M3;
    out.row_bytes = NS_RAW_BIN_ROW_BYTES;
    out.rows_total = rows1 + rows14;
    out.n_slots = 2;
    out.slots[0].table = t1;
    out.slots[0].row_lo = 0;
    out.slots[0].row_hi = rows1;
    out.slots[0].data_offset = NS_RAW_BIN_DATA_OFFSET;
    out.slots[0].rows = rows1;
    out.slots[1].table = t14;
    out.slots[1].row_lo = rows1;
    out.slots[1].row_hi = rows1 + rows14;
    out.slots[1].data_offset = NS_RAW_BIN_DATA_OFFSET;
    out.slots[1].rows = rows14;
    return true;
}

// ---- donor detection: GGUF paths (merged or 2-shard) ----

static bool ns_gguf_donor(const NemosandConfig& cfg, NemosandDonor& out, std::string& err) {
    strata::nemochonk::NcGgufDir dir;
    if (!dir.open(cfg.engram_file, err)) return false;
    const strata::nemochonk::GgufTensorInfo* merged =
        dir.find("per_layer_token_embd.weight");
    const strata::nemochonk::GgufTensorInfo* s1 = dir.find("blk.1.engram_embd.weight");
    const strata::nemochonk::GgufTensorInfo* s14 = dir.find("blk.14.engram_embd.weight");
    const strata::nemochonk::GgufTensorInfo* ref = (merged != nullptr) ? merged : s1;
    if (ref == nullptr) {
        err = "[nemosand] no engram tensor in GGUF (expect per_layer_token_embd.weight or "
              "blk.N.engram_embd.weight): " + cfg.engram_file;
        return false;
    }
    const strata::nemochonk::GgufTensorInfo& r0 = *ref;
    if (r0.dims.empty() || r0.dims[0] != NS_HEAD_DIM) {
        err = "[nemosand] engram tensor head dim != 256: " + cfg.engram_file;
        return false;
    }
    NemosandRowFormat fmt = NemosandRowFormat::GgufQ8_0;
    if (r0.qtype == strata::nemochonk::NcQuantType::Q8_0) {
        fmt = NemosandRowFormat::GgufQ8_0;
    } else if (r0.qtype == strata::nemochonk::NcQuantType::Q6_K) {
        fmt = NemosandRowFormat::GgufQ6_K;
    } else {
        err = "[nemosand] unsupported engram GGUF dtype (expect type 8 Q8_0 or type 14 Q6_K), got "
              + std::to_string(r0.gguf_type);
        return false;
    }
    const uint64_t rb = (uint64_t)strata::nemochonk::nc_qtype_row_bytes(
        r0.qtype, (int64_t)NS_HEAD_DIM);
    out.format = fmt;
    out.row_bytes = rb;
    if (merged != nullptr) {
        // Single merged tensor: one file, both slots share the table.  Row mapping (design doc
        // section 2.2): blk.1 rows [0, 384006168), blk.14 rows [384006168, 768022850).
        const strata::nemochonk::GgufTensorInfo& rm = *merged;
        if ((int)rm.dims.size() < 2 || rm.dims[1] != (int64_t)NS_ENGRAM_ROWS_TOTAL) {
            err = "[nemosand] merged engram rows != 768022850 (meta engram_ne1): " +
                  cfg.engram_file;
            return false;
        }
        if (rm.nbytes != (uint64_t)rm.dims[1] * rb) {
            err = "[nemosand] merged engram nbytes mismatch vs rows * row_bytes: " +
                  cfg.engram_file;
            return false;
        }
        const std::filesystem::path shard = dir.shard_paths().at((size_t)rm.shard_idx);
        NemosandMmapTable* t = new NemosandMmapTable();
        if (!(*t).open(shard, rm.file_offset, (uint64_t)rm.dims[1], rb, err)) {
            delete t;
            return false;
        }
        out.kind = NemosandDonorKind::GgufMerged;
        out.rows_total = (uint64_t)rm.dims[1];
        out.n_slots = 2;
        out.slots[0].table = t;
        out.slots[0].row_lo = 0;
        out.slots[0].row_hi = NS_ENGRAM_ROWS_L1;
        out.slots[0].data_offset = rm.file_offset;
        out.slots[0].rows = NS_ENGRAM_ROWS_L1;
        out.slots[1].table = t;
        out.slots[1].row_lo = NS_ENGRAM_ROWS_L1;
        out.slots[1].row_hi = NS_ENGRAM_ROWS_TOTAL;
        out.slots[1].data_offset = rm.file_offset;
        out.slots[1].rows = NS_ENGRAM_ROWS_L14;
        return true;
    }
    if (s1 != nullptr && s14 != nullptr) {
        // 2-shard GGUF: one tensor per slot (each may live in its own shard file).
        const strata::nemochonk::GgufTensorInfo& r1 = *s1;
        const strata::nemochonk::GgufTensorInfo& r14 = *s14;
        if (r1.dims[1] != (int64_t)NS_ENGRAM_ROWS_L1 || r14.dims[1] != (int64_t)NS_ENGRAM_ROWS_L14) {
            err = "[nemosand] shard engram rows differ from the meta layout (blk.1 " +
                  std::to_string((uint64_t)r1.dims[1]) + ", blk.14 " +
                  std::to_string((uint64_t)r14.dims[1]) + ")";
            return false;
        }
        const std::filesystem::path path1 = dir.shard_paths().at((size_t)r1.shard_idx);
        const std::filesystem::path path14 = dir.shard_paths().at((size_t)r14.shard_idx);
        NemosandMmapTable* t1 = new NemosandMmapTable();
        NemosandMmapTable* t14 = new NemosandMmapTable();
        if (!(*t1).open(path1, r1.file_offset, (uint64_t)r1.dims[1], rb, err) ||
            !(*t14).open(path14, r14.file_offset, (uint64_t)r14.dims[1], rb, err)) {
            delete t1;
            delete t14;
            return false;
        }
        out.kind = NemosandDonorKind::GgufSharded;
        out.rows_total = NS_ENGRAM_ROWS_TOTAL;
        out.n_slots = 2;
        out.slots[0].table = t1;
        out.slots[0].row_lo = 0;
        out.slots[0].row_hi = NS_ENGRAM_ROWS_L1;
        out.slots[0].data_offset = r1.file_offset;
        out.slots[0].rows = NS_ENGRAM_ROWS_L1;
        out.slots[1].table = t14;
        out.slots[1].row_lo = NS_ENGRAM_ROWS_L1;
        out.slots[1].row_hi = NS_ENGRAM_ROWS_TOTAL;
        out.slots[1].data_offset = r14.file_offset;
        out.slots[1].rows = NS_ENGRAM_ROWS_L14;
        return true;
    }
    err = "[nemosand] half-defined shard GGUF (one shard tensor missing): " + cfg.engram_file;
    return false;
}

// ---- three-path entry (design doc section 2.2) ----

bool ns_load_donor(const NemosandConfig& cfg, NemosandDonor& out, std::string& err) {
    out = NemosandDonor();
    if (!cfg.engram_file.empty()) {
        // FILE takes precedence over DIR (design doc section 4.2).
        std::FILE* f = std::fopen(cfg.engram_file.c_str(), "rb");
        if (f == nullptr) {
            err = "[nemosand] cannot open NEMOSAND_ENGRAM_FILE: " + cfg.engram_file;
            return false;
        }
        uint8_t head[8] = {0};
        const size_t got = std::fread(head, 1, sizeof(head), f);
        std::fclose(f);
        if (got != sizeof(head)) {
            err = "[nemosand] donor file shorter than 8 bytes: " + cfg.engram_file;
            return false;
        }
        if (head[0] == NS_GGUF_MAGIC0 && head[1] == 'G' && head[2] == 'U' && head[3] == 'F') {
            return ns_gguf_donor(cfg, out, err);
        }
        if (head[0] == 'D' && head[1] == 'S' && head[2] == 'V' && head[3] == '1' &&
            head[4] == 'E' && head[5] == 'N' && head[6] == '4' && head[7] == '1') {
            // A raw bin file passed directly: single slot 0 only (the canonical raw bin donor
            // is the directory flow below; this branch supports hand-picked files).
            ns_log("[nemosand] single raw bin file given as NEMOSAND_ENGRAM_FILE; the "
                   "directory flow (NEMOSAND_ENGRAM_DIR) is the canonical raw bin path");
            const std::filesystem::path p(cfg.engram_file);
            uint64_t rows = 0;
            if (!ns_probe_rawbin(p, rows, err)) return false;
            NemosandMmapTable* t = new NemosandMmapTable();
            if (!(*t).open(p, NS_RAW_BIN_DATA_OFFSET, rows, NS_RAW_BIN_ROW_BYTES, err)) {
                delete t;
                return false;
            }
            out.kind = NemosandDonorKind::RawBin;
            out.format = NemosandRowFormat::RawBinE4M3;
            out.row_bytes = NS_RAW_BIN_ROW_BYTES;
            out.rows_total = rows;
            out.n_slots = 1;
            out.slots[0].table = t;
            out.slots[0].row_lo = 0;
            out.slots[0].row_hi = rows;
            out.slots[0].data_offset = NS_RAW_BIN_DATA_OFFSET;
            out.slots[0].rows = rows;
            return true;
        }
        err = "[nemosand] unknown donor magic in " + cfg.engram_file +
              " (expect GGUF or DSV1EN41)";
        return false;
    }
    if (!cfg.engram_dir.empty()) {
        return ns_load_rawbin(cfg, out, err);
    }
    return false;  // no donor env: caller decides (warn and continue, donor-less start)
}

void ns_close_donor(NemosandDonor& donor) {
    // The merged GGUF path wires both slots to the SAME table: delete it exactly once.
    if (donor.slots[0].table != nullptr && donor.slots[0].table == donor.slots[1].table) {
        donor.slots[1].table = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (donor.slots[i].table != nullptr) {
            (*donor.slots[i].table).close();
            delete donor.slots[i].table;
            donor.slots[i].table = nullptr;
        }
        donor.slots[i].row_lo = 0;
        donor.slots[i].row_hi = 0;
        donor.slots[i].data_offset = 0;
        donor.slots[i].rows = 0;
    }
    donor.kind = NemosandDonorKind::None;
    donor.n_slots = 0;
    donor.rows_total = 0;
    donor.row_bytes = 0;
}

// ---- ncx-facing entry points (P2-5, card t_d1dd44ac: runtime wiring of the ncx hooks) ----
//
// Module-side runtime state (single-threaded engine loop):
//   ns_rt      - config snapshot, donor mmap, meta/token map, both tokenizers, the 128 MiB
//                Hot-Row cache and the recipient token history [0, pos+T).
//   ns_batches - one NsInjectBatch per streams base pointer (see ns_prepare_batch): prefill
//                embeds S chunks BEFORE the layer loop runs, so chunk c's batch must survive
//                until the active-layer inject of chunk c.  The store is keyed by the chunk
//                base pointer and capped at NS_BATCH_TOKEN_CAP stored tokens (oldest evicted;
//                one prefill_super call stores at most step_cap tokens).
//
// Per-token composition (every piece verified by the P2-2/P2-3/P2-4 goldens):
//   recipient history -> ns_bridge_donor_ids (P2-2 causal UTF-8 suffix bridge + donor BPE)
//                -> ns_hash_from_ds_ids slot 0 (P2-3 rolling N-gram hash, token_map applied
//                inside) -> ns_gather_rows (P2-1/P2-3 dequant + Hot-Row cache)
//                -> f16 RTNE pack (P2-4 ns_f32_to_f16_rn) -> NsInjectBatch.
//   keep0 = the alive flag of BOTH steps: a dead bridge window or a DEAD canonical id keeps
//   the token at keep 0, and k_nemosand_inject returns before any write (design doc 3.4).
//
// Engine-level skip (design doc section 3.4, note section 5 L224): when the module is
// disabled or every configured alpha is 0, ns_active_lid() is false and ns_prepare_batch
// returns before any work, so the CUDA Graph segmentation and the generated tokens match the
// stock engine 100%.

// HIP builds exclude ncx_nemosand.cu (k_nemosand_kv_gemm + cudaLaunchKernel are CUDA-only),
// so the disabled-side stubs live here and the ncx hooks link and gate off - the same contract
// as a failed upload on the CUDA build.
#if defined(STRATA_USE_HIP)
bool ns_upload_adapter(const NemosandConfig&, uint64_t& vram_out, std::string&) {
    vram_out = 0;
    return false;
}
bool ns_engram_enabled() { return false; }
uint64_t ns_gpu_vram_bytes() { return 0; }
void ns_inject_layer(int, void*, float*) {}
// P2-6: gate 3 needs the CUDA kernel; the HIP lane builds no ncx_nemosand.cu, so the
// selftest gate reports SKIP with the reason (the same contract as a failed upload).
bool ns_selftest_inject_parity(NsSelftestInjectResult& out) {
    out = NsSelftestInjectResult();
    out.err = "ncx_nemosand.cu not built (HIP lane)";
    return true;
}
#endif

// defined further down in this TU (ns_adapter_path, adapter section)
static std::string ns_adapter_path(const NemosandConfig& cfg, const std::string& specific,
                                   const char* default_name);

// cap on the total tokens kept alive across the keyed batch store (16384 tokens x 12 KiB
// rows0 = about 200 MiB host RAM worst case; a single prefill_super call never exceeds
// step_cap tokens, so the eviction never touches the current call's chunks)
static constexpr int NS_BATCH_TOKEN_CAP = 16384;

struct NsBatchEntry {
    const float* streams = nullptr;
    NsInjectBatch batch;
};
static std::vector<NsBatchEntry> ns_batches;

struct NsRuntime {
    bool on = false;             // ACTIVE after ns_maybe_auto_init
    bool alpha_possible = false; // some configured alpha is nonzero (engine-level skip)
    int cur_T = 0;               // T of the most recently prepared batch (PREFILL_ONLY skip)
    NemosandConfig cfg;
    NemosandDonor donor;
    NsEngramMeta meta;
    NsTokenMap token_map;
    NemosandHashParams hp;
    NemosandBridgeParams bp;
    NemosandBridgeSource src;
    NsDs41BpeTokenizer* dtok = nullptr;  // donor vocab (owned)
    strata::nemochonk::TekkenTokenizer* rtok = nullptr;  // recipient tokenizer (owned)
    NemosandRowCache cache;      // 131072 slots x 1024 B = 128 MiB (P2-1)
    std::vector<int32_t> hist;   // recipient token history [0, pos+T)
};
static NsRuntime ns_rt;

static bool ns_alpha_possible(const NemosandConfig& cfg) {
    if (cfg.alpha0 != 0.0f || cfg.alpha1 != 0.0f) return true;
    if (cfg.phase_enable && (cfg.alpha_think != 0.0f || cfg.alpha_ans != 0.0f)) return true;
    return false;
}

// One token's slot-0 engram rows: P2-2 bridge (recipient window -> donor ids) + P2-3 rolling
// N-gram hash with the token map applied inside.  Returns the alive flag; rows24 always
// holds the fully computed 24 row ids (pad-hash rows for blocked vectors, hash_bridge.py
// L59-69 semantics kept by P2-3).
static bool ns_compose_token(const NemosandHashParams& hp, const NemosandBridgeParams& bp,
                             const NemosandBridgeSource& src, const NsDs41BpeTokenizer& dtok,
                             const int32_t* prefix, int n_prefix, int pos, uint64_t* rows24) {
    std::vector<int32_t> ds;
    const bool bridge_alive =
        ns_bridge_donor_ids(prefix, n_prefix, pos, bp, src, dtok, ds);
    const bool hash_alive =
        ns_hash_from_ds_ids(hp, 0, ds.data(), (int)ds.size(), rows24);
    return bridge_alive && hash_alive;
}

// Per-token (alpha, tau): mode 0 uses (cfg.alpha0, cfg.tau0) for every token; the 3-phase
// schedule (NEMOSAND_PHASE_ENABLE) resolves the phase per token (P2-2 classify) and picks
// the think/answer pair (gating.py L57-72 defaults).
static void ns_phase_alpha_tau(const NemosandConfig& cfg, const NemosandBridgeParams& bp,
                               const NemosandBridgeSource& src, const int32_t* prefix,
                               int n_prefix, int pos, float& alpha, float& tau) {
    if (!cfg.phase_enable) {
        alpha = cfg.alpha0;
        tau = cfg.tau0;
        return;
    }
    const NemosandPhaseInfo ph =
        ns_classify_token_phase(prefix, n_prefix, pos, cfg.think_bridge, bp.patch_promote);
    if (ph.phase == 1) {
        alpha = cfg.alpha_think;
        tau = cfg.tau_think;
    } else if (ph.phase == 2) {
        alpha = cfg.alpha_ans;
        tau = cfg.tau_ans;
    } else {
        alpha = cfg.alpha0;
        tau = cfg.tau0;
    }
}

// Keyed batch store: same pointer replaces, oldest entries evict while the stored tokens
// exceed NS_BATCH_TOKEN_CAP.
static void ns_store_put(const float* streams, NsInjectBatch&& b) {
    for (size_t i = 0; i < ns_batches.size(); ++i) {
        if (ns_batches[i].streams == streams) {
            ns_batches[i].batch = std::move(b);
            return;
        }
    }
    ns_batches.push_back(NsBatchEntry{streams, std::move(b)});
    size_t total = 0;
    for (size_t i = 0; i < ns_batches.size(); ++i) total += (size_t)ns_batches[i].batch.T;
    while ((size_t)NS_BATCH_TOKEN_CAP < total && !ns_batches.empty()) {
        total -= (size_t)ns_batches.front().batch.T;
        ns_batches.erase(ns_batches.begin());
    }
}

NsInjectBatch* ns_batch_for(const void* streams) {
    if (streams == nullptr) return nullptr;
    const float* key = (const float*)streams;
    for (size_t i = 0; i < ns_batches.size(); ++i)
        if (ns_batches[i].streams == key) return &ns_batches[i].batch;
    return nullptr;
}

static std::string ns_donor_type_name(const NemosandDonor& d) {
    if (d.format == NemosandRowFormat::GgufQ8_0) return "Q8_0";
    if (d.format == NemosandRowFormat::GgufQ6_K) return "Q6_K";
    return "E4M3-raw";
}

static bool ns_load_recipient_tokenizer(const std::string& model_path, std::string& err) {
    const char* envp = std::getenv("NEMOSAND_TEKKEN_JSON");
    std::filesystem::path p = (envp != nullptr) ? std::filesystem::path(envp)
                                                : std::filesystem::path();
    if (p.empty()) {
        // the host resolves the tokenizer beside the pack (note section 4.3 L209): the
        // pack's directory when model_path is a non-GGUF file, the path itself otherwise
        std::filesystem::path mp(model_path);
        std::error_code ec;
        if (std::filesystem::is_regular_file(mp, ec) &&
            !strata::nemochonk::NcGgufDir::is_gguf_path(model_path)) {
            mp = mp.parent_path();
        }
        p = mp;
    }
    ns_rt.rtok = new (std::nothrow) strata::nemochonk::TekkenTokenizer();
    if (ns_rt.rtok == nullptr) {
        err = "[nemosand] recipient tokenizer alloc failed";
        return false;
    }
    if (!(*ns_rt.rtok).load_auto(p.string(), err)) {
        err = "[nemosand] recipient tokenizer load failed: " + err;
        delete ns_rt.rtok;
        ns_rt.rtok = nullptr;
        return false;
    }
    return true;
}

bool ns_maybe_auto_init(const std::string& model_path) {
    if (ns_rt.on) return true;  // Engine::load runs once per process
    NemosandConfig cfg;
    ns_apply_env(cfg);
    if (!cfg.auto_init) {
        ns_log("[nemosand] DISABLED: no donor configured (NEMOSAND_ENGRAM_AUTO not set, "
               "engine continues donor-less)");
        return false;
    }
    std::string err;
    NemosandDonor donor;
    if (!ns_load_donor(cfg, donor, err)) {
        if (!err.empty()) ns_log(err.c_str());
        ns_log("[nemosand] DISABLED: donor load failed (engine continues donor-less, alpha "
               "treated as zero)");
        ns_close_donor(donor);
        return false;
    }
    const std::string meta_path = ns_adapter_path(cfg, cfg.meta_json, "ds41_engram_meta.json");
    const std::string map_path = ns_adapter_path(cfg, cfg.token_map, "ds41_token_map.bin");
    if (meta_path.empty() || map_path.empty()) {
        ns_log("[nemosand] DISABLED: ds41_engram_meta.json / ds41_token_map.bin not "
               "configured (NEMOSAND_META_JSON / NEMOSAND_TOKEN_MAP / NEMOSAND_ADAPTER_DIR)");
        ns_close_donor(donor);
        return false;
    }
    if (!ns_rt.meta.load(meta_path, err)) {
        ns_log(err.c_str());
        ns_log("[nemosand] DISABLED: engram meta load failed");
        ns_close_donor(donor);
        return false;
    }
    // donor vocab first (note section 4.2 item 3: both paths, GGUF primary / JSON fallback)
    ns_rt.dtok = new (std::nothrow) NsDs41BpeTokenizer();
    if (ns_rt.dtok == nullptr) {
        ns_log("[nemosand] DISABLED: donor tokenizer alloc failed");
        ns_close_donor(donor);
        return false;
    }
    bool vocab_ok = false;
    if (!cfg.donor_gguf.empty()) vocab_ok = (*ns_rt.dtok).load_gguf(cfg.donor_gguf, err);
    else if (!cfg.donor_tokjson.empty())
        vocab_ok = (*ns_rt.dtok).load_tokenizer_json(cfg.donor_tokjson, err);
    else
        err = "[nemosand] no donor vocabulary (NEMOSAND_DONOR_GGUF / NEMOSAND_DONOR_TOKJSON)";
    if (!vocab_ok) {
        ns_log(err.c_str());
        ns_log("[nemosand] DISABLED: donor vocabulary load failed");
        delete ns_rt.dtok;
        ns_rt.dtok = nullptr;
        ns_close_donor(donor);
        return false;
    }
    if (!ns_rt.token_map.load(map_path, (*ns_rt.dtok).vocab_size(), err)) {
        ns_log(err.c_str());
        ns_log("[nemosand] DISABLED: token map load failed (expected_n = donor vocab size)");
        delete ns_rt.dtok;
        ns_rt.dtok = nullptr;
        ns_close_donor(donor);
        return false;
    }
    if (!ns_load_recipient_tokenizer(model_path, err)) {
        ns_log(err.c_str());
        ns_log("[nemosand] DISABLED: recipient tokenizer load failed (bridge cannot run)");
        delete ns_rt.dtok;
        ns_rt.dtok = nullptr;
        ns_close_donor(donor);
        return false;
    }
    uint64_t vram = 0;
    // P4-4fix: alpha=0 zero-touch must reserve zero VRAM.  When every configured
    // alpha is 0 and NEMOSAND_ENV_OVERRIDE is off, the alpha can never become
    // nonzero mid-run (ns_apply_env re-reads only under env override) and the
    // engine-level skip already no-ops every inject hook, yet ns_upload_adapter
    // still reserved ~79.5 MiB BEFORE setup_experts - the expert pool then lost
    // 25 slots (measured POOL 2448 vs 2423 on .216, P4-4) and out-of-pool experts
    // fell to the CPU avx2 path, breaking bit parity with the unmodified ncx.
    // Skipping the upload leaves the load-time VRAM state identical to vanilla,
    // so the pool plan matches bit-for-bit; ns_gpu stays not-ready and
    // ns_inject_layer returns exactly as the alpha_possible=false path does.
    // alpha!=0 runs (or env-override runs, where alpha may flip mid-run) upload
    // exactly as before - the P4-2/P4-5 ACTIVE/firing behavior is untouched.
    if (!ns_alpha_possible(cfg) && !cfg.env_override) {
        ns_log("[nemosand] zero-touch (alpha=0, env override off): sidecar VRAM "
               "upload skipped - the sidecar reserves no VRAM (spec note section 5 L183)");
    } else if (!ns_upload_adapter(cfg, vram, err)) {
        ns_log(err.c_str());
        ns_log("[nemosand] DISABLED: adapter upload failed (engine continues donor-less)");
        delete ns_rt.rtok;
        ns_rt.rtok = nullptr;
        delete ns_rt.dtok;
        ns_rt.dtok = nullptr;
        ns_close_donor(donor);
        return false;
    }
    if (!cfg.cache_disable) {
        if (!ns_rt.cache.init(NS_CACHE_BITS))
            ns_log("[nemosand] Hot-Row cache init failed (continuing cache-less)");
    } else {
        ns_rt.cache.enabled = false;
    }
    ns_rt.cfg = cfg;
    ns_rt.donor = donor;
    ns_rt.hp.tm = &ns_rt.token_map;
    ns_rt.hp.pad_mapped = (uint64_t)ns_rt.meta.pad_mapped;
    for (int i = 0; i < 8; ++i) ns_rt.hp.multipliers[i] = (uint64_t)ns_rt.meta.layer_multipliers_u64[i];
    for (int i = 0; i < 48; ++i) {
        ns_rt.hp.head_offsets[i] = (uint64_t)ns_rt.meta.head_offsets[i];
        ns_rt.hp.head_primes[i] = (uint64_t)ns_rt.meta.head_vocab_sizes[i];
    }
    ns_rt.hp.shuffled = (ns_rt.cfg.mode == 1);
    ns_rt.hp.shuffle_seed = ns_rt.cfg.shuffle_seed;
    ns_rt.bp.window = ns_rt.cfg.window;
    ns_rt.bp.think_bridge = ns_rt.cfg.think_bridge;
    // U1: the patch (llama.cpp port) is the engine ground truth, so the turn-boundary set is
    // the patch set {1,2,3,4,7,8,17,18} with the tk 4/8 phase-2 promotion (P2-2 verified both
    // goldens; with the v0.1.0 defaults the phase is unused so the difference never manifests)
    ns_rt.bp.patch_promote = true;
    ns_rt.src = ns_tekken_bridge_source(ns_rt.rtok);
    ns_rt.alpha_possible = ns_alpha_possible(ns_rt.cfg);
    ns_rt.on = true;
    std::fprintf(stderr,
                 "[nemosand] ACTIVE M4-Sparse sidecar (type=%s, engram=%llu rows, vram=%.1f "
                 "MiB, alpha=[%.2f,%.2f], tau=[%.2f,%.2f], smask=[%.1f,%.1f,%.1f], window=%d)\n",
                 ns_donor_type_name(ns_rt.donor).c_str(), (unsigned long long)ns_rt.donor.rows_total,
                 (double)ns_gpu_vram_bytes() / 1048576.0, (double)ns_rt.cfg.alpha0,
                 (double)ns_rt.cfg.alpha1, (double)ns_rt.cfg.tau0, (double)ns_rt.cfg.tau1,
                 (double)ns_rt.cfg.smask[0], (double)ns_rt.cfg.smask[1],
                 (double)ns_rt.cfg.smask[2], ns_rt.cfg.window);
    return true;
}

void ns_reset_history() {
    // Engine::reset hook (design doc section 5.2): clear the per-seq recipient token history
    // and the keyed batch store (stale pointers from the previous sequence).
    ns_rt.hist.clear();
    ns_rt.cur_T = 0;
    ns_batches.clear();
}

void ns_restore_history(const int32_t* toks, int n) {
    // ckpt_restore hook (ncx_serve.inc): rebuild the history from the restored token sequence
    // so the bridge windows of the next batch see the full prefix.
    if (toks != nullptr && 0 < n) {
        ns_rt.hist.assign(toks, toks + n);
    } else {
        ns_rt.hist.clear();
    }
    ns_batches.clear();
    ns_rt.cur_T = 0;
}

void ns_prepare_batch(int pos, const int32_t* ids, int T, void* st, const float* streams) {
    // Causal UTF-8 suffix bridge + 64-bit rolling N-gram hash + row gather + f16 pack +
    // mmap prefetch (design doc sections 5.2 hook positions and 2.5; the adapter acts on the
    // dequantized 6144-dim row, so the donor format difference closes inside the dequantizer,
    // design doc section 3.1).  st is the engine stream (the inject H2D happens in
    // ns_inject_layer, on the same stream the hook passes).
    (void)st;
    if (!ns_rt.on || streams == nullptr || ids == nullptr || T <= 0) return;
    if (ns_rt.cfg.env_override) {  // dynamic alpha/tau changes (note section 4.2 L186-189)
        ns_apply_env(ns_rt.cfg);
        ns_rt.hp.shuffled = (ns_rt.cfg.mode == 1);
        ns_rt.hp.shuffle_seed = ns_rt.cfg.shuffle_seed;
        ns_rt.alpha_possible = ns_alpha_possible(ns_rt.cfg);
    }
    if (!ns_rt.alpha_possible) return;  // alpha=0 zero-touch: full engine-level skip
    // 1. recipient token history [0, pos+T) (the bridge windows read prefix[0..p])
    const int end = pos + T;
    if (0 <= pos) {
        if ((int)ns_rt.hist.size() < end) ns_rt.hist.resize((size_t)end, 0);
        for (int i = 0; i < T; ++i) ns_rt.hist[(size_t)pos + i] = ids[i];
    }
    ns_rt.cur_T = T;
    if (ns_rt.cfg.prefill_only && T == 1) return;  // decode is passed through
    // 2. per-token compose + gather + f16 pack
    NsInjectBatch b;
    b.T = T;
    b.rows0.assign((size_t)T * (size_t)NS_ROW_DIM, 0);
    b.alpha0.assign((size_t)T, 0.0f);
    b.tau0.assign((size_t)T, 0.0f);
    b.keep0.assign((size_t)T, 0.0f);
    std::vector<uint64_t> rows24((size_t)NS_N_COLS, 0);
    std::vector<uint64_t> all_rows((size_t)T * (size_t)NS_N_COLS, 0);
    std::vector<float> g6144((size_t)NS_ROW_DIM, 0.0f);
    NemosandRowCache* cache_ptr = ns_rt.cfg.cache_disable ? nullptr : &ns_rt.cache;
    bool all_dead = true;
    const int n_prefix = (int)ns_rt.hist.size();
    const bool have_donor = 0 < ns_rt.donor.n_slots;
    for (int t = 0; t < T; ++t) {
        const int p = pos + t;
        const bool alive = ns_compose_token(ns_rt.hp, ns_rt.bp, ns_rt.src, *ns_rt.dtok,
                                            ns_rt.hist.data(), n_prefix, p, rows24.data());
        float alpha = 0.0f, tau = 0.0f;
        ns_phase_alpha_tau(ns_rt.cfg, ns_rt.bp, ns_rt.src, ns_rt.hist.data(), n_prefix, p,
                           alpha, tau);
        b.alpha0[(size_t)t] = alpha;
        b.tau0[(size_t)t] = tau;
        b.keep0[(size_t)t] = alive ? 1.0f : 0.0f;
        if (alive) all_dead = false;
        for (int c = 0; c < NS_N_COLS; ++c) all_rows[(size_t)t * NS_N_COLS + c] = rows24[c];
        float* g = g6144.data();
        if (have_donor) {
            ns_gather_rows(ns_rt.donor, 0, rows24.data(), g, cache_ptr);
        } else {
            std::memset(g, 0, (size_t)NS_ROW_DIM * sizeof(float));
        }
        uint16_t* dst = b.rows0.data() + (size_t)t * (size_t)NS_ROW_DIM;
        for (int j = 0; j < NS_ROW_DIM; ++j) dst[j] = ns_inject::ns_f32_to_f16_rn(g[j]);
    }
    b.all_dead = all_dead;
    // 3. mmap prefetch (design doc section 2.5): prefill batches the whole chunk's slot-0
    // rows into NS_PREFETCH_BATCH-entry parallel calls; decode hints the 24 rows of the
    // current token with T1.
    if (have_donor && ns_rt.donor.slots[0].table != nullptr) {
        NemosandMmapTable* t0 = ns_rt.donor.slots[0].table;
        if (2 <= T) {
            std::vector<uint64_t> locals;
            locals.reserve(all_rows.size());
            for (size_t i = 0; i < all_rows.size(); ++i) {
                NsRowLocate loc;
                if (ns_row_locate(ns_rt.donor, all_rows[i], loc) && loc.slot == 0)
                    locals.push_back(loc.local_row);
            }
            (*t0).prefetch_batch(locals.data(), (int)locals.size());
        } else {
            for (int c = 0; c < NS_N_COLS; ++c) {
                NsRowLocate loc;
                if (ns_row_locate(ns_rt.donor, all_rows[c], loc) && loc.slot == 0 &&
                    loc.ptr != nullptr)
                    (*t0).decode_hint(loc.ptr);
            }
        }
    }
    // 4. store keyed by the streams base pointer the inject hook will pass
    ns_store_put(streams, std::move(b));
}

bool ns_active_lid(int lid) {
    // Engine-side skip (design doc section 3.4): a disabled module or an all-alpha-zero run
    // keeps the stock segmentation and skips the injection entirely.  The PREFILL_ONLY decode
    // skip lives in ns_decode_skip() (forward hooks) and the .cu's per-batch check.
    if (!ns_rt.on || !ns_rt.alpha_possible) return false;
    if (lid != NS_ACTIVE_LID0 && lid != NS_ACTIVE_LID1) return false;
    return true;
}

bool ns_decode_skip() {
    // The patch's skip_decode (prefill_only && nt == 1, patch diff L438) for the forward
    // path: one prepare per step, so cur_T == T here.  Keeps the stock graph structure.
    // prefill_super's S chunks are covered by the producer's per-batch early return.
    return ns_rt.cfg.prefill_only && ns_rt.cur_T == 1;
}

uint64_t ns_vram_bytes() {
    // P2-4: the adapter + Q8 workspace accounting lives in ncx_nemosand.cu
    // (ns_gpu_vram_bytes).  Measured constants: 144.0 MiB f16 path, 76.49 MiB + 3.0 MiB
    // chunk workspace for NEMOSAND_WKV_Q8 (the note section 5 log line reports 144.0 MiB).
    return ns_gpu_vram_bytes();
}

// ==== P2-6 (card t_23d3f12a): nemosand-selftest subcommand (design doc section 3.2) ====
//
// `ncx nemosand-selftest <ds41_engram_meta.json>` (note section 5 L223) runs the 3 gates of
// the design doc section 3.2 and prints each gate's numeric pass criterion (pass/fail
// decidable from the log alone).  No build needed to read the spec - THIS IS THE OUTPUT
// FORMAT SPEC (all lines on stderr, "[nemosand] " prefixed):
//
//   [nemosand] selftest: meta=<meta json path> vectors=<vector json path> map=<token map>
//   [nemosand] gate 1 hash                : vectors=64 mismatches=0 meta_agree=1 -> PASS
//   [nemosand] gate 1 hash (negative ctrl): shuffled differs from true on 64/64 vectors
//   [nemosand] gate 2a q8_0 dequant       : rows=4 elements=1024 max_err=0.00000000e+00
//                                           mismatches=0 -> PASS
//   [nemosand] gate 2b raw bin dequant    : rows=4 elements=1024 max_err=0.00000000e+00
//                                           mismatches=0 -> PASS
//   [nemosand] gate 2c q6_k dequant       : rows=4 elements=1024 max_err=0.00000000e+00
//                                           mismatches=0 -> PASS
//   [nemosand] gate 2 row0 ground truth   : donor=<path> norm_err=... first4_err=... -> PASS
//                 (only when the raw bin donor is configured; otherwise an informational
//                  "SKIP (no raw bin donor configured; synthetic golden covers the path)",
//                  which is NOT a failure - the design doc section 3.2 row 2 orders the
//                  synthetic rows to run unconditionally, and they did, above)
//   [nemosand] gate 3 cuda inject         : w=<source> configs=3 tokens=4
//                                           written_blocks=3 max_err=1.23e-07
//                                           masked_err=0.00000000e+00 -> PASS|FAIL
//   [nemosand] gate 3 cuda inject         : SKIP (<reason: no CUDA device / alloc failure
//                 / HIP lane without the .cu>) - inconclusive, gates 1/2 verdicts stand
//   [nemosand] selftest result: PASS (3/3 gates)  |  FAIL (<passed>/3)  |  SKIP (gate 3)
//
// Exit codes: 0 = all three gates PASS; 1 = at least one gate FAIL; 3 = gate 3 SKIP while
// gates 1/2 PASS (inconclusive).  A gate FAIL prints its numbers in the gate line, so CI
// greps "gate N ... -> PASS" / "selftest result: PASS".
//
// Gate definitions (design doc section 3.2, all numbers printed by the code):
//   1. hash  : the vector file's 64 golden vectors (generated by the REAL hash_bridge.py
//              with the real adapter v0.1.0 meta constants + ds41_token_map.bin) must match
//              ns_hash_all_slots bit-for-bit on all 48 columns x (TRUE_HASH + SHUFFLED_HASH
//              seed 42).  Pass criterion: mismatches == 0 AND meta_agree == 1 (the vector
//              file's meta block equals the real ds41_engram_meta.json constants).
//   2. q6_k_dequant_parity, generalized per design doc section 3.2 row 2 into the per-
//              format dequant parity on synthetic rows (donor-file independent):
//     2a Q8_0  (GGUF path)      rows x 256 elements, max_err == 0.0 (bit-exact)
//     2b raw bin (main line)    rows x 256 elements, max_err == 0.0 (bit-exact)
//     2c Q6_K (future donors)   rows x 256 elements, max_err == 0.0 (bit-exact)
//     The goldens are independent numpy float32 mirrors of the fixed evaluation order of
//     the design doc section 3.3, stored as f32 bit patterns in
//     nemosand_selftest_vectors.json (next to this source, also copied beside
//     ds41_engram_meta.json on the .216 box or given through NEMOSAND_SELFTEST_VECTORS).
//     Row 0 ground truth: when the raw bin donor is configured, dequantize global row 0
//     and compare against ds41_engram_meta.json sample_row_verify row 0 at E4M3 precision
//     (allowance 0.02: the measured P0-2 max element diff is 0.0103, so the bound is the
//     measured value x 2 - a real measurement, not an invention).
//   3. cuda_inject_parity: ns_selftest_inject_parity (ncx_nemosand.cu, spec in the hpp).
//
// Vector file resolution (first hit wins): NEMOSAND_SELFTEST_VECTORS env, then
// <meta dir>/nemosand_selftest_vectors.json.  The file ships in the repo beside this
// source (engine/src/nemochonk/ncx/nemosand_selftest_vectors.json, schema version
// "nemosand-selftest-vectors-v1", generated by the P2-6 gen_vectors.py; regenerate it
// with a different meta/token map pair BEFORE running the selftest against that pair).
//
// chr62 discipline: this whole section contains no chr(62) character (the parser and the
// gates use "<" / "!=" / "(*ptr).field" / unsigned division only).

// ---- minimal JSON value tree for the vector file (fixed schema subset: ints, strings
// without escapes, arrays, objects; no floats, no exponentials, depth-capped) ----

struct NsJv {
    enum Kind : uint8_t { Nul = 0, Bool, Num, Str, Arr, Obj };
    Kind kind = Nul;
    bool b = false;
    long long num = 0;
    double dnum = 0.0;   // set for decimal literals (meta norm/first4 floats)
    std::string str;
    std::vector<NsJv> arr;
    std::vector<std::string> obj_keys;  // object keys (parallel to obj_vals)
    std::vector<NsJv> obj_vals;         // object values (parallel to obj_keys)

    const NsJv* find(const char* key) const {
        if (kind != Obj) return nullptr;
        for (size_t i = 0; i < obj_keys.size(); ++i)
            if (obj_keys[i] == key) return &obj_vals[i];
        return nullptr;
    }
};

static void ns_jv_ws(const std::string& s, size_t& p) {
    while (p < s.size()) {
        const char c = s[p];
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') { ++p; continue; }
        break;
    }
}

static bool ns_jv_value(const std::string& s, size_t& p, NsJv& v, std::string& err, int depth);

static bool ns_jv_string(const std::string& s, size_t& p, NsJv& v) {
    ns_jv_ws(s, p);
    if (!(p < s.size()) || s[p] != '"') return false;
    ++p;
    v.kind = NsJv::Str;
    v.str.clear();
    // the vector file is generated ASCII hex + labels: no escapes are emitted, so none
    // are consumed (a bare backslash would end the parse - the generator never writes one)
    while (p < s.size() && s[p] != '"') { v.str.push_back(s[p]); ++p; }
    if (!(p < s.size())) return false;
    ++p;  // closing quote
    return true;
}

static bool ns_jv_number(const std::string& s, size_t& p, NsJv& v) {
    ns_jv_ws(s, p);
    const size_t st = p;
    if (p < s.size() && s[p] == '-') ++p;
    const size_t d0 = p;
    while (p < s.size() && (uint32_t)(s[p] - '0') < 10u) ++p;
    if (p == d0) return false;
    bool is_float = false;
    if (p < s.size() && s[p] == '.') {  // decimal fraction (the meta's norm/first4 floats)
        ++p;
        is_float = true;
        while (p < s.size() && (uint32_t)(s[p] - '0') < 10u) ++p;
    }
    v.kind = NsJv::Num;
    v.num = std::strtoll(s.substr(st, p - st).c_str(), nullptr, 10);
    v.dnum = is_float ? std::strtod(s.substr(st, p - st).c_str(), nullptr)
                      : (double)v.num;
    return true;
}

static bool ns_jv_value(const std::string& s, size_t& p, NsJv& v, std::string& err, int depth) {
    if (!(depth < 64)) { err = "json depth cap"; return false; }
    ns_jv_ws(s, p);
    if (!(p < s.size())) { err = "json eof"; return false; }
    const char c = s[p];
    if (c == '"') return ns_jv_string(s, p, v);
    if (c == '-' || (uint32_t)(c - '0') < 10u) return ns_jv_number(s, p, v);
    if (c == '[') {
        ++p;
        v.kind = NsJv::Arr;
        v.arr.clear();
        ns_jv_ws(s, p);
        if (p < s.size() && s[p] == ']') { ++p; return true; }
        while (true) {
            NsJv e;
            if (!ns_jv_value(s, p, e, err, depth + 1)) return false;
            v.arr.push_back(std::move(e));
            ns_jv_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            break;
        }
        if (!(p < s.size()) || s[p] != ']') { err = "json array not closed"; return false; }
        ++p;
        return true;
    }
    if (c == '{') {
        ++p;
        v.kind = NsJv::Obj;
        v.obj_keys.clear();
        v.obj_vals.clear();
        ns_jv_ws(s, p);
        if (p < s.size() && s[p] == '}') { ++p; return true; }
        while (true) {
            ns_jv_ws(s, p);
            std::string key;
            NsJv k;
            if (!ns_jv_string(s, p, k)) { err = "json key expected"; return false; }
            key = k.str;
            ns_jv_ws(s, p);
            if (!(p < s.size()) || s[p] != ':') { err = "json colon expected"; return false; }
            ++p;
            NsJv e;
            if (!ns_jv_value(s, p, e, err, depth + 1)) return false;
            v.obj_keys.push_back(key);
            v.obj_vals.push_back(std::move(e));
            ns_jv_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            break;
        }
        if (!(p < s.size()) || s[p] != '}') { err = "json object not closed"; return false; }
        ++p;
        return true;
    }
    // literals: true / false / null
    if (s.compare(p, 4, "true") == 0) { p += 4; v.kind = NsJv::Bool; v.b = true; return true; }
    if (s.compare(p, 5, "false") == 0) { p += 5; v.kind = NsJv::Bool; v.b = false; return true; }
    if (s.compare(p, 4, "null") == 0) { p += 4; v.kind = NsJv::Nul; return true; }
    err = "json unexpected byte";
    return false;
}

static bool ns_jv_parse_file(const std::string& path, NsJv& root, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "[nemosand] selftest: cannot open json: " + path;
        return false;
    }
    std::string data;
    char chunk[4096];
    size_t nr = 0;
    while ((nr = std::fread(chunk, 1, sizeof(chunk), f)) != 0) data.append(chunk, nr);
    std::fclose(f);
    size_t p = 0;
    if (!ns_jv_value(data, p, root, err, 0)) {
        err = "[nemosand] selftest: json parse failed (" + path + "): " + err;
        return false;
    }
    return true;
}

// integer array extraction (caps the output; the vector file is well-formed by generator)
static void ns_jv_ints(const NsJv& a, std::vector<long long>& out) {
    out.clear();
    if (a.kind != NsJv::Arr) return;
    out.reserve(a.arr.size());
    for (size_t i = 0; i < a.arr.size(); ++i) out.push_back(a.arr[i].num);
}

static bool ns_jv_ll(const NsJv* v, long long& out) {
    if (v == nullptr || v->kind != NsJv::Num) return false;
    out = v->num;
    return true;
}

static bool ns_jv_ull(const NsJv* v, uint64_t& out) {
    if (v == nullptr || v->kind != NsJv::Num || v->num < 0) return false;
    out = (uint64_t)v->num;
    return true;
}

// ---- vector file model ----

struct NsSelftestVec {
    std::vector<int32_t> ids;   // donor token ids (int32 like the hash API; < 2^31 by the
                                // meta: token_map entries stay below engram_ne1)
    uint64_t seed = 42;
    int alive_s0 = 0;
    int alive_s1 = 0;
    uint64_t true_s0[24] = {};
    uint64_t shuf_s0[24] = {};
    uint64_t true_s1[24] = {};
    uint64_t shuf_s1[24] = {};
};

struct NsSelftestFmt {
    uint64_t row_bytes = 0;
    std::vector<uint8_t> rows;       // flattened: rows.size() = n_rows x row_bytes
    std::vector<uint32_t> expected;  // flattened: rows.size() / row_bytes x 256 f32 bits
};

struct NsSelftestVectors {
    // meta block (cross-checked against the real ds41_engram_meta.json)
    long long ngram_size = 0;
    long long heads_per_ngram = 0;
    long long pad = -1;
    long long ne1 = 0;
    long long token_map_size = 0;
    std::vector<long long> mults;      // 8
    std::vector<long long> head_offsets;    // 48
    std::vector<long long> head_vocab_sizes;  // 48
    std::vector<NsSelftestVec> hash;
    NsSelftestFmt raw_bin;
    NsSelftestFmt q8_0;
    NsSelftestFmt q6_k;
};

static bool ns_selftest_fmt(const NsJv& fmt, NsSelftestFmt& out, std::string& err) {
    uint64_t rb = 0;
    if (!ns_jv_ull(fmt.find("row_bytes"), rb)) {
        err = "row_bytes missing";
        return false;
    }
    out.row_bytes = rb;
    const NsJv* rows = fmt.find("rows");
    const NsJv* exp = fmt.find("expected");
    if (rows == nullptr || rows->kind != NsJv::Arr ||
        exp == nullptr || exp->kind != NsJv::Arr ||
        rows->arr.size() != exp->arr.size()) {
        err = "rows/expected missing or mismatched";
        return false;
    }
    for (size_t r = 0; r < rows->arr.size(); ++r) {
        const NsJv& rh = rows->arr[r];
        if (rh.kind != NsJv::Str || rh.str.size() != out.row_bytes * 2) {
            err = "row hex length mismatch";
            return false;
        }
        for (size_t i = 0; i < out.row_bytes; ++i) {
            int v = 0;
            for (int k = 0; k < 2; ++k) {
                const char c = rh.str[i * 2 + (size_t)k];
                int d = 0;
                if ((uint32_t)(c - '0') < 10u) d = c - '0';
                else if ((uint32_t)(c - 'a') < 6u) d = c - 'a' + 10;
                else if ((uint32_t)(c - 'A') < 6u) d = c - 'A' + 10;
                else { err = "row hex digit invalid"; return false; }
                v = v * 16 + d;
            }
            out.rows.push_back((uint8_t)v);
        }
        const NsJv& eb = exp->arr[r];
        if (eb.kind != NsJv::Arr || eb.arr.size() != 256) {
            err = "expected must be 256 f32 bit patterns per row";
            return false;
        }
        for (size_t i = 0; i < 256; ++i) out.expected.push_back((uint32_t)eb.arr[i].num);
    }
    return true;
}

static bool ns_selftest_load_vectors(const std::string& path, NsSelftestVectors& out,
                                     std::string& err) {
    NsJv root;
    if (!ns_jv_parse_file(path, root, err)) return false;
    const NsJv* meta = root.find("meta");
    const NsJv* hv = root.find("hash_vectors");
    const NsJv* dq = root.find("dequant");
    if (meta == nullptr || hv == nullptr || hv->kind != NsJv::Arr || dq == nullptr) {
        err = "[nemosand] selftest: vector file schema (meta/hash_vectors/dequant)";
        return false;
    }
    ns_jv_ll(meta->find("ngram_size"), out.ngram_size);
    ns_jv_ll(meta->find("heads_per_ngram"), out.heads_per_ngram);
    ns_jv_ll(meta->find("engram_pad_mapped_id"), out.pad);
    ns_jv_ll(meta->find("engram_ne1"), out.ne1);
    ns_jv_ll(meta->find("token_map_size"), out.token_map_size);
    const NsJv* m1 = meta->find("layer_multipliers_u64");
    const NsJv* m2 = meta->find("head_offsets");
    const NsJv* m3 = meta->find("head_vocab_sizes");
    if (m1 == nullptr || m2 == nullptr || m3 == nullptr) {
        err = "[nemosand] selftest: vector file meta arrays missing";
        return false;
    }
    ns_jv_ints(*m1, out.mults);
    ns_jv_ints(*m2, out.head_offsets);
    ns_jv_ints(*m3, out.head_vocab_sizes);
    for (size_t v = 0; v < hv->arr.size(); ++v) {
        const NsJv& jv = hv->arr[v];
        NsSelftestVec sv;
        long long seed = 42;
        ns_jv_ll(jv.find("seed"), seed);
        sv.seed = (uint64_t)seed;
        const NsJv* ids = jv.find("ids");
        if (ids == nullptr || ids->kind != NsJv::Arr) {
            err = "hash vector ids missing";
            return false;
        }
        sv.ids.reserve(ids->arr.size());
        for (size_t i = 0; i < ids->arr.size(); ++i) sv.ids.push_back((int32_t)ids->arr[i].num);
        long long a0 = 0, a1 = 0;
        ns_jv_ll(jv.find("alive_s0"), a0);
        ns_jv_ll(jv.find("alive_s1"), a1);
        sv.alive_s0 = (int)a0;
        sv.alive_s1 = (int)a1;
        struct NsColName { const char* name; uint64_t* dst; };
        const NsColName cols[4] = {{"true_s0", sv.true_s0}, {"shuf_s0", sv.shuf_s0},
                                   {"true_s1", sv.true_s1}, {"shuf_s1", sv.shuf_s1}};
        for (int c = 0; c < 4; ++c) {
            const NsJv* ca = jv.find(cols[c].name);
            if (ca == nullptr || ca->kind != NsJv::Arr || ca->arr.size() != 24) {
                err = std::string("hash vector column ") + cols[c].name + " must be 24 ids";
                return false;
            }
            for (int i = 0; i < 24; ++i) cols[c].dst[i] = (uint64_t)ca->arr[i].num;
        }
        out.hash.push_back(std::move(sv));
    }
    const NsJv* rb = dq->find("raw_bin");
    const NsJv* q8 = dq->find("q8_0");
    const NsJv* q6 = dq->find("q6_k");
    if (rb == nullptr || q8 == nullptr || q6 == nullptr) {
        err = "[nemosand] selftest: dequant formats missing (raw_bin/q8_0/q6_k)";
        return false;
    }
    if (!ns_selftest_fmt(*rb, out.raw_bin, err) ||
        !ns_selftest_fmt(*q8, out.q8_0, err) ||
        !ns_selftest_fmt(*q6, out.q6_k, err)) {
        err = "[nemosand] selftest: dequant vector file: " + err;
        return false;
    }
    return true;
}

// ---- gate 2 runner: one format's synthetic rows through the module dequantizer vs the
// numpy f32 golden bit patterns.  Returns mismatches and the max |f32 diff| (0.0 iff all
// 256 bits per row match the golden). ----

static void ns_selftest_dequant_gate(const NsSelftestFmt& fmt,
                                     void (*dequant)(const uint8_t*, float*),
                                     long long& mismatches, double& max_err) {
    mismatches = 0;
    max_err = 0.0;
    if (fmt.row_bytes == 0 || fmt.rows.empty()) return;
    const size_t stride = (size_t)fmt.row_bytes;
    const size_t n_rows = fmt.rows.size() / stride;
    const size_t n_exp = fmt.expected.size() / 256;
    const size_t rows_cmp = n_rows < n_exp ? n_rows : n_exp;
    float vals[256];
    for (size_t r = 0; r < rows_cmp; ++r) {
        std::memset(vals, 0, sizeof(vals));
        dequant(fmt.rows.data() + r * stride, vals);
        const uint32_t* exp = fmt.expected.data() + r * 256;
        for (int i = 0; i < 256; ++i) {
            uint32_t got = 0;
            std::memcpy(&got, &vals[i], 4);
            if (got != exp[i]) {
                ++mismatches;
                // max over differing elements (the golden never holds NaN and the
                // synthetic rows never hit the NaN bytes: see the generator)
                const uint32_t eb = exp[i];
                float ev = 0.0f;
                std::memcpy(&ev, &eb, 4);
                const double diff = std::fabs((double)vals[i] - (double)ev);
                if (max_err < diff) max_err = diff;
            }
        }
    }
}

// ---- meta sample_row_verify row 0 (row0 ground truth when the raw bin donor exists) ----

static bool ns_selftest_row0_truth(const NsJv& meta_json, double& norm_out,
                                   double first4_out[4], std::string& err) {
    const NsJv* srv = meta_json.find("sample_row_verify");
    if (srv == nullptr || srv->kind != NsJv::Arr) {
        err = "sample_row_verify missing";
        return false;
    }
    for (size_t i = 0; i < srv->arr.size(); ++i) {
        const NsJv& e = srv->arr[i];
        long long row = -1;
        if (!ns_jv_ll(e.find("row"), row)) continue;
        if (row != 0) continue;
        const NsJv* norm = e.find("norm");
        const NsJv* f4 = e.find("first4");
        if (norm == nullptr || norm->kind != NsJv::Num || f4 == nullptr ||
            f4->kind != NsJv::Arr || f4->arr.size() != 4) {
            err = "sample_row_verify row 0 malformed";
            return false;
        }
        norm_out = norm->dnum;
        for (int k = 0; k < 4; ++k) first4_out[k] = f4->arr[k].dnum;
        return true;
    }
    err = "sample_row_verify row 0 missing";
    return false;
}

int ns_cmd_selftest(const std::string& model_path) {
    // see the section comment above for the output format spec (P2-6)
    NemosandConfig cfg;
    ns_apply_env(cfg);

    // ---- meta resolution: the given path when it loads, else the NEMOSAND_* env, else
    // beside the given path ----
    std::string meta_path = model_path;
    NsEngramMeta meta;
    std::string err;
    bool meta_ok = !meta_path.empty() && meta.load(meta_path, err);
    if (!meta_ok) {
        meta_path = ns_adapter_path(cfg, cfg.meta_json, "ds41_engram_meta.json");
        if (meta_path.empty() && !model_path.empty()) {
            meta_path = (std::filesystem::path(model_path).parent_path() /
                         "ds41_engram_meta.json").string();
        }
        err.clear();
        meta_ok = !meta_path.empty() && meta.load(meta_path, err);
    }
    if (!meta_ok) {
        ns_log("[nemosand] selftest FAIL: ds41_engram_meta.json not found/resolved "
               "(pass the meta json as the argument or set NEMOSAND_META_JSON / "
               "NEMOSAND_ADAPTER_DIR)");
        if (!err.empty()) ns_log(err.c_str());
        return 1;
    }

    // ---- vector file + meta JSON (token_map_size + sample_row_verify come from it) ----
    std::string vec_path = "";
    const char* env_vec = std::getenv("NEMOSAND_SELFTEST_VECTORS");
    if (env_vec != nullptr) vec_path = env_vec;
    if (vec_path.empty()) {
        vec_path = (std::filesystem::path(meta_path).parent_path() /
                    "nemosand_selftest_vectors.json").string();
    }
    if (!std::filesystem::exists(vec_path)) {
        // the vector file ships in the repo beside this source; that copy is the fallback
        vec_path = (std::filesystem::path(__FILE__) / ".." / "nemosand_selftest_vectors.json")
                       .lexically_normal()
                       .string();
    }
    NsSelftestVectors vecs;
    if (!ns_selftest_load_vectors(vec_path, vecs, err)) {
        ns_log(err.c_str());
        ns_log("[nemosand] selftest FAIL: vector file not loadable (NEMOSAND_SELFTEST_VECTORS "
               "or <meta dir>/nemosand_selftest_vectors.json)");
        return 1;
    }
    NsJv meta_json;
    if (!ns_jv_parse_file(meta_path, meta_json, err)) {
        ns_log(err.c_str());
        ns_log("[nemosand] selftest FAIL: meta json not parseable");
        return 1;
    }

    // ---- token map (gate 1's canonical_id source; expected_n from the vector file meta) ----
    std::string map_path = ns_adapter_path(cfg, cfg.token_map, "ds41_token_map.bin");
    if (map_path.empty()) {
        map_path = (std::filesystem::path(meta_path).parent_path() /
                    "ds41_token_map.bin").string();
    }
    NsTokenMap tmap;
    if (!tmap.load(map_path, vecs.token_map_size, err)) {
        ns_log(err.c_str());
        ns_log("[nemosand] selftest FAIL: ds41_token_map.bin not loadable");
        return 1;
    }

    std::fprintf(stderr, "[nemosand] selftest: meta=%s vectors=%s map=%s\n",
                 meta_path.c_str(), vec_path.c_str(), map_path.c_str());

    int gates_passed = 0;
    const int gates_total = 3;
    bool gate1_fail = false, gate2_fail = false;
    bool gate3_skip = false, gate3_fail = false;

    // ================= gate 1: hash bit-exactness =================
    {
        NemosandHashParams hp;
        hp.tm = &tmap;
        hp.pad_mapped = (uint64_t)meta.pad_mapped;
        for (int i = 0; i < 8; ++i) hp.multipliers[i] = (uint64_t)meta.layer_multipliers_u64[i];
        for (int i = 0; i < 48; ++i) {
            hp.head_offsets[i] = (uint64_t)meta.head_offsets[i];
            hp.head_primes[i] = (uint64_t)meta.head_vocab_sizes[i];
        }
        // meta_agree: the vector file's meta block must equal the real meta constants,
        // otherwise the goldens were generated from a different meta and are invalid here.
        bool meta_agree = (vecs.ngram_size == meta.ngram_size) &&
                          (vecs.heads_per_ngram == meta.heads_per_ngram) &&
                          (vecs.pad == meta.pad_mapped) && (vecs.ne1 == meta.engram_ne1) &&
                          (vecs.mults.size() == 8) && (vecs.head_offsets.size() == 48) &&
                          (vecs.head_vocab_sizes.size() == 48);
        if (meta_agree) {
            for (int i = 0; i < 8 && meta_agree; ++i)
                meta_agree = vecs.mults[(size_t)i] == meta.layer_multipliers_u64[i];
            for (int i = 0; i < 48 && meta_agree; ++i) {
                meta_agree = vecs.head_offsets[(size_t)i] == meta.head_offsets[i] &&
                             vecs.head_vocab_sizes[(size_t)i] == meta.head_vocab_sizes[i];
            }
        }
        long long mism = 0;
        long long alive_mism = 0;
        long long shuf_diff = 0;
        uint64_t rows48[48];
        for (size_t v = 0; v < vecs.hash.size(); ++v) {
            const NsSelftestVec& sv = vecs.hash[v];
            for (int pass = 0; pass < 2; ++pass) {
                hp.shuffled = pass == 1;
                hp.shuffle_seed = sv.seed;
                const bool alive0 = ns_hash_from_ds_ids(hp, 0, sv.ids.data(),
                                                        (int)sv.ids.size(), rows48);
                ns_hash_from_ds_ids(hp, 1, sv.ids.data(), (int)sv.ids.size(), rows48 + 24);
                if (pass == 0 && (alive0 ? 1 : 0) != sv.alive_s0) ++alive_mism;
                const uint64_t* gold_true[2] = {sv.true_s0, sv.true_s1};
                const uint64_t* gold_shuf[2] = {sv.shuf_s0, sv.shuf_s1};
                for (int slot = 0; slot < 2; ++slot) {
                    for (int c = 0; c < 24; ++c) {
                        const uint64_t got = rows48[(size_t)slot * 24ull + (size_t)c];
                        const uint64_t gold = pass == 0 ? gold_true[slot][c]
                                                        : gold_shuf[slot][c];
                        if (got != gold) ++mism;
                    }
                }
            }
            // SHUFFLED_HASH negative control (informational): a vector counts when any of
            // the 48 shuffled columns differs from its true column.
            bool differs = false;
            for (int c = 0; c < 24 && !differs; ++c) {
                if (sv.true_s0[c] != sv.shuf_s0[c] || sv.true_s1[c] != sv.shuf_s1[c]) {
                    differs = true;
                }
            }
            if (differs) ++shuf_diff;
        }
        const bool gate1_bad = (mism != 0) || (alive_mism != 0) || !meta_agree;
        if (!gate1_bad) ++gates_passed;
        else gate1_fail = true;
        std::fprintf(stderr,
                     "[nemosand] gate 1 hash                : vectors=%lld mismatches=%lld "
                     "alive_mism=%lld meta_agree=%d -> %s\n",
                     (long long)vecs.hash.size(), mism, alive_mism, meta_agree ? 1 : 0,
                     gate1_fail ? "FAIL" : "PASS");
        std::fprintf(stderr,
                     "[nemosand] gate 1 hash (negative ctrl): shuffled differs from true on "
                     "%lld/%lld vectors\n",
                     shuf_diff, (long long)vecs.hash.size());
    }

    // ================= gate 2: per-format dequant parity (synthetic rows, donor-free) ==
    {
        long long m2a = 0, m2b = 0, m2c = 0;
        double e2a = 0.0, e2b = 0.0, e2c = 0.0;
        ns_selftest_dequant_gate(vecs.q8_0, ns_dequant_q8_0_row, m2a, e2a);
        ns_selftest_dequant_gate(vecs.raw_bin, ns_dequant_raw_bin_row, m2b, e2b);
        ns_selftest_dequant_gate(vecs.q6_k, ns_dequant_q6_k_row, m2c, e2c);
        const long long n_a = (long long)vecs.q8_0.rows.size() /
                              (long long)vecs.q8_0.row_bytes;
        const long long n_b = (long long)vecs.raw_bin.rows.size() /
                              (long long)vecs.raw_bin.row_bytes;
        const long long n_c = (long long)vecs.q6_k.rows.size() /
                              (long long)vecs.q6_k.row_bytes;
        const bool gate2_bad = (m2a != 0) || (m2b != 0) || (m2c != 0);
        std::fprintf(stderr,
                     "[nemosand] gate 2a q8_0 dequant       : rows=%lld elements=%lld "
                     "max_err=%.8e mismatches=%lld -> %s\n",
                     n_a, n_a * 256ll, e2a, m2a, m2a == 0 ? "PASS" : "FAIL");
        std::fprintf(stderr,
                     "[nemosand] gate 2b raw bin dequant    : rows=%lld elements=%lld "
                     "max_err=%.8e mismatches=%lld -> %s\n",
                     n_b, n_b * 256ll, e2b, m2b, m2b == 0 ? "PASS" : "FAIL");
        std::fprintf(stderr,
                     "[nemosand] gate 2c q6_k dequant       : rows=%lld elements=%lld "
                     "max_err=%.8e mismatches=%lld -> %s\n",
                     n_c, n_c * 256ll, e2c, m2c, m2c == 0 ? "PASS" : "FAIL");

        // ---- row 0 ground truth (raw bin donor present: the real first row against the
        // meta's sample_row_verify row 0 at E4M3 precision, allowance = the P0-2 measured
        // max element diff 0.0103 x 2) ----
        NemosandDonor donor;
        std::string derr;
        const bool donor_ok = !cfg.engram_dir.empty() &&
                              ns_load_donor(cfg, donor, derr) &&
                              donor.kind == NemosandDonorKind::RawBin;
        bool row0_bad = false;
        if (donor_ok) {
            const uint8_t* row0 = nullptr;
            if (donor.slots[0].table != nullptr) row0 = (*donor.slots[0].table).row_ptr(0);
            double n_ref = 0.0;
            double f4_ref[4] = {0.0, 0.0, 0.0, 0.0};
            if (row0 != nullptr && ns_selftest_row0_truth(meta_json, n_ref, f4_ref, err)) {
                float v0[256];
                std::memset(v0, 0, sizeof(v0));
                ns_dequant_raw_bin_row(row0, v0);
                double nrm = 0.0;
                for (int i = 0; i < 256; ++i) nrm += (double)v0[i] * (double)v0[i];
                nrm = std::sqrt(nrm);
                double f4_err = 0.0;
                for (int i = 0; i < 4; ++i) {
                    const double d = std::fabs((double)v0[i] - f4_ref[i]);
                    if (f4_err < d) f4_err = d;
                }
                const double norm_err = std::fabs(nrm - n_ref);
                const bool ok = (norm_err <= 0.02) && (f4_err <= 0.02);
                row0_bad = !ok;
                std::fprintf(stderr,
                             "[nemosand] gate 2 row0 ground truth   : norm=%.6f "
                             "norm_err=%.6f first4_err=%.6f -> %s\n",
                             nrm, norm_err, f4_err, ok ? "PASS" : "FAIL");
            } else {
                std::fprintf(stderr,
                             "[nemosand] gate 2 row0 ground truth   : SKIP (meta "
                             "sample_row_verify row 0 not readable: %s)\n", err.c_str());
            }
        } else {
            std::fprintf(stderr,
                         "[nemosand] gate 2 row0 ground truth   : SKIP (no raw bin donor "
                         "configured; the synthetic golden above covers the path)\n");
        }
        ns_close_donor(donor);
        if (gate2_bad || row0_bad) {
            gate2_fail = true;
        } else {
            ++gates_passed;
        }
    }

    // ================= gate 3: cuda_inject_parity (ncx_nemosand.cu; SKIP without CUDA) ==
    {
        NsSelftestInjectResult inj;
        ns_selftest_inject_parity(inj);
        if (inj.ran) {
            const bool ok = (inj.max_err < 1e-5) && (inj.masked_err == 0.0);
            if (ok) {
                ++gates_passed;
            } else {
                gate3_fail = true;
            }
            std::fprintf(stderr,
                         "[nemosand] gate 3 cuda inject         : w=%s configs=%d tokens=%d "
                         "written_blocks=%d max_err=%.8e masked_err=%.8e -> %s\n",
                         inj.w_source.c_str(), inj.configs, inj.tokens, inj.written_blocks,
                         inj.max_err, inj.masked_err, ok ? "PASS" : "FAIL");
        } else {
            gate3_skip = true;
            std::fprintf(stderr,
                         "[nemosand] gate 3 cuda inject         : SKIP (%s)\n",
                         inj.err.empty() ? "no CUDA on this build"
                                         : inj.err.c_str());
        }
    }

    // ---- verdict ----
    const bool any_fail = gate1_fail || gate2_fail || gate3_fail;
    if (any_fail) {
        std::fprintf(stderr, "[nemosand] selftest result: FAIL (%d/%d gates)\n",
                     gates_passed, gates_total);
        return 1;
    }
    if (gate3_skip) {
        std::fprintf(stderr,
                     "[nemosand] selftest result: SKIP (gate 3 inconclusive on this box; "
                     "gates 1/2 passed)\n");
        return 3;
    }
    std::fprintf(stderr, "[nemosand] selftest result: PASS (%d/%d gates)\n",
                 gates_passed, gates_total);
    return 0;
}

// ==== P2-2 (card t_ec79d7d8): causal UTF-8 suffix bridge + Ds41BpeTokenizer + token map ====
//
// Python reference: /home/takahashi/tools/NemoSand/src/engram_graft/hash_bridge.py
//   (CausalCrossTokenizerBridge L87-223, DEAD_TOKEN L7, classify L123-147).
// C++ reference: patches/llama_cpp_b13522/nemochonk.cpp.diff (phase block L521-540, mode 0
//   window L556-565, mode 2 anchor L567-593, mode 1 transparent L594-617, prompt skip L588).
// Donor tokenizer: note section 4.2 item 3 - lightweight Ds41BpeTokenizer, DeepSeek v3/v4
//   style pre-split (real measured pre_tokenizer of deepseek-ai/DeepSeek-V4.1-Flash-1214
//   tokenizer.json: 3 Regex Split steps + ByteLevel use_regex=false) + GPT-2 byte-level BPE.
// token_map ground truth: adapter v0.1.0 ds41_token_map.bin, 129,280 entries.
//
// Verification (standalone, no engine needed): p2_2/p22_test.cpp + p2_2/p22_verify.sh compare
//   (1) ns_bridge_suffix_bytes / ns_classify_token_phase against the Python hash_bridge.py
//       reference (mode 0/1/2 x window 1..12; patch_promote false = Python semantics, true =
//       patch transcription golden),
//   (2) NsDs41BpeTokenizer.encode against the real donor tokenizer.json via HF `tokenizers`
//       (~250-string corpus, byte-exact ids) and against a synthetic tokenizer.ggml GGUF
//       written from the same vocab (json vs gguf source parity on non-added-token cases),
//   (3) NsTokenMap.load against a full 129,280-value dump of ds41_token_map.bin
//       (v0.1.0 ground truth) plus ds41_engram_meta.json cross-checks.
// .216 commands are on the card comment (P3-2 runs the same harness with the real model).

// ---- UTF-8 helpers (decode the bridge window / encode byte-unicode chars) ----

static void ns_utf8_push(uint32_t cp, std::string& out) {
    if (cp < 0x80u) {
        out.push_back((char)cp);
    } else if (cp < 0x800u) {
        out.push_back((char)(0xC0u | (cp / 64u)));
        out.push_back((char)(0x80u | (cp % 64u)));
    } else if (cp < 0x10000u) {
        out.push_back((char)(0xE0u | (cp / 4096u)));
        out.push_back((char)(0x80u | ((cp / 64u) % 64u)));
        out.push_back((char)(0x80u | (cp % 64u)));
    } else {
        out.push_back((char)(0xF0u | (cp / 262144u)));
        out.push_back((char)(0x80u | ((cp / 4096u) % 64u)));
        out.push_back((char)(0x80u | ((cp / 64u) % 64u)));
        out.push_back((char)(0x80u | (cp % 64u)));
    }
}

// Decodes UTF-8; invalid sequences fall back to one raw byte per codepoint (the bridge window
// is always valid UTF-8 because it is concatenated Tekken token pieces).
static void ns_decode_utf8(const uint8_t* s, size_t n, std::vector<uint32_t>& cps) {
    size_t i = 0;
    while (i < n) {
        const uint8_t c0 = s[i];
        if (c0 < 0x80u) {
            cps.push_back(c0);
            i += 1;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < n) {
            cps.push_back(((uint32_t)(c0 & 0x1Fu) * 64u) + (uint32_t)(s[i + 1] & 0x3Fu));
            i += 2;
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < n) {
            cps.push_back(((uint32_t)(c0 & 0x0Fu) * 4096u) +
                          ((uint32_t)(s[i + 1] & 0x3Fu) * 64u) + (uint32_t)(s[i + 2] & 0x3Fu));
            i += 3;
        } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < n) {
            cps.push_back(((uint32_t)(c0 & 0x07u) * 262144u) +
                          ((uint32_t)(s[i + 1] & 0x3Fu) * 4096u) +
                          ((uint32_t)(s[i + 2] & 0x3Fu) * 64u) + (uint32_t)(s[i + 3] & 0x3Fu));
            i += 4;
        } else {
            cps.push_back(c0);  // malformed or truncated: keep the raw byte
            i += 1;
        }
    }
}

// GPT-2 byte-to-unicode bijection (same construction as the nc_tekken load_from_gguf inverse:
// bytes 33..126 / 161..172 / 174..255 map to themselves, the rest get 256 + k in scan order).
static void ns_build_byte_char(std::vector<std::string>& bc) {
    bc.assign(256, std::string());
    bool present[256] = {};
    for (int b = 33; b < 127; ++b) present[b] = true;
    for (int b = 161; b < 173; ++b) present[b] = true;
    for (int b = 174; b < 256; ++b) present[b] = true;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (present[b]) {
            ns_utf8_push((uint32_t)b, bc[(size_t)b]);
        } else {
            ns_utf8_push((uint32_t)(256 + extra), bc[(size_t)b]);
            ++extra;
        }
    }
}

// ---- donor pre-split category helpers (real pre_tokenizer, measured 2026-12-23) ----
//
// Sequence: (1) Split N-run up to 3, isolated; (2) Split the CJK/hiragana/katakana class,
// isolated; (3) Split the Tekken-like alternation, isolated; (4) ByteLevel use_regex=false.
// L / N / whitespace come from tekken_uni (cross-checked against Python unicodedata over all
// 0x110000 codepoints, bad = 0); P / S / M from ncx_nemosand_cats.hpp (auto-generated tables).

static bool ns_is_PS(uint32_t cp) {
    return ns_cats::is_P(cp) || ns_cats::is_S(cp);
}

static bool ns_is_LM(uint32_t cp) {
    return strata::nemochonk::tekken_uni::is_L(cp) || ns_cats::is_M(cp);
}

// Alternative (a) head: the 32-char ASCII punctuation set (bytes 0x21-0x2F, 0x3A-0x40,
// 0x5B-0x60, 0x7B-0x7E; spelled as ranges so the source keeps its chr(62)-free discipline).
static bool ns_is_ascii_punct(uint32_t cp) {
    return (cp >= 0x21u && cp <= 0x2Fu) || (cp >= 0x3Au && cp <= 0x40u) ||
           (cp >= 0x5Bu && cp <= 0x60u) || (cp >= 0x7Bu && cp <= 0x7Eu);
}

static bool ns_is_ascii_letter(uint32_t cp) {
    return (cp >= 0x41u && cp <= 0x5Au) || (cp >= 0x61u && cp <= 0x7Au);
}

static bool ns_is_cjk(uint32_t cp) {
    return (cp >= 0x4E00u && cp <= 0x9FA5u) || (cp >= 0x3040u && cp <= 0x309Fu) ||
           (cp >= 0x30A0u && cp <= 0x30FFu);
}

// match_end semantics: the end of the match starting at i (covers i..end, end beyond i), or
// i itself when the pattern does not match here.  Leftmost-first regex preference.

static int ns_match_n13(const std::vector<uint32_t>& cps, int i, int e) {
    int k = i;
    while (k < e && k - i < 3 && strata::nemochonk::tekken_uni::is_N(cps[(size_t)k])) ++k;
    return k;  // k == i when cps[i] is not numeric
}

static int ns_match_cjk(const std::vector<uint32_t>& cps, int i, int e) {
    int k = i;
    while (k < e && ns_is_cjk(cps[(size_t)k])) ++k;
    return k;
}

// The third Split alternation, tried in the written order at each position.
static int ns_match_alt3(const std::vector<uint32_t>& cps, int i, int e) {
    const uint32_t c0 = cps[(size_t)i];
    // (a) ASCII-punct head then one or more ASCII letters
    if (ns_is_ascii_punct(c0)) {
        int k = i + 1;
        while (k < e && ns_is_ascii_letter(cps[(size_t)k])) ++k;
        if (i + 1 < k) return k;
    }
    // (b) optional non-LPS prefix then one or more letters-or-marks (greedy prefix first)
    {
        const bool pref_ok = c0 != 0x0Du && c0 != 0x0Au &&
                             !strata::nemochonk::tekken_uni::is_L(c0) && !ns_is_PS(c0);
        if (pref_ok && i + 1 < e && ns_is_LM(cps[(size_t)(i + 1)])) {
            int k = i + 1;
            while (k < e && ns_is_LM(cps[(size_t)k])) ++k;
            return k;
        }
        if (ns_is_LM(c0)) {
            int k = i;
            while (k < e && ns_is_LM(cps[(size_t)k])) ++k;
            return k;
        }
    }
    // (c) optional space then one or more punctuation-or-symbols then any run of CR/LF
    {
        int k = i;
        if (c0 == 0x20u && i + 1 < e && ns_is_PS(cps[(size_t)(i + 1)])) k = i + 1;
        if (k < e && ns_is_PS(cps[(size_t)k])) {
            while (k < e && ns_is_PS(cps[(size_t)k])) ++k;
            while (k < e && (cps[(size_t)k] == 0x0Du || cps[(size_t)k] == 0x0Au)) ++k;
            return k;
        }
    }
    // (d) whitespace run then a CR/LF run (greedy prefix backtracks from the full run length)
    int wEnd = i;
    while (wEnd < e && strata::nemochonk::tekken_uni::is_ws(cps[(size_t)wEnd])) ++wEnd;
    {
        for (int k = wEnd; !(k < i); --k) {
            if (k < e && (cps[(size_t)k] == 0x0Du || cps[(size_t)k] == 0x0Au)) {
                int m = k;
                while (m < e && (cps[(size_t)m] == 0x0Du || cps[(size_t)m] == 0x0Au)) ++m;
                return m;
            }
        }
    }
    // (e) whitespace run not followed by a non-space (whole run only at end of text)
    {
        const int run = wEnd - i;
        for (int L = run; L >= 1; --L) {
            const int nx = i + L;
            if (!(nx < e) || strata::nemochonk::tekken_uni::is_ws(cps[(size_t)nx])) return nx;
        }
    }
    // (f) plain whitespace run
    if (i < wEnd) return wEnd;
    return i;  // no match at i
}

// HF "Split" with behavior Isolated: matched spans become their own chunks, the text between
// matches forms the surrounding chunks (find_iter semantics).
struct NsSpan {
    int b;
    int e;
};

static void ns_isolated_split(const std::vector<uint32_t>& cps, int b, int e,
                              int (*match_end)(const std::vector<uint32_t>&, int, int),
                              std::vector<NsSpan>& out) {
    if (!(b < e)) return;
    int i = b;
    int acc = b;
    while (i < e) {
        const int me = match_end(cps, i, e);
        if (i < me) {
            if (acc < i) {
                NsSpan sp;
                sp.b = acc;
                sp.e = i;
                out.push_back(sp);
            }
            NsSpan sp;
            sp.b = i;
            sp.e = me;
            out.push_back(sp);
            i = me;
            acc = i;
        } else {
            ++i;
        }
    }
    if (acc < e) {
        NsSpan sp;
        sp.b = acc;
        sp.e = e;
        out.push_back(sp);
    }
}

// Split a UTF-8 string into one std::string per codepoint.
static void ns_split_chars(const std::string& piece, std::vector<std::string>& parts) {
    std::vector<uint32_t> cps;
    ns_decode_utf8((const uint8_t*)piece.data(), piece.size(), cps);
    size_t i = 0;
    for (size_t k = 0; k < cps.size() && i < piece.size(); ++k) {
        std::string one;
        ns_utf8_push(cps[k], one);
        size_t adv = one.size();
        if (piece.size() < i + adv) adv = piece.size() - i;
        parts.push_back(piece.substr(i, adv));
        i += adv;
    }
}

// ---- Ds41BpeTokenizer ----

void NsDs41BpeTokenizer::bpe_piece(const std::string& piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    std::vector<std::string> parts;
    ns_split_chars(piece, parts);
    while (1 < parts.size()) {
        int best = INT_MAX;
        size_t bi = parts.size();
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            const std::string key = parts[i] + " " + parts[i + 1];
            const std::unordered_map<std::string, int>::const_iterator it = merge_rank_.find(key);
            if (it != merge_rank_.end() && (*it).second < best) {
                best = (*it).second;
                bi = i;
            }
        }
        if (bi == parts.size()) break;
        parts[bi] += parts[bi + 1];
        parts.erase(parts.begin() + (long)bi + 1);
    }
    for (size_t i = 0; i < parts.size(); ++i) {
        const std::unordered_map<std::string, int>::const_iterator it = piece_to_id_.find(parts[i]);
        if (it != piece_to_id_.end()) out.push_back((*it).second);
    }
}

void NsDs41BpeTokenizer::encode_raw(const uint8_t* bytes, size_t n,
                                    std::vector<int32_t>& out) const {
    if (n == 0) return;
    std::vector<uint32_t> cps;
    ns_decode_utf8(bytes, n, cps);
    const int e = (int)cps.size();
    if (!(0 < e)) return;
    // Split step 1: numeric runs up to 3 digits
    std::vector<NsSpan> s1;
    ns_isolated_split(cps, 0, e, ns_match_n13, s1);
    // Split step 2: CJK / hiragana / katakana runs
    std::vector<NsSpan> s2;
    for (size_t i = 0; i < s1.size(); ++i) {
        ns_isolated_split(cps, s1[i].b, s1[i].e, ns_match_cjk, s2);
    }
    // Split step 3: Tekken-like alternation
    std::vector<NsSpan> s3;
    for (size_t i = 0; i < s2.size(); ++i) {
        ns_isolated_split(cps, s2[i].b, s2[i].e, ns_match_alt3, s3);
    }
    // ByteLevel (use_regex=false) + byte-level BPE per chunk
    for (size_t i = 0; i < s3.size(); ++i) {
        std::string raw;
        for (int k = s3[i].b; k < s3[i].e; ++k) ns_utf8_push(cps[(size_t)k], raw);
        std::string piece;
        for (size_t k = 0; k < raw.size(); ++k) {
            piece += byte_char_[(size_t)((uint8_t)raw[k])];
        }
        bpe_piece(piece, out);
    }
}

void NsDs41BpeTokenizer::encode(const uint8_t* bytes, size_t n,
                                std::vector<int32_t>& out) const {
    out.clear();
    if (n == 0) return;
    // Added-token segmentation on the raw input, leftmost + longest first (HF AddedVocabulary
    // behavior for tokenizer.json).  The GGUF path has no added-token list and encodes plain
    // text only, matching the llama.cpp patch's llama_tokenize with parse_special=false.
    size_t i = 0;
    size_t segB = 0;
    while (i < n) {
        bool matched = false;
        for (size_t a = 0; a < added_piece_.size(); ++a) {
            const std::string& s = added_piece_[a];
            if (s.size() <= n - i && std::memcmp(bytes + i, s.data(), s.size()) == 0) {
                if (segB < i) encode_raw(bytes + segB, i - segB, out);
                out.push_back(added_ids_[a]);
                i += s.size();
                segB = i;
                matched = true;
                break;
            }
        }
        if (!matched) ++i;
    }
    if (segB < n) encode_raw(bytes + segB, n - segB, out);
}

void NsDs41BpeTokenizer::finish_load() {
    ns_build_byte_char(byte_char_);
    // added tokens sorted longest first (ties by id ascending)
    std::vector<size_t> ord(added_piece_.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](size_t x, size_t y) {
        const size_t lx = added_piece_[x].size();
        const size_t ly = added_piece_[y].size();
        if (lx != ly) return ly < lx;
        return added_ids_[x] < added_ids_[y];
    });
    std::vector<std::string> sp(added_piece_.size());
    std::vector<int> si(added_ids_.size());
    for (size_t i = 0; i < ord.size(); ++i) {
        sp[i] = added_piece_[ord[i]];
        si[i] = added_ids_[ord[i]];
    }
    added_piece_.swap(sp);
    added_ids_.swap(si);
}

// ---- minimal JSON scanner for tokenizer.json (raw multi-byte UTF-8 + \uXXXX escapes) ----

static void ns_json_skip_ws(const char* s, size_t n, size_t& p) {
    while (p < n) {
        const char c = s[p];
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
            ++p;
        } else {
            break;
        }
    }
}

static bool ns_json_string(const char* s, size_t n, size_t& p, std::string& out) {
    ns_json_skip_ws(s, n, p);
    if (!(p < n) || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < n && s[p] != '"') {
        if (s[p] == '\\' && p + 1 < n) {
            const char e = s[p + 1];
            if (e == 'u') {
                // \uXXXX at p..p+5 (backslash, u, 4 hex digits)
                uint32_t cp = 0;
                bool ok = (p + 5 < n);
                if (ok) {
                    for (int j = 0; j < 4; ++j) {
                        const char h = s[p + 2 + (size_t)j];
                        uint32_t d = 0;
                        if (h >= '0' && h <= '9') {
                            d = (uint32_t)(h - '0');
                        } else if (h >= 'a' && h <= 'f') {
                            d = (uint32_t)(h - 'a' + 10);
                        } else if (h >= 'A' && h <= 'F') {
                            d = (uint32_t)(h - 'A' + 10);
                        } else {
                            ok = false;
                        }
                        cp = cp * 16u + d;
                    }
                }
                if (!ok) {
                    out.push_back('u');
                    p += 2;
                    continue;
                }
                p += 2;  // p now at the first hex digit
                if (cp >= 0xD800u && cp <= 0xDBFFu && p + 9 < n && s[p + 4] == '\\' &&
                    s[p + 5] == 'u') {
                    // low surrogate \uXXXX at p+4..p+9
                    uint32_t lo = 0;
                    bool ok2 = true;
                    for (int j = 0; j < 4; ++j) {
                        const char h = s[p + 6 + (size_t)j];
                        uint32_t d = 0;
                        if (h >= '0' && h <= '9') {
                            d = (uint32_t)(h - '0');
                        } else if (h >= 'a' && h <= 'f') {
                            d = (uint32_t)(h - 'a' + 10);
                        } else if (h >= 'A' && h <= 'F') {
                            d = (uint32_t)(h - 'A' + 10);
                        } else {
                            ok2 = false;
                        }
                        lo = lo * 16u + d;
                    }
                    if (ok2 && lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + ((cp - 0xD800u) * 1024u) + (lo - 0xDC00u);
                        p += 10;
                    } else {
                        cp = 0xFFFDu;  // unpaired high surrogate
                        p += 4;
                    }
                } else {
                    p += 4;
                }
                ns_utf8_push(cp, out);
            } else if (e == 'n') {
                out.push_back('\n');
                p += 2;
            } else if (e == 't') {
                out.push_back('\t');
                p += 2;
            } else if (e == 'r') {
                out.push_back('\r');
                p += 2;
            } else if (e == 'b') {
                out.push_back('\b');
                p += 2;
            } else if (e == 'f') {
                out.push_back('\f');
                p += 2;
            } else {
                out.push_back(e);  // \" \\ \/ and unknown escapes keep the literal char
                p += 2;
            }
        } else {
            out.push_back(s[p]);
            ++p;
        }
    }
    if (!(p < n)) return false;
    ++p;  // closing quote
    return true;
}

static bool ns_json_int(const char* s, size_t n, size_t& p, long long& out) {
    ns_json_skip_ws(s, n, p);
    const size_t st = p;
    if (p < n && s[p] == '-') ++p;
    const size_t d0 = p;
    while (p < n && s[p] >= '0' && s[p] <= '9') ++p;
    if (p == d0) return false;
    out = std::strtoll(std::string(s + st, p - st).c_str(), nullptr, 10);
    return true;
}

// Skip any JSON value with proper nesting; string-aware.
static bool ns_json_skip(const char* s, size_t n, size_t& p) {
    ns_json_skip_ws(s, n, p);
    if (!(p < n)) return false;
    const char c = s[p];
    if (c == '"') {
        std::string tmp;
        return ns_json_string(s, n, p, tmp);
    }
    if (c == '{' || c == '[') {
        const char open = c;
        const char close = (c == '{') ? '}' : ']';
        int depth = 0;
        while (p < n) {
            const char ch = s[p];
            if (ch == '"') {
                std::string tmp;
                if (!ns_json_string(s, n, p, tmp)) return false;
                continue;
            }
            if (ch == open) {
                ++depth;
            } else if (ch == close) {
                --depth;
                if (depth == 0) {
                    ++p;
                    return true;
                }
            }
            ++p;
        }
        return false;
    }
    while (p < n) {
        const char ch = s[p];
        if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\n' || ch == '\r' ||
            ch == '\t') {
            break;
        }
        ++p;
    }
    return true;
}

bool NsDs41BpeTokenizer::load_tokenizer_json(const std::string& path, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "[nemosand] cannot open donor tokenizer.json: " + path;
        return false;
    }
    std::string data;
    char chunk[65536];
    size_t nr = 0;
    while ((nr = std::fread(chunk, 1, sizeof(chunk), f)) != 0) data.append(chunk, nr);
    std::fclose(f);
    const char* s = data.c_str();
    const size_t n = data.size();

    std::vector<std::pair<std::string, int>> vocab;
    std::vector<std::string> merges;
    std::vector<std::pair<std::string, int>> added;
    std::string model_type;

    size_t p = 0;
    ns_json_skip_ws(s, n, p);
    if (!(p < n) || s[p] != '{') {
        err = "[nemosand] donor tokenizer.json root is not an object: " + path;
        return false;
    }
    ++p;
    while (p < n) {
        ns_json_skip_ws(s, n, p);
        if (p < n && s[p] == '}') {
            ++p;
            break;
        }
        std::string key;
        if (!ns_json_string(s, n, p, key)) {
            err = "[nemosand] bad key in donor tokenizer.json";
            return false;
        }
        ns_json_skip_ws(s, n, p);
        if (!(p < n) || s[p] != ':') {
            err = "[nemosand] missing ':' after key " + key + " in donor tokenizer.json";
            return false;
        }
        ++p;
        ns_json_skip_ws(s, n, p);
        if (key == "model") {
            if (!(p < n) || s[p] != '{') {
                err = "[nemosand] model section is not an object";
                return false;
            }
            ++p;
            while (p < n) {
                ns_json_skip_ws(s, n, p);
                if (p < n && s[p] == '}') {
                    ++p;
                    break;
                }
                std::string mk;
                if (!ns_json_string(s, n, p, mk)) {
                    err = "[nemosand] bad key in model section";
                    return false;
                }
                ns_json_skip_ws(s, n, p);
                if (!(p < n) || s[p] != ':') {
                    err = "[nemosand] missing ':' after model key " + mk;
                    return false;
                }
                ++p;
                ns_json_skip_ws(s, n, p);
                if (mk == "type") {
                    if (!ns_json_string(s, n, p, model_type)) {
                        err = "[nemosand] model.type parse failed";
                        return false;
                    }
                } else if (mk == "vocab") {
                    if (!(p < n) || s[p] != '{') {
                        err = "[nemosand] model.vocab is not an object (dict form expected)";
                        return false;
                    }
                    ++p;
                    while (p < n) {
                        ns_json_skip_ws(s, n, p);
                        if (p < n && s[p] == '}') {
                            ++p;
                            break;
                        }
                        std::string piece;
                        if (!ns_json_string(s, n, p, piece)) {
                            err = "[nemosand] bad vocab key";
                            return false;
                        }
                        ns_json_skip_ws(s, n, p);
                        if (!(p < n) || s[p] != ':') {
                            err = "[nemosand] missing ':' in vocab entry";
                            return false;
                        }
                        ++p;
                        long long id = 0;
                        if (!ns_json_int(s, n, p, id)) {
                            err = "[nemosand] bad vocab id for a piece";
                            return false;
                        }
                        vocab.push_back(std::pair<std::string, int>(piece, (int)id));
                        ns_json_skip_ws(s, n, p);
                        if (p < n && s[p] == ',') ++p;
                    }
                } else if (mk == "merges") {
                    if (!(p < n) || s[p] != '[') {
                        err = "[nemosand] model.merges is not an array";
                        return false;
                    }
                    ++p;
                    while (p < n) {
                        ns_json_skip_ws(s, n, p);
                        if (p < n && s[p] == ']') {
                            ++p;
                            break;
                        }
                        std::string mg;
                        if (!ns_json_string(s, n, p, mg)) {
                            err = "[nemosand] bad merge entry";
                            return false;
                        }
                        merges.push_back(mg);
                        ns_json_skip_ws(s, n, p);
                        if (p < n && s[p] == ',') ++p;
                    }
                } else {
                    if (!ns_json_skip(s, n, p)) {
                        err = "[nemosand] skip failed in model section";
                        return false;
                    }
                }
                ns_json_skip_ws(s, n, p);
                if (p < n && s[p] == ',') ++p;
            }
        } else if (key == "added_tokens") {
            if (!(p < n) || s[p] != '[') {
                err = "[nemosand] added_tokens is not an array";
                return false;
            }
            ++p;
            while (p < n) {
                ns_json_skip_ws(s, n, p);
                if (p < n && s[p] == ']') {
                    ++p;
                    break;
                }
                ns_json_skip_ws(s, n, p);
                if (!(p < n) || s[p] != '{') {
                    err = "[nemosand] bad added_tokens entry";
                    return false;
                }
                ++p;
                long long aid = -1;
                std::string content;
                bool got_id = false;
                bool got_content = false;
                while (p < n) {
                    ns_json_skip_ws(s, n, p);
                    if (p < n && s[p] == '}') {
                        ++p;
                        break;
                    }
                    std::string fk;
                    if (!ns_json_string(s, n, p, fk)) {
                        err = "[nemosand] bad added_tokens field";
                        return false;
                    }
                    ns_json_skip_ws(s, n, p);
                    if (!(p < n) || s[p] != ':') {
                        err = "[nemosand] missing ':' in added_tokens field";
                        return false;
                    }
                    ++p;
                    ns_json_skip_ws(s, n, p);
                    if (fk == "id") {
                        if (!ns_json_int(s, n, p, aid)) {
                            err = "[nemosand] bad added_tokens id";
                            return false;
                        }
                        got_id = true;
                    } else if (fk == "content") {
                        if (!ns_json_string(s, n, p, content)) {
                            err = "[nemosand] bad added_tokens content";
                            return false;
                        }
                        got_content = true;
                    } else {
                        if (!ns_json_skip(s, n, p)) {
                            err = "[nemosand] skip failed in added_tokens field";
                            return false;
                        }
                    }
                    ns_json_skip_ws(s, n, p);
                    if (p < n && s[p] == ',') ++p;
                }
                if (got_id && got_content && !(aid < 0) && !content.empty()) {
                    added.push_back(std::pair<std::string, int>(content, (int)aid));
                }
                ns_json_skip_ws(s, n, p);
                if (p < n && s[p] == ',') ++p;
            }
        } else {
            if (!ns_json_skip(s, n, p)) {
                err = "[nemosand] skip failed in donor tokenizer.json (key " + key + ")";
                return false;
            }
        }
        ns_json_skip_ws(s, n, p);
        if (p < n && s[p] == ',') ++p;
    }

    if (!model_type.empty() && model_type != "BPE") {
        err = "[nemosand] donor tokenizer model type is not BPE: " + model_type;
        return false;
    }
    if (vocab.empty() || merges.empty()) {
        err = "[nemosand] donor tokenizer.json vocab/merges empty: " + path;
        return false;
    }
    int max_id = 0;
    for (size_t i = 0; i < vocab.size(); ++i) {
        if (max_id < vocab[i].second) max_id = vocab[i].second;
    }
    id_to_piece_.assign((size_t)max_id + 1, std::string());
    piece_to_id_.clear();
    for (size_t i = 0; i < vocab.size(); ++i) {
        const int id = vocab[i].second;
        if (id < 0 || !((size_t)id < id_to_piece_.size())) {
            err = "[nemosand] donor vocab id out of range";
            return false;
        }
        id_to_piece_[(size_t)id] = vocab[i].first;
        piece_to_id_[vocab[i].first] = id;
    }
    merge_rank_.clear();
    for (size_t i = 0; i < merges.size(); ++i) {
        if (merges[i].empty()) continue;
        merge_rank_[merges[i]] = (int)i;
    }
    // added tokens grow the donor id space (base vocab + added = 129,280 for the real donor)
    for (size_t i = 0; i < added.size(); ++i) {
        const int id = added[i].second;
        if (id < 0) continue;
        if (!((size_t)id < id_to_piece_.size())) {
            id_to_piece_.resize((size_t)id + 1, std::string());
        }
        added_piece_.push_back(added[i].first);
        added_ids_.push_back(id);
        piece_to_id_[added[i].first] = id;  // added ids win (same content, same or new slot)
        id_to_piece_[(size_t)id] = added[i].first;
    }
    finish_load();
    return true;
}

// Fallback KV scanner for the donor GGUF path.  NcGgufDir keeps tokenizer.ggml.tokens /
// token_type in full but drops string arrays with more than 4096 entries (the
// keep_large whitelist in nc_gguf.hpp covers tokens/token_type only, and nc_gguf.hpp must
// not be modified per the design doc section 5.1/6), so merges are read here directly.
// GGUF v2/v3: magic "GGUF", u32 version, u64 n_tensors, u64 n_kv, then KV entries
// (u64-length string key, u32 value type, value; type 9 = u32 elem type + u64 count + items;
// strings are u64 length + bytes).

static bool ns_gguf_rd32(std::FILE* f, uint32_t& v) {
    return std::fread(&v, 4, 1, f) == 1;
}

static bool ns_gguf_rd64(std::FILE* f, uint64_t& v) {
    return std::fread(&v, 8, 1, f) == 1;
}

static bool ns_gguf_rd_str(std::FILE* f, std::string& out) {
    uint64_t n = 0;
    if (!ns_gguf_rd64(f, n)) return false;
    if (n > (uint64_t)1 << 26) return false;
    out.resize((size_t)n);
    if (n != 0 && std::fread(out.data(), 1, (size_t)n, f) != n) return false;
    return true;
}

static bool ns_gguf_skip_val(std::FILE* f, uint32_t vt, std::vector<std::string>* toks,
                             std::vector<std::string>* merges) {
    if (vt != 9) {
        switch (vt) {
            case 0: { uint8_t x; return std::fread(&x, 1, 1, f) == 1; }
            case 1: { int8_t x; return std::fread(&x, 1, 1, f) == 1; }
            case 2: { uint16_t x; return std::fread(&x, 2, 1, f) == 1; }
            case 3: { int16_t x; return std::fread(&x, 2, 1, f) == 1; }
            case 4: { uint32_t x; return std::fread(&x, 4, 1, f) == 1; }
            case 5: { int32_t x; return std::fread(&x, 4, 1, f) == 1; }
            case 6: { float x; return std::fread(&x, 4, 1, f) == 1; }
            case 7: { uint8_t x; return std::fread(&x, 1, 1, f) == 1; }
            case 8: { std::string s; return ns_gguf_rd_str(f, s); }
            case 10: { uint64_t x; return std::fread(&x, 8, 1, f) == 1; }
            case 11: { int64_t x; return std::fread(&x, 8, 1, f) == 1; }
            case 12: { double x; return std::fread(&x, 8, 1, f) == 1; }
            default: return false;
        }
    }
    uint32_t et = 0;
    uint64_t cnt = 0;
    if (!ns_gguf_rd32(f, et) || !ns_gguf_rd64(f, cnt)) return false;
    if (cnt > (uint64_t)16 * 1024 * 1024) return false;
    if (et == 8) {
        std::vector<std::string>* dst = (toks != nullptr) ? toks : merges;
        for (uint64_t i = 0; i < cnt; ++i) {
            std::string s;
            if (!ns_gguf_rd_str(f, s)) return false;
            if (dst != nullptr) dst->push_back(s);
        }
        return true;
    }
    size_t sz = 0;
    switch (et) {
        case 0: case 1: case 7: sz = 1; break;
        case 2: case 3: sz = 2; break;
        case 4: case 5: case 6: sz = 4; break;
        case 10: case 11: case 12: sz = 8; break;
        default: return false;
    }
    if (std::fseek(f, (long long)((double)cnt * (double)sz), SEEK_CUR) != 0) return false;
    return true;
}

// Minimal KV scan of a donor GGUF (single-file shard; multi-shard donors go through the
// NcGgufDir path above).  Fills toks/merges for the tokenizer keys it finds.
static bool ns_gguf_scan_tokenizer(const std::string& path, std::vector<std::string>& toks,
                                   std::vector<std::string>& merges, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "[nemosand] cannot open donor GGUF: " + path;
        return false;
    }
    char magic[4] = {};
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "GGUF", 4) != 0 ||
        !ns_gguf_rd32(f, version) || !ns_gguf_rd64(f, n_tensors) || !ns_gguf_rd64(f, n_kv)) {
        std::fclose(f);
        err = "[nemosand] invalid GGUF header: " + path;
        return false;
    }
    if (!(version == 2 || version == 3)) {
        std::fclose(f);
        err = "[nemosand] unsupported GGUF version " + std::to_string((long long)version) +
              " in " + path;
        return false;
    }
    (void)n_tensors;
    bool got_toks = false;
    bool got_merges = false;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!ns_gguf_rd_str(f, key) || !ns_gguf_rd32(f, vt)) {
            std::fclose(f);
            err = "[nemosand] truncated GGUF KV entry: " + path;
            return false;
        }
        std::vector<std::string>* kt = nullptr;
        std::vector<std::string>* km = nullptr;
        if (key == "tokenizer.ggml.tokens") kt = &toks;
        if (key == "tokenizer.ggml.merges") km = &merges;
        if (!ns_gguf_skip_val(f, vt, kt, km)) {
            std::fclose(f);
            err = "[nemosand] GGUF KV value parse failed for key " + key;
            return false;
        }
        if (kt != nullptr) got_toks = true;
        if (km != nullptr) got_merges = true;
    }
    std::fclose(f);
    if (!got_toks || !got_merges) {
        err = "[nemosand] donor GGUF lacks tokenizer.ggml.tokens/merges: " + path;
        return false;
    }
    return true;
}

bool NsDs41BpeTokenizer::load_gguf(const std::string& path, std::string& err) {
    std::vector<std::string> toks;
    std::vector<std::string> merges;
    // First the existing NcGgufDir reader (handles shard patterns; it keeps
    // tokenizer.ggml.tokens in full but DROPS merges arrays larger than 4096 entries
    // because the nc_gguf.hpp keep_large whitelist covers tokens/token_type only and that
    // header must stay untouched per the design doc section 5.1/6).
    {
        strata::nemochonk::NcGgufDir dir;
        std::string derr;
        if (dir.open(path, derr)) {
            const strata::nemochonk::GgufMetaVal* toksV = dir.get_meta("tokenizer.ggml.tokens");
            const strata::nemochonk::GgufMetaVal* mgsV = dir.get_meta("tokenizer.ggml.merges");
            if (toksV != nullptr && !(*toksV).arr_str.empty() && mgsV != nullptr &&
                !(*mgsV).arr_str.empty()) {
                toks = (*toksV).arr_str;
                merges = (*mgsV).arr_str;
            }
        }
    }
    if (toks.empty() || merges.empty()) {
        // Fallback: direct KV scan (reads merges of any size).
        if (!ns_gguf_scan_tokenizer(path, toks, merges, err)) return false;
    }
    id_to_piece_ = toks;
    piece_to_id_.clear();
    for (size_t i = 0; i < id_to_piece_.size(); ++i) {
        if (id_to_piece_[i].empty()) continue;
        piece_to_id_[id_to_piece_[i]] = (int)i;
    }
    merge_rank_.clear();
    for (size_t i = 0; i < merges.size(); ++i) {
        if (merges[i].empty()) continue;
        merge_rank_[merges[i]] = (int)i;
    }
    added_piece_.clear();
    added_ids_.clear();
    finish_load();
    return true;
}

// ---- ds41 token map (v0.1.0 ground truth, 129,280 entries) ----

bool NsTokenMap::load(const std::string& path, long long expected_n, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "[nemosand] cannot open token map: " + path;
        return false;
    }
    if (!(0 < expected_n)) {
        std::fclose(f);
        err = "[nemosand] token map expected_n must be positive";
        return false;
    }
    long long size = 0;
    if (std::fseek(f, 0, SEEK_END) == 0) {
        size = (long long)std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
    }
    long long w = 0;
    if (size == expected_n * 8) {
        w = 8;
    } else if (size == expected_n * 4) {
        w = 4;
    } else {
        std::fclose(f);
        err = "[nemosand] token map size " + std::to_string((long long)size) +
              " matches neither 4 nor 8 bytes per entry for n=" +
              std::to_string((long long)expected_n) + ": " + path;
        return false;
    }
    vals.assign((size_t)expected_n, 0);
    n = expected_n;
    width = (int)w;
    if (w == 8) {
        std::vector<int64_t> raw((size_t)expected_n);
        const size_t got = std::fread(raw.data(), 8, (size_t)expected_n, f);
        if (got != (size_t)expected_n) {
            std::fclose(f);
            err = "[nemosand] token map short read: " + path;
            return false;
        }
        for (size_t i = 0; i < vals.size(); ++i) vals[i] = raw[i];
    } else {
        std::vector<int32_t> raw((size_t)expected_n);
        const size_t got = std::fread(raw.data(), 4, (size_t)expected_n, f);
        if (got != (size_t)expected_n) {
            std::fclose(f);
            err = "[nemosand] token map short read: " + path;
            return false;
        }
        for (size_t i = 0; i < vals.size(); ++i) vals[i] = (int64_t)raw[i];
    }
    std::fclose(f);
    return true;
}

// ---- causal bridge (hash_bridge.py donor_suffix_ids port) ----

// Turn boundaries: the Python reference uses {1,2,3,7,17} (hash_bridge.py L107); the patch
// (diff L139-142) adds 4 ([/INST]), 8 ([/TOOL_RESULTS]) and 18 ([/SYSTEM_PROMPT]) - enabled
// together with the patch_promote flag (design doc section 6 U1).
static bool ns_is_turn_boundary(int tk, bool patch_promote) {
    if (tk == 1 || tk == 2 || tk == 3 || tk == 7 || tk == 17) return true;
    if (patch_promote && (tk == 4 || tk == 8 || tk == 18)) return true;
    return false;
}

NemosandPhaseInfo ns_classify_token_phase(const int32_t* prefix, int n_prefix, int pos,
                                          int think_bridge_mode, bool patch_promote) {
    NemosandPhaseInfo r;
    int phase = 0;
    if (pos < 0 || !(pos < n_prefix)) {
        r.phase = phase;
        return r;
    }
    for (int d = 1; !(pos < d); ++d) {
        const int k = pos - d;
        const int tk = prefix[k];
        if (tk == NS_THINK_CLOSE_ID) {
            if (r.think_close_pos < 0) r.think_close_pos = k;
            if (phase == 0) phase = 2;
            if (think_bridge_mode != 2) break;
        } else if (tk == NS_THINK_OPEN_ID) {
            r.think_open_pos = k;
            if (phase == 0) phase = 1;
            break;
        } else if (ns_is_turn_boundary(tk, patch_promote)) {
            // patch diff L532-538: a direct non-thinking reply right after [/INST] (4) or
            // [/TOOL_RESULTS] (8) promotes to Answer phase (the Python reference only breaks)
            if (patch_promote && phase == 0 &&
                (tk == NS_INST_CLOSE_ID || tk == NS_TURN_BOUNDARY_2)) {
                phase = 2;
            }
            break;
        }
    }
    r.phase = phase;
    return r;
}

bool ns_bridge_suffix_bytes(const int32_t* prefix, int n_prefix, int pos,
                            const NemosandBridgeParams& p, const NemosandBridgeSource& src,
                            std::string& out_bytes) {
    out_bytes.clear();
    if (pos < 0 || !(pos < n_prefix)) return false;
    if (p.window < 1) return false;
    if (src.is_control(src.ctx, prefix[pos])) return false;

    if (p.think_bridge == 0) {
        // hash_bridge.py L157-168: hard window reset at all control tokens
        int start = pos - (p.window - 1);
        if (start < 0) start = 0;
        int st2 = start;
        const int span = pos - start + 1;
        for (int d = 0; d < span; ++d) {
            const int k = pos - d;
            if (src.is_control(src.ctx, prefix[k])) {
                st2 = k + 1;
                break;
            }
        }
        if (pos < st2) return false;
        for (int k = st2; k <= pos; ++k) {
            src.decode_piece(src.ctx, prefix[k], out_bytes);
        }
        return !out_bytes.empty();
    }

    const NemosandPhaseInfo pi =
        ns_classify_token_phase(prefix, n_prefix, pos, p.think_bridge, p.patch_promote);

    if (p.think_bridge == 2 && pi.phase == 2 && !(pi.think_close_pos < 0)) {
        // hash_bridge.py L173-198: prompt-anchored post-[/THINK] bridge
        std::vector<int> ans;  // collected pos..think_close_pos+1 (reverse order)
        const int span = pos - pi.think_close_pos;
        for (int d = 0; d < span; ++d) {
            const int k = pos - d;
            const int tk = prefix[k];
            if (src.is_control(src.ctx, tk)) break;
            ans.push_back(tk);
            if (!((int)ans.size() < p.window)) break;
        }
        std::vector<int> pr;  // prompt pieces (reverse order)
        const int rem = p.window - (int)ans.size();
        int p_idx = pi.think_open_pos - 1;
        if (0 < rem && 0 < pi.think_open_pos) {
            for (;;) {
                if (p_idx < 0) break;
                const int tk = prefix[p_idx];
                if (tk != NS_INST_CLOSE_ID && !(p.patch_promote && tk == NS_TURN_BOUNDARY_2)) {
                    break;
                }
                --p_idx;
            }
            for (;;) {
                if (p_idx < 0) break;
                if (!((int)pr.size() < rem)) break;
                const int tk = prefix[p_idx];
                if (src.is_control(src.ctx, tk)) break;
                pr.push_back(tk);
                --p_idx;
            }
        }
        // forward order: prompt pieces, then the "\n" separator, then answer pieces
        for (size_t j = pr.size(); j != 0; --j) {
            src.decode_piece(src.ctx, pr[j - 1], out_bytes);
        }
        if (!pr.empty()) out_bytes.push_back('\n');
        for (size_t j = ans.size(); j != 0; --j) {
            src.decode_piece(src.ctx, ans[j - 1], out_bytes);
        }
        return !out_bytes.empty();
    }

    // hash_bridge.py L200-223: newline-transparent across [THINK] / [/THINK] / [/INST]
    // (mode 1, or mode 2 in phase 0/1)
    std::vector<int> wrev;  // reverse order; -9999 marks the pending newline
    int n_real = 0;
    bool pending_nl = false;
    for (int d = 0; !(pos < d); ++d) {
        const int k = pos - d;
        const int tk = prefix[k];
        if (tk == NS_THINK_OPEN_ID || tk == NS_THINK_CLOSE_ID || tk == NS_INST_CLOSE_ID) {
            if (n_real > 0) pending_nl = true;
            continue;
        }
        if (src.is_control(src.ctx, tk)) break;
        if (pending_nl) {
            wrev.push_back(-9999);
            pending_nl = false;
        }
        wrev.push_back(tk);
        ++n_real;
        if (!(n_real < p.window)) break;
    }
    for (size_t j = wrev.size(); j != 0; --j) {
        const int tk = wrev[j - 1];
        if (tk == -9999) {
            out_bytes.push_back('\n');
        } else {
            src.decode_piece(src.ctx, tk, out_bytes);
        }
    }
    return !out_bytes.empty();
}

bool ns_bridge_donor_ids(const int32_t* prefix, int n_prefix, int pos,
                         const NemosandBridgeParams& p, const NemosandBridgeSource& src,
                         const NsDs41BpeTokenizer& tok, std::vector<int32_t>& out_ids) {
    out_ids.clear();
    std::string raw;
    if (!ns_bridge_suffix_bytes(prefix, n_prefix, pos, p, src, raw)) return false;
    tok.encode((const uint8_t*)raw.data(), raw.size(), out_ids);
    return true;  // alive even with zero ids (hash_bridge.py returns (False, enc) as-is)
}

// ---- nc_tekken adapter (recipient side) ----
//
// decode_piece appends TekkenTokenizer::id_to_bytes[token], which is exactly the byte string
// TekkenTokenizer::decode concatenates for the same regular-token run (nc_tekken.hpp L761-775);
// control tokens never reach the window because the bridge checks is_control first.

static void ns_tekken_decode_piece_fn(void* ctx, int token, std::string& out) {
    const strata::nemochonk::TekkenTokenizer* t = (const strata::nemochonk::TekkenTokenizer*)ctx;
    if (t == nullptr) return;
    const size_t ti = (size_t)token;  // a negative token wraps out of range and is dropped
    if (ti < (*t).id_to_bytes.size()) out += (*t).id_to_bytes[ti];
}

static bool ns_tekken_is_control_fn(void* ctx, int token) {
    const strata::nemochonk::TekkenTokenizer* t = (const strata::nemochonk::TekkenTokenizer*)ctx;
    if (t == nullptr) return true;
    const size_t ti = (size_t)token;
    if (!(ti < (*t).is_control.size())) return true;
    return (*t).is_control[ti];
}

NemosandBridgeSource ns_tekken_bridge_source(const strata::nemochonk::TekkenTokenizer* tok) {
    NemosandBridgeSource s;
    s.ctx = (void*)tok;
    s.decode_piece = &ns_tekken_decode_piece_fn;
    s.is_control = &ns_tekken_is_control_fn;
    return s;
}

// ==== P2-3 (card t_d4e5b5a3): 64-bit rolling N-gram hash + SHUFFLED_HASH negative control ====
//
// Bit-exact transcription of hash_bridge.py compute_engram_row_ids / shuffle_in_bucket with
// the patch nc_hash_from_ds_ids / nc_shuffle_in_bucket (diff L342-394) as the 1:1 C++
// reference (design doc section 1.2(a)).  All arithmetic is u64 (wraps mod 2^64 = the
// Python MASK64 masking), so BE holds.  The Python right-shifts 30/27/31 are written as
// unsigned division by the matching powers of two (identical for unsigned integers; the
// source keeps its chr62-free discipline, which forbids the shift operator literally).

// SplitMix64 mixer constants as unsigned division by 2^k = the Python right-shift by k
// exactly (the source keeps its chr62-free discipline, so the shift operator is not used).
static const uint64_t NS_SMIX_SHR30 = 1073741824ull;  // 2^30
static const uint64_t NS_SMIX_SHR27 = 134217728ull;   // 2^27
static const uint64_t NS_SMIX_SHR31 = 2147483648ull;  // 2^31

uint64_t ns_shuffle_in_bucket(uint64_t row_id, uint64_t offset, uint64_t prime,
                              uint64_t seed, int slot, int col) {
    // hash_bridge.py L22-27: r = (row_id - offset) & MASK64 - the u64 subtraction is the
    // same wrap-around (row_id is always in-bucket for reachable inputs).
    const uint64_t r = row_id - offset;
    // L23: salt = ((seed & MASK64) * 64 + slot * 24 + col + 1) & MASK64
    const uint64_t salt = seed * 64ull + (uint64_t)slot * 24ull + (uint64_t)col + 1ull;
    uint64_t x = r + 0x9E3779B97F4A7C15ull * salt;                 // L24
    x = (x ^ (x / NS_SMIX_SHR30)) * 0xBF58476D1CE4E5B9ull;         // L25 (shr 30)
    x = (x ^ (x / NS_SMIX_SHR27)) * 0x94D049BB133111EBull;         // L26 (shr 27)
    x = x ^ (x / NS_SMIX_SHR31);                                   // L27 (shr 31)
    return offset + (x % prime);                                   // L28
}

bool ns_hash_from_ds_ids(const NemosandHashParams& hp, int slot,
                         const int32_t* ds_ids, int n_ds, uint64_t* out_rows) {
    const uint64_t* mult = hp.multipliers + (size_t)slot * 4ull;
    const uint64_t* primes = hp.head_primes + (size_t)slot * 24ull;
    const uint64_t* offs = hp.head_offsets + (size_t)slot * 24ull;
    const NsTokenMap* tm = hp.tm;
    const uint64_t pad = hp.pad_mapped;

    // hash_bridge.py L53-69: canonical_id of the current token, DEAD when out of range;
    // blocked vectors still produce pad-hash rows (L59-69 semantics kept exactly).
    const bool dead0 = (n_ds <= 0) || (tm == nullptr);
    int64_t c0 = NS_DEAD_TOKEN;
    if (!dead0) {
        c0 = ns_canonical_id(*tm, ds_ids[n_ds - 1]);
    }
    // L61-62: blocked = dead_current or (n_ds <= 0), then blocked |= (c0 == DEAD) - the
    // current token itself is pad-filled when its canonical id is DEAD.
    const bool blocked0 = dead0 || (c0 == NS_DEAD_TOKEN);
    const bool alive = !blocked0;

    uint64_t toks[4];
    bool blocked = blocked0;
    toks[0] = blocked ? pad : (uint64_t)c0;
    for (int shift = 1; shift < 4; ++shift) {
        const int idx = n_ds - 1 - shift;
        int64_t c = NS_DEAD_TOKEN;
        if (!(idx < 0) && tm != nullptr) {
            c = ns_canonical_id(*tm, ds_ids[idx]);
        }
        blocked = blocked || (c == NS_DEAD_TOKEN);
        toks[shift] = blocked ? pad : (uint64_t)c;
    }

    // L72-84: u64 rolling XOR-multiply; rid = rolling % prime + offset, then the
    // SplitMix64 in-bucket scrambler when SHUFFLED_HASH mode is on (negative control).
    uint64_t rolling = toks[0] * mult[0];
    for (int order = 1; order < 4; ++order) {
        rolling ^= toks[order] * mult[order];
        for (int h = 0; h < 8; ++h) {
            const int col = (order - 1) * 8 + h;
            uint64_t rid = (rolling % primes[col]) + offs[col];
            if (hp.shuffled) {
                rid = ns_shuffle_in_bucket(rid, offs[col], primes[col],
                                           hp.shuffle_seed, slot, col);
            }
            out_rows[col] = rid;
        }
    }
    return alive;
}

bool ns_hash_all_slots(const NemosandHashParams& hp, const int32_t* ds_ids, int n_ds,
                       uint64_t* out_rows48) {
    const bool alive0 = ns_hash_from_ds_ids(hp, 0, ds_ids, n_ds, out_rows48);
    ns_hash_from_ds_ids(hp, 1, ds_ids, n_ds, out_rows48 + 24);
    return alive0;
}

bool ns_row_locate(const NemosandDonor& d, uint64_t global_row, NsRowLocate& out) {
    out.slot = -1;
    out.local_row = 0;
    out.ptr = nullptr;
    for (int s = 0; s < d.n_slots; ++s) {
        const NemosandSlot& sl = d.slots[s];
        if (global_row < sl.row_lo) continue;
        if (!(global_row < sl.row_hi)) continue;  // beyond slot s: try the next slot
        out.slot = s;
        out.local_row = global_row - sl.row_lo;
        if (sl.table != nullptr) {
            out.ptr = (*sl.table).row_ptr(out.local_row);
        }
        return true;
    }
    return false;
}

void ns_gather_rows(const NemosandDonor& d, int slot, const uint64_t* row_ids24,
                    float* out6144, NemosandRowCache* cache) {
    if (!(0 <= slot) || !(slot < d.n_slots)) return;
    const NemosandSlot& sl = d.slots[slot];
    for (int c = 0; c < NS_N_COLS; ++c) {
        float* dst = out6144 + (size_t)c * (size_t)NS_HEAD_DIM;
        const uint64_t rid = row_ids24[c];
        float* target = dst;
        bool via_cache = false;
        if (cache != nullptr && (*cache).enabled) {
            bool hit = false;
            float* slotv = (*cache).probe(rid, hit);
            if (hit) {
                std::memcpy(dst, slotv, (size_t)NS_HEAD_DIM * sizeof(float));
                continue;
            }
            target = slotv;
            via_cache = true;
        }
        const uint8_t* row = nullptr;
        if (!(rid < sl.row_lo) && rid < sl.row_hi && sl.table != nullptr) {
            row = (*sl.table).row_ptr(rid - sl.row_lo);
        }
        if (row == nullptr) {
            std::memset(target, 0, (size_t)NS_HEAD_DIM * sizeof(float));
        } else if (d.format == NemosandRowFormat::RawBinE4M3) {
            ns_dequant_raw_bin_row(row, target);
        } else if (d.format == NemosandRowFormat::GgufQ8_0) {
            ns_dequant_q8_0_row(row, target);
        } else {
            ns_dequant_q6_k_row(row, target);
        }
        if (via_cache && row != nullptr) {
            (*cache).store(rid, target);
        }
    }
}

// ---- ds41_engram_meta.json hash constants loader (minimal integer-key scan) ----

static bool ns_meta_key_pos(const std::string& buf, const char* key, size_t& p) {
    const std::string needle = std::string("\"") + key + "\"";
    const size_t at = buf.find(needle);
    if (at == std::string::npos) return false;
    const size_t c = buf.find(':', at + needle.size());
    if (c == std::string::npos) return false;
    p = c + 1;
    return true;
}

static void ns_meta_skip_ws(const std::string& buf, size_t& p) {
    while (p < buf.size()) {
        const char c = buf[p];
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
            ++p;
        } else {
            break;
        }
    }
}

static bool ns_meta_parse_ll(const std::string& buf, size_t& p, long long& out) {
    ns_meta_skip_ws(buf, p);
    const size_t st = p;
    if (p < buf.size() && buf[p] == '-') ++p;
    const size_t d0 = p;
    while (p < buf.size() && (uint32_t)(buf[p] - '0') < 10u) ++p;
    if (p == d0) return false;
    out = std::strtoll(buf.substr(st, p - st).c_str(), nullptr, 10);
    return true;
}

static bool ns_meta_int(const std::string& buf, const char* key, long long& out) {
    size_t p = 0;
    if (!ns_meta_key_pos(buf, key, p)) return false;
    return ns_meta_parse_ll(buf, p, out);
}

static bool ns_meta_int_array(const std::string& buf, const char* key, long long* out,
                              int cap, std::string& err) {
    size_t p = 0;
    if (!ns_meta_key_pos(buf, key, p)) {
        err = std::string("[nemosand] meta key not found: ") + key;
        return false;
    }
    ns_meta_skip_ws(buf, p);
    if (!(p < buf.size()) || buf[p] != '[') {
        err = std::string("[nemosand] meta key is not an array: ") + key;
        return false;
    }
    ++p;
    int got = 0;
    while (p < buf.size() && buf[p] != ']') {
        long long v = 0;
        if (!ns_meta_parse_ll(buf, p, v)) {
            err = std::string("[nemosand] meta array parse failed: ") + key;
            return false;
        }
        if (got < cap) out[got] = v;
        ++got;
        ns_meta_skip_ws(buf, p);
        if (p < buf.size() && buf[p] == ',') ++p;
        ns_meta_skip_ws(buf, p);
    }
    if (!(p < buf.size())) {
        err = std::string("[nemosand] meta array not closed: ") + key;
        return false;
    }
    ++p;  // ']'
    if (got != cap) {
        err = std::string("[nemosand] meta array size ") + std::to_string(got) +
              " != " + std::to_string(cap) + " for " + key;
        return false;
    }
    return true;
}

bool NsEngramMeta::load(const std::string& path, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "[nemosand] cannot open ds41_engram_meta.json: " + path;
        return false;
    }
    std::string data;
    char chunk[4096];
    size_t nr = 0;
    while ((nr = std::fread(chunk, 1, sizeof(chunk), f)) != 0) data.append(chunk, nr);
    std::fclose(f);

    if (!ns_meta_int(data, "ngram_size", ngram_size) ||
        !ns_meta_int(data, "heads_per_ngram", heads_per_ngram) ||
        !ns_meta_int(data, "n_cols_per_layer", n_cols_per_layer) ||
        !ns_meta_int(data, "n_cols_total", n_cols_total) ||
        !ns_meta_int(data, "engram_ne1", engram_ne1) ||
        !ns_meta_int(data, "engram_pad_mapped_id", pad_mapped)) {
        err = "[nemosand] meta scalar parse failed: " + path;
        return false;
    }
    if (!ns_meta_int_array(data, "layer_multipliers_u64", layer_multipliers_u64, 8, err) ||
        !ns_meta_int_array(data, "head_offsets", head_offsets, 48, err) ||
        !ns_meta_int_array(data, "head_vocab_sizes", head_vocab_sizes, 48, err)) {
        err += " (" + path + ")";
        return false;
    }
    // Design doc section 1.2(a) layout + section 2.3 measured identities (BE, exact).
    if (ngram_size != 4 || heads_per_ngram != 8 || n_cols_per_layer != 24 ||
        n_cols_total != 48) {
        err = "[nemosand] meta layout mismatch (ngram_size 4 x heads_per_ngram 8 x 24 cols "
              "expected): " + path;
        return false;
    }
    const long long rows_l1 = (long long)NS_ENGRAM_ROWS_L1;
    const long long rows_l14 = (long long)NS_ENGRAM_ROWS_L14;
    if (head_offsets[24] != rows_l1 ||
        head_offsets[25] - head_vocab_sizes[24] != rows_l1 ||
        head_offsets[47] + head_vocab_sizes[47] - rows_l1 != rows_l14 ||
        head_offsets[47] + head_vocab_sizes[47] != engram_ne1) {
        err = "[nemosand] meta section 2.3 arithmetic identity failed (head_offsets / "
              "head_vocab_sizes vs rows_l1/rows_l14/engram_ne1): " + path;
        return false;
    }
    long long prime_sum = 0;
    for (int i = 0; i < 48; ++i) prime_sum += head_vocab_sizes[i];
    if (prime_sum != engram_ne1) {
        err = "[nemosand] meta total_vocab_sum_check failed (sum(head_vocab_sizes) " +
              std::to_string(prime_sum) + " != engram_ne1): " + path;
        return false;
    }
    return true;
}

// ==== P2-4 (card t_5d0a4649): M4-Sparse adapter loader (host side; ncx_nemosand.cu uploads) ====
//
// The host-only half of the adapter path stays here (P2-1 pattern: zero CUDA dependency, so
// the loader + requant are syntax-checkable and testable on the no-CUDA box; p24/p24_test.cpp
// exercises them against the real v0.1.0 distribution).  The .cu half (upload + kv GEMM +
// k_nemosand_inject) lives in ncx_nemosand.cu.
//
// File resolution (design doc section 4.2 rows NEMOSAND_KV_BIN/GATE_BIN/ADAPTER_DIR):
//   NEMOSAND_KV_BIN / NEMOSAND_GATE_BIN win; otherwise the standard file names under
//   NEMOSAND_ADAPTER_DIR (deploy/run_nemosand_server.sh L12-15 convention); slot-1 bins are
//   optional (NEMOSAND_KV1_BIN/GATE1_BIN, absent for v0.1.0).

static std::string ns_adapter_path(const NemosandConfig& cfg, const std::string& specific,
                                   const char* default_name) {
    if (!specific.empty()) return specific;
    if (!cfg.adapter_dir.empty()) {
        return (std::filesystem::path(cfg.adapter_dir) / default_name).string();
    }
    return "";
}

static bool ns_read_bin_exact(const std::string& path_str, uint64_t expect_bytes, void* dst,
                              std::string& err) {
    const std::filesystem::path path(path_str);
    std::error_code ec;
    const uint64_t fsize = (uint64_t)std::filesystem::file_size(path, ec);
    if (ec) {
        err = "[nemosand] adapter stat failed: " + path_str;
        return false;
    }
    if (fsize != expect_bytes) {
        err = "[nemosand] adapter size mismatch: " + path_str + " size " +
              std::to_string(fsize) + " expect " + std::to_string(expect_bytes);
        return false;
    }
    std::FILE* f = std::fopen(path_str.c_str(), "rb");
    if (f == nullptr) {
        err = "[nemosand] adapter open failed: " + path_str;
        return false;
    }
    const size_t got = std::fread(dst, 1, (size_t)expect_bytes, f);
    std::fclose(f);
    if (got != (size_t)expect_bytes) {
        err = "[nemosand] adapter short read: " + path_str;
        return false;
    }
    return true;
}

void ns_quantize_f16_to_q8_0(const uint16_t* src_f16, int64_t n_elems, uint8_t* dst_q8) {
    // 1:1 transcription of patch diff L302-326 nc_quantize_f16_to_q8_0 (the runtime requant
    // the MANIFEST.json L21 describes as "quantized on-the-fly to Q8_0 ~76.5 MiB VRAM").
    // ggml_fp16_to_fp32 is replaced by nc_dq::fp16_to_f32 (bit-identical IEEE decode) and
    // ggml_fp32_to_fp16 by ns_inject::ns_f32_to_f16_rn (RTNE, bit-identical - verified
    // exhaustively on edge values by p24/p24_test.cpp).  Block layout: ggml Q8_0 blocks of 32
    // consecutive 6144-dim-axis elements, 34 B each (2 B f16 d + 32 B int8 q, q clamped).
    const int64_t n_blocks = n_elems / NS_Q8_0_BLOCK_SIZE;
    for (int64_t b = 0; b < n_blocks; ++b) {
        float tmp[32];
        float amax = 0.0f;
        const uint16_t* s = src_f16 + b * NS_Q8_0_BLOCK_SIZE;
        for (int j = 0; j < 32; ++j) {
            float v = strata::nemochonk::nc_dq::fp16_to_f32(s[j]);
            if (!std::isfinite(v)) v = 0.0f;
            tmp[j] = v;
            const float av = std::fabs(v);
            if (amax < av) amax = av;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        uint8_t* out = dst_q8 + b * NS_Q8_0_BLOCK_BYTES;
        const uint16_t d_f16 = ns_inject::ns_f32_to_f16_rn(d);
        std::memcpy(out, &d_f16, sizeof(uint16_t));
        int8_t* qs = reinterpret_cast<int8_t*>(out + 2);
        for (int j = 0; j < 32; ++j) {
            const int32_t q = (int32_t)std::lround(tmp[j] * id);
            qs[j] = (int8_t)((q < -127) ? -127 : ((127 < q) ? 127 : q));
        }
    }
}

bool ns_load_adapter(const NemosandConfig& cfg, NemosandAdapter& ad, std::string& err) {
    const std::string kv = ns_adapter_path(cfg, cfg.kv_bin, "adapter_m4mx_slot0_kv_f16.bin");
    const std::string gate = ns_adapter_path(cfg, cfg.gate_bin, "adapter_m4mx_slot0_gate_f32.bin");
    if (kv.empty() || gate.empty()) {
        err = "[nemosand] adapter not configured (NEMOSAND_KV_BIN/GATE_BIN or "
              "NEMOSAND_ADAPTER_DIR)";
        return false;
    }
    ad.kv_f16.assign((size_t)NS_KV_ROWS * (size_t)NS_ROW_DIM, 0);
    if (!ns_read_bin_exact(kv, NS_KV_F16_BYTES, ad.kv_f16.data(), err)) return false;
    ad.gate.assign((size_t)NS_WIDE_R * (size_t)NS_WIDE_H, 0.0f);
    if (!ns_read_bin_exact(gate, NS_GATE_BYTES, ad.gate.data(), err)) return false;
    if (cfg.wkv_q8) {
        ad.kv_q8.assign((size_t)NS_KV_Q8_BYTES, 0);
        ns_quantize_f16_to_q8_0(ad.kv_f16.data(), (int64_t)NS_KV_ROWS * (int64_t)NS_ROW_DIM,
                                ad.kv_q8.data());
        ad.q8 = true;
    }
    // Slot 1 (NEMOSAND_KV1_BIN/GATE1_BIN): optional, absent for v0.1.0; a missing file is not
    // an error (ns_inject_layer skips the slot when no weight is present).
    const std::string kv1 = ns_adapter_path(cfg, cfg.kv1_bin, "adapter_m4mx_slot1_kv_f16.bin");
    const std::string gate1 = ns_adapter_path(cfg, cfg.gate1_bin, "adapter_m4mx_slot1_gate_f32.bin");
    if (!kv1.empty() && !gate1.empty() && std::filesystem::exists(kv1) &&
        std::filesystem::exists(gate1)) {
        ad.kv1_f16.assign((size_t)NS_KV_ROWS * (size_t)NS_ROW_DIM, 0);
        if (!ns_read_bin_exact(kv1, NS_KV_F16_BYTES, ad.kv1_f16.data(), err)) return false;
        ad.gate1.assign((size_t)NS_WIDE_R * (size_t)NS_WIDE_H, 0.0f);
        if (!ns_read_bin_exact(gate1, NS_GATE_BYTES, ad.gate1.data(), err)) return false;
        if (cfg.wkv_q8) {
            ad.kv1_q8.assign((size_t)NS_KV_Q8_BYTES, 0);
            ns_quantize_f16_to_q8_0(ad.kv1_f16.data(), (int64_t)NS_KV_ROWS * (int64_t)NS_ROW_DIM,
                                    ad.kv1_q8.data());
            ad.q8_1 = true;
        }
        ad.slot1_present = true;
    }
    return true;
}

NsInjectBatch* ns_batch() {
    // Singleton consumed by ns_prepare_batch (P2-5 producer) and ns_inject_layer (.cu).
    static NsInjectBatch batch;
    return &batch;
}

}  // namespace ncx
