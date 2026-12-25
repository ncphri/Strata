// ncx_nemosand.hpp - NemoSand Engram graft module for ncx (P2-1 skeleton: interfaces and stubs).
//
// Card t_4c81aaf4 scope: donor detection entry (3 paths), mmap + prefetch interfaces, and stub
// entry points.  Design source of truth: /home/takahashi/Strata/.hermes/plans/nemosand-port-spec.md
// (P1-1 design doc: section 2 donor loading, section 2.5 mmap, section 4 NEMOSAND_* env, section
// 5.1/5.2 layer scope and ncx hooks, about 28 lines total).
//
// Three donor paths (design doc section 2.1/2.2):
//   (1) raw bin direct read (main line): directory with engram-l1-r0of1.bin,
//       engram-l14-r0of1.bin, engram-manifest.json (format dsv41-engram-manifest v1,
//       row_bytes 264).  Magic "DSV1EN41", 96 B header, row data starts at byte 4096
//       (measured P0-2 report 1.5 + R-P0 correction t_621755c7).  Row = 264 B
//       = 256 B E4M3 data + 8 B E8M0 scale (bias 127, one byte per 32-element block).
//   (2) single merged GGUF: tensor "per_layer_token_embd.weight", Q8_0 (GGUF dtype 8,
//       272 B per 256-dim row).  Combined row space: blk.1 rows [0, 384006168),
//       blk.14 rows [384006168, 768022850).  NOTE (P0-2 section 3.2): never trust the meta
//       engram_data_offset 192; the Cloudroom variant measures header 521568 B and tensor
//       offset 0, so the row base always comes from NcGgufDir file_offset.
//   (3) 2-shard GGUF: tensors "blk.1.engram_embd.weight" and "blk.14.engram_embd.weight",
//       Q8_0 or Q6_K (GGUF dtype 14, 210 B per row).  Q6_K path exists for future donor
//       variants; the dequantizer reuses nc_gguf.hpp dequant_q6_k_block.
// Precedence: NEMOSAND_ENGRAM_FILE wins over NEMOSAND_ENGRAM_DIR (design doc section 4.2).
//
// P2-1 deviation from the design doc section 5.1 (flagged on the card): NemosandMmapTable is
// defined in ncx_nemosand.cpp (host-only code, zero CUDA dependency) instead of ncx_nemosand.cu;
// this keeps the mmap code syntax-checkable on the no-CUDA box and reviewable in isolation.
// P2-4 (card t_5d0a4649) kept the same pattern and FILLED the .cu bodies: ncx_nemosand.cu now
// holds the device state, k_nemosand_inject, the Q8_0 dequant chunk kernel, the kv GEMM
// ns_upload_adapter and ns_inject_layer, while ns_inject_math.cuh (shared with the selftest
// oracle) holds the inject math that both nvcc and g++ compile; the adapter loader and the
// runtime Q8_0 requant (ns_load_adapter / ns_quantize_f16_to_q8_0) stay host-side in
// ncx_nemosand.cpp.  ncx_nemosand.cu compiles ONLY on the CUDA box; everything else is
// syntax-checkable and testable here (p24/).
//
// Receiver-side tokenizer (nc_tekken.hpp TekkenTokenizer) and the causal UTF-8 bridge are NOT
// included here (P2-2 card): this header only forward-declares nothing and stays independent.
#pragma once

#include "../nc_gguf.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::nemochonk {
struct TekkenTokenizer;  // nc_tekken.hpp (host-only header, included by ncx_nemosand.cpp)
}

namespace ncx {

// ---- constants (design doc section 1.4 NC_ENG_* set + measured donor values) ----
static constexpr int NS_N_COLS = 24;                 // 24 columns of row ids per token
static constexpr int NS_HEAD_DIM = 256;              // donor row dimension per column
static constexpr int NS_ROW_DIM = 6144;              // 24 x 256 concatenated per token
static constexpr int NS_KV_ROWS = 12288;             // adapter kv_f16[12288, 6144]
static constexpr int NS_Q8_0_BLOCK_SIZE = 32;        // q8_mmap.py L10
static constexpr int NS_Q8_0_BLOCK_BYTES = 34;       // q8_mmap.py L11 (2 B fp16 d + 32 B int8)
static constexpr uint64_t NS_Q8_0_ROW_BYTES = 272;   // 8 blocks x 34 B per 256-dim row
static constexpr uint64_t NS_Q6_K_ROW_BYTES = 210;   // nc_gguf.hpp nc_qtype_row_bytes(Q6_K, 256)
static constexpr uint64_t NS_RAW_BIN_ROW_BYTES = 264;      // dsv41-engram-manifest v1
static constexpr uint64_t NS_RAW_BIN_DATA_OFFSET = 4096;   // P0-2 1.5, corrected by R-P0
static constexpr uint64_t NS_RAW_BIN_HEADER_BYTES = 96;    // DSV1EN41 header size
static constexpr uint64_t NS_ENGRAM_ROWS_L1 = 384006168ull;    // blk.1 / engram-l1-r0of1.bin
static constexpr uint64_t NS_ENGRAM_ROWS_L14 = 384016682ull;   // blk.14 / engram-l14-r0of1.bin
static constexpr uint64_t NS_ENGRAM_ROWS_TOTAL = 768022850ull; // L1 + L14 (meta engram_ne1)
static constexpr int NS_PAD_ID = 2;                  // hash_bridge.py pad_mapped
static constexpr int NS_ACTIVE_LID0 = 1;             // active layer id 1 (blk.1)
static constexpr int NS_ACTIVE_LID1 = 14;            // active layer id 14 (blk.14)
static constexpr int NS_WINDOW = 8;                  // bridge window (v0.1.0 recommended)
static constexpr int NS_CACHE_BITS = 17;             // 2^17 = 131072 direct-mapped slots
static constexpr int NS_CACHE_SLOTS = 1 << NS_CACHE_BITS;
static constexpr uint64_t NS_CACHE_SLOT_BYTES =
    (uint64_t)NS_HEAD_DIM * (uint64_t)sizeof(float); // 1024 B per slot = 128 MiB total
static constexpr int NS_PREFETCH_BATCH = 4096;       // PrefetchVirtualMemory entries per batch

// GGUF magic as a byte comparison in the loader (explicit byte checks, no escaping surprises).
static constexpr uint8_t NS_GGUF_MAGIC0 = 0x47;

// ---- donor row format and detection result ----

enum class NemosandRowFormat : uint8_t {
    RawBinE4M3 = 0,  // 264 B rows: E4M3 data + E8M0 scale (main line, raw bin)
    GgufQ8_0 = 1,    // 272 B rows: fp16 d + int8 q blocks (single merged or shard GGUF)
    GgufQ6_K = 2     // 210 B rows: ql/qh/sc/d blocks (shard GGUF, future donor variants)
};

enum class NemosandDonorKind : uint8_t {
    None = 0,
    RawBin = 1,      // two raw bin files, one per slot
    GgufMerged = 2,  // one merged tensor covering both slots
    GgufSharded = 3  // two tensors, one per slot
};

class NemosandMmapTable;

// One slot covers the combined global row range [row_lo, row_hi) and maps global row r to the
// local row (r - row_lo) of its table.  For the merged GGUF both slots share one table.
struct NemosandSlot {
    NemosandMmapTable* table = nullptr;
    uint64_t row_lo = 0;
    uint64_t row_hi = 0;
    uint64_t data_offset = 0;  // byte offset of local row 0 inside the mapped file
    uint64_t rows = 0;
};

struct NemosandDonor {
    NemosandDonorKind kind = NemosandDonorKind::None;
    NemosandRowFormat format = NemosandRowFormat::RawBinE4M3;
    uint64_t row_bytes = 0;
    uint64_t rows_total = 0;
    NemosandSlot slots[2];
    int n_slots = 0;
};

// ---- env config (design doc section 4.2, full NEMOSAND_* set) ----

struct NemosandConfig {
    bool auto_init = false;        // NEMOSAND_ENGRAM_AUTO (v0.1.0 recommends 1)
    std::string engram_dir;        // NEMOSAND_ENGRAM_DIR: raw bin 4-file set directory
    std::string engram_file;       // NEMOSAND_ENGRAM_FILE: single GGUF (takes precedence)
    std::string donor_gguf;        // NEMOSAND_DONOR_GGUF: donor vocabulary (tokenizer.ggml)
    std::string donor_tokjson;     // NEMOSAND_DONOR_TOKJSON: HF tokenizer.json fallback
    std::string meta_json;         // NEMOSAND_META_JSON: ds41_engram_meta.json
    std::string token_map;         // NEMOSAND_TOKEN_MAP: ds41_token_map.bin
    std::string adapter_dir;       // NEMOSAND_ADAPTER_DIR: bulk resolve of the 4 adapter files
    std::string kv_bin;            // NEMOSAND_KV_BIN (adapter_m4mx_slot0_kv_f16.bin)
    std::string gate_bin;          // NEMOSAND_GATE_BIN (adapter_m4mx_slot0_gate_f32.bin)
    std::string kv1_bin;           // NEMOSAND_KV1_BIN (slot 1, unused by v0.1.0)
    std::string gate1_bin;         // NEMOSAND_GATE1_BIN (slot 1, unused by v0.1.0)
    bool wkv_q8 = false;           // NEMOSAND_WKV_Q8: runtime Q8_0 requant (76.5 MiB VRAM)
    float alpha0 = 0.80f;          // NEMOSAND_ALPHA0
    float alpha1 = 0.00f;          // NEMOSAND_ALPHA1
    float tau0 = 0.05f;            // NEMOSAND_TAU0
    float tau1 = 0.00f;            // NEMOSAND_TAU1
    float smooth_temp0 = 0.0f;     // NEMOSAND_SMOOTH_TEMP0 (M5-KL rectification temperature)
    float smooth_temp1 = 0.0f;     // NEMOSAND_SMOOTH_TEMP1
    int smask[3] = {0, 0, 1};      // NEMOSAND_SMASK "0,0,1" (Stream 2 only)
    bool prefill_only = false;     // NEMOSAND_PREFILL_ONLY
    int window = NS_WINDOW;        // NEMOSAND_WINDOW
    bool phase_enable = false;     // NEMOSAND_PHASE_ENABLE (3-phase schedule, v0.1.0 off)
    float alpha_think = 0.30f;     // NEMOSAND_ALPHA_THINK
    float tau_think = 0.07f;       // NEMOSAND_TAU_THINK
    float alpha_ans = 0.80f;       // NEMOSAND_ALPHA_ANS
    float tau_ans = 0.05f;         // NEMOSAND_TAU_ANS
    int think_bridge = 0;          // NEMOSAND_THINK_BRIDGE (0 baseline / 1 / 2)
    bool cache_disable = false;    // NEMOSAND_CACHE_DISABLE (Hot-Row cache off for ablation)
    bool env_override = false;     // NEMOSAND_ENV_OVERRIDE (re-read env at graph build)
    int mode = 0;                  // NEMOSAND_MODE (0 TRUE_HASH, 1 SHUFFLED_HASH negative control)
    uint64_t shuffle_seed = 42;    // NEMOSAND_SHUFFLE_SEED (SplitMix64 seed)
    bool donor_sha256 = false;     // full sha256 verification at load (default: O(1) size identity)
};

// ---- mmap table (Win32 primary path, POSIX fallback; implementation in ncx_nemosand.cpp) ----
//
// Win32: CreateFileW(FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS) with a UTF-16 wstring
// path, then CreateFileMappingW(PAGE_READONLY), then MapViewOfFile(FILE_MAP_READ) (note
// section 4.2 item 2).  POSIX fallback (HIP builds): mmap(PROT_READ) + madvise(MADV_RANDOM).
class NemosandMmapTable {
public:
    NemosandMmapTable() = default;
    ~NemosandMmapTable() { close(); }

    NemosandMmapTable(const NemosandMmapTable&) = delete;
    NemosandMmapTable& operator=(const NemosandMmapTable&) = delete;

    // Maps the whole file read-only.  data_offset points at the first row's data (4096 for raw
    // bin, NcGgufDir file_offset for GGUF tensors).  Checks size_identity: file size must be at
    // least data_offset + rows * row_bytes.
    bool open(const std::filesystem::path& path, uint64_t data_offset, uint64_t rows,
              uint64_t row_bytes, std::string& err);
    void close();
    bool ok() const { return base_ != nullptr; }
    uint64_t rows() const { return rows_; }
    uint64_t row_bytes() const { return row_bytes_; }

    // Zero-copy pointer to the raw row, or nullptr when row_id is out of range.
    const uint8_t* row_ptr(uint64_t row_id) const;

    // Prefill path (T at least 2): batched parallel prefetch, NS_PREFETCH_BATCH entries per
    // PrefetchVirtualMemory call (Win32) or sorted/unique MADV_WILLNEED page runs (POSIX).
    void prefetch_batch(const uint64_t* row_ids, int n) const;

    // Decode path (T == 1): T1 cache hint on the row address.
    void decode_hint(const uint8_t* row) const;

private:
#if defined(_WIN32)
    void* fh_ = nullptr;   // HANDLE from CreateFileW
    void* fmh_ = nullptr;  // HANDLE from CreateFileMappingW
#else
    int fd_ = -1;
#endif
    uint8_t* base_ = nullptr;     // mapped file base
    uint64_t map_len_ = 0;
    uint64_t data_offset_ = 0;
    uint64_t rows_ = 0;
    uint64_t row_bytes_ = 0;
};

// ---- Hot-Row cache (direct-mapped f32, 131072 slots, 128 MiB) ----
//
// Cache keys are COMBINED GLOBAL row ids (0 to 768022850), so both slots share one cache.
// Index formula (q8_mmap.py L77-78, bit-exact): hash32 = (row_id * 2654435761) & 0xFFFFFFFF,
// idx = hash32 / 2^(32 - NS_CACHE_BITS).  For unsigned integers division by 2^k equals the
// logical right shift, so the formula is bit-identical to the Python version.
// Cached values are the dequantized f32 row (256 floats); they do not depend on cache presence.
struct NemosandRowCache {
    bool enabled = true;
    std::vector<uint64_t> tags;
    std::vector<float> vals;   // NS_CACHE_SLOTS * NS_HEAD_DIM f32 (128 MiB, allocated by init)
    uint64_t hits = 0;
    uint64_t misses = 0;

    bool init(int bits);
    void shutdown();
    int index(uint64_t row_id) const;
    float* probe(uint64_t row_id, bool& hit);       // returns the slot row pointer (hit or not)
    void store(uint64_t row_id, const float* row256);
};

// ---- dequantizers (evaluation order fixed per design doc section 3.3) ----
//
// raw bin: out[i] = e4m3(data[i]) * e8m0(scale[i / 32]) - a single f32 multiply of an exact
//          E4M3 value by a power-of-two scale, so the result is exact (max_err == 0.0 base).
// Q8_0:    out[i] = (float)(int8_t)q * d with d from fp16_to_f32; identical to nc_gguf.hpp
//          dequant_q8_0_block and q8_mmap.py L37 (one f32 multiply, order-free).
// Q6_K:    out[i] = (d * sc) * q left-associated (nc_gguf.hpp dequant_q6_k_block); the Python
//          reference must be written with the same order or 1 ulp differences break max_err.
void ns_dequant_raw_bin_row(const uint8_t* row, float* out);
void ns_dequant_q8_0_row(const uint8_t* row, float* out);
void ns_dequant_q6_k_row(const uint8_t* row, float* out);

// ---- env parsing and donor loading ----

void ns_apply_env(NemosandConfig& cfg);

// Three-path entry (design doc section 2.2).  Returns false with an empty err when no donor
// environment is set at all (caller logs "[nemosand] DISABLED: no donor configured" and keeps
// running, per the note section 4.1 policy of never blocking engine start).
bool ns_load_donor(const NemosandConfig& cfg, NemosandDonor& out, std::string& err);
void ns_close_donor(NemosandDonor& donor);

// Checks the raw bin directory manifest (format dsv41-engram-manifest v1, row_bytes 264) with
// the O(1) size identity per file; full sha256 is env-gated (cfg.donor_sha256).
bool ns_manifest_check(const std::filesystem::path& dir, std::string& err);

// ---- ncx-facing entry points (P2-5, card t_d1dd44ac, fills the P2-1/P2-4 stubs) ----

// Engine::load() before setup_experts(): one-time init from env.  Loads the donor mmap,
// ds41_engram_meta.json + ds41_token_map.bin, the donor vocab (NEMOSAND_DONOR_GGUF, fallback
// NEMOSAND_DONOR_TOKJSON), the recipient TekkenTokenizer (NEMOSAND_TEKKEN_JSON, else beside
// model_path) and uploads the M4-Sparse adapter, then logs the note section 4.3 ACTIVE line.
// Returns true when active.  P2-5 deviation from the P2-1 0-arg stub: model_path is needed to
// load the recipient tokenizer (note section 4.2 L187 maybe_auto_init(path, &ns_vram)).
bool ns_maybe_auto_init(const std::string& model_path);

// Per-seq history hooks (note section 4.2 item on Engine::reset / ckpt restore).
void ns_reset_history();
void ns_restore_history(const int32_t* toks, int n);

// Called right after nc_embed_to_wide_streams in prefill_super (per chunk, Tc at least 2,
// streams = the d_lm_streams chunk base the embed wrote) and in forward (T == 1 decode or
// the non-super prefill chunks, streams = the engine d_streams).  st is the engine stream.
// P2-5 deviation from the design doc section 5.2 4-arg hook line (note section 4.2 L189):
// prefill_super injects into the d_lm_streams chunk buffers (ncx_main.cu L3052, P2-4), so
// the batch is keyed by the streams base pointer and ns_inject_layer looks it up by the
// pointer its hook passes.
void ns_prepare_batch(int pos, const int32_t* ids, int T, void* st, const float* streams);

// Injects into the wide stream buffer for the active layer lid (1 or 14); defined in
// ncx_nemosand.cu (P2-4 body).  Deviation from the design doc section 5.2 hook line (2 args):
// prefill_super injects into the d_lm_streams chunk buffers (ncx_main.cu L3052), not into
// d_streams, so the streams pointer must come from the hook - it is in scope at both hook
// sites (ncx_main.cu L3998/L4337 region), which P2-5 passes as the third argument.  st is the
// cudaStream_t the hook uses (ncx_main.cu Engine::forward / prefill_super `st`).
void ns_inject_layer(int lid, void* st, float* streams);

// Uploads the M4-Sparse adapter to VRAM (kv_f16 144.0 MiB, gate_f32 36 KiB, optional runtime
// Q8_0 requant 76.49 MiB + 3 MiB dequant chunk workspace) and reports the bytes through
// vram_out; defined in ncx_nemosand.cu (P2-4 body).
bool ns_upload_adapter(const NemosandConfig& cfg, uint64_t& vram_out, std::string& err);

// VRAM pre-counted before setup_experts (144.0 MiB f16 kv buffer, + 76.5 MiB when WKV_Q8);
// 0 at alpha=0 zero-touch - P4-4fix skips the upload there so the expert pool plan
// stays bit-identical to the unmodified ncx.
uint64_t ns_vram_bytes();

// nemosand-selftest subcommand (design doc section 3.2): 3 parities, exit code 0 on pass.
int ns_cmd_selftest(const std::string& model_path);

// ==== P2-6 (card t_23d3f12a): nemosand-selftest gate 3 (cuda_inject_parity) ====
//
// The gate compares k_nemosand_inject against the CPU oracle ns_inject_ref_one
// (ns_inject_math.cuh) on the same dequantized f16 rows (design doc section 3.2 row 3):
//   max_err     < 1e-5  over every element of every block the oracle wrote (P2-FIX card
//                       t_58d004fa: the pipeline is bit-identical to the oracle by
//                       construction - deterministic kv gemm kernel, thread-0 sequential
//                       sums, IEEE 1/sqrtf, shared deterministic exp - so the measured
//                       residual is expected to be exactly 0.0; the criterion itself is
//                       the note section 5 L223 bar), and
//   masked_err  == 0.0  bit-exact on every masked block (oracle gate == 0.0f: smask 0,
//                       keep 0, alpha 0, or the gate-below-tau exact-zero branch).
// Inputs are generated inside the .cu (synthetic raw bin rows E4M3 x E8M0 dequantized by
// ns_dequant_raw_bin_row then f16-packed, T = 4 tokens x 24 columns x 256 dims, so the raw
// bin manifest path feeds the gate 3 input); the kv weight and gate weights come from the
// real adapter (ns_load_adapter via NEMOSAND_* env) when it loads, else a deterministic
// LCG fallback - both sides use the SAME weights, so the parity does not depend on which.
// The gate runs 3 configs: A (alpha .80 / tau .05), B (alpha .80 / tau .95: the
// wide-margin masked case), C (alpha 0: zero-touch).
//
// Defined in ncx_nemosand.cu (CUDA box, never touches the engine ns_gpu state); the
// STRATA_USE_HIP lane stubs it below in ncx_nemosand.cpp (ran = false, gate SKIP).
struct NsSelftestInjectResult {
    bool ran = false;             // the kernel comparison completed (false = SKIP)
    double max_err = 0.0;         // max |kernel - oracle| over the written blocks
    double masked_err = 0.0;      // max |kernel - oracle| over the masked blocks (BE: 0.0)
    int tokens = 0;
    int configs = 0;
    int written_blocks = 0;       // blocks with oracle gate != 0.0f (max_err population)
    std::string w_source;         // "real adapter (kv_f16+gate_f32)" / "synthetic LCG"
    std::string err;              // CUDA failure reason (ran = false)
};
bool ns_selftest_inject_parity(NsSelftestInjectResult& out);

// ==== P2-2 (card t_ec79d7d8): causal UTF-8 suffix bridge + donor BPE tokenizer + token map ====
//
// Pipeline (note section 4.2 item 3, design doc section 1.2(a), NemoSand src/engram_graft/
// hash_bridge.py as the Python reference):
//   recipient tokens (nc_tekken decode) - UTF-8 byte window reconstruction per think_bridge mode
//   - Ds41BpeTokenizer (lightweight donor BPE) - donor token ids (token_map applied by the
//   P2-3 hash step, same as hash_bridge.py compute_engram_row_ids canonical_id).
//
// The window reconstruction is isolated in ns_bridge_suffix_bytes so it can be verified
// standalone against the Python reference; ns_bridge_donor_ids composes it with the donor
// tokenizer exactly like CausalCrossTokenizerBridge.donor_suffix_ids.

static constexpr int NS_DEAD_TOKEN = -1;      // hash_bridge.py L7
static constexpr int NS_THINK_OPEN_ID = 34;   // [THINK]  (hash_bridge.py default)
static constexpr int NS_THINK_CLOSE_ID = 35;  // [/THINK]
static constexpr int NS_INST_CLOSE_ID = 4;    // [/INST]
static constexpr int NS_TURN_BOUNDARY_2 = 8;  // patch-only second prompt-skip token (diff L588)

// think IDs / turn boundary defaults (hash_bridge.py L104-107; patch NC_TOK_* at diff L62-64).
struct NemosandBridgeParams {
    int window = NS_WINDOW;      // NEMOSAND_WINDOW, v0.1.0 default 8
    int think_bridge = 0;        // NEMOSAND_THINK_BRIDGE: 0 baseline / 1 transparent / 2 anchor
    bool patch_promote = false;  // U1: true = patch semantics (turn-boundary tk 4/8 promotes
                                 // phase 2, mode-2 prompt skip also covers token 8)
};

// Recipient-side piece source.  The nc_tekken adapter (ns_tekken_bridge_source, ncx_nemosand.cpp)
// decodes exactly the bytes TekkenTokenizer::decode concatenates for the same token run:
// id_to_bytes[id] for regular tokens; control tokens never reach the window.
struct NemosandBridgeSource {
    void* ctx = nullptr;
    void (*decode_piece)(void* ctx, int token, std::string& out) = nullptr;  // appends raw bytes
    bool (*is_control)(void* ctx, int token) = nullptr;
};

// phase: 0 = prompt/prefill, 1 = inside [THINK], 2 = post-[/THINK] answer
// (hash_bridge.py classify_token_phase L123-147; patch diff L521-540 adds the tk 4/8
// promotion when patch_promote is set, design doc section 6 U1).
struct NemosandPhaseInfo {
    int phase = 0;
    int think_open_pos = -1;
    int think_close_pos = -1;
};

NemosandPhaseInfo ns_classify_token_phase(const int32_t* prefix, int n_prefix, int pos,
                                          int think_bridge_mode, bool patch_promote);

// Window reconstruction (donor_suffix_ids minus the donor encode).  Reads ONLY prefix[0..pos].
// Returns false (dead) when pos is out of range, the current token is control, or the
// reconstructed window is empty; out_bytes then stays empty.
bool ns_bridge_suffix_bytes(const int32_t* prefix, int n_prefix, int pos,
                            const NemosandBridgeParams& p, const NemosandBridgeSource& src,
                            std::string& out_bytes);

// Lightweight donor-side BPE (note section 4.2 item 3: DeepSeek v3/v4-style pre-split plus
// GPT-2 byte-level BPE).  Two input paths:
//   1. HF tokenizer.json (model BPE, vocab dict piece - id, merges "left right", added_tokens)
//   2. GGUF metadata (tokenizer.ggml.tokens + tokenizer.ggml.merges), id = array index
// Both paths run the same pre-split + merge algorithm, so ids agree across sources.
class NsDs41BpeTokenizer {
public:
    bool load_tokenizer_json(const std::string& path, std::string& err);
    // Donor vocab from GGUF metadata (tokenizer.ggml.tokens + tokenizer.ggml.merges),
    // id = array index.  Falls back to an internal KV scan when NcGgufDir drops the merges
    // array (its keep_large whitelist covers tokens/token_type only, arrays under 4096).
    bool load_gguf(const std::string& path, std::string& err);
    // Encodes raw UTF-8 bytes (the bridge window is always valid UTF-8 since it is
    // concatenated token pieces); added tokens matched in the input like HF encode does.
    void encode(const uint8_t* bytes, size_t n, std::vector<int32_t>& out) const;
    int vocab_size() const { return (int)id_to_piece_.size(); }
    int added_count() const { return (int)added_ids_.size(); }
    // read-only introspection for the verification harness
    int merge_count() const { return (int)merge_rank_.size(); }
    int piece_count() const { return (int)piece_to_id_.size(); }

private:
    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, int> piece_to_id_;
    std::unordered_map<std::string, int> merge_rank_;  // key = raw "left right" merge string
    std::vector<std::string> byte_char_;               // byte - GPT-2 byte-unicode UTF-8
    std::vector<std::string> added_piece_;             // added token contents, longest first
    std::vector<int> added_ids_;

    // DeepSeek-style pre-split + byte-level BPE for one raw segment (no added-token matching).
    void encode_raw(const uint8_t* bytes, size_t n, std::vector<int32_t>& out) const;
    // One already-byte-unicode piece through the BPE merge table; ids appended to out.
    void bpe_piece(const std::string& piece, std::vector<int32_t>& out) const;
    void finish_load();
};

// ds41_token_map.bin (adapter v0.1.0, the ground truth per the card): 129,280 entries.
// The distributed file measures 1,034,240 bytes = 129,280 x 8, so the loader detects the
// element width from the file size (4 or 8) instead of trusting MANIFEST prose (which says
// int32 while the measured size says 8-byte entries); values are widened to int64.
struct NsTokenMap {
    long long n = 0;
    int width = 0;  // 4 or 8 bytes per entry, detected from the file size
    std::vector<int64_t> vals;

    bool load(const std::string& path, long long expected_n, std::string& err);
};

// hash_bridge.py compute_engram_row_ids canonical_id (L53-56): out-of-range donor id - DEAD.
static inline int64_t ns_canonical_id(const NsTokenMap& tm, int donor_tid) {
    if (donor_tid < 0 || (long long)donor_tid >= tm.n) return NS_DEAD_TOKEN;
    return tm.vals[(size_t)donor_tid];
}

// Full bridge: ns_bridge_suffix_bytes + Ds41BpeTokenizer encode.  Returns false (dead) when
// the window is dead or empty; out_ids then stays empty.  donor_ids are raw donor tokenizer
// ids; token_map application stays in the P2-3 hash step (hash_bridge.py L53-61).
bool ns_bridge_donor_ids(const int32_t* prefix, int n_prefix, int pos,
                         const NemosandBridgeParams& p, const NemosandBridgeSource& src,
                         const NsDs41BpeTokenizer& tok, std::vector<int32_t>& out_ids);

// Adapter over nc_tekken.hpp TekkenTokenizer (defined in ncx_nemosand.cpp).
NemosandBridgeSource ns_tekken_bridge_source(const strata::nemochonk::TekkenTokenizer* tok);

// ==== P2-3 (card t_d4e5b5a3): 64-bit rolling N-gram hash + SHUFFLED_HASH negative control ====
//
// Python reference: hash_bridge.py compute_engram_row_ids (L31-84) and shuffle_in_bucket
// (L11-28); C++ reference: patches/llama_cpp_b13522/nemochonk.cpp.diff nc_hash_from_ds_ids
// (L351-394) and nc_shuffle_in_bucket (L342-349).  The port is u64-only arithmetic
// (multiplication, XOR, modulo - design doc section 1.2(a)/1.3: no floating point at all),
// so the bit-exactness requirement (BE) holds by construction.
//
// Algorithm constants (SplitMix64): 0x9E3779B97F4A7C15 / 0xBF58476D1CE4E5B9 /
// 0x94D049BB133111EB with the Python right-shifts 30/27/31 written as UNSIGNED DIVISION by
// 2^30 = 1073741824 / 2^27 = 134217728 / 2^31 = 2147483648.  For unsigned integers division
// by 2^k equals the logical right shift bit-for-bit, so the two forms are identical; the
// source keeps its chr62-free discipline, which forbids the shift operator literally.
//
// Expected-value sample (measured 2026-12-23 by running hash_bridge.py in the p2_3 harness
// with the real ds41_engram_meta.json constants and ds41_token_map.bin):
//   ids = [72918, 13534, 21921, -84, 3611, 44665, 39292, 9968, -1, 129812, -1, 82987,
//          98498, 96071, 89536, 129162] (n=16, current token mapped, two unmapped ids
//          pad-filled per hash_bridge.py L65-69), TRUE_HASH slot 0 rows[0..5] =
//          9017460, 26943989, 35876154, 52238750, 74467738, 84460091; SHUFFLED_HASH
//          (seed 42) slot 0 rows[0..5] = 4855733, 26960255, 44065177, 55964164,
//          75749394, 87976758.  The full 24-column x 2-slot vectors live in the p2_3
//          golden (1253 vectors); the harness compares all 48 columns per vector.
//
// ---- ds41_engram_meta.json hash constants (design doc sections 2.2/2.3) ----
//
// layer_multipliers_u64 (8 = 2 slots x 4), head_offsets (48), head_vocab_sizes (48 =
// the per-column primes).  The loader validates the section 2.3 arithmetic identities
// before accepting the file (all measured, exact):
//   head_offsets[24] == 384006168 (rows_l1)
//   head_offsets[25] - head_vocab_sizes[24] == 384006168
//   head_offsets[47] + head_vocab_sizes[47] == 768022850 (engram_ne1)
//   sum(head_vocab_sizes) == engram_ne1 (meta total_vocab_sum_check)
struct NsEngramMeta {
    long long ngram_size = 4;
    long long heads_per_ngram = 8;
    long long n_cols_per_layer = 24;
    long long n_cols_total = 48;
    long long engram_ne1 = 0;
    long long pad_mapped = 2;                 // meta engram_pad_mapped_id
    long long layer_multipliers_u64[8] = {};
    long long head_offsets[48] = {};
    long long head_vocab_sizes[48] = {};

    bool load(const std::string& path, std::string& err);
};

// hash_bridge.py shuffle_in_bucket (L11-28) - SplitMix64 scrambler inside the bucket
// [offset, offset + prime).  u64 wrap-around equals the Python MASK64 masking (L22-27);
// row_id is always inside the bucket for reachable inputs (rid = rolling % prime +
// offset, and the scrambler output stays in-bucket), where the uint64 subtraction
// matches the patch's uint32 form (diff L343) as well.
uint64_t ns_shuffle_in_bucket(uint64_t row_id, uint64_t offset, uint64_t prime,
                              uint64_t seed, int slot, int col);

// Hash parameters for both slots (design doc section 1.2(a): slot 0 uses meta
// layer_multipliers_u64[0:4] / head_offsets[0:24] / head_vocab_sizes[0:24], slot 1 the
// [4:8] / [24:48] blocks).
struct NemosandHashParams {
    const NsTokenMap* tm = nullptr;   // canonical_id source (hash_bridge.py L53-56)
    uint64_t pad_mapped = 2;          // meta engram_pad_mapped_id (hash_bridge.py pad_mapped)
    uint64_t multipliers[8] = {};     // meta layer_multipliers_u64
    uint64_t head_offsets[48] = {};   // meta head_offsets
    uint64_t head_primes[48] = {};    // meta head_vocab_sizes
    bool shuffled = false;            // NEMOSAND_MODE == 1 (SHUFFLED_HASH negative control)
    uint64_t shuffle_seed = 42;       // NEMOSAND_SHUFFLE_SEED
};

// hash_bridge.py compute_engram_row_ids (L31-84) / patch nc_hash_from_ds_ids (L351-394)
// for one slot.  Writes the 24 row ids into out_rows (uint64; the patch stores int32,
// which is lossless for reachable rows because offset + prime stays below 2^31).
// Returns the alive flag (false when n_ds == 0 or the current donor token maps to DEAD,
// which is the patch's early-return contract: the caller never injects those rows).
// The Python semantics are kept exactly, so the rows are STILL fully computed for
// blocked vectors (pad-hash rows, hash_bridge.py L59-69) and the golden comparison
// covers them bit-for-bit.
bool ns_hash_from_ds_ids(const NemosandHashParams& hp, int slot,
                         const int32_t* ds_ids, int n_ds, uint64_t* out_rows);

// Both slots in one call (patch diff L627-628: one call per slot, the second writes at
// out_rows48 + 24).  Returns the slot 0 alive flag.
bool ns_hash_all_slots(const NemosandHashParams& hp, const int32_t* ds_ids, int n_ds,
                       uint64_t* out_rows48);

// The "24 columns x 256 dims" index step: each of the 24 hash columns indexes one
// 256-dim donor row of the combined global row space.  ns_row_locate resolves the
// combined global row id to (slot, local row, mapped pointer) using the NemosandSlot
// ranges (design doc section 2.3 row mapping; q8_mmap.py gather_concat L100-104 base).
struct NsRowLocate {
    int slot = -1;
    uint64_t local_row = 0;
    const uint8_t* ptr = nullptr;
};
bool ns_row_locate(const NemosandDonor& d, uint64_t global_row, NsRowLocate& out);

// Gathers one slot's 24 columns (each a 256-dim donor row, dequantized by the donor
// format) into out6144[24*256] f32 in gather_concat layout (out[col*256 + i]).  When
// cache is non-null and enabled, probes/stores the Hot-Row cache per column (P2-1);
// out-of-range rows zero-fill and never enter the cache.
void ns_gather_rows(const NemosandDonor& d, int slot, const uint64_t* row_ids24,
                    float* out6144, NemosandRowCache* cache);

// ==== P2-4 (card t_5d0a4649): M4-Sparse adapter + CUDA inject ====
//
// Scope: adapter load + upload (kv weight path) + k_nemosand_inject gating kernel.
// The inject math itself lives in ns_inject_math.cuh (shared with the selftest oracle and
// compiled by both nvcc and g++); this section carries the host-side types and the measured
// constants, plus the parity conditions the .216 box must satisfy.
//
// Layout facts (all measured on this box / upstream sources):
//   - adapter_m4mx_slot0_kv_f16.bin: f16 [12288, 6144] row-major, 150,994,944 B = 144.0 MiB
//     (P1-2 measured sha256 eefeca34..., V10).  W_grafted = P @ W_donor, already folded in the
//     distribution (MANIFEST.json L21) - no runtime translator matmul (design doc section
//     1.2(b) row fold_linear_projection_stdlib).
//   - adapter_m4mx_slot0_gate_f32.bin: f32 [3, 3072] row-major, 36,864 B = 36 KiB
//     (sha256 252efb6b...).  gate_f32[s][j] at s * 3072 + j, matching the patch view w_gate
//     (ne0 = 3072, ne1 = 3) and the note section 4.2 formula w_gate[s, j].
//   - The adapter acts ONLY on the dequantized 6,144-dim row (24 columns x 256 dims), so the
//     donor format (raw bin E4M3+E8M0 / Q8_0 / Q6_K) closes inside ns_dequant_* (note section
//     4.2, design doc section 3.1) - the inject path below is format-independent.
//   - k_nemosand_kv_gemm layout (derived from the patch graph, ncx row-major buffers;
//     P2-FIX card t_58d004fa replaced cublasGemmEx with this deterministic kernel):
//         kv[t, r] = sum_d rows[t, d] * W[r, d]      (rows @ W^T, note section 4.2 L178)
//     C = f32 col-major [12288, T] with ldc 12288 (identical layout to the old cublas
//     call).  C[t * 12288 + r] then holds: keys = slices s*3072 for s of 0..2, val =
//     slice 9216.  The accumulation shares ns_gemm_acc_step with the oracle ns_ref_gemm_row,
//     so the device kv is bit-identical to the oracle's kv_ref.
//   - d_streams is [T][R][H] f32 with H fastest (U2 of the design doc section 6, RESOLVED by
//     reading nc_kernels.cu: k_embed_to_wide_streams writes idx = t*R*H + s*H + h and
//     k_wide_read_rmsnorm_v4 walks three contiguous H-wide blocks per token).
//
// WKV_Q8 (NEMOSAND_WKV_Q8, default 0): the MANIFEST describes the requant as "quantized
// on-the-fly to Q8_0 ~76.5 MiB VRAM at runtime", so the .cu stores the weight as Q8_0
// (80,216,064 B = 76.49 MiB, 12288 rows x 192 blocks x 34 B) and dequantizes ONE CHUNK of
// NS_WKV_CHUNK_ROWS = 256 rows (256 x 6144 x 2 = 3,145,728 B workspace) before each
// kv gemm chunk launch (48 launches per inject; the C base pointer + chunk rows with ldc
// 12288 keeps the C layout identical).  VRAM accounting reports adapter + workspace only;
// per-batch scratch (rows 12 KB/token f16, kv output 48 KB/token f32, alpha/tau/keep vectors)
// grows lazily and is NOT counted (transient, design doc section 5.2 row 2 counts the adapter
// for the expert-pool OOM check).
//
// Expected parity conditions (cuda_inject_parity, note section 5 L223 / design doc section
// 3.2 row 3 - verified by the .216 selftest, kernel vs ns_inject_ref_one on the same f16
// rows; locally evidenced by p24/p24_test.cpp on this box):
//   1. max_err < 1e-5 over all (t, s, j): P2-FIX (card t_58d004fa) makes the device
//      pipeline BIT-IDENTICAL to the oracle by construction (deterministic kv gemm kernel
//      sharing ns_gemm_acc_step, thread-0 sequential sums with the shared ns_mul_rn /
//      ns_add_rn helpers, IEEE 1/sqrtf on both sides, and the shared deterministic exp), so
//      the measured residual is expected to be exactly 0.0.  The R-P3 measured FAIL before
//      the fix (2.26974487e-04 = 22.70x the bar on .216) came from the cublas accumulation
//      order, amplified by the kv magnitude through out = x + gate*v.
//   2. masked_err == 0.0 exactly (BE): for every (t, s) whose threshold branch returns
//      exactly 0.0f (gate is not above tau), for keep == 0.0 (dead token, design doc section
//      3.4) and for alpha == 0.0f (zero-touch, note section 4.2 L183), the stream values are
//      left BIT-IDENTICAL - the kernel returns before any write and the oracle copies x.
//   3. alpha == 0 or no donor or PREFILL_ONLY+decode: the engine branch (P2-5) skips
//      prepare_batch/inject_layer entirely, so the CUDA Graph structure matches the stock
//      engine and the generation tokens match 100% (note section 5 L224).
static constexpr int NS_WIDE_H = 3072;              // ncx wide stream width (ncx_main.cu L196)
static constexpr int NS_WIDE_R = 3;                 // wide stream count (same source)
static constexpr float NS_INJECT_EPS = 1e-5f;       // ncx_main.cu L203 EPS (wide-stream norm)
static constexpr int NS_WKV_CHUNK_ROWS = 256;       // Q8_0 dequant chunk rows per gemm call
static constexpr uint64_t NS_KV_F16_BYTES =
    (uint64_t)NS_KV_ROWS * (uint64_t)NS_ROW_DIM * 2ull;          // 150,994,944 B = 144.0 MiB
static constexpr uint64_t NS_GATE_BYTES =
    (uint64_t)NS_WIDE_R * (uint64_t)NS_WIDE_H * 4ull;            // 36,864 B
static constexpr int NS_KV_ROW_BLOCKS = NS_ROW_DIM / NS_Q8_0_BLOCK_SIZE;   // 192 blocks/row
static constexpr uint64_t NS_KV_Q8_BYTES =
    (uint64_t)NS_KV_ROWS * (uint64_t)NS_KV_ROW_BLOCKS *
    (uint64_t)NS_Q8_0_BLOCK_BYTES;                               // 80,216,064 B = 76.49 MiB
static constexpr uint64_t NS_WKV_CHUNK_BYTES =
    (uint64_t)NS_WKV_CHUNK_ROWS * (uint64_t)NS_ROW_DIM * 2ull;   // 3,145,728 B

// Host-side adapter contents (loaded by ns_load_adapter in ncx_nemosand.cpp, uploaded by
// ns_upload_adapter in ncx_nemosand.cu).
struct NemosandAdapter {
    bool q8 = false;                 // WKV_Q8: kv_q8 filled, kv_f16 kept as the RTNE source
    std::vector<uint16_t> kv_f16;    // [12288, 6144] f16 row-major (150,994,944 B)
    std::vector<uint8_t> kv_q8;      // runtime Q8_0 requant (80,216,064 B) when q8
    std::vector<float> gate;         // [3, 3072] f32 row-major (36,864 B)
    bool slot1_present = false;      // NEMOSAND_KV1_BIN/GATE1_BIN (absent for v0.1.0)
    bool q8_1 = false;
    std::vector<uint16_t> kv1_f16;
    std::vector<uint8_t> kv1_q8;
    std::vector<float> gate1;
};

// Reads the adapter bins (NEMOSAND_KV_BIN/GATE_BIN, or the standard file names under
// NEMOSAND_ADAPTER_DIR - deploy/run_nemosand_server.sh L12-15 convention), exact-size checked.
bool ns_load_adapter(const NemosandConfig& cfg, NemosandAdapter& ad, std::string& err);

// Patch diff L302-326 transcription (runtime Q8_0 requant; block layout is ggml Q8_0 over the
// 6144-dim axis, d = f16 RTNE of amax/127, q = lround clamped to [-127, 127]).
void ns_quantize_f16_to_q8_0(const uint16_t* src_f16, int64_t n_elems, uint8_t* dst_q8);

// Per-batch inject inputs (filled by ns_prepare_batch in P2-5; consumed by ns_inject_layer).
// The P2-2/P2-3 pieces feed it: ns_bridge_donor_ids + ns_hash_all_slots + ns_gather_rows,
// then the f32 6144-dim gather is packed to f16 (12 KB/token, note section 4.2 L176).
struct NsInjectBatch {
    int T = 0;
    float rms_eps = NS_INJECT_EPS;   // model norm_rms_eps (patch hparams; ncx EPS default)
    std::vector<uint16_t> rows0;     // [T, 6144] f16 packed slot-0 rows
    std::vector<uint16_t> rows1;     // slot-1 rows (future slot-1 adapter, empty for v0.1.0)
    std::vector<float> alpha0;       // [T] slot-0 per-token alpha (phase-resolved or cfg.alpha0)
    std::vector<float> tau0;         // [T] slot-0 per-token tau
    std::vector<float> keep0;        // [T] 1.0 alive / 0.0 dead (zero-touch, design doc 3.4)
    float alpha1 = 0.0f;             // slot-1 scalars (patch branch L1360-1370, no vectors)
    float tau1 = 0.0f;
    float smooth1 = 0.0f;
    bool all_dead = false;           // every keep0 == 0: ns_inject_layer skips the gemm
};

// Singleton shared between ncx_nemosand.cpp (prepare_batch side) and ncx_nemosand.cu (inject
// side); P2-5 wires the producer.
NsInjectBatch* ns_batch();

// P2-5 batch lookup by the streams base pointer the hook passed to ns_prepare_batch (see the
// deviation note there): returns the batch prepared for that buffer or nullptr when the
// module is disabled or the pointer is unknown.  ns_batch() stays for the selftest.
NsInjectBatch* ns_batch_for(const void* streams);

// True when the adapter is uploaded (any slot); the P2-5 engine branch uses it together with
// the all-dead check to skip prepare_batch/inject_layer entirely (design doc section 3.4).
bool ns_engram_enabled();

// Engine-side skip flag (design doc section 3.4, note section 5 L224): true only when the
// module is ACTIVE, some configured alpha is nonzero (an alpha=0 zero-touch run skips the
// hooks ENTIRELY so the CUDA Graph segmentation matches the stock engine), and lid is one of
// the active layers.  The forward hook combines it with ns_decode_skip() in the graph segment
// split condition and around ns_inject_layer.
bool ns_active_lid(int lid);

// True when the CURRENT batch must not inject (the patch's skip_decode = prefill_only &&
// nt == 1, patch diff L438): correct only for the forward path, one prepare per step.  The
// forward hooks use it to keep the stock graph structure during a PREFILL_ONLY decode;
// prefill_super's S chunks are covered by the producer's per-batch early return (a T == 1
// batch in PREFILL_ONLY mode stores nothing, so ns_batch_for() returns null there).
bool ns_decode_skip();

// Adapter + Q8 workspace VRAM accounting (the .cu state); cpp ns_vram_bytes forwards to it.
uint64_t ns_gpu_vram_bytes();

}  // namespace ncx
