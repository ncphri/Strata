// ncx_nemosand.cu - CUDA side of the NemoSand Engram graft: M4-Sparse adapter upload +
// deterministic kv GEMM kernel + k_nemosand_inject gating kernel (P2-4 card t_5d0a4649;
// P2-FIX card t_58d004fa replaced cublasGemmEx with the bit-matching k_nemosand_kv_gemm).
//
// ---- P2-4 structure ----
//   ns_upload_adapter: loads the adapter bins through ns_load_adapter (ncx_nemosand.cpp,
//     host-only, tested on the no-CUDA box) and uploads the device state below.  The f16
//     weight is 150,994,944 B = 144.0 MiB; NEMOSAND_WKV_Q8 == 1 stores the runtime Q8_0
//     requant instead (80,216,064 B = 76.49 MiB, MANIFEST.json L21 "quantized on-the-fly
//     ... ~76.5 MiB VRAM at runtime") plus a 3,145,728 B f16 dequant chunk workspace.
//   ns_inject_layer: per active layer (lid 1 = slot 0, lid 14 = slot 1): H2D the batch rows
//     f16 [T, 6144] + alpha/tau/keep vectors, run the kv gemm on this stream, then launch
//     k_nemosand_inject which adds the gated val into the wide stream buffer in place.
//   ns_gpu_vram_bytes / ns_engram_enabled: VRAM accounting + the engine-side skip flag that
//     P2-5 wraps around the hooks (design doc section 3.4 zero-touch structure).
//
// ---- The inject math (note section 4.2 item 5, design doc section 1.2(b)) ----
// For one token t and stream s of R = 3 (kv gemm output row: keys at s*3072, val at 9216):
//   dot  = (1/sqrt(3072)) * sum_j RN(x_s)_j * RN(k_s)_j * w_gate[s][j]
//          with RN(x)_j = x_j * rsqrt(mean(x^2) + eps)  (ggml rms_norm convention, eps = the
//          ncx wide-stream EPS 1e-5f, ncx_main.cu L203)
//   g    = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6f)))      (gating.py L9-20; the sign branch
//          must keep the -0.0f half-open behavior, never copysignf)
//   gtld = clamp(g - tau, 0, 1)                              (gating.py L51-54; the "gate is
//          not above tau" branch returns EXACTLY 0.0f - masked_err == 0.0 basis)
//   gate = ((gtld * keep_t) * smask_s) * alpha_t             (gating.py L91 combine order)
//   x_s += gate * v_t                                        (ggml mul-then-add order, NOT fmaf)
// Zero-touch contracts (design doc sections 1.3/3.4, note section 4.2 L183):
//   - keep_t == 0.0 (dead token) or alpha_t == 0.0: the block returns before ANY write, so the
//     stream values stay bit-identical (masked_err == 0.0 and the alpha=0 100% token match).
//   - gate == 0.0 exactly: this (t, s) block returns before writing its lanes.
//
// ---- Expected parity conditions (cuda_inject_parity, note section 5 L223 / design doc
// section 3.2 row 3; the .216 selftest compares k_nemosand_inject against
// ns_inject_ref_one (ns_inject_math.cuh, the same f16 rows, f32 oracle) ----
//   1. max_err < 1e-5 over all (t, s, j)  -  P2-FIX (card t_58d004fa): the pipeline is now
//      BIT-IDENTICAL to the oracle by construction, so the measured residual is expected to
//      be exactly 0.0 (the criterion itself stays the note section 5 L223 bar).  The R-P3
//      measured FAIL had two deviation sources, both amplified by the kv magnitude through
//      out = x + gate*v, and both are removed:
//        (a) the kv gemm: cublasGemmEx is replaced by the deterministic k_nemosand_kv_gemm,
//            which shares ns_gemm_acc_step with the oracle's ns_ref_gemm_row (the measured
//            cublas accumulation order was 2.26974487e-04 = 22.70x the bar on .216),
//        (b) the inject sums: thread 0 runs the oracle's sequential j order with the shared
//            ns_mul_rn/ns_add_rn helpers (the old 12-lane + warp/block tree reduction is
//            gone), ns_rsqrt is the IEEE 1.0f/sqrtf pair on both sides, and the sigmoid exp
//            runs ns_exp_det, the same deterministic implementation on both sides (the LCG
//            contrast residual without a shared exp would sit at about 1e-5, since
//            |v|*gate*2 ulp(expf) = 1286.9*0.8*0.040*2.384e-7 = 9.9e-6 on that data).
//   2. max_masked_err == 0.0 exactly (BE): every branch above is a float comparison branch,
//      so masked rows (gate == 0.0), dead tokens (keep == 0.0) and alpha == 0.0 write nothing.
//   3. alpha == 0 / no donor / PREFILL_ONLY+decode: P2-5's engine branch skips
//      prepare_batch/inject_layer entirely, so the CUDA Graph structure stays identical and
//      the generated tokens match the stock engine (note section 5 L224, design doc 3.4).
//
// ---- Layout facts (measured; see the hpp P2-4 section for the full derivation) ----
//   - d_streams is [T][R][H] f32 with H fastest: U2 of the design doc section 6 RESOLVED by
//     reading nc_kernels.cu (k_embed_to_wide_streams writes idx = t*R*H + s*H + h;
//     k_wide_read_rmsnorm_v4 walks three contiguous H-wide blocks per token).
//   - kv output C is f32 col-major [12288, T] with ldc 12288: C[t * 12288 + r], keys at
//     r = s * 3072 .. s * 3072 + 3071 for s of 0..2, val at r = 9216 .. 12287 (the patch's
//     key/val view_3d layout, patch diff L1331-1334).
//   - k_nemosand_kv_gemm computes rows @ W^T: one thread per (r, t), sequential d = 0..6143
//     f32 accumulation through ns_inject::ns_gemm_acc_step (bit-matching the oracle's
//     ns_ref_gemm_row; P2-FIX t_58d004fa replaced cublasGemmEx, whose accumulation order
//     measured 2.26974487e-04 on .216, 22.70x the 1e-5 bar).
//   - Kernel launch uses cudaLaunchKernel instead of the "angle-angle-angle" launcher syntax
//     so this file keeps the chr62-free discipline of the ncx_nemosand sources (P2-3
//     precedent); it is the identical runtime API.
//
// This translation unit compiles ONLY on the CUDA box (.216, CUDA 13, arch 89); on the
// no-CUDA box it is excluded from every verification (P2-2 precedent).
#include "ncx_nemosand.hpp"
#include "ns_inject_math.cuh"

#include <cstdio>
#include <cstdlib>
#include <string>

#include <cuda_runtime.h>

namespace ncx {

namespace {

struct NsGpu {
    bool ready = false;
    bool slot0 = false;   // adapter uploaded for slot 0 (v0.1.0 always true after upload)
    bool slot1 = false;   // NEMOSAND_KV1_BIN/GATE1_BIN (absent for v0.1.0)
    // slot 0 weight: exactly one of the two (f16 path vs WKV_Q8 path)
    uint16_t* kv0_f16 = nullptr;   // [12288, 6144] f16, 144.0 MiB
    uint8_t* kv0_q8 = nullptr;     // [12288, 192] x 34 B Q8_0, 76.49 MiB
    uint16_t* wkv_chunk = nullptr; // [256, 6144] f16 dequant chunk workspace, 3.0 MiB
    float* gate0 = nullptr;        // [3, 3072] f32, 36,864 B
    // slot 1 weight (future adapters)
    uint16_t* kv1_f16 = nullptr;
    uint8_t* kv1_q8 = nullptr;
    float* gate1 = nullptr;
    // per-batch scratch, grown lazily; NOT counted in ns_gpu_vram_bytes (transient per-batch
    // work; the OOM-relevant accounting is the adapter itself, design doc section 5.2 row 2)
    uint16_t* rows = nullptr;      // [cap_t, 6144] f16 (12 KB/token)
    float* kvout = nullptr;        // [12288, cap_t] f32 (48 KB/token)
    float* alpha = nullptr;        // [cap_t]
    float* tau = nullptr;
    float* keep = nullptr;
    float* smask = nullptr;        // [3]
    int cap_t = 0;
    uint64_t vram_fixed = 0;       // adapter + chunk workspace (ns_gpu_vram_bytes)
    bool err_logged = false;
    // P4-5 firing-rate stats (NEMOSAND_STATS=1): device counter [pass, alive, dead] plus the
    // host mirror read back after every inject launch.  Measurement-only: with the env unset
    // the pointer stays null and every counter is skipped, so the default path is untouched.
    unsigned long long* stat = nullptr;
    unsigned long long stat_h[3] = {0, 0, 0};
    uint64_t stat_calls = 0;
};

NsGpu ns_gpu;

static constexpr int kDqArgs = 6;    // cudaLaunchKernel args array length (dequant kernel)
static constexpr int kInjArgs = 17;  // cudaLaunchKernel args array length (inject kernel; P4-5 appends the stats pointer)

void ns_gpu_err(const char* what, cudaError_t rc) {
    if (!ns_gpu.err_logged) {
        ns_gpu.err_logged = true;
        std::fprintf(stderr, "[nemosand] CUDA inject error (%s): %s\n", what,
                     cudaGetErrorString(rc));
    }
}

// (The old 12-lane + warp/block tree reduction helpers are gone: P2-FIX card t_58d004fa
// runs the inject sums thread-0 sequential in the oracle's j order with the shared
// ns_inject::ns_mul_rn / ns_add_rn helpers, so the sums are bit-identical to
// ns_inject_ref_one.)

}  // namespace

// k_nemosand_inject: one block per (t, s) pair, 256 threads.  P2-FIX (card t_58d004fa):
// thread 0 reproduces the oracle's sequential j-order sums (ns_inject_ref_one) with the
// SAME shared helpers, so sx / sk / dotsum are bit-identical to the oracle; the 256-thread
// write loop only spreads the element-wise adds (each lane reads then writes its own
// element, so the result is bit-exact regardless of thread order).  The old 12-lane +
// warp/block tree reduction is gone.
// grid.x = T * R.  Layouts: streams [T][R][H] (so + base), kv row [T][4H] with keys at
// s*H and val at R*H, gate row [R][H] at s*H.
__global__ void k_nemosand_inject(float* streams, const float* kv, const float* gate_w,
                                  const float* alpha_vec, const float* tau_vec,
                                  const float* keep_vec, const float* smask,
                                  float alpha_sc, float tau_sc, float smooth, float eps,
                                  float inv_h, int gate_vec, int T, int H, int R,
                                  unsigned long long* stat) {
    const int t = blockIdx.x / R;
    const int s = blockIdx.x % R;
    const float keep_t = keep_vec[t];
    const float alpha_t = (gate_vec != 0) ? alpha_vec[t] : alpha_sc;
    // P4-5 firing-rate stats (stat != nullptr only): count the gate population per token at
    // the s == 0 block (alive tokens reach the gate; dead ones cannot).  All atomics compile
    // away when the pointer is null, so the default path stays bit-identical.
    if (stat != nullptr && threadIdx.x == 0 && s == 0) {
        atomicAdd(&stat[(keep_t == 0.0f || alpha_t == 0.0f) ? 2 : 1], 1ULL);
    }
    // Zero-touch (design doc section 3.4): dead token or alpha == 0 -> never write anything.
    // This branch is what makes the alpha=0 path bit-identical to the stock engine.
    if (keep_t == 0.0f || alpha_t == 0.0f) return;  // uniform: no thread returns early below
    __shared__ float ns_gate_sh;
    if (threadIdx.x == 0) {
        const int so0 = (int)(t * R + s) * H;
        const int koff0 = t * ((R + 1) * H) + s * H;
        const float* x0 = streams + so0;
        const float* k0 = kv + koff0;
        float sx = 0.0f, sk = 0.0f;
        for (int j = 0; j < H; ++j) {
            sx = ns_inject::ns_add_rn(sx, ns_inject::ns_mul_rn(x0[j], x0[j]));
            sk = ns_inject::ns_add_rn(sk, ns_inject::ns_mul_rn(k0[j], k0[j]));
        }
        const float rx = ns_inject::ns_rsqrt(sx / (float)H + eps);
        const float rk = ns_inject::ns_rsqrt(sk / (float)H + eps);
        const float* gw = gate_w + s * H;
        float dotsum = 0.0f;
        for (int j = 0; j < H; ++j) {
            const float px = rx * x0[j];
            const float pk = rk * k0[j];
            dotsum = ns_inject::ns_add_rn(dotsum,
                ns_inject::ns_mul_rn(ns_inject::ns_mul_rn(px, pk), gw[j]));
        }
        const float dot = dotsum * inv_h;
        const float g = ns_inject::ns_signed_sqrt_sigmoid(dot);
        const float tau_t = (gate_vec != 0) ? tau_vec[t] : tau_sc;
        const float gtld = ns_inject::ns_sparse_gate_threshold(g, tau_t, smooth);
        ns_gate_sh = ((gtld * keep_t) * smask[s]) * alpha_t;  // gating.py L91 order
        if (stat != nullptr && ns_gate_sh != 0.0f) atomicAdd(&stat[0], 1ULL);  // gate pass
    }
    __syncthreads();
    if (ns_gate_sh == 0.0f) return;  // masked stream: exactly zero contribution (BE)
    const int per = H / (int)blockDim.x;               // 256 threads x 12 lanes = 3072
    const int base = (int)threadIdx.x * per;
    const int so = (int)(t * R + s) * H + base;        // streams[t][s] block
    const int voff = t * ((R + 1) * H) + R * H + base; // val block (same for all s)
    float* ov = streams + so;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const float xi = streams[so + i];  // pristine x: stream writes stay inside this block
        const float p = ns_inject::ns_mul_rn(kv[voff + i], ns_gate_sh);  // mul first
        ov[i] = ns_inject::ns_add_rn(xi, p);                             // then add (NOT fmaf)
    }
}

// k_nemosand_kv_gemm: rows @ W^T with the oracle's exact accumulation (P2-FIX card
// t_58d004fa).  One thread per (output row r, token t): sequential d = 0..D-1 f32
// accumulation through ns_inject::ns_gemm_acc_step, the SAME helper the oracle
// ns_ref_gemm_row uses, so the device kv output is bit-identical to the oracle's kv_ref by
// construction.  C is f32 col-major [NS_KV_ROWS, T] with ldc NS_KV_ROWS: out[row0 + r +
// t * out_rows] (the full path passes row0 = 0 and out_rows = NS_KV_ROWS; the WKV_Q8 chunk
// path passes the chunk's row0 with the same ldc, keeping the C layout identical to the
// previous cublasGemmEx calls).
__global__ void k_nemosand_kv_gemm(const uint16_t* w, const uint16_t* rows, float* out,
                                   int T, int n_rows, int row0, int d_dim, int out_rows) {
    const int64_t id = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if ((int64_t)n_rows * (int64_t)T <= id) return;
    const int t = (int)(id / (int64_t)n_rows);
    const int r = (int)(id % (int64_t)n_rows);
    const uint16_t* wrow = w + (int64_t)r * (int64_t)d_dim;
    const uint16_t* xrow = rows + (int64_t)t * (int64_t)d_dim;
    float acc = 0.0f;
    for (int d = 0; d < d_dim; ++d) {
        acc = ns_inject::ns_gemm_acc_step(acc, wrow[d], xrow[d]);
    }
    out[(int64_t)row0 + (int64_t)r + (int64_t)t * (int64_t)out_rows] = acc;
}

// k_nemosand_wkv_dequant_q8: dequantizes one NS_WKV_CHUNK_ROWS chunk of the Q8_0 weight into
// the f16 gemm workspace.  Value = (f16 d) * (float)q - the single-multiply evaluation order
// of the nc_gguf.hpp / nc_dq reference dequant (design doc section 3.3); the f16 store is
// RTNE (ns_inject::ns_f32_to_f16_rn).  One thread per output element.
__global__ void k_nemosand_wkv_dequant_q8(const uint8_t* q8, uint16_t* dst, int row0,
                                          int rows, int row_blocks, int D) {
    const int64_t i = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    const int64_t total = (int64_t)rows * (int64_t)D;
    if (total <= i) return;
    const int r = (int)(i / (int64_t)D);
    const int j = (int)(i % (int64_t)D);
    const int blk = j / NS_Q8_0_BLOCK_SIZE;
    const uint8_t* bp =
        q8 + ((int64_t)(row0 + r) * (int64_t)row_blocks + (int64_t)blk) * NS_Q8_0_BLOCK_BYTES;
    const uint16_t dbits = (uint16_t)((uint16_t)bp[0] | (uint16_t)((int)bp[1] << 8));
    const float d = ns_inject::ns_fp16_to_f32(dbits);
    const float v = d * (float)(int8_t)bp[2 + (j % NS_Q8_0_BLOCK_SIZE)];
    dst[i] = ns_inject::ns_f32_to_f16_rn(v);
}

namespace {

// rows @ W^T for the whole f16 weight (one kernel, C f32 [12288, T] ldc 12288).  P2-FIX
// (card t_58d004fa): cublasGemmEx is REPLACED by the deterministic bit-matching kernel -
// the R-P3 measured FAIL (real max_err=2.26974487e-04 = 22.70x the 1e-5 bar) came from the
// cublas accumulation order vs the oracle's sequential gemm, amplified by the kv magnitude
// (out = x + gate*v).  k_nemosand_kv_gemm shares ns_gemm_acc_step with the oracle
// (ns_ref_gemm_row), so the device kv is bit-identical to the oracle's kv_ref.
cudaError_t ns_gemm_kv(cudaStream_t st, int T, const uint16_t* w, const uint16_t* rows_in,
                       float* out) {
    const int n_rows = NS_KV_ROWS;
    const int row0 = 0;
    const int d_dim = NS_ROW_DIM;
    const int out_rows = NS_KV_ROWS;
    const void* fn = (const void*)k_nemosand_kv_gemm;
    void* args[8] = {(void*)&w,      (void*)&rows_in,  (void*)&out,   (void*)&T,
                     (void*)&n_rows, (void*)&row0,     (void*)&d_dim, (void*)&out_rows};
    const int grid = (T * NS_KV_ROWS + 255) / 256;
    return cudaLaunchKernel(fn, dim3(grid), dim3(256), args, 0, st);
}

// rows @ chunk^T for one WKV_Q8 chunk: A = the chunk f16 [rows, 6144] (row-major [rows, D],
// stride D), C base = out + row0 with the SAME ldc 12288, so the chunk lands at
// out[row0 + r + t * 12288] and the C layout stays identical to the full-weight path.  The
// per-output accumulation order over d is unchanged by the chunking, so the chunk path is
// bit-identical to the oracle for those rows too.
cudaError_t ns_gemm_kv_chunk(cudaStream_t st, int T, int row0, int rows,
                             const uint16_t* wchunk, const uint16_t* rows_in, float* out) {
    const int n_rows = rows;
    const int d_dim = NS_ROW_DIM;
    const int out_rows = NS_KV_ROWS;
    const void* fn = (const void*)k_nemosand_kv_gemm;
    void* args[8] = {(void*)&wchunk,   (void*)&rows_in,  (void*)&out,   (void*)&T,
                     (void*)&n_rows,   (void*)&row0,     (void*)&d_dim, (void*)&out_rows};
    const int grid = (T * rows + 255) / 256;
    return cudaLaunchKernel(fn, dim3(grid), dim3(256), args, 0, st);
}

bool ns_gpu_grow(int T, std::string& err) {
    if (T <= ns_gpu.cap_t) return true;
    // Free the old scratch first (happens at most a handful of times per session; the inject
    // runs OUTSIDE the CUDA Graph capture, design doc section 5.3, so freeing is safe).
    #define NS_SCRATCH_FREE(P) do { if ((P) != nullptr) { cudaFree(P); (P) = nullptr; } } while (0)
    NS_SCRATCH_FREE(ns_gpu.rows);
    NS_SCRATCH_FREE(ns_gpu.kvout);
    NS_SCRATCH_FREE(ns_gpu.alpha);
    NS_SCRATCH_FREE(ns_gpu.tau);
    NS_SCRATCH_FREE(ns_gpu.keep);
    #undef NS_SCRATCH_FREE
    ns_gpu.cap_t = 0;
    cudaError_t rc;
    rc = cudaMalloc((void**)&ns_gpu.rows, (size_t)T * NS_ROW_DIM * 2);
    if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMalloc rows: ") + cudaGetErrorString(rc); return false; }
    rc = cudaMalloc((void**)&ns_gpu.kvout, (size_t)NS_KV_ROWS * (size_t)T * 4);
    if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMalloc kvout: ") + cudaGetErrorString(rc); return false; }
    rc = cudaMalloc((void**)&ns_gpu.alpha, (size_t)T * 4);
    if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMalloc alpha: ") + cudaGetErrorString(rc); return false; }
    rc = cudaMalloc((void**)&ns_gpu.tau, (size_t)T * 4);
    if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMalloc tau: ") + cudaGetErrorString(rc); return false; }
    rc = cudaMalloc((void**)&ns_gpu.keep, (size_t)T * 4);
    if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMalloc keep: ") + cudaGetErrorString(rc); return false; }
    ns_gpu.cap_t = T;
    return true;
}

}  // namespace

bool ns_upload_adapter(const NemosandConfig& cfg, uint64_t& vram_out, std::string& err) {
    vram_out = 0;
    if (ns_gpu.ready) {
        vram_out = ns_gpu.vram_fixed;
        return true;
    }
    NemosandAdapter ad;
    if (!ns_load_adapter(cfg, ad, err)) return false;
    uint64_t vram = 0;
    cudaError_t rc;
    // slot 0 (the v0.1.0 distribution)
    if (ad.q8) {
        rc = cudaMalloc((void**)&ns_gpu.kv0_q8, NS_KV_Q8_BYTES);
        if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMalloc kv q8: ") + cudaGetErrorString(rc); return false; }
        rc = cudaMemcpy(ns_gpu.kv0_q8, ad.kv_q8.data(), NS_KV_Q8_BYTES, cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMemcpy kv q8: ") + cudaGetErrorString(rc); return false; }
        rc = cudaMalloc((void**)&ns_gpu.wkv_chunk, NS_WKV_CHUNK_BYTES);
        if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMalloc wkv chunk: ") + cudaGetErrorString(rc); return false; }
        vram += NS_KV_Q8_BYTES + NS_WKV_CHUNK_BYTES;
    } else {
        rc = cudaMalloc((void**)&ns_gpu.kv0_f16, NS_KV_F16_BYTES);
        if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMalloc kv f16: ") + cudaGetErrorString(rc); return false; }
        rc = cudaMemcpy(ns_gpu.kv0_f16, ad.kv_f16.data(), NS_KV_F16_BYTES, cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMemcpy kv f16: ") + cudaGetErrorString(rc); return false; }
        vram += NS_KV_F16_BYTES;
    }
    rc = cudaMalloc((void**)&ns_gpu.gate0, NS_GATE_BYTES);
    if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMalloc gate0: ") + cudaGetErrorString(rc); return false; }
    rc = cudaMemcpy(ns_gpu.gate0, ad.gate.data(), NS_GATE_BYTES, cudaMemcpyHostToDevice);
    if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMemcpy gate0: ") + cudaGetErrorString(rc); return false; }
    vram += NS_GATE_BYTES;
    // slot 1 (optional)
    if (ad.slot1_present) {
        if (ad.q8_1) {
            rc = cudaMalloc((void**)&ns_gpu.kv1_q8, NS_KV_Q8_BYTES);
            if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMalloc kv1 q8: ") + cudaGetErrorString(rc); return false; }
            rc = cudaMemcpy(ns_gpu.kv1_q8, ad.kv1_q8.data(), NS_KV_Q8_BYTES, cudaMemcpyHostToDevice);
            if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMemcpy kv1 q8: ") + cudaGetErrorString(rc); return false; }
            vram += NS_KV_Q8_BYTES + NS_WKV_CHUNK_BYTES;
        } else {
            rc = cudaMalloc((void**)&ns_gpu.kv1_f16, NS_KV_F16_BYTES);
            if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMalloc kv1 f16: ") + cudaGetErrorString(rc); return false; }
            rc = cudaMemcpy(ns_gpu.kv1_f16, ad.kv1_f16.data(), NS_KV_F16_BYTES, cudaMemcpyHostToDevice);
            if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMemcpy kv1 f16: ") + cudaGetErrorString(rc); return false; }
            vram += NS_KV_F16_BYTES;
        }
        rc = cudaMalloc((void**)&ns_gpu.gate1, NS_GATE_BYTES);
        if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMalloc gate1: ") + cudaGetErrorString(rc); return false; }
        rc = cudaMemcpy(ns_gpu.gate1, ad.gate1.data(), NS_GATE_BYTES, cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMemcpy gate1: ") + cudaGetErrorString(rc); return false; }
        vram += NS_GATE_BYTES;
    }
    // stream mask (NEMOSAND_SMASK, v0.1.0 recommendation "0,0,1")
    float smask_host[NS_WIDE_R];
    for (int i = 0; i < NS_WIDE_R; ++i) smask_host[i] = (float)cfg.smask[i];
    rc = cudaMalloc((void**)&ns_gpu.smask, (size_t)NS_WIDE_R * 4);
    if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMalloc smask: ") + cudaGetErrorString(rc); return false; }
    rc = cudaMemcpy(ns_gpu.smask, smask_host, (size_t)NS_WIDE_R * 4, cudaMemcpyHostToDevice);
    if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMemcpy smask: ") + cudaGetErrorString(rc); return false; }
    vram += (uint64_t)NS_WIDE_R * 4;
    // P4-5 firing-rate stats: one 24 B device counter when NEMOSAND_STATS=1
    const char* st_env = std::getenv("NEMOSAND_STATS");
    if (st_env != nullptr && st_env[0] == '1') {
        rc = cudaMalloc((void**)&ns_gpu.stat, 3 * sizeof(unsigned long long));
        if (rc != cudaSuccess) { err = std::string("[nemosand] cudaMalloc stats: ") + cudaGetErrorString(rc); return false; }
        rc = cudaMemset(ns_gpu.stat, 0, 3 * sizeof(unsigned long long));
        if (rc != cudaSuccess) { err = std::string("[nemosand] stats memset: ") + cudaGetErrorString(rc); return false; }
        std::fprintf(stderr, "[nemosand] firing-rate stats enabled (NEMOSAND_STATS=1)\n");
    }
    ns_gpu.slot0 = true;
    ns_gpu.slot1 = ad.slot1_present;
    ns_gpu.vram_fixed = vram;
    ns_gpu.ready = true;
    vram_out = vram;
    std::fprintf(stderr,
                 "[nemosand] adapter uploaded (kv0=%s gate0=f32 slot1=%d, vram=%.1f MiB, "
                 "smask=[%.1f %.1f %.1f])\n",
                 ad.q8 ? "q8_0" : "f16", ad.slot1_present ? 1 : 0,
                 (double)vram / 1048576.0, (double)cfg.smask[0], (double)cfg.smask[1],
                 (double)cfg.smask[2]);
    return true;
}

bool ns_engram_enabled() {
    return ns_gpu.ready;
}

uint64_t ns_gpu_vram_bytes() {
    return ns_gpu.vram_fixed;
}

void ns_inject_layer(int lid, void* st, float* streams) {
    if (!ns_gpu.ready || streams == nullptr || st == nullptr) return;
    const cudaStream_t stream = (cudaStream_t)st;
    const int slot = (lid == NS_ACTIVE_LID0) ? 0 : ((lid == NS_ACTIVE_LID1) ? 1 : -1);
    if (slot < 0) return;
    NsInjectBatch* b = ns_batch_for(streams);
    if (b == nullptr || b->T <= 0) return;
    if (b->all_dead) return;  // every token keep 0: the gemm + kernel would be a no-op
    const int T = b->T;
    if (slot == 1 && !ns_gpu.slot1) return;  // no slot-1 adapter (v0.1.0): slot 1 never injects
    if (slot == 1 && (int)(b->rows1.size() / NS_ROW_DIM) < T) return;
    if (slot == 0 && (int)(b->rows0.size() / NS_ROW_DIM) < T) return;
    // Kernel specialization guard: 256 threads x 12 lanes = NS_WIDE_H and the R = 3 kv row
    // layout (R * H keys + H val).  The engine's wide streams are fixed (ncx_main.cu L196).
    if (NS_WIDE_H != 3072 || NS_WIDE_R != 3 || (NS_WIDE_H % 256) != 0) return;
    if (ns_gpu.cap_t < T) {
        std::string grow_err;
        if (!ns_gpu_grow(T, grow_err)) {
            if (!ns_gpu.err_logged) {
                ns_gpu.err_logged = true;
                std::fprintf(stderr, "%s\n", grow_err.c_str());
            }
            return;
        }
    }
    // 1. H2D the batch (rows f16 + per-token alpha/tau/keep); same stream = ordered.  Slot 1
    //    reads rows1 when a slot-1 adapter exists (v0.1.0: rows1 empty -> slot 1 never runs).
    const uint16_t* rows_src = (slot == 0) ? b->rows0.data() : b->rows1.data();
    cudaMemcpyAsync(ns_gpu.rows, rows_src,
                    (size_t)T * NS_ROW_DIM * 2, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(ns_gpu.alpha, b->alpha0.data(), (size_t)T * 4, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(ns_gpu.tau, b->tau0.data(), (size_t)T * 4, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(ns_gpu.keep, b->keep0.data(), (size_t)T * 4, cudaMemcpyHostToDevice, stream);
    // 2. kv gemm: C[12288, T] f32 = rows f16 @ W^T (note section 4.2 L178).  WKV_Q8 runs 48
    //    dequant+gemm chunk pairs; the C base pointer keeps the ldc 12288 layout.
    cudaError_t rc = cudaSuccess;
    if (slot == 0) {
        if (ns_gpu.kv0_q8 != nullptr) {
            const int row_blocks = NS_KV_ROW_BLOCKS;
            for (int c0 = 0; c0 < NS_KV_ROWS; c0 += NS_WKV_CHUNK_ROWS) {
                const int rows = (NS_KV_ROWS - c0 < NS_WKV_CHUNK_ROWS) ? (NS_KV_ROWS - c0)
                                                                       : NS_WKV_CHUNK_ROWS;
                const int grid = (rows * NS_ROW_DIM + 255) / 256;
                const void* fn = (const void*)k_nemosand_wkv_dequant_q8;
                int row0_arg = c0;
                void* args_dq[kDqArgs] = {(void*)&ns_gpu.kv0_q8, (void*)&ns_gpu.wkv_chunk,
                                          (void*)&row0_arg, (void*)&rows,
                                          (void*)&row_blocks, (void*)&NS_ROW_DIM};
                cudaError_t lrc = cudaLaunchKernel(fn, dim3(grid), dim3(256), args_dq, 0, stream);
                if (lrc != cudaSuccess) { ns_gpu_err("wkv dequant launch", lrc); return; }
                rc = ns_gemm_kv_chunk(stream, T, c0, rows, ns_gpu.wkv_chunk, ns_gpu.rows,
                                      ns_gpu.kvout);
                if (rc != cudaSuccess) { ns_gpu_err("wkv chunk gemm", rc); return; }
            }
        } else {
            rc = ns_gemm_kv(stream, T, ns_gpu.kv0_f16, ns_gpu.rows, ns_gpu.kvout);
            if (rc != cudaSuccess) { ns_gpu_err("kv gemm", rc); return; }
        }
    } else if (ns_gpu.slot1) {
        if (ns_gpu.kv1_q8 != nullptr) {
            // slot-1 Q8 path mirrors slot 0 (future adapters)
            const int row_blocks = NS_KV_ROW_BLOCKS;
            for (int c0 = 0; c0 < NS_KV_ROWS; c0 += NS_WKV_CHUNK_ROWS) {
                const int rows = (NS_KV_ROWS - c0 < NS_WKV_CHUNK_ROWS) ? (NS_KV_ROWS - c0)
                                                                       : NS_WKV_CHUNK_ROWS;
                const int grid = (rows * NS_ROW_DIM + 255) / 256;
                const void* fn = (const void*)k_nemosand_wkv_dequant_q8;
                int row0_arg = c0;
                void* args_dq[kDqArgs] = {(void*)&ns_gpu.kv1_q8, (void*)&ns_gpu.wkv_chunk,
                                          (void*)&row0_arg, (void*)&rows,
                                          (void*)&row_blocks, (void*)&NS_ROW_DIM};
                cudaError_t lrc = cudaLaunchKernel(fn, dim3(grid), dim3(256), args_dq, 0, stream);
                if (lrc != cudaSuccess) { ns_gpu_err("wkv dequant launch", lrc); return; }
                rc = ns_gemm_kv_chunk(stream, T, c0, rows, ns_gpu.wkv_chunk, ns_gpu.rows,
                                      ns_gpu.kvout);
                if (rc != cudaSuccess) { ns_gpu_err("wkv chunk gemm", rc); return; }
            }
        } else {
            rc = ns_gemm_kv(stream, T, ns_gpu.kv1_f16, ns_gpu.rows, ns_gpu.kvout);
            if (rc != cudaSuccess) { ns_gpu_err("kv gemm", rc); return; }
        }
    } else {
        return;  // no slot-1 adapter (v0.1.0): slot 1 never injects
    }
    // 3. k_nemosand_inject: grid = T * R blocks (one per (t, s)), 256 threads.
    const float eps = b->rms_eps;
    const float inv_h = 1.0f / sqrtf((float)NS_WIDE_H);
    const float alpha_sc = b->alpha1;
    const float tau_sc = b->tau1;
    const float smooth = (slot == 0) ? 0.0f : b->smooth1;
    const int gate_vec = (slot == 0) ? 1 : 0;
    const float* gate_p = (slot == 0) ? ns_gpu.gate0 : ns_gpu.gate1;
    const void* fn = (const void*)k_nemosand_inject;
    void* args[kInjArgs] = {(void*)&streams,      (void*)&ns_gpu.kvout,
                            (void*)&gate_p,       (void*)&ns_gpu.alpha,
                            (void*)&ns_gpu.tau,   (void*)&ns_gpu.keep,
                            (void*)&ns_gpu.smask, (void*)&alpha_sc,
                            (void*)&tau_sc,       (void*)&smooth,
                            (void*)&eps,          (void*)&inv_h,
                            (void*)&gate_vec,     (void*)&T,
                            (void*)&NS_WIDE_H,    (void*)&NS_WIDE_R,
                            (void*)&ns_gpu.stat};
    cudaError_t lrc = cudaLaunchKernel(fn, dim3(T * NS_WIDE_R), dim3(256), args, 0, stream);
    if (lrc != cudaSuccess) { ns_gpu_err("inject launch", lrc); }
    // P4-5 firing-rate stats (NEMOSAND_STATS=1): read the [pass, alive, dead] counters back
    // after the launch and log the cumulative gate-pass ratio (measurement-only; the sync
    // stalls the stream on purpose so the log line matches the just-submitted call).
    if (ns_gpu.stat != nullptr && lrc == cudaSuccess) {
        cudaMemcpyAsync(ns_gpu.stat_h, ns_gpu.stat, 3 * sizeof(unsigned long long),
                        cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        ++ns_gpu.stat_calls;
        const double alive_f = (double)ns_gpu.stat_h[1];
        const double rate = (alive_f == 0.0) ? 0.0 : (double)ns_gpu.stat_h[0] / alive_f;
        std::fprintf(stderr,
                     "[nemosand] stats: call=%llu pass=%llu alive=%llu dead=%llu rate=%.6f\n",
                     (unsigned long long)ns_gpu.stat_calls, ns_gpu.stat_h[0],
                     ns_gpu.stat_h[1], ns_gpu.stat_h[2], rate);
    }
}

// ==== P2-6 (card t_23d3f12a): gate 3 cuda_inject_parity (design doc section 3.2 row 3) ====
//
// Spec (hpp P2-6 section + the full output format spec in ncx_nemosand.cpp P2-6):
//   k_nemosand_inject vs the CPU oracle ns_inject_ref_one (ns_inject_math.cuh) on the SAME
//   dequantized f16 rows; PASS when max_err < 1e-5 AND masked_err == 0.0 (bit-exact).
//   P2-FIX (card t_58d004fa): the device pipeline is now bit-identical to the oracle by
//   construction (deterministic kv gemm kernel sharing ns_gemm_acc_step, thread-0
//   sequential sums with the shared ns_mul_rn/ns_add_rn helpers, IEEE 1/sqrtf, and the
//   shared deterministic exp), so the measured residual is expected to be exactly 0.0 on
//   .216; the R-P3 run measured 2.26974487e-04 (cublas accumulation order) before the fix.
//   Inputs: T = 4 tokens x 24 columns x 256 dims, each column a synthetic raw bin row
//   (E4M3 data + E8M0 scale) dequantized by ns_dequant_raw_bin_row and f16-packed with
//   ns_f32_to_f16_rn - so the raw bin manifest path feeds the gate 3 input.  The kv weight
//   and gate weights come from the real adapter (ns_load_adapter via the NEMOSAND_* env)
//   when it loads, else a deterministic LCG fallback; BOTH sides use the same weights, so
//   the parity does not depend on which.  3 configs:
//     A: alpha .80 / tau .05 / keep {1,1,0,1} / smask {0,0,1}  (3 written blocks, the
//        max_err population; 9 masked blocks: smask 8 + keep 0)
//     B: alpha .80 / tau .95 (every stream gate lands below tau on the real adapter: the
//        wide-margin masked case, 12 masked blocks; the LCG fallback writes 2 blocks above
//        tau - measured on .216, and the dot is bit-identical to the oracle after P2-FIX,
//        so no threshold flip is possible in either case)
//     C: alpha 0 (zero-touch: the kernel returns before any write, out == x bit-for-bit)
//   The masked verdict uses the ORACLE's gate (the reference); a threshold flip would show
//   up as masked_err != 0.0 and fail the gate honestly.
//   This function never touches the engine's ns_gpu state: it allocates its own buffers
//   and frees everything before returning (the kv gemm is the deterministic kernel, so no
//   cublas handle exists anymore).
//
// chr62 discipline: no chr(62) character (unsigned division instead of shifts, reversed
// comparisons, cudaLaunchKernel args array instead of the angle-angle-angle launcher).

namespace {

uint32_t ns_tst_lcg(uint32_t& s) {
    s = s * 1662683249u + 1u;   // Numerical Recipes LCG, no shift operator needed
    return s;
}

float ns_tst_f32(uint32_t& s) {
    return (float)(int)(s % 3001u) * (1.0f / 1000.0f) - 1.5f;
}

struct NsTstCfg {
    float alpha[4];
    float tau[4];
    float keep[4];
    float smask[3];
};

void ns_tst_cfgs(NsTstCfg* c) {
    for (int i = 0; i < 4; ++i) {
        c[0].alpha[i] = 0.80f;
        c[0].tau[i] = 0.05f;
        c[1].alpha[i] = 0.80f;
        c[1].tau[i] = 0.95f;
        c[2].alpha[i] = 0.0f;
        c[2].tau[i] = 0.05f;
        c[0].keep[i] = (i == 2) ? 0.0f : 1.0f;
        c[1].keep[i] = c[0].keep[i];
        c[2].keep[i] = c[0].keep[i];
    }
    for (int i = 0; i < 3; ++i) {
        const float v = (i == 2) ? 1.0f : 0.0f;
        c[0].smask[i] = v;
        c[1].smask[i] = v;
        c[2].smask[i] = v;
    }
}

// the oracle's gate value for one (t, s) block - the same math, in the same order, as
// ns_inject_ref_one (so the classifier agrees with the reference bit-for-bit)
float ns_tst_oracle_gate(const float* x, const float* k, const float* w, int H, float eps,
                         float tau, float alpha, float keep, float smask_v) {
    float sx = 0.0f, sk = 0.0f;
    for (int j = 0; j < H; ++j) {
        sx = sx + x[j] * x[j];
        sk = sk + k[j] * k[j];
    }
    const float rx = ns_inject::ns_rsqrt(sx / (float)H + eps);
    const float rk = ns_inject::ns_rsqrt(sk / (float)H + eps);
    float dotsum = 0.0f;
    for (int j = 0; j < H; ++j) {
        dotsum = dotsum + (rx * x[j]) * (rk * k[j]) * w[j];
    }
    const float dot = dotsum * (1.0f / sqrtf((float)H));
    const float g = ns_inject::ns_signed_sqrt_sigmoid(dot);
    const float gtld = ns_inject::ns_sparse_gate_threshold(g, tau, 0.0f);
    return ((gtld * keep) * smask_v) * alpha;
}

}  // namespace

bool ns_selftest_inject_parity(NsSelftestInjectResult& out) {
    out = NsSelftestInjectResult();
    const int T = 4;
    const int R = NS_WIDE_R;
    const int H = NS_WIDE_H;
    const int D = NS_ROW_DIM;
    const int KV = NS_KV_ROWS;
    out.tokens = T;
    out.configs = 3;

    // ---- 0. device sanity ----
    int ndev = 0;
    cudaError_t rc = cudaGetDeviceCount(&ndev);
    if (rc != cudaSuccess || ndev <= 0) {
        out.err = std::string("no CUDA device (rc=") + cudaGetErrorString(rc) + ")";
        return true;  // ran stays false: SKIP
    }

    // ---- 1. synthetic raw bin rows: dequantize + f16 pack (the raw bin path feeds the
    // gate 3 input) ----
    uint32_t lcg = 0x5EED1E5Du;
    std::vector<uint16_t> rows0((size_t)T * (size_t)D, 0);
    std::vector<uint8_t> syn(264);
    std::vector<float> row_f(256);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < 24; ++c) {
            for (int i = 0; i < 256; ++i) {
                uint32_t b = ns_tst_lcg(lcg) % 256u;
                if (b == 0x7Fu || b == 0xFFu) b = 0x7Eu;  // NaN bytes excluded by design
                syn[i] = (uint8_t)b;
            }
            for (int i = 0; i < 8; ++i) {
                syn[256 + i] = (uint8_t)(0x68u + ns_tst_lcg(lcg) % 0x19u);
            }
            ns_dequant_raw_bin_row(syn.data(), row_f.data());
            uint16_t* dst = rows0.data() + (size_t)t * (size_t)D + (size_t)c * 256ull;
            for (int i = 0; i < 256; ++i) {
                dst[i] = ns_inject::ns_f32_to_f16_rn(row_f[i]);
            }
        }
    }

    // ---- 2. kv weight + gate weights: the real adapter when it loads, else LCG ----
    NemosandConfig cfg;
    ns_apply_env(cfg);
    NemosandAdapter ad;
    std::string aerr;
    std::vector<uint16_t> w_h((size_t)KV * (size_t)D, 0);
    std::vector<float> gate_h((size_t)R * (size_t)H, 0.0f);
    bool have_ad = (!cfg.kv_bin.empty() || !cfg.adapter_dir.empty()) &&
                   ns_load_adapter(cfg, ad, aerr);
    if (have_ad) {
        std::memcpy(w_h.data(), ad.kv_f16.data(),
                    (size_t)KV * (size_t)D * sizeof(uint16_t));
        std::memcpy(gate_h.data(), ad.gate.data(), (size_t)R * (size_t)H * sizeof(float));
        out.w_source = "real adapter (kv_f16+gate_f32)";
    } else {
        for (size_t i = 0; i < w_h.size(); ++i) {
            w_h[i] = ns_inject::ns_f32_to_f16_rn(ns_tst_f32(lcg));
        }
        for (size_t i = 0; i < gate_h.size(); ++i) {
            gate_h[i] = ns_tst_f32(lcg) * 0.25f;
        }
        out.w_source = "synthetic LCG (adapter not configured: NEMOSAND_KV_BIN/"
                       "GATE_BIN or NEMOSAND_ADAPTER_DIR)";
    }

    // ---- 3. local device buffers + handle (never the engine ns_gpu state) ----
    uint16_t* w_dev = nullptr;
    uint16_t* rows_dev = nullptr;
    float* kv_dev = nullptr;
    float* gate_dev = nullptr;
    float* streams_dev = nullptr;
    float* alpha_dev = nullptr;
    float* tau_dev = nullptr;
    float* keep_dev = nullptr;
    float* smask_dev = nullptr;
    size_t streams_bytes = (size_t)T * (size_t)R * (size_t)H * sizeof(float);
    std::vector<float> x_ref((size_t)T * (size_t)R * (size_t)H);
    std::vector<float> ref_out((size_t)T * (size_t)R * (size_t)H);
    std::vector<float> ker_out((size_t)T * (size_t)R * (size_t)H);
    std::vector<float> kv_ref((size_t)T * (size_t)KV);
    const char* fail = nullptr;
    for (int step = 0; step == 0; ++step) {  // one sequential setup block
        rc = cudaMalloc((void**)&w_dev, (size_t)KV * (size_t)D * sizeof(uint16_t));
        if (rc != cudaSuccess) { fail = "cudaMalloc w"; break; }
        rc = cudaMalloc((void**)&rows_dev, (size_t)T * (size_t)D * sizeof(uint16_t));
        if (rc != cudaSuccess) { fail = "cudaMalloc rows"; break; }
        rc = cudaMalloc((void**)&kv_dev, (size_t)KV * (size_t)T * sizeof(float));
        if (rc != cudaSuccess) { fail = "cudaMalloc kv"; break; }
        rc = cudaMalloc((void**)&gate_dev, (size_t)R * (size_t)H * sizeof(float));
        if (rc != cudaSuccess) { fail = "cudaMalloc gate"; break; }
        rc = cudaMalloc((void**)&streams_dev, streams_bytes);
        if (rc != cudaSuccess) { fail = "cudaMalloc streams"; break; }
        rc = cudaMalloc((void**)&alpha_dev, (size_t)T * sizeof(float));
        if (rc != cudaSuccess) { fail = "cudaMalloc alpha"; break; }
        rc = cudaMalloc((void**)&tau_dev, (size_t)T * sizeof(float));
        if (rc != cudaSuccess) { fail = "cudaMalloc tau"; break; }
        rc = cudaMalloc((void**)&keep_dev, (size_t)T * sizeof(float));
        if (rc != cudaSuccess) { fail = "cudaMalloc keep"; break; }
        rc = cudaMalloc((void**)&smask_dev, (size_t)R * sizeof(float));
        if (rc != cudaSuccess) { fail = "cudaMalloc smask"; break; }
        rc = cudaMemcpy(w_dev, w_h.data(), (size_t)KV * (size_t)D * sizeof(uint16_t),
                        cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) { fail = "memcpy w"; break; }
        rc = cudaMemcpy(rows_dev, rows0.data(), (size_t)T * (size_t)D * sizeof(uint16_t),
                        cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) { fail = "memcpy rows"; break; }
        rc = cudaMemcpy(gate_dev, gate_h.data(), (size_t)R * (size_t)H * sizeof(float),
                        cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) { fail = "memcpy gate"; break; }
        const cudaError_t grc = ns_gemm_kv((cudaStream_t)0, T, w_dev, rows_dev, kv_dev);
        if (grc != cudaSuccess) { fail = "kv gemm launch"; break; }
        rc = cudaDeviceSynchronize();
        if (rc != cudaSuccess) { fail = "gemm sync"; break; }
    }
    if (fail != nullptr) {
        out.err = std::string("selftest CUDA setup: ") + fail + " (" +
                  cudaGetErrorString(rc) + ")";
        cudaFree(w_dev);
        cudaFree(rows_dev);
        cudaFree(kv_dev);
        cudaFree(gate_dev);
        cudaFree(streams_dev);
        cudaFree(alpha_dev);
        cudaFree(tau_dev);
        cudaFree(keep_dev);
        cudaFree(smask_dev);
        return true;  // ran stays false: SKIP with the reason
    }

    // ---- 4. host oracle: kv via the sequential gemm reference, then one inject per
    // (t, s) per config ----
    for (int t = 0; t < T; ++t) {
        ns_inject::ns_ref_gemm_row(w_h.data(), D, rows0.data() + (size_t)t * (size_t)D, D, KV,
                        kv_ref.data() + (size_t)t * (size_t)KV);
    }

    NsTstCfg cfgs[3];
    ns_tst_cfgs(cfgs);
    const float eps = NS_INJECT_EPS;
    const float inv_h = 1.0f / sqrtf((float)H);
    int written = 0;
    double max_err = 0.0;
    double masked_err = 0.0;
    bool ran_ok = true;
    std::string run_err;
    const int kInj = 17;
    for (int ci = 0; ci < 3 && ran_ok; ++ci) {
        const NsTstCfg& cf = cfgs[ci];
        // pristine stream values x (the oracle input AND the kernel input)
        for (int i = 0; i < (int)x_ref.size(); ++i) x_ref[i] = ns_tst_f32(lcg);
        // oracle
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < R; ++s) {
                const float* x = x_ref.data() + (size_t)(t * R + s) * (size_t)H;
                const float* kk = kv_ref.data() + (size_t)t * (size_t)KV +
                                  (size_t)s * (size_t)H;
                const float* vv = kv_ref.data() + (size_t)t * (size_t)KV +
                                  (size_t)R * (size_t)H;
                const float* w = gate_h.data() + (size_t)s * (size_t)H;
                float* o = ref_out.data() + (size_t)(t * R + s) * (size_t)H;
                ns_inject::ns_inject_ref_one(x, kk, vv, w, H, cf.tau[t], cf.alpha[t], cf.keep[t],
                                  cf.smask[s], 0.0f, eps, o);
            }
        }
        // kernel (same stream 0, ordered after the gemm)
        rc = cudaMemcpy(streams_dev, x_ref.data(), streams_bytes, cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) { ran_ok = false; run_err = "memcpy streams"; break; }
        rc = cudaMemcpy(alpha_dev, cf.alpha, (size_t)T * sizeof(float),
                        cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) { ran_ok = false; run_err = "memcpy alpha"; break; }
        rc = cudaMemcpy(tau_dev, cf.tau, (size_t)T * sizeof(float), cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) { ran_ok = false; run_err = "memcpy tau"; break; }
        rc = cudaMemcpy(keep_dev, cf.keep, (size_t)T * sizeof(float),
                        cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) { ran_ok = false; run_err = "memcpy keep"; break; }
        rc = cudaMemcpy(smask_dev, cf.smask, (size_t)R * sizeof(float),
                        cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) { ran_ok = false; run_err = "memcpy smask"; break; }
        float alpha_sc = 0.0f;   // ignored: gate_vec = 1 uses the per-token vectors
        float tau_sc = 0.0f;
        float smooth = 0.0f;     // v0.1.0 rectification temperature is 0
        int gate_vec = 1;
        unsigned long long* st_null = nullptr;  // P4-5 stats pointer: selftest counts nothing
        const void* fn = (const void*)k_nemosand_inject;
        void* args[kInj] = {(void*)&streams_dev, (void*)&kv_dev,     (void*)&gate_dev,
                            (void*)&alpha_dev,   (void*)&tau_dev,    (void*)&keep_dev,
                            (void*)&smask_dev,   (void*)&alpha_sc,   (void*)&tau_sc,
                            (void*)&smooth,      (void*)&eps,        (void*)&inv_h,
                            (void*)&gate_vec,    (void*)&T,          (void*)&H,
                            (void*)&R,           (void*)&st_null};
        rc = cudaLaunchKernel(fn, dim3(T * R), dim3(256), args, 0, (cudaStream_t)0);
        if (rc != cudaSuccess) { ran_ok = false; run_err = "inject launch"; break; }
        rc = cudaDeviceSynchronize();
        if (rc != cudaSuccess) { ran_ok = false; run_err = "inject sync"; break; }
        rc = cudaMemcpy(ker_out.data(), streams_dev, streams_bytes, cudaMemcpyDeviceToHost);
        if (rc != cudaSuccess) { ran_ok = false; run_err = "d2h streams"; break; }
        // compare
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < R; ++s) {
                const size_t off = (size_t)(t * R + s) * (size_t)H;
                const float gate = ns_tst_oracle_gate(
                    x_ref.data() + off, kv_ref.data() + (size_t)t * (size_t)KV +
                    (size_t)s * (size_t)H, gate_h.data() + (size_t)s * (size_t)H,
                    H, eps, cf.tau[t], cf.alpha[t], cf.keep[t], cf.smask[s]);
                if (gate == 0.0f) {
                    // masked: the kernel must have left the stream bit-identical
                    for (int j = 0; j < H; ++j) {
                        const double d = std::fabs((double)ker_out[off + j] -
                                                   (double)ref_out[off + j]);
                        if (masked_err < d) masked_err = d;
                    }
                } else {
                    ++written;
                    for (int j = 0; j < H; ++j) {
                        const double d = std::fabs((double)ker_out[off + j] -
                                                   (double)ref_out[off + j]);
                        if (max_err < d) max_err = d;
                    }
                }
            }
        }
    }
    out.written_blocks = written;
    out.max_err = max_err;
    out.masked_err = masked_err;
    out.ran = ran_ok;
    if (!ran_ok) {
        out.err = "selftest inject run: " + run_err + " (" + cudaGetErrorString(rc) + ")";
    }
    cudaFree(w_dev);
    cudaFree(rows_dev);
    cudaFree(kv_dev);
    cudaFree(gate_dev);
    cudaFree(streams_dev);
    cudaFree(alpha_dev);
    cudaFree(tau_dev);
    cudaFree(keep_dev);
    cudaFree(smask_dev);
    return true;
}

}  // namespace ncx
