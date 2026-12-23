// ns_inject_math.cuh - Shared float math of the M4-Sparse CUDA inject (P2-4, card t_5d0a4649).
//
// One header, two compilers.  The CUDA kernel (k_nemosand_inject, ncx_nemosand.cu) and the CPU
// reference / selftest harness (g++ on the no-CUDA box) include this very file: the macro NS_HD
// expands to "__host__ __device__" under nvcc and to nothing under g++, so the same function
// bodies serve as the kernel's inner math AND as the oracle the selftest compares against.
//
// Sources of truth (design doc section 1.2(b), note section 4.2 item 5):
//   - gating.py L9-20   engram_signed_sqrt_gate : sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))
//   - gating.py L29-54  apply_sparse_gate_threshold : clamp(g - tau, 0, 1) / rectified smooth
//   - gating.py L91     out.append(g * keep * sm * alpha)  (left-associative combine order)
//   - patch diff L1344-1346 (ggml graph): abs/sqrt clamp, sign via step, sigmoid
//   - patch diff L1351-1370: threshold branch, then smask, keep, alpha multipliers
//   - patch diff L59-60: NC_RECT_SCALE = 1.03019738f / NC_RECT_BIAS = -0.03019738f (M5-KL only)
//
// Bit-exactness contracts carried here (design doc sections 1.3/3.3/3.4):
//   1. The "gate is not above tau" branch returns EXACTLY 0.0f - a float comparison branch,
//      never a rounded expression.  That is what makes masked_err == 0.0 possible at all.
//   2. dot == 0.0f and dot == -0.0f behave like gating.py L16 (-mag only when dot < 0.0f), NOT
//      like copysignf: copysignf(mag, -0.0f) gives -mag while gating.py gives +mag (the
//      half-open sigmoid(1e-3) ~= 0.50025 path).  Never replace the branch with copysignf.
//   3. Masking happens POST-sigmoid; the w_gate weights are never zeroed (gating.py L12-13).
//   4. The combined gate multiplies in the gating.py L91 order: ((g * keep) * sm) * alpha.
//      (The ggml patch multiplies smask first; the design doc section 1.2(b) row fixes the
//      Python order for the CUDA side, and the three factors are scalars.)
//   5. The stream add uses the ggml mul-then-add two-rounding order (x + (v * gate)), NOT a
//      fused multiply-add (fmaf would differ by one rounding from the patch reference).
//
// IEEE conversion helpers: ns_fp16_to_f32 is bit-identical to nc_gguf.hpp nc_dq::fp16_to_f32
// (L176-198) and to CUDA __half2float; ns_f32_to_f16_rn is round-to-nearest-even, bit-identical
// to ggml_fp32_to_fp16 and to numpy's float32-to-float16 cast (verified exhaustively on edge
// values by p24/p24_test.cpp).
//
// chr62 discipline (card body, P2-3 precedent): this file contains no chr(62) character.  The
// right-shift, ">= / ->" spellings are written as unsigned division, reversed "<=" comparisons
// and explicit loads.  Left-shifts are allowed and used for bit packing.
#pragma once

#if defined(__CUDACC__)
#define NS_HD __host__ __device__
#else
#define NS_HD
#endif

#include <cmath>
#include <cstdint>
#include <cstring>

namespace ncx {
namespace ns_inject {

// patch diff L59-60 literals (design doc section 1.2(b) row: BE - the patch literals are
// adopted; gating.py L23-26 computes the same values in double and 1.03019738f is the same
// f32 rounding).  Used only when smooth_temp is above 0 (M5-KL adapters, v0.1.0 has none).
static constexpr float NS_RECT_SCALE = 1.03019738f;
static constexpr float NS_RECT_BIAS = -0.03019738f;
static constexpr float NS_GATE_CLAMP_EPS = 1e-6f;  // gating.py L9 clamp_eps

// IEEE half to f32.  Bit-identical to nc_dq::fp16_to_f32 (nc_gguf.hpp L176-198): the two right
// shifts of the reference are written as unsigned division by 1024 (2^10) so the file stays
// chr62-free; division by a power of two on an unsigned value equals the logical shift
// bit-for-bit (P2-3 convention).
NS_HD inline float ns_fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h / 1024u) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            // subnormal half: renormalize (same loop as the nc_gguf.hpp reference)
            uint32_t mm = m;
            int shift = -14;
            while ((mm & 0x0400u) == 0u) { mm <<= 1; --shift; }
            mm &= 0x03FFu;
            u = s | ((uint32_t)(shift + 127) << 23) | (mm << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// f32 to IEEE half, round-to-nearest-even (RTNE).
//  - normal half range (f32 exponent 113..142, i.e. values in [2^-14, 65504]): the classic bias
//    trick rounds at bit 13 of the f32 word - add (2^12 - 1) + the bit-13 lsb, then the half
//    mantissa is bits 13..22 and the exponent is bits 23..30 minus 112; a carry out of bit 23
//    lands the exponent at 143, which is the correct RTNE overflow to infinity.
//  - tiny f32 subnormals / values below 2^-14 (exponent below 113): f64 path, scale by 2^24 and
//    round half-even to the half-subnormal mantissa grid.
//  - NaN maps to the canonical quiet half NaN 0x7E00 (sign preserved), infinity to 0x7C00.
NS_HD inline uint16_t ns_f32_to_f16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sg = (u / 2147483648u) * 32768u;      // bit31 -> bit15
    const uint32_t rest = u % 2147483648u;               // abs bits
    const uint32_t e32 = (rest / 8388608u) % 256u;       // rest / 2^23, 8 exponent bits
    const uint32_t m32 = rest % 8388608u;                // 23 mantissa bits
    if (e32 == 255u) {
        return (uint16_t)(sg + (m32 != 0u ? 32256u : 31744u));  // NaN 0x7E00 / inf 0x7C00
    }
    if (e32 < 113u) {
        // half-subnormal grid: |value| * 2^24, round half-even to an integer
        const double mag_d = (f < 0.0f) ? -(double)f : (double)f;
        const double scaled = mag_d * 16777216.0;
        uint32_t m10 = 0;
        if (0.5 <= scaled) {
            const double fl = ::floor(scaled);
            const double diff = scaled - fl;
            if (0.5 < diff || (diff == 0.5 && (::fmod(fl, 2.0) != 0.0))) {
                m10 = (uint32_t)(fl + 1.0);
            } else {
                m10 = (uint32_t)fl;
            }
        }
        return (uint16_t)(sg + m10);
    }
    const uint32_t full = rest + 4095u + ((rest / 8192u) % 2u);  // RTNE at bit 13
    const uint32_t e16 = (full / 8388608u) % 256u;
    if (143u <= e16) {
        return (uint16_t)(sg + 31744u);  // rounded past the half maximum -> infinity
    }
    const uint32_t m10 = (full / 8192u) % 1024u;
    return (uint16_t)(sg + (e16 - 112u) * 1024u + m10);
}

// rsqrt wrapper: the device maps to the CUDA intrinsic rsqrtf (approximate, part of the
// cuda_inject_parity max_err budget); the host maps to the IEEE-correct reciprocal sqrt, which
// is what the selftest oracle uses.
NS_HD inline float ns_rsqrt(float v) {
#if defined(__CUDACC__)
    return rsqrtf(v);
#else
    return 1.0f / sqrtf(v);
#endif
}

// gating.py L9-20 engram_signed_sqrt_gate (see contract 2 above for the -0.0f branch).
NS_HD inline float ns_signed_sqrt_sigmoid(float dot) {
    const float mag = sqrtf(fmaxf(fabsf(dot), NS_GATE_CLAMP_EPS));
    const float signedv = (dot < 0.0f) ? -mag : mag;
    if (0.0f <= signedv) {
        return 1.0f / (1.0f + expf(-signedv));
    }
    const float ez = expf(signedv);
    return ez / (1.0f + ez);
}

// gating.py L29-54 apply_sparse_gate_threshold.  Precondition (checked by the env loader):
// tau is at least 0.0f, smooth_temp is at least 0.0f.  BE contract 1: the branch that returns
// exactly 0.0f stays a float comparison branch.
NS_HD inline float ns_sparse_gate_threshold(float gate, float tau, float smooth_temp) {
    if (0.0f < smooth_temp) {
        const float z = (gate - tau) / smooth_temp;
        const float sig = (0.0f <= z) ? (1.0f / (1.0f + expf(-z))) : (expf(z) / (1.0f + expf(z)));
        float ind = NS_RECT_SCALE * sig + NS_RECT_BIAS;
        if (ind <= 0.0f) return 0.0f;
        if (1.0f < ind) ind = 1.0f;
        const float val = gate * ind;
        if (val <= 0.0f) return 0.0f;
        if (1.0f <= val) return 1.0f;
        return val;
    }
    const float val = gate - tau;
    if (val <= 0.0f) return 0.0f;
    if (1.0f <= val) return 1.0f;
    return val;
}

// ---- CPU reference oracle (design doc section 3.2 row 3: cuda_inject_parity compares
// k_nemosand_inject against this host implementation on the same dequantized f16 rows) ----

// One (token, stream) inject, f32, strictly sequential j = 0..H-1 accumulation.  The kernel
// differs only in its parallel reduction structure (the max_err < 1e-5 budget) and in the
// device rsqrtf/expf (same budget); the exact-zero branches are identical float comparisons.
//
//   x      : the stream values (H f32, d_streams[t][s])
//   k      : this stream's key block (H f32, the kv gemm output slice s*H)
//   v      : the token's val block (H f32, the kv gemm output slice R*H)
//   w      : this stream's gate weights (H f32, gate_f32 row s)
//   out    : the post-inject stream values (H f32)
NS_HD inline void ns_inject_ref_one(const float* x, const float* k, const float* v,
                                    const float* w, int H, float tau, float alpha, float keep,
                                    float smask, float smooth, float eps, float* out) {
    float sx = 0.0f, sk = 0.0f;
    for (int j = 0; j < H; ++j) {
        sx = sx + x[j] * x[j];
        sk = sk + k[j] * k[j];
    }
    const float rx = ns_rsqrt(sx / (float)H + eps);
    const float rk = ns_rsqrt(sk / (float)H + eps);
    float dotsum = 0.0f;
    for (int j = 0; j < H; ++j) {
        const float px = rx * x[j];
        const float pk = rk * k[j];
        dotsum = dotsum + px * pk * w[j];
    }
    const float inv_h = 1.0f / sqrtf((float)H);
    const float dot = dotsum * inv_h;
    for (int j = 0; j < H; ++j) out[j] = x[j];
    if (alpha == 0.0f || keep == 0.0f) return;  // exact zero-touch: out == x bit-for-bit
    const float g = ns_signed_sqrt_sigmoid(dot);
    const float gtld = ns_sparse_gate_threshold(g, tau, smooth);
    const float gate = ((gtld * keep) * smask) * alpha;
    if (gate == 0.0f) return;                   // masked stream: exactly zero contribution
    for (int j = 0; j < H; ++j) {
        const float p = v[j] * gate;            // mul first, then add (contract 5)
        out[j] = x[j] + p;
    }
}

// Reference kv gemm for the oracle: one token row (f16) against the weight rows (f16),
// strictly sequential d = 0..D-1 f32 accumulation, out[r] written per output row r.
NS_HD inline void ns_ref_gemm_row(const uint16_t* w_f16, int w_stride, const uint16_t* row,
                                  int D, int n_out, float* out) {
    for (int r = 0; r < n_out; ++r) {
        const uint16_t* wrow = w_f16 + (size_t)r * (size_t)w_stride;
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) {
            acc = acc + ns_fp16_to_f32(wrow[d]) * ns_fp16_to_f32(row[d]);
        }
        out[r] = acc;
    }
}

}  // namespace ns_inject
}  // namespace ncx
