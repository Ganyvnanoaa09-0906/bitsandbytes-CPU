#include "cpu_ops.h"
#include "cpu_features.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

// HAS_OPENMP comes from CMake; _OPENMP is defined by the compiler itself when
// -fopenmp (gcc/clang) or /openmp[:llvm] (MSVC) is on the command line. Honoring
// both keeps standalone compiles (bench/tests) multithreaded without -DHAS_OPENMP.
#if defined(HAS_OPENMP) || defined(_OPENMP)
#include <omp.h>
#define BNB_OMP_PARALLEL_FOR _Pragma("omp parallel for")
#else
#define BNB_OMP_PARALLEL_FOR
#endif


// ─────────────────────────────────────────────────────────────────────────

namespace {

constexpr int kCodebookSize = 256;

// 2026-09-22 删除：lookup_code_index 是死代码。
// 它是最早的二分查找版码表查询，后来被 build_quantize_lut + 65536 项 LUT
// （见 avx2_quant_tree_8 / build_opt_quant_lut）完全替代，已无任何调用点
// （外部 review 指出；实测全文件只出现它自己的定义一次）。
// 留着会让读者以为还有谁在用，故删除。

} // namespace

#if defined(_M_ARM64) || defined(__aarch64__)
#include <arm_neon.h>

// ARM NEON NF4 lookup table (16 float values indexed by 4-bit code)
static inline void neon_nf4_lut(float32x4_t lut[4]) {
    // Indices 0-15 map to NF4 dequantized values
    // Order: index 0 = -1.0, index 1 = -0.6962, ..., index 7 = 0.0, ..., index 15 = 1.0
    static const float nf4_values[16] = {
        -1.0f,
        -0.6961928009986877f,
        -0.5250730514526367f,
        -0.39491748809814453f,
        -0.28444138169288635f,
        -0.18477343022823334f,
        -0.09105003625154495f,
        0.0f,
        0.07958029955625534f,
        0.16093020141124725f,
        0.24611230194568634f,
        0.33791524171829224f,
        0.44070982933044434f,
        0.5626170039176941f,
        0.7229568362236023f,
        1.0f
    };
    lut[0] = vld1q_f32(nf4_values);
    lut[1] = vld1q_f32(nf4_values + 4);
    lut[2] = vld1q_f32(nf4_values + 8);
    lut[3] = vld1q_f32(nf4_values + 12);
}

// ARM NEON FP4 lookup table
static inline void neon_fp4_lut(float32x4_t lut[4]) {
    static const float fp4_values[16] = {
        0.0f, 5.208333333e-03f,  0.66666667f,  1.0f,  0.33333333f,  0.5f,  0.16666667f,  0.25f,
        0.0f, -5.208333333e-03f, -0.66666667f, -1.0f, -0.33333333f, -0.5f, -0.16666667f, -0.25f
    };
    lut[0] = vld1q_f32(fp4_values);
    lut[1] = vld1q_f32(fp4_values + 4);
    lut[2] = vld1q_f32(fp4_values + 8);
    lut[3] = vld1q_f32(fp4_values + 12);
}

// Efficient NEON float LUT lookup using indexed lane extraction
// The LUT has 16 float entries stored as a flat array for direct indexing
static inline float neon_lut_lookup_flat(const float* flat_lut, uint8_t idx) { return flat_lut[idx]; }

// Vectorized 4-bit dequantization: process 8 packed bytes = 16 output values
// Each byte contains two 4-bit values: high nibble first, low nibble second
static inline void
    neon_dequant_4bit_16values(const uint8_t* packed, float scale, const float32x4_t lut[4], float* out) {
    // Load 8 bytes = 16 x 4-bit values
    uint8x8_t raw = vld1_u8(packed);

    // Extract high and low nibbles
    uint8x8_t mask4 = vdup_n_u8(0x0F);
    uint8x8_t lo_nibbles = vand_u8(raw, mask4); // low nibble (second value)
    uint8x8_t hi_nibbles = vshr_n_u8(raw, 4);   // high nibble (first value)

    // Interleave hi/lo into 16-element index array for output ordering
    // output[2*i] = hi_nibble[i], output[2*i+1] = lo_nibble[i]
    uint8x8x2_t interleaved = vzip_u8(hi_nibbles, lo_nibbles);
    // interleaved.val[0] has elements 0-7, interleaved.val[1] has elements 8-15
    uint8x16_t indices = vcombine_u8(interleaved.val[0], interleaved.val[1]);

    // Reinterpret float LUT as 64-byte table for vqtbl4q_u8 lookup.
    // Each 4-bit index i maps to bytes [i*4 .. i*4+3] in the table.
    uint8x16x4_t lut_bytes = {
        vreinterpretq_u8_f32(lut[0]), vreinterpretq_u8_f32(lut[1]), vreinterpretq_u8_f32(lut[2]),
        vreinterpretq_u8_f32(lut[3])
    };
    // Multiply each index by 4 to get byte offset (max 15*4=60 < 64, safe)
    uint8x16_t base = vshlq_n_u8(indices, 2);
    // Expand each base offset to 4 consecutive bytes via zip
    const uint8x16_t off = vreinterpretq_u8_u32(vdupq_n_u32(0x03020100));
    uint8x8_t lo = vget_low_u8(base), hi = vget_high_u8(base);
    uint8x8x2_t z0 = vzip_u8(lo, lo);
    uint8x8x2_t z1 = vzip_u8(hi, hi);
    uint8x8x2_t zlo = vzip_u8(z0.val[0], z0.val[0]);
    uint8x8x2_t zhi = vzip_u8(z0.val[1], z0.val[1]);
    uint8x8x2_t zlo2 = vzip_u8(z1.val[0], z1.val[0]);
    uint8x8x2_t zhi2 = vzip_u8(z1.val[1], z1.val[1]);
    float32x4_t vscale = vdupq_n_f32(scale);
    float32x4_t v0 = vreinterpretq_f32_u8(vqtbl4q_u8(lut_bytes, vaddq_u8(vcombine_u8(zlo.val[0], zlo.val[1]), off)));
    float32x4_t v1 = vreinterpretq_f32_u8(vqtbl4q_u8(lut_bytes, vaddq_u8(vcombine_u8(zhi.val[0], zhi.val[1]), off)));
    float32x4_t v2 = vreinterpretq_f32_u8(vqtbl4q_u8(lut_bytes, vaddq_u8(vcombine_u8(zlo2.val[0], zlo2.val[1]), off)));
    float32x4_t v3 = vreinterpretq_f32_u8(vqtbl4q_u8(lut_bytes, vaddq_u8(vcombine_u8(zhi2.val[0], zhi2.val[1]), off)));

    vst1q_f32(out, vmulq_f32(v0, vscale));
    vst1q_f32(out + 4, vmulq_f32(v1, vscale));
    vst1q_f32(out + 8, vmulq_f32(v2, vscale));
    vst1q_f32(out + 12, vmulq_f32(v3, vscale));
}

// NEON-optimized BF16 to float conversion (4 values at a time)
static inline float32x4_t neon_bf16x4_to_f32(const bf16_t* src) {
    // BF16 is upper 16 bits of float32, so shift left by 16
    uint16x4_t raw = vld1_u16(reinterpret_cast<const uint16_t*>(src));
    uint32x4_t wide = vshll_n_u16(raw, 16);
    return vreinterpretq_f32_u32(wide);
}

// NEON-optimized float to BF16 conversion (4 values at a time, with rounding)
static inline void neon_f32_to_bf16x4(const float32x4_t src, bf16_t* dst) {
    const uint32x4_t bits = vreinterpretq_u32_f32(src);
    // Round to nearest even: add 0x7FFF + ((bits >> 16) & 1), keep the upper 16 bits.
    const uint32x4_t lsb = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1));
    const uint32x4_t rounding = vaddq_u32(vdupq_n_u32(0x7FFF), lsb);
    // vaddhn instead of vaddq + vshrn: MSVC ARM64 (14.51+) fuses a vaddq_u32 on the reinterpreted
    // result of a preceding vmulq_f32 into an integer MLA, see google/XNNPACK#11368.
    const uint16x4_t result = vaddhn_u32(bits, rounding);
    vst1_u16(reinterpret_cast<uint16_t*>(dst), result);
}

// NEON-optimized float to FP16 conversion (4 values at a time)
static inline void neon_f32_to_fp16x4(const float32x4_t src, fp16_t* dst) {
    // ARM64 has native FP16 conversion
    float16x4_t half = vcvt_f16_f32(src);
    vst1_u16(reinterpret_cast<uint16_t*>(dst), vreinterpret_u16_f16(half));
}

// NEON-optimized FP16 to float conversion (4 values at a time)
static inline float32x4_t neon_fp16x4_to_f32(const fp16_t* src) {
    uint16x4_t raw = vld1_u16(reinterpret_cast<const uint16_t*>(src));
    return vcvt_f32_f16(vreinterpret_f16_u16(raw));
}

// NEON-optimized absmax computation for a block of float32, bf16, or fp16.
template <typename T> static inline float neon_absmax(const T* data, long long n) {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    long long i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t v0, v1, v2, v3;
        if constexpr (std::is_same<T, float>::value) {
            const float* p = reinterpret_cast<const float*>(data + i);
            v0 = vld1q_f32(p);
            v1 = vld1q_f32(p + 4);
            v2 = vld1q_f32(p + 8);
            v3 = vld1q_f32(p + 12);
        } else if constexpr (std::is_same<T, bf16_t>::value) {
            v0 = neon_bf16x4_to_f32(data + i);
            v1 = neon_bf16x4_to_f32(data + i + 4);
            v2 = neon_bf16x4_to_f32(data + i + 8);
            v3 = neon_bf16x4_to_f32(data + i + 12);
        } else {
            v0 = neon_fp16x4_to_f32(data + i);
            v1 = neon_fp16x4_to_f32(data + i + 4);
            v2 = neon_fp16x4_to_f32(data + i + 8);
            v3 = neon_fp16x4_to_f32(data + i + 12);
        }
        vmax = vmaxq_f32(
            vmax, vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)), vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)))
        );
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t v;
        if constexpr (std::is_same<T, float>::value)
            v = vld1q_f32(reinterpret_cast<const float*>(data + i));
        else if constexpr (std::is_same<T, bf16_t>::value)
            v = neon_bf16x4_to_f32(data + i);
        else
            v = neon_fp16x4_to_f32(data + i);
        vmax = vmaxq_f32(vmax, vabsq_f32(v));
    }
    float result = vmaxvq_f32(vmax);
    for (; i < n; ++i) {
        float val;
        if constexpr (std::is_same<T, float>::value)
            val = data[i];
        else if constexpr (std::is_same<T, bf16_t>::value)
            val = bf16_to_float(data[i].v);
        else
            val = fp16_to_float(data[i].v);
        result = std::max(result, std::fabs(val));
    }
    return result;
}

// NEON-optimized norm_to_lut_index for 4 float values at a time
// Maps [-1, 1] → [0, 65535]
static inline uint16x4_t neon_norm_to_lut_index_x4(float32x4_t vals) {
    // clamp to [-1, 1]
    vals = vmaxq_f32(vals, vdupq_n_f32(-1.0f));
    vals = vminq_f32(vals, vdupq_n_f32(1.0f));
    // (val + 1.0) * 0.5 * 65535 + 0.5
    float32x4_t result = vmlaq_f32(vdupq_n_f32(0.5f), vaddq_f32(vals, vdupq_n_f32(1.0f)), vdupq_n_f32(0.5f * 65535.0f));
    uint32x4_t u32 = vcvtq_u32_f32(result);
    return vmovn_u32(u32);
}

#endif // _M_ARM64 || __aarch64__

#if defined(__AVX512F__)

inline __m256i cvt_fp32_to_fp16(const __m512 src) {
    return _mm512_cvtps_ph(src, (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

inline __m256i cvt_fp32_to_bf16(const __m512 src) {
#if defined(__AVX512BF16__)
    if (has_avx512bf16()) {
        return reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(src));
    }
#endif
    __m512i value = _mm512_castps_si512(src);
    __m512i nan = _mm512_set1_epi32(0xffff);
    auto mask_value = _mm512_cmp_ps_mask(src, src, _CMP_ORD_Q);
    __m512i ones = _mm512_set1_epi32(0x1);
    __m512i vec_bias = _mm512_set1_epi32(0x7fff);
    // uint32_t lsb = (input >> 16) & 1;
    auto t_value = _mm512_and_si512(_mm512_srli_epi32(value, 16), ones);
    // uint32_t rounding_bias = 0x7fff + lsb;
    t_value = _mm512_add_epi32(t_value, vec_bias);
    // input += rounding_bias;
    t_value = _mm512_add_epi32(t_value, value);
    // input = input >> 16;
    t_value = _mm512_srli_epi32(t_value, 16);
    // Check NaN before converting back to bf16
    t_value = _mm512_mask_blend_epi32(mask_value, nan, t_value);
    return _mm512_cvtusepi32_epi16(t_value);
}

static inline __m512 set_nf4_lut() {
    return _mm512_set_ps(
        1.0f, 0.7229568362236023, 0.5626170039176941, 0.44070982933044434, 0.33791524171829224, 0.24611230194568634,
        0.16093020141124725, 0.07958029955625534, 0.0f, -0.09105003625154495, -0.18477343022823334,
        -0.28444138169288635, -0.39491748809814453, -0.5250730514526367, -0.6961928009986877, -1.0f
    );
}

static inline __m512 set_fp4_lut() {
    return _mm512_set_ps(
        -0.2500f, -0.16666667f, -0.5000f, -0.33333333f, -1.0000f, -0.66666667f, -5.208333333e-03f, 0.0000f, 0.2500f,
        0.16666667f, 0.5000f, 0.33333333f, 1.0000f, 0.66666667f, 5.208333333e-03f, 0.0000f
    );
}
#endif

static constexpr float fp4_lut[16] = {
    0.0f,  0.005208333333f,  0.66666667f,  1.0f,  0.33333333f,  0.5f,  0.16666667f,  0.25f,
    -0.0f, -0.005208333333f, -0.66666667f, -1.0f, -0.33333333f, -0.5f, -0.16666667f, -0.25f,
};
static constexpr float nf4_lut[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
    0.0f,
    0.07958029955625534f,
    0.16093020141124725f,
    0.24611230194568634f,
    0.33791524171829224f,
    0.44070982933044434f,
    0.5626170039176941f,
    0.7229568362236023f,
    1.0f,
};

// ============================================================================
// AVX2 kernels (runtime-dispatched via CPUID).
//
// These close the gap between the scalar fallback and the AVX512/NEON paths:
// every AVX2-only CPU (e.g. i5-10400 / R5-4500U class, no AVX512) previously
// ran plain scalar loops for 4-bit dequantization and had no 4-bit
// quantization / int8 vector quantization at all. The kernels below are
// direct ports of the CUDA kernels in kernels.cu:
//   - avx2_dequant_4bit        <- kDequantizeBlockwise (DATA_TYPE > 0 path)
//   - avx2_quant_tree_8        <- dQuantizeNF4 / dQuantizeFP4 decision trees
//   - avx2_quantize_4bit       <- kQuantizeBlockwiseSmall (FP4/NF4 path)
//   - avx2_quantize_8bit_block <- kQuantizeBlockwise (General8bit path, LUT)
//   - avx2_int8_vector_quant   <- kInt8VectorQuant
// Tie-breaking follows the CUDA code exactly: strict `>` pivots, RNE int
// rounding (__float2int_rn), outlier zeroing for sparse decomposition.
// ============================================================================

#include <cstdlib>

// 2026-09-22 删除：bnb_avx2_supported 是死代码，且与下面的 has_avx2_cpu 重复。
//   · 它只查 CPUID leaf 7 的 AVX2 位；has_avx2_cpu 是它的严格超集
//     （多了 OSXSAVE / AVX / F16C / FMA 检查、_xgetbv 的 YMM 状态确认，
//      以及 BNB_CPU_NO_AVX2 环境变量覆盖）
//   · 全文件只出现它自己的定义一次，无任何调用点（外部 review 指出）
// ⇒ 保留 has_avx2_cpu 一个即可。

// ---------------------------------------------------------------------------
// Portability switch for the generic artifact (BNB_CPU_PORTABLE).
//
// The regular build compiles this file with -mavx2 -mfma, so the compiler is free to emit
// AVX2/FMA anywhere -- including in the scalar fallback twins -- which is why the artifact
// cannot run on a pre-Haswell x86 CPU even though every kernel has a runtime CPUID guard.
// With BNB_CPU_PORTABLE the AVX2/FMA code is removed at COMPILE time: the guards below
// become false, has_avx2_cpu() reports false, and only baseline x86-64 (SSE2) code is
// emitted, so the generic library runs anywhere and simply takes the scalar path.
// ---------------------------------------------------------------------------
#if defined(BNB_CPU_PORTABLE)
#define BNB_AVX2_CODE 0
#else
#define BNB_AVX2_CODE 1
#endif

// Env override for A/B benchmarking: BNB_CPU_NO_AVX2=1 forces the scalar path.
#if defined(_MSC_VER) && (defined(__x86_64__) || defined(_M_X64) || defined(_M_IX86))
#include <intrin.h> // __cpuid, __cpuidex, _xgetbv
#endif
static inline bool has_avx2_cpu() {
#if defined(BNB_CPU_PORTABLE)
    // 通用产物里没有 AVX2/FMA 代码可调，直接走标量路径。
    return false;
#elif defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
    // MSVC has no __builtin_cpu_supports; probe CPUID directly. OSXSAVE is
    // checked via _xgetbv because AVX2 instructions fault unless the OS has
    // enabled YMM state saving (true on Win10, but check anyway).
    static const bool use_avx2 = [] {
        int info[4];
        __cpuid(info, 0);
        if (info[0] < 7)
            return false;
        __cpuid(info, 1);
        const bool osxsave = (info[2] & (1u << 27)) != 0;
        const bool avx = (info[2] & (1u << 28)) != 0;
        const bool f16c = (info[2] & (1u << 29)) != 0;
        const bool fma = (info[2] & (1u << 12)) != 0;
        if (!osxsave || !avx || !f16c || !fma)
            return false;
        if ((_xgetbv(_XCR_XFEATURE_ENABLED_MASK) & 0x6) != 0x6) // XMM + YMM state
            return false;
        __cpuidex(info, 7, 0);
        const bool avx2 = (info[1] & (1u << 5)) != 0;
        return avx2 && std::getenv("BNB_CPU_NO_AVX2") == nullptr;
    }();
    return use_avx2;
#else
    static const bool use_avx2 = bnb_cpu::avx2_f16c_fma() &&
                                 (std::getenv("BNB_CPU_NO_AVX2") == nullptr);
    return use_avx2;
#endif
#else
    return false;
#endif
}

// ---------------------------------------------------------------------------
// scalar absmax over a range, with optional outlier rejection
// (kInt8VectorQuant semantics).
//
// 🔴 2026-09-27 【ARM64 构建修复】本函数原在下面的 AVX2 守卫块**内部**（原 445 行），
//    但它的调用者是**无守卫的标量回退路径**（quantize_4bit_cpu_impl:2021、
//    int8_vector_quant_cpu_impl:2390）。x86 上守卫恒真所以从不报错；ARM64 上守卫为假
//    ⇒ clang 报 `use of undeclared identifier 'scalar_absmax'`。
//    它是**纯标量**实现（只用 bf16_to_float / fp16_to_float，两者都在守卫外），
//    因此正确位置就是守卫外 —— 与 NEON 助手放在 __aarch64__ 守卫内是对称的做法。
// ---------------------------------------------------------------------------
template <typename T> static inline float scalar_absmax(const T* p, long long n, float threshold) {
    float am = 0.0f;
    const bool sparse = threshold > 0.0f;
    for (long long i = 0; i < n; ++i) {
        float val;
        if constexpr (std::is_same<T, float>::value)
            val = p[i];
        else if constexpr (std::is_same<T, bf16_t>::value)
            val = bf16_to_float(p[i].v);
        else
            val = fp16_to_float(p[i].v);
        float a = std::fabs(val);
        if (sparse && !(a < threshold))
            continue; // |val| >= threshold: excluded from row absmax
        am = std::max(am, a);
    }
    return am;
}

// scalar reference of dQuantizeNF4 (kernels.cu), used by the non-AVX2 fallback
inline unsigned char scalar_quant_nf4(float x) {
    if (x > 0.03979014977812767f)
        if (x > 0.3893125355243683f)
            if (x > 0.6427869200706482f)
                return x > 0.8614784181118011f ? 0b1111 : 0b1110;
            else
                return x > 0.5016634166240692f ? 0b1101 : 0b1100;
        else if (x > 0.2035212516784668f)
            return x > 0.2920137718319893f ? 0b1011 : 0b1010;
        else
            return x > 0.1202552504837513f ? 0b1001 : 0b1000;
    else if (x > -0.33967943489551544f)
        if (x > -0.13791173323988914f)
            return x > -0.045525018125772476f ? 0b0111 : 0b0110;
        else
            return x > -0.23460740596055984f ? 0b0101 : 0b0100;
    else if (x > -0.6106329262256622f)
        return x > -0.4599952697753906f ? 0b0011 : 0b0010;
    else
        return x > -0.8480964004993439f ? 0b0001 : 0b0000;
}

// scalar reference of dQuantizeFP4 (kernels.cu)
inline unsigned char scalar_quant_fp4(float x) {
    int sign = x < 0 ? 0b1000 : 0b0000;
    x = std::fabs(x);
    if (x > 0.29166667f)
        if (x > 0.583333f)
            return x > 0.8333333f ? 0b0011 + sign : 0b0010 + sign;
        else
            return x > 0.4166667f ? 0b101 + sign : 0b100 + sign;
    else if (x > 0.0859375f)
        return x > 0.20833333f ? 0b0111 + sign : 0b0110 + sign;
    else
        return x > 0.00260417f ? 0b0001 + sign : 0b0000 + sign;
}

#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
#if defined(__GNUC__)
#pragma GCC push_options
// f16c is included because every shipping AVX2 CPU (Haswell+, Zen+) also has F16C;
// the runtime probe below double-checks it anyway.
#pragma GCC target("avx2,fma,f16c")
#endif

// must match kLUTSize defined further below (quantize LUT region)
static constexpr int kAvx2QuantLUTSize = 65536;

// ---- typed loads / stores (T in {float, bf16_t, fp16_t}) ----
static inline __m256 avx2_load8_f32(const float* p) { return _mm256_loadu_ps(p); }
static inline __m256 avx2_load8_bf16(const bf16_t* p) {
    __m128i w = _mm_loadu_si128((const __m128i*)p);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w), 16));
}
static inline __m256 avx2_load8_fp16(const fp16_t* p) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p)); // F16C ships with AVX2
}
template <typename T> static inline __m256 avx2_load8(const T* p) {
    if constexpr (std::is_same<T, float>::value)
        return avx2_load8_f32(p);
    else if constexpr (std::is_same<T, bf16_t>::value)
        return avx2_load8_bf16(p);
    else
        return avx2_load8_fp16(p);
}

static inline void avx2_store8_f32(float* p, __m256 v) { _mm256_storeu_ps(p, v); }
static inline void avx2_store8_fp16(fp16_t* p, __m256 v) {
    // PORTABILITY: the VEX-encoded F16C form of cvtps2ph takes a 3-bit immediate
    // (0 = round to nearest even, 4 = use MXCSR) and has NO SAE bit -- unlike the
    // EVEX-encoded _mm512_cvtps_ph used above, where `| _MM_FROUND_NO_EXC` is legal.
    // OR-ing _MM_FROUND_NO_EXC (0x08) here yields 8, which MSVC only warns about
    // (C4556) but GCC/Clang reject outright as an out-of-range immediate. The
    // hardware masks it to the low 3 bits, so the emitted code is identical.
    _mm_storeu_si128(
        (__m128i*)p, _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT)
    );
}
static inline void avx2_store8_bf16(bf16_t* p, __m256 v) {
    // round-to-nearest-even, matching float_to_bf16() above
    __m256i i = _mm256_castps_si256(v);
    __m256i r = _mm256_add_epi32(i, _mm256_set1_epi32(0x7FFF));
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(i, 16), _mm256_set1_epi32(1));
    r = _mm256_srli_epi32(_mm256_add_epi32(r, lsb), 16); // 8 lanes, bf16 in low 16 bits
    __m128i lo = _mm256_castsi256_si128(r);
    __m128i hi = _mm256_extracti128_si256(r, 1);
    _mm_storeu_si128((__m128i*)p, _mm_packus_epi32(lo, hi));
}
template <typename T> static inline void avx2_store8(T* p, __m256 v) {
    if constexpr (std::is_same<T, float>::value)
        avx2_store8_f32(p, v);
    else if constexpr (std::is_same<T, bf16_t>::value)
        avx2_store8_bf16(p, v);
    else
        avx2_store8_fp16(p, v);
}

// horizontal max of a __m256
static inline float avx2_hmax(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}

// Drop NaN lanes before an absmax reduction. CUDA uses fmaxf chains
// (fmaxf(NaN, x) == x), so a NaN input must NOT poison the block scale; and
// the scalar fallback's std::max(am, a) ignores NaN for the same reason.
// _mm256_max_ps(a, b) instead returns b when either operand is NaN, which
// would propagate NaN into absmax and garbage the whole block.
static inline __m256 avx2_abs_sanitized(__m256 v) {
    return _mm256_and_ps(v, _mm256_cmp_ps(v, v, _CMP_ORD_Q));
}

// horizontal sum of a __m256
static inline float avx2_hsum(__m256 v) {
    __m128 m = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_add_ps(m, _mm_movehl_ps(m, m));
    m = _mm_add_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}

// ---- 4-bit dequantization: 4 packed bytes -> 8 floats per iteration ----
// LUT lookup via 4 byte-plane pshufb (AVX2 has no vpermps-with-indices for this
// that would beat 4 shuffles; the planes replace NEON vqtbl4q / AVX512 vpermi2ps).
template <typename T, int DATA_TYPE>
static void avx2_dequant_4bit(
    const unsigned char* A, const float* absmax, T* out, long long blocksize, long long m, long long n
) {
    const float* lut = DATA_TYPE == 1 ? fp4_lut : nf4_lut;
    alignas(16) unsigned char plane[4][16];
    for (int k = 0; k < 16; ++k) {
        uint32_t bits;
        std::memcpy(&bits, &lut[k], 4);
        for (int b = 0; b < 4; ++b)
            plane[b][k] = (bits >> (8 * b)) & 0xFF;
    }
    const __m128i p0 = _mm_load_si128((const __m128i*)plane[0]);
    const __m128i p1 = _mm_load_si128((const __m128i*)plane[1]);
    const __m128i p2 = _mm_load_si128((const __m128i*)plane[2]);
    const __m128i p3 = _mm_load_si128((const __m128i*)plane[3]);
    const __m128i mask4 = _mm_set1_epi8(0x0F);

    const long long input_dim_1 = n >> 1;        // packed bytes per row

    // ---- NT store 分档：2026-10-29 重测【按尺寸启用】----
    // out 是【纯写】（从头到尾不读），普通 store 会触发 RFO：写 32 MB 实际产生
    // "读 32 MB + 写 32 MB" 的 DRAM 流量。NT store 省掉这次读。
    //
    // 数据来源：同一脚本（_audit_perf/dll_nt_cache.py）、同一台 4500U、6 线程、NF4 -> float、
    // 真 DLL 新旧对比，**在测量互斥池内跑**（每次都有 ticket，可从 pool/events.jsonl 反查）。
    // "cold" = 每轮前先读 96 MB 冲掉 L3。
    //
    //   2048x4096 (32 MB, 走 NT):
    //       cold 1.69x ~ 1.99x  —— 两个**独立运行者/两次运行**的结果（ticket 不同）
    //       warm 2.1x ~ 3.1x    —— 波动太大，**不作为结论引用**
    //   4096x4096 (64 MB, 走 NT): cold 1.84x（仅一次运行，另一运行者未复测该 shape）
    //    512x4096 ( 8 MB, 低于门限): cold 0.98x ~ 0.995x（两版走同一条普通 store 路径）
    //
    // 为什么要写区间而不是单点：**同一个脚本、同一台机器，两次运行的比值本身就会漂**
    // （cold 1.69 vs 1.99 差 18%，warm 3.13 vs 2.11 差 48%）。绝对时间和比值都受频率/热/
    // 线程摆放影响。所以本注释只断言"方向 + 区间"，不把任何单次比值当常数。
    // 8 MB 那行反而是最稳的（两次 0.98/0.995），因为两版**代码路径相同**，差异只能来自噪声
    // ——这正好是"门限取 2x L3 是对的"的直接证据。
    //
    // 8 MB 的输出正好等于本机 L3，warm 档同一份代码能在 0.19~0.37 ms 之间摆动（43 vs 23 GB/s），
    // 那是缓存驻留态噪声，不是实现差异；跨 harness 的数字（早期原型基准，每轮重建线程，
    // 小 shape 被固定开销主导）同样不可混用。
    //
    // 门限取 2x L3（本机 L3 = 8 MB）：输出 <= L3 时普通写会命中缓存，NT 反而把数据赶到 DRAM；
    // 实测 8 MB 档在旧门限（>= 8 MB）下 NT 慢 1.6x，把门限提到 > 16 MB 后 8 MB 档两版同路径、无回退。
    //
    // 2026-09-22 的"NT 无效"是在本 kernel 只有 5.2 GB/s（解码受限）的版本上测的，已过期：
    // 那时瓶颈在 LUT 位平面解码，不在存储通路；现在 kernel 已到 8.0 GB/s，是写受限。
    // 注意：_mm256_stream_ps 要求 32 字节对齐；n 为 8 的倍数（调用点保证）=> 行首对齐，
    //       只要基址对齐即可，故这里额外检查基址。仅对 4 字节输出启用（bf16/fp16 未测）。
    // 2026-11-16 审查修正：阈值改走 bnb_nt_threshold_bytes()，与其它纯写核共用
    // 单一来源（BNB_NT_THRESHOLD_MB 可覆盖），否则清单里的六份 -D 测试件对本核无效、
    // dequant 的 A/B 没有控制臂。BNB_NT_FORCE_OFF 同样作用于本核。
    const bool nt_aligned = (sizeof(T) == sizeof(float))
        && ((reinterpret_cast<uintptr_t>(out) & 31) == 0);
#if defined(BNB_NT_FORCE_OFF)
    const bool use_nt = false;   // 仅供 A/B：彻底关闭本核 NT，作为控制臂
#else
    const bool use_nt = nt_aligned
        && (static_cast<unsigned long long>(m) * static_cast<unsigned long long>(n) * sizeof(T)
            > (unsigned long long)bnb_nt_threshold_bytes());
#endif

    BNB_OMP_PARALLEL_FOR
    for (long long row = 0; row < m; ++row) {
        const unsigned char* arow = A + row * input_dim_1;
        T* orow = out + row * n;
        // Flat block index (the scalar twin walks m*n as one stream). With
        // blocksize % 8 == 0 and n % 8 == 0 a group of 8 never straddles a block,
        // so this also works when the last block is partial.
        const long long row_off = row * n;
        long long k = 0;
        for (; k + 4 <= input_dim_1; k += 4) {
            const float scale = absmax[(row_off + k * 2) / blocksize];
            int w32;
            std::memcpy(&w32, arow + k, 4);
            __m128i raw = _mm_cvtsi32_si128(w32);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask4);
            __m128i lo = _mm_and_si128(raw, mask4);
            __m128i idx = _mm_unpacklo_epi8(hi, lo); // 8 nibble indices in output order
            __m128i b0 = _mm_shuffle_epi8(p0, idx);
            __m128i b1 = _mm_shuffle_epi8(p1, idx);
            __m128i b2 = _mm_shuffle_epi8(p2, idx);
            __m128i b3 = _mm_shuffle_epi8(p3, idx);
            __m128i w01 = _mm_unpacklo_epi8(b0, b1); // [f0.b0,f0.b1, f1.b0,f1.b1, ...]
            __m128i w23 = _mm_unpacklo_epi8(b2, b3);
            __m128i dlo = _mm_unpacklo_epi16(w01, w23); // floats 0..3
            __m128i dhi = _mm_unpackhi_epi16(w01, w23); // floats 4..7
            __m256 v = _mm256_castsi256_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(dlo), dhi, 1));
            v = _mm256_mul_ps(v, _mm256_set1_ps(scale));
            if (use_nt)
                _mm256_stream_ps(reinterpret_cast<float*>(orow + k * 2), v);
            else
                avx2_store8(orow + k * 2, v);
        }
        if (use_nt) _mm_sfence();  // 每行一次：保证本行的 NT 写在进入下一行前完成
        for (; k < input_dim_1; ++k) {
            const float scale = absmax[(row_off + k * 2) / blocksize];
            const unsigned char byte = arow[k];
            float v0 = lut[byte >> 4] * scale;
            float v1 = lut[byte & 0x0F] * scale;
            if constexpr (std::is_same<T, bf16_t>::value) {
                orow[k * 2] = float_to_bf16(v0);
                orow[k * 2 + 1] = float_to_bf16(v1);
            } else if constexpr (std::is_same<T, fp16_t>::value) {
                orow[k * 2] = float_to_fp16(v0);
                orow[k * 2 + 1] = float_to_fp16(v1);
            } else {
                orow[k * 2] = v0;
                orow[k * 2 + 1] = v1;
            }
        }
    }
}

// ---- 8-bit dequantization: code[A[i]] * absmax, vectorized via gather ----
template <typename T>
static void avx2_dequant_8bit(
    const float* code, const unsigned char* A, const float* absmax, T* out, long long blocksize, long long n
) {
    const long long num_blocks = (n + blocksize - 1) / blocksize;
    // ---- 非临时存储（NT store）分档，2026-09-22 ----
    // 本 kernel 的 out 是【纯写】——从头到尾不读它，也没有别的 kernel 在同一时刻读它。
    // 这正是 NT store 的用武之地：省掉 write-allocate 的 RFO 读。
    // 实测（standalone int8->fp32 dequantize，存储占 ~80% 流量）：
    //     输出 <= 1.0 MB : 普通存储赢（NT 亏 0.69~0.73x）
    //     输出 >= 4.2 MB : NT 赢 2.0~3.1x
    // ⇒ 阈值必须【运行时发现】(L3 在 8/12/32+ MB 间变化)。
    // 对齐：NT 要求 32 字节。out 基址对齐 + blocksize 是 8 的倍数 ⇒ 块内偏移天然对齐。
    // 只在 T=float（4 字节）时启用；bf16/fp16 的 2 字节流是另一套指令。
    //
    // ⚠️ 反面教材（同一天实测）：优化器的 p 写入【不能】用 NT —— 那里是读-改-写，
    //    cache line 已被读过，普通 store 只是标脏，NT 反而强制刷出 ⇒ 倒退 21%。
    const bool use_nt =
        (sizeof(T) == 4) && bnb_is_aligned_for_nt(out) && (blocksize % 8 == 0) &&
        ((size_t)n * sizeof(T) >= bnb_nt_threshold_bytes());

    // 用 omp parallel + omp for 而不是 parallel for：这样 fence 能放在
    // 每线程的 parallel 区域末尾（块之间不需要 fence，见下面说明）。
#if defined(_OPENMP)
#pragma omp parallel
#endif
    {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
    for (long long b = 0; b < num_blocks; ++b) {
        const long long start = b * blocksize;
        const long long end = std::min(start + blocksize, n);
        const float scale = absmax[b];
        const __m256 vs = _mm256_set1_ps(scale);
        long long i = start;
        for (; i + 8 <= end; i += 8) {
            // Zen2 vpgatherdd is slow (~20 cyc/elem). The codebook (256 floats,
            // 1KB) stays in L1: use 8 scalar L1 lookups + vector broadcast-mul
            // instead of one gather per 8 elems (gather is the dequant hotspot).
            float vals[8];
            vals[0] = code[A[i]];
            vals[1] = code[A[i + 1]];
            vals[2] = code[A[i + 2]];
            vals[3] = code[A[i + 3]];
            vals[4] = code[A[i + 4]];
            vals[5] = code[A[i + 5]];
            vals[6] = code[A[i + 6]];
            vals[7] = code[A[i + 7]];
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(vals), vs);
            if (use_nt)
                _mm256_stream_ps(reinterpret_cast<float*>(out + i), v);
            else
                avx2_store8(out + i, v);
        }
        for (; i < end; ++i) {
            float v = code[A[i]] * scale;
            if constexpr (std::is_same<T, bf16_t>::value)
                out[i] = float_to_bf16(v);
            else if constexpr (std::is_same<T, fp16_t>::value)
                out[i] = float_to_fp16(v);
            else
                out[i] = v;
        }
    }
    // 2026-09-22 改进（外部 review 指出）：sfence 原来放在【块循环体内】，
    // 小块（如 blocksize=256，每块 1 KB）时就是每 1 KB 一次全屏障。
    // 但 NT store 的可见性只需在 kernel 返回前保证，块间不需要 ——
    // 放到 parallel 区域末尾，每线程一次。
    if (use_nt)
        _mm_sfence();
    }   // omp parallel
}

// ---- 8-bit quantization: vectorized absmax + LUT gather ----
// Bit-exact with the scalar path in quantize_cpu_impl (same LUT, same rounding
// sequence: ((v+1)*0.5)*65535 + 0.5 truncated).
template <typename T>
static void avx2_quantize_8bit_block(
    const T* A, float* absmax, unsigned char* out, const unsigned char* lut, long long start, long long end,
    long long b
) {
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vmax = _mm256_setzero_ps();
    long long i = start;
    for (; i + 8 <= end; i += 8) {
        // NaN lanes -> 0 (CUDA fmaxf semantics): one NaN must not poison the
        // scale of the whole block.
        __m256 v = avx2_abs_sanitized(_mm256_and_ps(avx2_load8((const T*)(A + i)), vabs));
        vmax = _mm256_max_ps(vmax, v);
    }
    float am = avx2_hmax(vmax);
    for (; i < end; ++i) {
        float val;
        if constexpr (std::is_same<T, float>::value)
            val = A[i];
        else if constexpr (std::is_same<T, bf16_t>::value)
            val = bf16_to_float(A[i].v);
        else
            val = fp16_to_float(A[i].v);
        am = std::max(am, std::fabs(val));
    }
    absmax[b] = am;
    if (am == 0.0f) {
        std::memset(out + start, 0, end - start);
        return;
    }
    const __m256 inv = _mm256_set1_ps(1.0f / am);
    i = start;
    for (; i + 8 <= end; i += 8) {
        __m256 v = _mm256_mul_ps(avx2_load8((const T*)(A + i)), inv);
        v = _mm256_min_ps(_mm256_max_ps(v, _mm256_set1_ps(-1.0f)), _mm256_set1_ps(1.0f));
        __m256 t = _mm256_add_ps(v, _mm256_set1_ps(1.0f));
        t = _mm256_mul_ps(t, _mm256_set1_ps(0.5f));
        t = _mm256_mul_ps(t, _mm256_set1_ps(kAvx2QuantLUTSize - 1));
        t = _mm256_add_ps(t, _mm256_set1_ps(0.5f));
        __m256i idx = _mm256_cvttps_epi32(t);
        __m256i q = _mm256_i32gather_epi32((const int*)lut, idx, 1);
        q = _mm256_and_si256(q, _mm256_set1_epi32(0xFF));
        __m128i w16 = _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
        _mm_storel_epi64((__m128i*)(out + i), _mm_packus_epi16(w16, w16));
    }
    for (; i < end; ++i) {
        float val;
        if constexpr (std::is_same<T, float>::value)
            val = A[i];
        else if constexpr (std::is_same<T, bf16_t>::value)
            val = bf16_to_float(A[i].v);
        else
            val = fp16_to_float(A[i].v);
        val = std::clamp(val * (1.0f / am), -1.0f, 1.0f);
        out[i] = lut[static_cast<uint16_t>((val + 1.0f) * 0.5f * (kAvx2QuantLUTSize - 1) + 0.5f)];
    }
}

// ---- NF4 / FP4 quantization: vectorized decision trees ----
// Ported pivot-for-pivot from dQuantizeNF4 / dQuantizeFP4 (kernels.cu); all
// comparisons are strict `>` (FP4 sign: strict `<`), so results are bit-exact
// with the CUDA kernels. Returns 8 codes (0..15) as int32 lanes.
static inline __m256i avx2_quant_tree_nf4(__m256 x) {
    const __m256i one = _mm256_set1_epi32(1);
    // bit3: x > 0.03979014977812767
    __m256 m = _mm256_cmp_ps(x, _mm256_set1_ps(0.03979014977812767f), _CMP_GT_OQ);
    __m256i b3 = _mm256_and_si256(_mm256_castps_si256(m), one);
    // bit2 pivot: b3 ? 0.3893125355243683 : -0.33967943489551544
    const __m256 p2t = _mm256_setr_ps(-0.33967943489551544f, 0.3893125355243683f, 0, 0, 0, 0, 0, 0);
    m = _mm256_cmp_ps(x, _mm256_permutevar8x32_ps(p2t, b3), _CMP_GT_OQ);
    __m256i b2 = _mm256_and_si256(_mm256_castps_si256(m), one);
    __m256i sel = _mm256_add_epi32(_mm256_slli_epi32(b3, 1), b2); // 0..3
    const __m256 p1t =
        _mm256_setr_ps(-0.6106329262256622f, -0.13791173323988914f, 0.2035212516784668f, 0.6427869200706482f, 0, 0, 0, 0);
    m = _mm256_cmp_ps(x, _mm256_permutevar8x32_ps(p1t, sel), _CMP_GT_OQ);
    __m256i b1 = _mm256_and_si256(_mm256_castps_si256(m), one);
    sel = _mm256_add_epi32(_mm256_slli_epi32(sel, 1), b1); // 0..7
    const __m256 p0t = _mm256_setr_ps(
        -0.8480964004993439f, -0.4599952697753906f, -0.23460740596055984f, -0.045525018125772476f, 0.1202552504837513f,
        0.2920137718319893f, 0.5016634166240692f, 0.8614784181118011f
    );
    m = _mm256_cmp_ps(x, _mm256_permutevar8x32_ps(p0t, sel), _CMP_GT_OQ);
    __m256i b0 = _mm256_and_si256(_mm256_castps_si256(m), one);
    // MSB = top-level decision: code = b3<<3 | b2<<2 | b1<<1 | b0
    __m256i code = _mm256_or_si256(
        _mm256_or_si256(_mm256_slli_epi32(b3, 3), _mm256_slli_epi32(b2, 2)),
        _mm256_or_si256(_mm256_slli_epi32(b1, 1), b0)
    );
    return code;
}

static inline __m256i avx2_quant_tree_fp4(__m256 x) {
    const __m256i one = _mm256_set1_epi32(1);
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    // sign bit: x < 0 (strict)
    __m256 m = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
    __m256i b3 = _mm256_and_si256(_mm256_castps_si256(m), one);
    __m256 ax = _mm256_and_ps(x, vabs);
    // d1: |x| > 0.29166667
    m = _mm256_cmp_ps(ax, _mm256_set1_ps(0.29166667f), _CMP_GT_OQ);
    __m256i d1 = _mm256_and_si256(_mm256_castps_si256(m), one);
    // d2 pivot: d1 ? 0.583333 : 0.0859375
    const __m256 p2t = _mm256_setr_ps(0.0859375f, 0.583333f, 0, 0, 0, 0, 0, 0);
    m = _mm256_cmp_ps(ax, _mm256_permutevar8x32_ps(p2t, d1), _CMP_GT_OQ);
    __m256i d2 = _mm256_and_si256(_mm256_castps_si256(m), one);
    __m256i sel = _mm256_add_epi32(_mm256_slli_epi32(d1, 1), d2); // 0..3
    const __m256 p3t = _mm256_setr_ps(0.00260417f, 0.20833333f, 0.4166667f, 0.8333333f, 0, 0, 0, 0);
    m = _mm256_cmp_ps(ax, _mm256_permutevar8x32_ps(p3t, sel), _CMP_GT_OQ);
    __m256i d3 = _mm256_and_si256(_mm256_castps_si256(m), one);
    sel = _mm256_add_epi32(_mm256_slli_epi32(sel, 1), d3); // 0..7
    // leaf codes from dQuantizeFP4, indexed by d1*4+d2*2+d3
    const __m256 leaft = _mm256_castsi256_ps(_mm256_setr_epi32(0, 1, 6, 7, 4, 5, 2, 3));
    __m256i code = _mm256_or_si256(_mm256_castps_si256(_mm256_permutevar8x32_ps(leaft, sel)), _mm256_slli_epi32(b3, 3));
    return code;
}

template <int DATA_TYPE> static inline __m256i avx2_quant_tree_8(__m256 x) {
    if constexpr (DATA_TYPE == 2)
        return avx2_quant_tree_nf4(x);
    else
        return avx2_quant_tree_fp4(x);
}

// Pack 8 codes (int32 lanes, 0..15) into 4 bytes (hi nibble = even element).
// Fully vectorized: pack to bytes, shuffle evens/odds into place, then a 16-bit
// shift merges each pair (codes <= 15 so no cross-byte carry). Matches the CUDA
// packing qvals[j] = q(2j) << 4 | q(2j+1). Result: 4 valid bytes in lanes 0..3.
static inline __m128i avx2_pack_nibbles(__m256i code) {
    const __m128i w16 = _mm_packs_epi32(_mm256_castsi256_si128(code), _mm256_extracti128_si256(code, 1));
    const __m128i b = _mm_packus_epi16(w16, w16); // codes c0..c7 as bytes
    const __m128i ev = _mm_shuffle_epi8(b, _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1));
    const __m128i od = _mm_shuffle_epi8(b, _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1));
    return _mm_or_si128(_mm_slli_epi16(ev, 4), od);
}

// ---- 4-bit blockwise quantization (kQuantizeBlockwiseSmall port) ----
// Requires n % blocksize == 0 and n % 8 == 0 (checked by caller).
// Output packing: out[(row*n + i)/2], high nibble = element with even index.
template <typename T, int DATA_TYPE>
static void avx2_quantize_4bit(
    const T* A, float* absmax, unsigned char* out, long long blocksize, long long m, long long n
) {
    const long long total = m * n;
    const long long num_blocks = (total + blocksize - 1) / blocksize;
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    BNB_OMP_PARALLEL_FOR
    for (long long b = 0; b < num_blocks; ++b) {
        const long long start = b * blocksize;
        const long long end = std::min(start + blocksize, total);
        __m256 vmax = _mm256_setzero_ps();
        long long i = start;
        for (; i + 8 <= end; i += 8) {
            // NaN lanes -> 0 (CUDA fmaxf semantics): one NaN must not poison
            // the scale of the whole block.
            __m256 v = avx2_abs_sanitized(_mm256_and_ps(avx2_load8((const T*)(A + i)), vabs));
            vmax = _mm256_max_ps(vmax, v);
        }
        float am = avx2_hmax(vmax);
        for (; i < end; ++i) {
            float val;
            if constexpr (std::is_same<T, float>::value)
                val = A[i];
            else if constexpr (std::is_same<T, bf16_t>::value)
                val = bf16_to_float(A[i].v);
            else
                val = fp16_to_float(A[i].v);
            am = std::max(am, std::fabs(val));
        }
        absmax[b] = am;
        if (am == 0.0f) {
            // CUDA: 0 * (1/0) = NaN, all NaN comparisons false -> code 0
            std::memset(out + start / 2, 0, (end - start + 1) / 2);
            continue;
        }
        const __m256 inv = _mm256_set1_ps(1.0f / am);
        unsigned char* oblk = out + start / 2;
        long long o = 0;
        for (i = start; i + 32 <= end; i += 32, o += 16) {
            // 4 independent decision trees per iteration -> ILP against the
            // cmp -> vpermd dependency chain
            __m256 x0 = _mm256_mul_ps(avx2_load8((const T*)(A + i)), inv);
            __m256 x1 = _mm256_mul_ps(avx2_load8((const T*)(A + i + 8)), inv);
            __m256 x2 = _mm256_mul_ps(avx2_load8((const T*)(A + i + 16)), inv);
            __m256 x3 = _mm256_mul_ps(avx2_load8((const T*)(A + i + 24)), inv);
            __m128i pk01 = _mm_unpacklo_epi32(
                avx2_pack_nibbles(avx2_quant_tree_8<DATA_TYPE>(x0)), avx2_pack_nibbles(avx2_quant_tree_8<DATA_TYPE>(x1))
            );
            __m128i pk23 = _mm_unpacklo_epi32(
                avx2_pack_nibbles(avx2_quant_tree_8<DATA_TYPE>(x2)), avx2_pack_nibbles(avx2_quant_tree_8<DATA_TYPE>(x3))
            );
            _mm_storeu_si128((__m128i*)(oblk + o), _mm_unpacklo_epi64(pk01, pk23)); // 16 packed bytes
        }
        for (; i + 16 <= end; i += 16, o += 8) {
            __m256 x0 = _mm256_mul_ps(avx2_load8((const T*)(A + i)), inv);
            __m256 x1 = _mm256_mul_ps(avx2_load8((const T*)(A + i + 8)), inv);
            __m128i pk = _mm_unpacklo_epi32(
                avx2_pack_nibbles(avx2_quant_tree_8<DATA_TYPE>(x0)), avx2_pack_nibbles(avx2_quant_tree_8<DATA_TYPE>(x1))
            ); // low 8 bytes = 4 valid bytes from each half
            _mm_storel_epi64((__m128i*)(oblk + o), pk); // exactly 8 packed bytes
        }
        if (i + 8 <= end) { // exactly 8 elements remain
            __m256 x = _mm256_mul_ps(avx2_load8((const T*)(A + i)), inv);
            __m128i pk = avx2_pack_nibbles(avx2_quant_tree_8<DATA_TYPE>(x));
            std::memcpy(oblk + o, &pk, 4); // low 4 bytes only, no overrun
            i += 8;
        }
        // Partial last block (total % blocksize != 0): scalar tail, same arithmetic.
        // blocksize % 8 == 0 still holds, so every block starts on an even index.
        for (; i < end; ++i) {
            float val;
            if constexpr (std::is_same<T, float>::value)
                val = A[i];
            else if constexpr (std::is_same<T, bf16_t>::value)
                val = bf16_to_float(A[i].v);
            else
                val = fp16_to_float(A[i].v);
            const float x = val * (1.0f / am);
            const unsigned char c = (DATA_TYPE == FP4) ? scalar_quant_fp4(x) : scalar_quant_nf4(x);
            if ((i & 1) == 0)
                out[i >> 1] = (unsigned char)(c << 4);
            else
                out[i >> 1] = (unsigned char)((out[i >> 1] & 0xF0) | c);
        }
    }
}

// ---- shared 4-bit LUT plumbing ----
// Build the 4 byte-planes of the 16-entry quantization LUT for pshufb lookup
// (split out of avx2_dequant_4bit so the fused GEMV below can reuse it).
static inline void avx2_lut_planes(const float* lut, __m128i& p0, __m128i& p1, __m128i& p2, __m128i& p3) {
    alignas(16) unsigned char plane[4][16];
    for (int k = 0; k < 16; ++k) {
        uint32_t bits;
        std::memcpy(&bits, &lut[k], 4);
        for (int b = 0; b < 4; ++b)
            plane[b][k] = (bits >> (8 * b)) & 0xFF;
    }
    p0 = _mm_load_si128((const __m128i*)plane[0]);
    p1 = _mm_load_si128((const __m128i*)plane[1]);
    p2 = _mm_load_si128((const __m128i*)plane[2]);
    p3 = _mm_load_si128((const __m128i*)plane[3]);
}

// Expand 4 packed bytes (8 nibbles, hi nibble = even element) into 8 LUT
// floats. No scale here: callers fold in absmax where it is cheapest.
static inline __m256 avx2_nibbles_to_lut8(
    const unsigned char* p4, const __m128i& p0, const __m128i& p1, const __m128i& p2, const __m128i& p3
) {
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    int w32;
    std::memcpy(&w32, p4, 4);
    __m128i raw = _mm_cvtsi32_si128(w32);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask4);
    __m128i lo = _mm_and_si128(raw, mask4);
    __m128i idx = _mm_unpacklo_epi8(hi, lo); // 8 nibble indices in output order
    __m128i b0 = _mm_shuffle_epi8(p0, idx);
    __m128i b1 = _mm_shuffle_epi8(p1, idx);
    __m128i b2 = _mm_shuffle_epi8(p2, idx);
    __m128i b3 = _mm_shuffle_epi8(p3, idx);
    __m128i w01 = _mm_unpacklo_epi8(b0, b1);
    __m128i w23 = _mm_unpacklo_epi8(b2, b3);
    __m128i dlo = _mm_unpacklo_epi16(w01, w23); // floats 0..3
    __m128i dhi = _mm_unpackhi_epi16(w01, w23); // floats 4..7
    return _mm256_castsi256_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(dlo), dhi, 1));
}

// 256-bit version: decode 16 packed bytes (32 nibbles) into 4 output vectors
// at once. The 16 bytes live in lane0; unpacklo/hi_epi8 on the nibbles splits
// them into elements 0..15 and 16..31, and each half then runs its own
// pshufb LUT lookup + byte/word interleave chain. Two independent chains plus
// 4 independent FMAs downstream hide all the shuffle latency.
static inline void avx2_nibbles_to_lut32(
    const unsigned char* p16, const __m256i& pl0, const __m256i& pl1, const __m256i& pl2, const __m256i& pl3,
    __m256 out[4]
) {
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    const __m256i raw = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)p16));
    const __m256i hin = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask4);
    const __m256i lon = _mm256_and_si256(raw, mask4);
    const __m256i ql = _mm256_unpacklo_epi8(hin, lon); // idx e0..e15
    const __m256i qh = _mm256_unpackhi_epi8(hin, lon); // idx e16..e31
    for (int h = 0; h < 2; ++h) {
        const __m256i q = h ? qh : ql;
        const __m256i b0 = _mm256_shuffle_epi8(pl0, q); // per-lane pshufb LUT
        const __m256i b1 = _mm256_shuffle_epi8(pl1, q);
        const __m256i b2 = _mm256_shuffle_epi8(pl2, q);
        const __m256i b3 = _mm256_shuffle_epi8(pl3, q);
        const __m256i w01l = _mm256_unpacklo_epi8(b0, b1);
        const __m256i w23l = _mm256_unpacklo_epi8(b2, b3);
        const __m256i w01h = _mm256_unpackhi_epi8(b0, b1);
        const __m256i w23h = _mm256_unpackhi_epi8(b2, b3);
        const __m256i dll = _mm256_unpacklo_epi16(w01l, w23l); // floats +0..+3
        const __m256i dhl = _mm256_unpackhi_epi16(w01l, w23l); // floats +4..+7
        const __m256i dlh = _mm256_unpacklo_epi16(w01h, w23h); // floats +8..+11
        const __m256i dhh = _mm256_unpackhi_epi16(w01h, w23h); // floats +12..+15
        out[h * 2 + 0] = _mm256_castsi256_ps(_mm256_permute2x128_si256(dll, dhl, 0x20));
        out[h * 2 + 1] = _mm256_castsi256_ps(_mm256_permute2x128_si256(dlh, dhh, 0x20));
    }
}

// ---- fused 4-bit inference GEMV/GEMM (kgemm_4bit_inference_naive port) ----
// out[m, n] = sum_k A[m, k] * (quant_map[nib(B[n, k/2])] * absmax[n, k/blocksize])
//
// The whole point: weights are dequantized in registers straight from the
// 4-bit stream, so DRAM sees 0.5 B/element instead of the 4 B/element a
// dequant-then-MKL pipeline moves. That is the gap that made CPU 4-bit
// inference pointless on AVX2-only machines (i5-10400 / R5-4500U class).
// Rows of A are re-read per output column but stay L1/L2 resident; the m
// loop is chunked by 4 so each weight decode is amortized over 4 accumulators.
template <typename T, int DATA_TYPE>
static void avx2_gemv_4bit_inference(
    const T* A, const unsigned char* B, const float* absmax, T* out, long long M, long long N, long long K,
    long long lda, long long ldb, long long ldc, long long blocksize
) {
    const float* lut = DATA_TYPE == 1 ? fp4_lut : nf4_lut;
    __m128i p0, p1, p2, p3;
    avx2_lut_planes(lut, p0, p1, p2, p3);
    const __m256i pl0 = _mm256_broadcastsi128_si256(p0);
    const __m256i pl1 = _mm256_broadcastsi128_si256(p1);
    const __m256i pl2 = _mm256_broadcastsi128_si256(p2);
    const __m256i pl3 = _mm256_broadcastsi128_si256(p3);
    const long long blocks_per_row = K / blocksize;

    BNB_OMP_PARALLEL_FOR
    for (long long n = 0; n < N; ++n) {
        const unsigned char* wrow = B + n * ldb;
        const float* srow = absmax + n * blocks_per_row;
        for (long long m0 = 0; m0 < M; m0 += 4) {
            const long long mcnt = std::min(4LL, M - m0);
            __m256 acc[4];
            for (long long j = 0; j < mcnt; ++j) acc[j] = _mm256_setzero_ps();
            // ⚠️ scale 用【增量指针】kbi / next_scale，不要改成 srow[k / blocksize]。
            //    blocksize 是运行时变量 ⇒ 那是真整数除法（~20-40 周期），不是移位。
            //    实测（lib_ab.py，干净 A/B，M=1 / K=12288）：
            //        增量指针 1.79 ms   →   直接除法 4.46 ms   【慢 2.49x】
            //    这是本内核里最容易被"顺手简化"掉的一处。
            //    另注：kbi/next_scale 是 long long，住通用寄存器，不占 ymm ——
            //    它们不会和向量累加器抢寄存器。
            long long next_scale = blocksize;
            long long kbi = 0;
            long long k = 0;
            if (mcnt == 1) {
                // decode path（单查询行）：32 宽 LUT 解码 + 4 条独立 decode+FMA 链。
                //
                // 2026-09-22 改动：原来是【1 个累加器 acc0】—— K/8 条 FMA 全串在一条
                // 依赖链上（FMA 延迟约 4 周期）。改成 4 个独立累加器（每个 8 元素组一个），
                // 循环末尾再水平相加 ⇒ 依赖链缩短到 K/32，FMA 延迟能被解码指令遮住。
                const T* xr = A + m0 * lda;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                for (; k + 32 <= K; k += 32) {
                    __m256 wv[4];
                    avx2_nibbles_to_lut32(wrow + (k >> 1), pl0, pl1, pl2, pl3, wv);
                    float s[4];
                    for (int g = 0; g < 4; ++g) {
                        while (k + g * 8 >= next_scale) {
                            ++kbi;
                            next_scale += blocksize;
                        }
                        s[g] = srow[kbi];
                    }
                    if (mcnt == 1) {
                        a0 = _mm256_fmadd_ps(
                            wv[0], _mm256_mul_ps(avx2_load8(xr + k), _mm256_set1_ps(s[0])), a0);
                        a1 = _mm256_fmadd_ps(
                            wv[1], _mm256_mul_ps(avx2_load8(xr + k + 8), _mm256_set1_ps(s[1])), a1);
                        a2 = _mm256_fmadd_ps(
                            wv[2], _mm256_mul_ps(avx2_load8(xr + k + 16), _mm256_set1_ps(s[2])), a2);
                        a3 = _mm256_fmadd_ps(
                            wv[3], _mm256_mul_ps(avx2_load8(xr + k + 24), _mm256_set1_ps(s[3])), a3);
                    }
                }
                acc[0] = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            } else {
                // ===== 实验：保留增量指针（无除法），只换解码结构 =====
                // 32 宽 pshufb 解码 + 栈缓冲中转；scale 仍用 kbi/next_scale 增量推进，
                // 且【提前抓出来】（与 mcnt==1 一样的正确写法，不在 j 循环内推进）。
                float wbuf[32];
                for (; k + 32 <= K; k += 32) {
                    __m256 wv[4];
                    avx2_nibbles_to_lut32(wrow + (k >> 1), pl0, pl1, pl2, pl3, wv);
                    float sg[4];
                    for (int g = 0; g < 4; ++g) {
                        while (k + g * 8 >= next_scale) {
                            ++kbi;
                            next_scale += blocksize;
                        }
                        sg[g] = srow[kbi];
                    }
                    for (int g = 0; g < 4; ++g)
                        _mm256_storeu_ps(wbuf + g * 8, _mm256_mul_ps(wv[g], _mm256_set1_ps(sg[g])));
                    for (long long j = 0; j < mcnt; ++j) {
                        const T* xr = A + (m0 + j) * lda + k;
                        for (int g = 0; g < 4; ++g)
                            acc[j] = _mm256_fmadd_ps(_mm256_loadu_ps(wbuf + g * 8),
                                                     avx2_load8(xr + g * 8), acc[j]);
                    }
                }
            }
            for (; k + 8 <= K; k += 8) {
                while (k >= next_scale) {
                    ++kbi;
                    next_scale += blocksize;
                }
                const float s = srow[kbi];
                __m256 wv = avx2_nibbles_to_lut8(wrow + (k >> 1), p0, p1, p2, p3);
                for (long long j = 0; j < mcnt; ++j) {
                    __m256 xs = _mm256_mul_ps(avx2_load8(A + (m0 + j) * lda + k), _mm256_set1_ps(s));
                    acc[j] = _mm256_fmadd_ps(wv, xs, acc[j]);
                }
            }
            float totals[4];
            for (long long j = 0; j < mcnt; ++j) totals[j] = avx2_hsum(acc[j]);
            // scalar tail over the remaining k (K % 8 != 0), same nibble order
            for (long long kt = k; kt < K; ++kt) {
                const unsigned char byte = wrow[kt >> 1];
                const float nibf = (kt & 1) ? lut[byte & 0x0F] : lut[byte >> 4];
                const float w = nibf * srow[kt / blocksize];
                for (long long j = 0; j < mcnt; ++j) {
                    float xv;
                    if constexpr (std::is_same<T, float>::value)
                        xv = A[(m0 + j) * lda + kt];
                    else if constexpr (std::is_same<T, bf16_t>::value)
                        xv = bf16_to_float(A[(m0 + j) * lda + kt].v);
                    else
                        xv = fp16_to_float(A[(m0 + j) * lda + kt].v);
                    totals[j] += w * xv;
                }
            }
            for (long long j = 0; j < mcnt; ++j) {
                if constexpr (std::is_same<T, float>::value)
                    out[(m0 + j) * ldc + n] = totals[j];
                else if constexpr (std::is_same<T, bf16_t>::value)
                    out[(m0 + j) * ldc + n] = float_to_bf16(totals[j]);
                else
                    out[(m0 + j) * ldc + n] = float_to_fp16(totals[j]);
            }
        }
    }
}

// ---- fused FP16-weight inference GEMV/GEMM ----
// Same loop structure as avx2_gemv_4bit_inference, but the weights are plain fp16, so the
// per-element "decode" is one _mm256_cvtph_ps per EIGHT elements instead of ~26 instructions
// per THIRTY-TWO (the NF4 path has to emulate vpermb with 4 byte-planes + pshufb).
//
// WHY THIS EXISTS (measured, see membw/FP16_WEIGHT_VERDICT.md):
//   pure decode, 64M elements:  nf4 2.87 GB/s | fp16 13.19 GB/s | fp32 17.69 GB/s
//   same-shape GEMV, M=1:       fp16 1.30 ms  | library nf4 14.67 ms
// On an AVX2-only CPU the NF4 decode costs more than the bytes it saves, so the 4-bit path
// is instruction-bound (0.57 GB/s) while this one is bandwidth-bound (25.8 GB/s ~ the ceiling).
// fp16 costs 4x the memory of NF4 but still half of fp32, and its 10-bit mantissa is far more
// accurate than NF4's 4 bits. Keep NF4 only when the model genuinely cannot fit otherwise.
//
// PORTABILITY: _mm256_cvtph_ps is F16C, which ships with AVX2 on every target CPU
// (Zen2 4500U, Comet Lake 10th-gen i5, EPYC Zen2/3). No AVX-512, no vendor-specific path.
template <typename T>
static void avx2_gemv_fp16w_inference(
    const T* A, const unsigned short* W, T* out, long long M, long long N, long long K,
    long long lda, long long ldb, long long ldc
) {
    BNB_OMP_PARALLEL_FOR
    for (long long n = 0; n < N; ++n) {
        const unsigned short* wrow = W + n * ldb;
        for (long long m0 = 0; m0 < M; m0 += 4) {
            const long long mcnt = std::min(4LL, M - m0);
            __m256 acc[4];
            for (long long j = 0; j < mcnt; ++j) acc[j] = _mm256_setzero_ps();
            long long k = 0;
            // one 8-wide convert feeds up to 4 independent FMA chains (amortizes the decode)
            for (; k + 8 <= K; k += 8) {
                const __m256 wv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(wrow + k)));
                for (long long j = 0; j < mcnt; ++j)
                    acc[j] = _mm256_fmadd_ps(wv, avx2_load8(A + (m0 + j) * lda + k), acc[j]);
            }
            float totals[4];
            for (long long j = 0; j < mcnt; ++j) totals[j] = avx2_hsum(acc[j]);
            for (long long kt = k; kt < K; ++kt) {
                const float w = fp16_to_float(wrow[kt]);
                for (long long j = 0; j < mcnt; ++j) {
                    float xv;
                    if constexpr (std::is_same<T, float>::value)
                        xv = A[(m0 + j) * lda + kt];
                    else if constexpr (std::is_same<T, bf16_t>::value)
                        xv = bf16_to_float(A[(m0 + j) * lda + kt].v);
                    else
                        xv = fp16_to_float(A[(m0 + j) * lda + kt].v);
                    totals[j] += w * xv;
                }
            }
            for (long long j = 0; j < mcnt; ++j) {
                if constexpr (std::is_same<T, float>::value)
                    out[(m0 + j) * ldc + n] = totals[j];
                else if constexpr (std::is_same<T, bf16_t>::value)
                    out[(m0 + j) * ldc + n] = float_to_bf16(totals[j]);
                else
                    out[(m0 + j) * ldc + n] = float_to_fp16(totals[j]);
            }
        }
    }
}

// ---- 已删除："权重行解码一次、对全部 M 行复用" 的大 M 路径（2026-09-22）----
// 实测为【负优化】，详见 gemv_4bit_inference_cpu_impl 里的分档说明。
// 简言之：它把权重解码从 O(M/4) 降到 O(1)，但让 A 被每个输出列重读一次
// ⇒ A 流量变成 O(N*M*K)，M=17 时就是 1.14 GB，比重新解码权重贵得多。
// 实测（K=N=4096，融合/行复用）：M=17 7.79/11.83、M=32 16.20/19.75、
//                               M=64 28.79/35.73、M=192 85.78/123.36 ms

// scalar reference for the fused GEMV moved OUT of the AVX2 guard -- see below.
// q = round(127 * x / row_absmax), RNE; sparse mode zeroes |x| >= threshold
// and excludes outliers from the row absmax.
template <typename T>
static void avx2_int8_vector_quant(
    const T* A, int8_t* out, float* rowStats, float threshold, long long rows, long long cols
) {
    const bool sparse = threshold > 0.0f;
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vth = _mm256_set1_ps(threshold);
    BNB_OMP_PARALLEL_FOR
    for (long long r = 0; r < rows; ++r) {
        const T* row = A + r * cols;
        __m256 vmax = _mm256_setzero_ps();
        long long i = 0;
        for (; i + 8 <= cols; i += 8) {
            // NaN lanes -> 0 (CUDA fmaxf semantics): rowStats must not become NaN.
            __m256 v = avx2_abs_sanitized(_mm256_and_ps(avx2_load8((const T*)(row + i)), vabs));
            if (sparse) {
                // outliers (|x| >= threshold) contribute nothing to the absmax;
                // NaN lanes fail the < threshold compare and are zeroed here too
                __m256 keep = _mm256_cmp_ps(v, vth, _CMP_LT_OQ);
                v = _mm256_and_ps(v, keep);
            }
            vmax = _mm256_max_ps(vmax, v);
        }
        float am = avx2_hmax(vmax);
        for (; i < cols; ++i) {
            float val;
            if constexpr (std::is_same<T, float>::value)
                val = row[i];
            else if constexpr (std::is_same<T, bf16_t>::value)
                val = bf16_to_float(row[i].v);
            else
                val = fp16_to_float(row[i].v);
            float a = std::fabs(val);
            if (!(sparse && !(a < threshold)))
                am = std::max(am, a);
        }
        rowStats[r] = am;
        int8_t* orow = out + r * cols;
        if (am == 0.0f) {
            std::memset(orow, 0, cols);
            continue;
        }
        const __m256 vscale = _mm256_set1_ps(127.0f / am);
        i = 0;
        for (; i + 8 <= cols; i += 8) {
            __m256 v = avx2_load8((const T*)(row + i));
            __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(v, vscale)); // RNE == __float2int_rn
            // NaN input -> 0: CUDA stores __float2int_rn(NaN) (=0x80000000)
            // into an int8_t which truncates to 0, and the scalar fallback's
            // lrintf does the same on x86. cvtps+pack would instead give -128.
            q = _mm256_and_si256(q, _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_ORD_Q)));
            if (sparse) {
                __m256 keep = _mm256_cmp_ps(_mm256_and_ps(v, vabs), vth, _CMP_LT_OQ);
                q = _mm256_and_si256(q, _mm256_castps_si256(keep));
            }
            __m128i w16 = _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
            _mm_storel_epi64((__m128i*)(orow + i), _mm_packs_epi16(w16, w16)); // signed saturate
        }
        for (; i < cols; ++i) {
            float val;
            if constexpr (std::is_same<T, float>::value)
                val = row[i];
            else if constexpr (std::is_same<T, bf16_t>::value)
                val = bf16_to_float(row[i].v);
            else
                val = fp16_to_float(row[i].v);
            if (sparse && !(std::fabs(val) < threshold)) {
                orow[i] = 0;
            } else {
                orow[i] = static_cast<int8_t>(std::lrintf(val * (127.0f / am)));
            }
        }
    }
}

#if defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // AVX2 available

// scalar reference for the fused GEMV (also the fallback for odd shapes).
//
// 🔴 2026-09-27 【ARM64 构建修复】本函数原在**上面的 AVX2 守卫块内部**（原 1112 行，
//    紧跟在 avx2_gemv_fp16w_inference 之后），但它的调用者是**无守卫的标量回退路径**
//    （gemv_4bit_inference_cpu_impl:2265/2267）。x86 上守卫恒真 ⇒ 从不报错；
//    ARM64 上守卫为假 ⇒ clang 报 `use of undeclared identifier`。
//    它只用 fp4_lut / nf4_lut / bf16_to_float / float_to_bf16（均在守卫外），
//    是**纯标量**实现 ⇒ 正确位置是守卫外。
//    注意：搬出后它同时供守卫内的 AVX2 路径回退使用，两边都可见。
template <typename T, int DATA_TYPE>
static void scalar_gemv_4bit_inference(
    const T* A, const unsigned char* B, const float* absmax, T* out, long long M, long long N, long long K,
    long long lda, long long ldb, long long ldc, long long blocksize
) {
    const float* lut = DATA_TYPE == 1 ? fp4_lut : nf4_lut;
    auto to_float = [](const T& v) -> float {
        if constexpr (std::is_same<T, float>::value)
            return v;
        else if constexpr (std::is_same<T, bf16_t>::value)
            return bf16_to_float(v.v);
        else
            return fp16_to_float(v.v);
    };
    for (long long n = 0; n < N; ++n) {
        const unsigned char* wrow = B + n * ldb;
        const float* srow = absmax + n * ((K + blocksize - 1) / blocksize);
        for (long long m = 0; m < M; ++m) {
            float total = 0.0f;
            for (long long k = 0; k < K; ++k) {
                const unsigned char byte = wrow[k >> 1];
                const float nibf = (k & 1) ? lut[byte & 0x0F] : lut[byte >> 4];
                total += nibf * srow[k / blocksize] * to_float(A[m * lda + k]);
            }
            if constexpr (std::is_same<T, float>::value)
                out[m * ldc + n] = total;
            else if constexpr (std::is_same<T, bf16_t>::value)
                out[m * ldc + n] = float_to_bf16(total);
            else
                out[m * ldc + n] = float_to_fp16(total);
        }
    }
}

// 4-bit (FP4 / NF4) dequantization helper extracted from the original else branch.
// DATA_TYPE: 1 = FP4, 2 = NF4
template <typename T, int DATA_TYPE>
void dequantizeBlockwise4bitCpu(
    unsigned char* A, const float* absmax, T* out, long long blocksize, long long m, long long n
) {
    static_assert(DATA_TYPE == 1 || DATA_TYPE == 2, "dequantizeBlockwise4bitCpu called with non 4-bit DATA_TYPE");
    if (blocksize <= 0 || m < 0 || n <= 0)
        return;

#if defined(_M_ARM64) || defined(__aarch64__)
    // Guards for the 16-values-per-step NEON kernel below:
    //  - n % blocksize == 0: absmax is organized by flat element blocks; row and
    //    block boundaries must align or the 2D absmax indexing gives wrong scales.
    //  - blocksize % 16 == 0: one scale is broadcast over each 16-value step, so
    //    a step must never straddle a scale boundary. This also implies n % 16 == 0
    //    (no partial step), which keeps the 8-byte loads / 16-float stores in
    //    bounds; without it, e.g. n=8/bs=8 reads 4 bytes and writes 8 floats
    //    past the end of the row.
    if (n % blocksize == 0 && blocksize % 16 == 0) {
        long long dim_0 = m;
        long long dim_1 = n;
        long long input_dim_1 = dim_1 >> 1;
        long long absmax_dim_1 = dim_1 / blocksize;
        float32x4_t neon_lut[4];
        if constexpr (DATA_TYPE == 1) {
            neon_fp4_lut(neon_lut);
        } else {
            neon_nf4_lut(neon_lut);
        }
        constexpr long long k_step = 8; // 8 packed bytes = 16 output values
        BNB_OMP_PARALLEL_FOR
        for (long long block_idx = 0; block_idx < dim_0; ++block_idx) {
            for (long long k = 0; k < input_dim_1; k += k_step) {
                long long scale_idx = k * 2 / blocksize;
                float scale = absmax[block_idx * absmax_dim_1 + scale_idx];
                const uint8_t* p = &A[block_idx * input_dim_1 + k];
                float tmp_f32[16];
                neon_dequant_4bit_16values(p, scale, neon_lut, tmp_f32);
                T* pout = &out[block_idx * dim_1 + k * 2];
                if constexpr (std::is_same<T, float>()) {
                    std::memcpy(pout, tmp_f32, 16 * sizeof(float));
                } else if constexpr (std::is_same<T, bf16_t>()) {
                    neon_f32_to_bf16x4(vld1q_f32(tmp_f32), pout);
                    neon_f32_to_bf16x4(vld1q_f32(tmp_f32 + 4), pout + 4);
                    neon_f32_to_bf16x4(vld1q_f32(tmp_f32 + 8), pout + 8);
                    neon_f32_to_bf16x4(vld1q_f32(tmp_f32 + 12), pout + 12);
                } else {
                    neon_f32_to_fp16x4(vld1q_f32(tmp_f32), pout);
                    neon_f32_to_fp16x4(vld1q_f32(tmp_f32 + 4), pout + 4);
                    neon_f32_to_fp16x4(vld1q_f32(tmp_f32 + 8), pout + 8);
                    neon_f32_to_fp16x4(vld1q_f32(tmp_f32 + 12), pout + 12);
                }
            }
        }
        return;
    }
#endif // _M_ARM64 || __aarch64__

#if defined(__AVX512F__)
    if (has_avx512f()) {
        long long dim_0 = m;
        long long dim_1 = n;
        long long input_dim_1 = dim_1 >> 1;
        long long absmax_dim_1 = dim_1 / blocksize;
        using Tcomp = float;
        constexpr auto VEC_LEN = sizeof(__m512i) / sizeof(Tcomp); // 16
        if (dim_1 % VEC_LEN == 0 && blocksize % VEC_LEN == 0 && dim_1 % blocksize == 0) {
            __m512 lut = DATA_TYPE == 1 ? set_fp4_lut() : set_nf4_lut();
            constexpr auto k_step = VEC_LEN / 2; // 8
            BNB_OMP_PARALLEL_FOR
            for (long long block_idx = 0; block_idx < dim_0; ++block_idx) {
                for (long long k = 0; k < input_dim_1; k += k_step) {
                    const uint8_t* p = &A[block_idx * input_dim_1 + k];
                    auto scale_idx = k * 2 / blocksize;
                    auto vscales = _mm512_set1_ps((float)absmax[block_idx * absmax_dim_1 + scale_idx]);
                    // Unpack 8 packed bytes into 16 nibble indices using SSE.
                    // Each byte holds two 4-bit values; high nibble is the first output element.
                    __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
                    __m128i mask4 = _mm_set1_epi8(0x0f);
                    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask4);
                    __m128i lo = _mm_and_si128(raw, mask4);
                    __m128i packed_128 = _mm_unpacklo_epi8(hi, lo);
                    __m512i vint32 = _mm512_cvtepu8_epi32(packed_128);
                    // Table look-up
                    __m512 vout = _mm512_permutexvar_ps(vint32, lut);
                    // Apply scale
                    vout = _mm512_mul_ps(vout, vscales);
                    // Store results
                    T* pout = &out[block_idx * dim_1 + k * 2];
                    if constexpr (std::is_same<T, float>()) {
                        _mm512_storeu_ps(pout, vout);
                    } else if constexpr (std::is_same<T, bf16_t>()) {
                        _mm256_storeu_si256((__m256i*)pout, cvt_fp32_to_bf16(vout));
                    } else if constexpr (std::is_same<T, fp16_t>()) {
                        _mm256_storeu_si256((__m256i*)pout, cvt_fp32_to_fp16(vout));
                    }
                }
            }
            return;
        }
    }
#endif
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    // AVX2 path: 4 packed bytes -> 8 floats per iteration (pshufb byte-plane LUT).
    // CUDA kDequantizeBlockwise takes the scale per element (absmax[elem/blocksize]),
    // so the vector loop broadcasting one scale over 8 elements is only valid when
    // an 8-element group cannot straddle a block boundary: blocksize % 8 == 0.
    if (has_avx2_cpu() && (n & 7) == 0 && (blocksize & 7) == 0) {
        avx2_dequant_4bit<T, DATA_TYPE>(A, absmax, out, blocksize, m, n);
        return;
    }
#endif
    // Scalar fallback branch
    const float* lut = DATA_TYPE == 1 ? fp4_lut : nf4_lut;
    long long total = m * n;
    BNB_OMP_PARALLEL_FOR
    for (long long block_idx = 0; block_idx < total; block_idx += blocksize) {
        long long valid_items = (total - block_idx >= blocksize ? blocksize : total - block_idx);
        float scale = absmax[block_idx / blocksize];
        for (long long i = 0; i < valid_items; i += 2) {
            long long byte_index = (block_idx + i) >> 1;
            unsigned char byte = A[byte_index];

            // High nibble first (matches previous code logic)
            float v0 = lut[byte >> 4] * scale;
            // Low nibble second
            float v1 = lut[byte & 0x0F] * scale;

            if constexpr (std::is_same<T, bf16_t>::value) {
                out[block_idx + i] = float_to_bf16(v0);
            } else if constexpr (std::is_same<T, fp16_t>::value) {
                out[block_idx + i] = float_to_fp16(v0);
            } else {
                out[block_idx + i] = static_cast<T>(v0);
            }

            if (i + 1 < valid_items) {
                if constexpr (std::is_same<T, bf16_t>::value) {
                    out[block_idx + i + 1] = float_to_bf16(v1);
                } else if constexpr (std::is_same<T, fp16_t>::value) {
                    out[block_idx + i + 1] = float_to_fp16(v1);
                } else {
                    out[block_idx + i + 1] = static_cast<T>(v1);
                }
            }
        }
    }
}

template <typename T>
void dequantizeBlockwise8bitCpu(
    float* code, unsigned char* A, const float* absmax, T* out, long long blocksize, long long n
) {
    if (blocksize <= 0 || n <= 0)
        return;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    // AVX2 path: vectorized codebook gather (code[A[i]] * absmax)
    if (has_avx2_cpu() && blocksize % 8 == 0) {
        avx2_dequant_8bit<T>(code, A, absmax, out, blocksize, n);
        return;
    }
#endif
    // 8-bit path
    BNB_OMP_PARALLEL_FOR
    for (long long block_idx = 0; block_idx < n; block_idx += blocksize) {
        long long valid_items = (n - block_idx >= blocksize ? blocksize : n - block_idx);
        long long block_end = block_idx + valid_items;
        float scale = absmax[block_idx / blocksize];
#if defined(_M_ARM64) || defined(__aarch64__)
        {
            float32x4_t vscale = vdupq_n_f32(scale);
            long long i = block_idx;
            for (; i + 4 <= block_end; i += 4) {
                float tmp[4] = {code[A[i]], code[A[i + 1]], code[A[i + 2]], code[A[i + 3]]};
                float32x4_t v = vmulq_f32(vld1q_f32(tmp), vscale);
                if constexpr (std::is_same<T, float>::value)
                    vst1q_f32(reinterpret_cast<float*>(out + i), v);
                else if constexpr (std::is_same<T, bf16_t>::value)
                    neon_f32_to_bf16x4(v, out + i);
                else
                    neon_f32_to_fp16x4(v, out + i);
            }
            for (; i < block_end; ++i) {
                float v = code[A[i]] * scale;
                if constexpr (std::is_same<T, bf16_t>::value)
                    out[i] = float_to_bf16(v);
                else if constexpr (std::is_same<T, fp16_t>::value)
                    out[i] = float_to_fp16(v);
                else
                    out[i] = static_cast<T>(v);
            }
        }
#else
#pragma omp simd
        for (long long i = block_idx; i < block_end; ++i) {
            float v = code[A[i]] * scale;
            if constexpr (std::is_same<T, bf16_t>::value) {
                out[i] = float_to_bf16(v);
            } else if constexpr (std::is_same<T, fp16_t>::value) {
                out[i] = float_to_fp16(v);
            } else {
                out[i] = static_cast<T>(v);
            }
        }
#endif
    }
}

// Prevent GCC/Clang from emitting EVEX-encoded AVX512 instructions in plain scalar code.
// The global -mavx512vl flag can cause GCC to fold broadcasts into EVEX encoding (e.g. vmulps {1to4})
// which would SIGILL on non-AVX512 CPUs like Zen3. These functions are scalar C++ and don't need AVX512.
//
// BNB_CPU_PORTABLE: a generic x86-64 build must not apply this target at all -- it would force
// ymm instructions into functions that are supposed to stay baseline, defeating the artifact.
#if !defined(BNB_CPU_PORTABLE) && defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#pragma GCC push_options
#pragma GCC target("avx2,fma,no-avx512f")
#endif

// Precomputed direct lookup table: maps quantized uint16 index [0..65535] to codebook index.
// Replaces binary search per element with a single array access.
static constexpr int kLUTSize = 65536;
static constexpr int kLUTCacheSlots = 4;

static void build_quantize_lut(const float* codebook, unsigned char* lut) {
    // codebook has 256 sorted entries in [-1, 1].
    // We discretize the [-1, 1] range into 65536 bins and find the nearest codebook entry for each.
    // Precompute midpoints between consecutive codebook entries for nearest-neighbor lookup.
    float midpoints[kCodebookSize - 1];
    for (int i = 0; i < kCodebookSize - 1; ++i) {
        midpoints[i] = 0.5f * (codebook[i] + codebook[i + 1]);
    }

    int code_idx = 0;
    for (int i = 0; i < kLUTSize; ++i) {
        // Map LUT index to normalized value in [-1, 1]
        float val = -1.0f + (2.0f * i) / (kLUTSize - 1);
        // Advance code_idx while the next midpoint is still below val
        while (code_idx < kCodebookSize - 1 && midpoints[code_idx] < val) {
            ++code_idx;
        }
        lut[i] = static_cast<unsigned char>(code_idx);
    }
}

// LUT table with tail padding: the AVX2 path gathers 4 bytes at lut[idx] with
// scale=1, so an idx == kLUTSize-1 would otherwise read 3 bytes past the table.
// The gathered garbage is masked away with & 0xFF (little-endian LSB first).
struct LUTEntry {
    unsigned char lut[kLUTSize + 4];
};

// LUT cache with multiple slots to avoid rebuilding when alternating codebooks
// (bnb double quantization alternates between two).
//
// Slots hold shared_ptr entries and get_lut() returns the shared_ptr by value:
// each caller pins its table for the whole quantize call, so a later cache miss
// that round-robin reuses the slot can never overwrite a table that another
// thread is still reading. (Returning a raw pointer into a fixed-size slot
// array instead would let a concurrent build_quantize_lut() tear the table
// under an active reader once more than kLUTCacheSlots codebooks are in play.)
struct LUTCache {
    std::shared_ptr<const LUTEntry> entries[kLUTCacheSlots];
    const float* cached_codes[kLUTCacheSlots] = {};
    // Store fingerprint to detect pointer reuse (ABA problem):
    // when a tensor is freed and a new one reuses the same address,
    // the pointer matches but the codebook content may differ.
    float cached_fingerprints[kLUTCacheSlots][4] = {};
    int next_slot = 0;

    static void compute_fingerprint(const float* code, float* fp) {
        fp[0] = code[0];
        fp[1] = code[1];
        fp[2] = code[127];
        fp[3] = code[255];
    }

    std::shared_ptr<const LUTEntry> get_lut(const float* code) {
        float fp[4];
        compute_fingerprint(code, fp);
        for (int i = 0; i < kLUTCacheSlots; ++i) {
            if (cached_codes[i] == code && cached_fingerprints[i][0] == fp[0] && cached_fingerprints[i][1] == fp[1] &&
                cached_fingerprints[i][2] == fp[2] && cached_fingerprints[i][3] == fp[3]) {
                return entries[i]; // shared_ptr copy: keeps this table alive even if the slot is evicted later
            }
        }
        // Cache miss: build a fresh table first (an evicted table stays alive
        // for anyone still holding it), then install it in the next slot.
        auto entry = std::make_shared<LUTEntry>();
        build_quantize_lut(code, entry->lut);
        const int slot = next_slot;
        next_slot = (next_slot + 1) % kLUTCacheSlots;
        entries[slot] = entry;
        cached_codes[slot] = code;
        for (int j = 0; j < 4; ++j)
            cached_fingerprints[slot][j] = fp[j];
        return entry;
    }
};

// Single global LUT cache (protected by mutex: lookup + build are both inside
// the lock; readers stay safe outside it via shared_ptr pinning).
static LUTCache g_lut_cache;
static std::mutex g_lut_mutex;

static std::shared_ptr<const LUTEntry> get_global_lut(const float* code) {
    std::lock_guard<std::mutex> lock(g_lut_mutex);
    return g_lut_cache.get_lut(code);
}

// Convert a normalized value in [-1, 1] to LUT index [0, 65535]
static inline uint16_t norm_to_lut_index(float val) {
    val = std::clamp(val, -1.0f, 1.0f);
    return static_cast<uint16_t>((val + 1.0f) * 0.5f * (kLUTSize - 1) + 0.5f);
}

template <typename T>
void quantize_cpu_impl(float* code, const T* A, float* absmax, unsigned char* out, long long blocksize, long long n) {
    if (blocksize <= 0 || n <= 0)
        return;

    // Pinned LUT entry: keeps the table alive for this whole call even if a
    // concurrent cache miss round-robin reuses its slot.
    const std::shared_ptr<const LUTEntry> lut_entry = get_global_lut(code);
    const unsigned char* lut = lut_entry->lut;

    const long long num_blocks = (n + blocksize - 1) / blocksize;

#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    // AVX2 path: vectorized absmax + LUT gather per block
    if (has_avx2_cpu() && blocksize % 8 == 0) {
        BNB_OMP_PARALLEL_FOR
        for (long long b = 0; b < num_blocks; ++b) {
            avx2_quantize_8bit_block<T>(
                A, absmax, out, lut, b * blocksize, std::min(b * blocksize + blocksize, n), b
            );
        }
        return;
    }
#endif

    BNB_OMP_PARALLEL_FOR
    for (long long b = 0; b < num_blocks; ++b) {
        const long long block_start = b * blocksize;
        const long long block_end = std::min(block_start + blocksize, n);
        const long long block_len = block_end - block_start;

        // Compute absmax for this block
        float absmax_block = 0.0f;

#if defined(_M_ARM64) || defined(__aarch64__)
        absmax_block = neon_absmax<T>(A + block_start, block_len);
#else
#pragma omp simd reduction(max : absmax_block)
        for (long long i = block_start; i < block_end; ++i) {
            float val;
            if constexpr (std::is_same<T, float>::value)
                val = A[i];
            else if constexpr (std::is_same<T, bf16_t>::value)
                val = bf16_to_float(A[i].v);
            else
                val = fp16_to_float(A[i].v);
            absmax_block = std::max(absmax_block, std::fabs(val));
        }
#endif

        absmax[b] = absmax_block;

        if (absmax_block == 0.0f) {
            for (long long i = block_start; i < block_end; ++i) {
                out[i] = 0;
            }
            continue;
        }

        const float inv_absmax = 1.0f / absmax_block;

#if defined(_M_ARM64) || defined(__aarch64__)
        {
            long long i = 0;
            float32x4_t vinv = vdupq_n_f32(inv_absmax);
            for (; i + 4 <= block_len; i += 4) {
                float32x4_t v;
                if constexpr (std::is_same<T, float>::value)
                    v = vld1q_f32(reinterpret_cast<const float*>(A + block_start + i));
                else if constexpr (std::is_same<T, bf16_t>::value)
                    v = neon_bf16x4_to_f32(A + block_start + i);
                else
                    v = neon_fp16x4_to_f32(A + block_start + i);
                v = vmulq_f32(v, vinv);
                uint16x4_t indices = neon_norm_to_lut_index_x4(v);
                uint16_t idx_arr[4];
                vst1_u16(idx_arr, indices);
                out[block_start + i] = lut[idx_arr[0]];
                out[block_start + i + 1] = lut[idx_arr[1]];
                out[block_start + i + 2] = lut[idx_arr[2]];
                out[block_start + i + 3] = lut[idx_arr[3]];
            }
            for (; i < block_len; ++i) {
                float val;
                if constexpr (std::is_same<T, float>::value)
                    val = A[block_start + i];
                else if constexpr (std::is_same<T, bf16_t>::value)
                    val = bf16_to_float(A[block_start + i].v);
                else
                    val = fp16_to_float(A[block_start + i].v);
                out[block_start + i] = lut[norm_to_lut_index(val * inv_absmax)];
            }
        }
#else
        for (long long i = block_start; i < block_end; ++i) {
            float val;
            if constexpr (std::is_same<T, float>::value)
                val = A[i];
            else if constexpr (std::is_same<T, bf16_t>::value)
                val = bf16_to_float(A[i].v);
            else
                val = fp16_to_float(A[i].v);
            out[i] = lut[norm_to_lut_index(val * inv_absmax)];
        }
#endif
    }
}

void quantize_cpu(float* code, float* A, float* absmax, unsigned char* out, long long blocksize, long long n) {
    quantize_cpu_impl<float>(code, A, absmax, out, blocksize, n);
}

void quantize_cpu_bf16(float* code, bf16_t* A, float* absmax, unsigned char* out, long long blocksize, long long n) {
    quantize_cpu_impl<bf16_t>(code, A, absmax, out, blocksize, n);
}

void quantize_cpu_fp16(float* code, fp16_t* A, float* absmax, unsigned char* out, long long blocksize, long long n) {
    quantize_cpu_impl<fp16_t>(code, A, absmax, out, blocksize, n);
}

#if !defined(BNB_CPU_PORTABLE) && defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#pragma GCC pop_options
#endif

#if defined(__AVX512F__) && defined(__AVX512BF16__)

#define CVT_BF16_TO_FP32(a) _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(a), 16))

template <typename scalar_t, int BLOCK_M, int BLOCK_N, int DATA_TYPE> struct tinygemm_kernel_nn {
    static inline void apply(
        const scalar_t*, const unsigned char*, scalar_t*, const scalar_t*, int64_t, int, int64_t, int64_t, int64_t,
        int64_t, int64_t
    ) {
        static_assert(sizeof(scalar_t) == 0, "tinygemm_kernel_nn primary template should never be instantiated");
    }
};

template <int BLOCK_M, int BLOCK_N, int DATA_TYPE> struct tinygemm_kernel_nn<bf16_t, BLOCK_M, BLOCK_N, DATA_TYPE> {
    static inline void apply(
        const bf16_t* __restrict__ A, const unsigned char* __restrict__ B, bf16_t* __restrict__ C,
        const bf16_t* __restrict__ Bs, int64_t K, int group_size, int64_t lda, int64_t ldb, int64_t ldc,
        int64_t strideBz, int64_t strideBs
    ) {
        static_assert(BLOCK_N % 32 == 0);
        constexpr int ROWS = BLOCK_M;      // 32
        constexpr int COLS = BLOCK_N / 16; // 2

        // prefetch distance
        constexpr int PREFETCH_SIZE_K = 16 * 4;

        __m512bh va;
        __m512bh vb[COLS];
        __m512 vc[ROWS * COLS];
        __m512 vc_master[ROWS * COLS];

        __m256i mask = _mm256_set1_epi8(0xF); // lower 4 bit
        __m256i fifteen = _mm256_set1_epi8(15);
        __m512i lut = DATA_TYPE == 1
                          ? _mm512_set_epi16(
                                0x0000, -0x4180, -0x41D5, -0x4100, -0x4155, -0x4080, -0x40D5, -0x4455, 0x0000, 0x3E80,
                                0x3E2B, 0x3F00, 0x3EAB, 0x3F80, 0x3F2B, 0x3BAB, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
                                0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000
                            )
                          : _mm512_set_epi16(
                                0x0000, 0x3F80, 0x3F39, 0x3F10, 0x3EE2, 0x3EAD, 0x3E7C, 0x3E25, 0x3DA3, 0x0000, -0x4246,
                                -0x41C3, -0x416E, -0x4136, -0x40FA, -0x40CE, -0x4080, 0x0000, 0x0000, 0x0000, 0x0000,
                                0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000
                            );
        __m512 scales[COLS];
        const int64_t K2 = K >> 1;
        const int64_t lda2 = lda >> 1;
        const int64_t ldb2 = ldb;            // ldb * 2 >> 1;
        const int64_t gs2 = group_size >> 1; // 64 / 2 = 32
        const float* a_ptr = reinterpret_cast<const float*>(A);

        auto loadc = [&](auto i) {
            constexpr int col = i % COLS;
            vc_master[i] = _mm512_set1_ps(0.f);
        };
        Unroll<ROWS * COLS>{}(loadc);

        auto pre_compute = [&](auto i, int64_t kgs) {
            constexpr int row = i / COLS;
            constexpr int col = i % COLS;
            vc[i] = _mm512_set1_ps(0.f); // reset accumulator

            // load scales
            if constexpr (row == 0 && col % 2 == 0) {
                // Bs layout: [K/gs, BLOCK_N] : [strideBs, 1], dtype=bf16
                __m512i tmp = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(Bs + kgs * strideBs + col * 16));
                scales[col] = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(tmp, 0));
                scales[col + 1] = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(tmp, 1));
            }
        };
        auto compute = [&](auto i, int64_t k) {
            constexpr int row = i / COLS;
            constexpr int col = i % COLS;

            if constexpr (col == 0) {
                va = (__m512bh)(_mm512_set1_ps(a_ptr[row * lda2 + k]));
            }
            if constexpr (row == 0 && col % 2 == 0) {
                __m256i vb_u4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + k * ldb + col * 16));

                // deinterleave and lookup to BF16
                __m256i vb_i8_lo = vb_u4 & mask;
                __m256i vb_i8_hi = _mm256_srli_epi16(vb_u4, 4) & mask;
                vb_i8_lo = _mm256_add_epi8(vb_i8_lo, fifteen);
                vb_i8_hi = _mm256_add_epi8(vb_i8_hi, fifteen);
                vb[col] = (__m512bh)_mm512_permutexvar_epi16(_mm512_cvtepi8_epi16(vb_i8_lo), lut);
                vb[col + 1] = (__m512bh)_mm512_permutexvar_epi16(_mm512_cvtepi8_epi16(vb_i8_hi), lut);

                if constexpr (PREFETCH_SIZE_K > 0) {
                    _mm_prefetch(B + (k + PREFETCH_SIZE_K) * ldb2 + col * 16, _MM_HINT_T0);
                }
            }
            vc[i] = _mm512_dpbf16_ps(vc[i], va, vb[col]);
        };
        auto post_compute = [&](auto i, int64_t kgs) {
            vc_master[i] = _mm512_fmadd_ps(vc[i], scales[i % COLS], vc_master[i]);
        };
        for (int64_t k = 0; k < K2; k += gs2) {
            Unroll<ROWS * COLS>{}(pre_compute, k / gs2);
            for (int64_t k_offset = 0; k_offset < gs2; ++k_offset) {
                Unroll<ROWS * COLS>{}(compute, k + k_offset);
            }
            Unroll<ROWS * COLS>{}(post_compute, k / gs2);
        }

        auto storec = [&](auto i) {
            constexpr int row = i / COLS;
            constexpr int col = i % COLS;
            if constexpr (col % 2 == 0) {
                _mm512_storeu_si512(
                    reinterpret_cast<__m512i*>(C + row * ldc + col * 16),
                    (__m512i)(_mm512_cvtne2ps_pbh(vc_master[i + 1], vc_master[i]))
                );
            }
        };
        Unroll<ROWS * COLS>{}(storec);
    }
};

#define LAUNCH_TINYGEMM_KERNEL_NN(MB_SIZE, NB_SIZE, DATA_TYPE)                                                         \
    tinygemm_kernel_nn<scalar_t, MB_SIZE, NB_SIZE, DATA_TYPE>::apply(                                                  \
        A + mb_start * lda, B + nb_start, C + mb_start * ldc + nb_start, Bs + nb_start, K, group_size, lda, ldb, ldc,  \
        strideBz, strideBs                                                                                             \
    );

template <typename scalar_t, int DATA_TYPE>
void tinygemm_kernel(
    const scalar_t* __restrict__ A, const unsigned char* __restrict__ B, scalar_t* __restrict__ C,
    const scalar_t* __restrict__ Bs, scalar_t* __restrict__ Btmp, float* __restrict__ Ctmp, int64_t M, int64_t N,
    int64_t K, int group_size, int64_t lda, int64_t ldb, int64_t ldc, int64_t strideBz, int64_t strideBs
) {
    constexpr int64_t BLOCK_M = 4;
    constexpr int64_t BLOCK_N = 64;
    const int64_t MB = div_up(M, BLOCK_M);
    const int64_t NB = div_up(N, BLOCK_N);
    for (int mb = 0; mb < MB; ++mb) {
        int64_t mb_start = mb * BLOCK_M;
        int64_t mb_size = std::min(BLOCK_M, M - mb_start);
        for (int64_t nb = 0; nb < NB; ++nb) {
            int64_t nb_start = nb * BLOCK_N;
            int64_t nb_size = std::min(BLOCK_N, N - nb_start);

            switch (mb_size << 4 | nb_size >> 4) {
            // mb_size = 1
            case 0x12:
                LAUNCH_TINYGEMM_KERNEL_NN(1, 32, DATA_TYPE);
                break;
            case 0x14:
                LAUNCH_TINYGEMM_KERNEL_NN(1, 64, DATA_TYPE);
                break;
            // mb_size = 2
            case 0x22:
                LAUNCH_TINYGEMM_KERNEL_NN(2, 32, DATA_TYPE);
                break;
            case 0x24:
                LAUNCH_TINYGEMM_KERNEL_NN(2, 64, DATA_TYPE);
                break;
            // mb_size = 3
            case 0x32:
                LAUNCH_TINYGEMM_KERNEL_NN(3, 32, DATA_TYPE);
                break;
            case 0x34:
                LAUNCH_TINYGEMM_KERNEL_NN(3, 64, DATA_TYPE);
                break;
            // mb_size = 4
            case 0x42:
                LAUNCH_TINYGEMM_KERNEL_NN(4, 32, DATA_TYPE);
                break;
            case 0x44:
                LAUNCH_TINYGEMM_KERNEL_NN(4, 64, DATA_TYPE);
                break;
            default: {
                std::fprintf(
                    stderr, "[bitsandbytes] Unexpected block size %lldx%lld\n", (long long)mb_size, (long long)nb_size
                );
                std::abort(); // or return; if you prefer silent exit
            }
            }
        }
    }
}

template <typename T, int DATA_TYPE>
void gemv_4bit_inference(
    int64_t M, int64_t N, int64_t K, const T* __restrict__ x, const unsigned char* __restrict__ w,
    const T* __restrict__ absmax, T* __restrict__ out, int64_t blocksize, int64_t x_stride, int64_t out_stride
) {
    constexpr int64_t BLOCK_M = block_size_m(); // 32
    constexpr int64_t BLOCK_N = block_size_n(); // 32
    const int64_t MB = div_up(M, BLOCK_M);      // （x + y -1）/ y, res = 1 when M <= 32
    const int64_t NB = div_up(N, BLOCK_N);
    // TODO: enable brgemm in the future.
    // const bool use_brgemm = M > 4;
    // const bool use_brgemm_dequant_out = M > 512;
    // T* Btmp_start = nullptr;
    // l2 cache block for n
    int64_t cache_blocks_nb = get_cache_blocks<T>(BLOCK_N * K);
    parallel_2d(MB, NB, [&](int64_t begin_mb, int64_t end_mb, int64_t begin_nb, int64_t end_nb) {
        // for brgemm, use float32 for accumulate
        alignas(64) float Ctmp[BLOCK_M * BLOCK_N];
        alignas(64) T Btmp_inner[BLOCK_N * BLOCK_K]; // BLOCK_K = 128
        for (int64_t nbb = begin_nb; nbb < end_nb; nbb += cache_blocks_nb) {
            for (int64_t mb = begin_mb; mb < end_mb; ++mb) { // 0-1
                for (int64_t nb = nbb; nb < std::min(nbb + cache_blocks_nb, end_nb); ++nb) {
                    int64_t mb_start = mb * BLOCK_M; // 0
                    int64_t mb_size = std::min(M - mb_start, BLOCK_M);
                    int64_t nb_start = nb * BLOCK_N;
                    int64_t nb_size = std::min(N - nb_start, BLOCK_N);
                    tinygemm_kernel<T, DATA_TYPE>(
                        /*   A  */ x + mb_start * x_stride,
                        /*   B  */ w + nb_start * K / 2, // divide by 2 since w is u4 packed in u8, K is w.size(1) * 2
                        /*   C  */ out + mb_start * out_stride + nb_start,
                        /*  Bs  */ absmax + nb_start,
                        /* Btmp */ Btmp_inner,
                        /* Ctmp */ Ctmp,
                        /*   M  */ mb_size,
                        /*   N  */ nb_size,
                        /*   K  */ K,
                        /*  gs  */ blocksize, // group_size
                        /* lda  */ x_stride,
                        /* ldb  */ nb_size,
                        /* ldc  */ out_stride,
                        /* sBz  */ N,
                        /* sBs  */ N
                    );
                }
            }
        }
        // if (use_brgemm) {
        //     at::native::cpublas::brgemm_release();
        // }
    });
}
#endif

//==============================================================
//                   TEMPLATE DEFINITIONS
//==============================================================

template void dequantizeBlockwise8bitCpu<float>(
    float* code, unsigned char* A, const float* absmax, float* out, long long blocksize, long long n
);
template void dequantizeBlockwise8bitCpu<fp16_t>(
    float* code, unsigned char* A, const float* absmax, fp16_t* out, long long blocksize, long long n
);
template void dequantizeBlockwise8bitCpu<bf16_t>(
    float* code, unsigned char* A, const float* absmax, bf16_t* out, long long blocksize, long long n
);

template void dequantizeBlockwise4bitCpu<float, FP4>(
    unsigned char* A, const float* absmax, float* out, long long blocksize, long long m, long long n
);
template void dequantizeBlockwise4bitCpu<float, NF4>(
    unsigned char* A, const float* absmax, float* out, long long blocksize, long long m, long long n
);

template void dequantizeBlockwise4bitCpu<fp16_t, FP4>(
    unsigned char* A, const float* absmax, fp16_t* out, long long blocksize, long long m, long long n
);
template void dequantizeBlockwise4bitCpu<fp16_t, NF4>(
    unsigned char* A, const float* absmax, fp16_t* out, long long blocksize, long long m, long long n
);

template void dequantizeBlockwise4bitCpu<bf16_t, FP4>(
    unsigned char* A, const float* absmax, bf16_t* out, long long blocksize, long long m, long long n
);
template void dequantizeBlockwise4bitCpu<bf16_t, NF4>(
    unsigned char* A, const float* absmax, bf16_t* out, long long blocksize, long long m, long long n
);

#if defined(__AVX512F__) && defined(__AVX512BF16__)
template void gemv_4bit_inference<bf16_t, FP4>(
    int64_t M, int64_t N, int64_t K, const bf16_t* __restrict__ x, const unsigned char* __restrict__ w,
    const bf16_t* __restrict__ absmax, bf16_t* __restrict__ out, int64_t blocksize, int64_t x_stride, int64_t out_stride
);
template void gemv_4bit_inference<bf16_t, NF4>(
    int64_t M, int64_t N, int64_t K, const bf16_t* __restrict__ x, const unsigned char* __restrict__ w,
    const bf16_t* __restrict__ absmax, bf16_t* __restrict__ out, int64_t blocksize, int64_t x_stride, int64_t out_stride
);
#endif

// ============================================================================
// 4-bit blockwise quantization (FP4 / NF4) and int8 vector quantization.
// CPU ports of kQuantizeBlockwiseSmall and kInt8VectorQuant; previously these
// ops had no CPU implementation at all. AVX2 is used when available (which is
// also the requirement level of the i5-10400 / R5-4500U target machines).
// ============================================================================

namespace {

inline unsigned char scalar_quant_4bit(float x, int data_type) {
    return data_type == 1 ? scalar_quant_fp4(x) : scalar_quant_nf4(x);
}

template <typename T>
void quantize_4bit_cpu_impl(
    const T* A, float* absmax, unsigned char* out, long long blocksize, long long m, long long n, int data_type
) {
    if (blocksize <= 0 || m < 0 || n <= 0)
        return;
    const long long total = m * n;
    if (data_type != FP4 && data_type != NF4)
        return;

#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    if (has_avx2_cpu() && blocksize % 8 == 0) {
        if (data_type == FP4)
            avx2_quantize_4bit<T, FP4>(A, absmax, out, blocksize, m, n);
        else
            avx2_quantize_4bit<T, NF4>(A, absmax, out, blocksize, m, n);
        return;
    }
#endif

    const long long num_blocks = (total + blocksize - 1) / blocksize;
    BNB_OMP_PARALLEL_FOR
    for (long long b = 0; b < num_blocks; ++b) {
        const long long start = b * blocksize;
        const long long end = std::min(start + blocksize, total);
        float am = scalar_absmax<T>(A + start, end - start, 0.0f);
        absmax[b] = am;
        if (am == 0.0f) {
            // CUDA semantics: 0 * (1/0) = NaN, all NaN comparisons false -> code 0
            std::memset(out + start / 2, 0, (end - start + 1) / 2);
            continue;
        }
        const float inv = 1.0f / am;
        auto to_float = [](const T& v) -> float {
            if constexpr (std::is_same<T, float>::value)
                return v;
            else if constexpr (std::is_same<T, bf16_t>::value)
                return bf16_to_float(v.v);
            else
                return fp16_to_float(v.v);
        };
        for (long long i = start; i + 1 < end; i += 2) {
            unsigned char hi, lo;
            if (data_type == FP4) {
                hi = scalar_quant_fp4(to_float(A[i]) * inv), lo = scalar_quant_fp4(to_float(A[i + 1]) * inv);
            } else {
                hi = scalar_quant_nf4(to_float(A[i]) * inv), lo = scalar_quant_nf4(to_float(A[i + 1]) * inv);
            }
            out[i >> 1] = (hi << 4) | lo;
        }
        if ((end - start) & 1) { // odd tail (only possible for the last block)
            float v;
            if constexpr (std::is_same<T, float>::value)
                v = A[end - 1];
            else if constexpr (std::is_same<T, bf16_t>::value)
                v = bf16_to_float(A[end - 1].v);
            else
                v = fp16_to_float(A[end - 1].v);
            unsigned char code = scalar_quant_4bit(v * inv, data_type);
            out[(end - 1) >> 1] = (out[(end - 1) >> 1] & 0x0F) | (code << 4);
        }
    }
}

// ---- v3 decode, M == 1 path (2026-09-22) ----------------------------------
// See D:\work\membw\NF4_V3_DECODE_WIN.md for the full measurements.
//
// Two independent defects in avx2_nibbles_to_lut32, both fixed here:
//
//  1) It loads only SIXTEEN packed bytes via castsi128_si256, so the upper
//     128-bit lane of every register is dead -- half of every pshufb and every
//     transpose step computes zero.  A plain 256-bit load of 32 packed bytes
//     fills both lanes: ql = [k0..k15 | k32..k47], qh = [k16..k31 | k48..k63].
//     That alone is 1.30x.
//
//  2) It accumulates eight FMAs into a SINGLE __m256, which on Zen2 is a serial
//     chain of latency 4 each = 32 cycles per 64 elements.  Measured 37 cycles
//     for a loop issuing only ~55 instructions, so the FMA latency, not the
//     port throughput, was the limit.  Four independent accumulators cut it to
//     0.0699 ns/element.
//
// Measured (K=4096, real Qwen3-8B weights, OMP=4):
//   inner loop   2.85x   GEMV 2.33x (24.4 / 22.9 / 19.4 GB/s vs 9.9 / 9.7 / 8.9)
//   end to end   1.65x (2.731 vs 1.660 token/s)
//   perplexity   7.6010 -> 7.6341 (+0.44%) — 2026-10-27 审计定稿口径如下，
//                这几行**不是 v3 的困惑度证据**（证据路径不覆盖交付路径）：
//                  * 该 PPL 的 v3 那一列是 `NF4_KERNEL=v3` 走**外部研究 DLL**
//                    (`membw/kvariant_lut2.dll:gemv_nf4_v3`，见 `load_qwen8b_nf4.py`)，
//                    不是本文件的内置路径；本文件的内置 v3 只在
//                    `M == 1 && blocksize == 64 && K % 64 == 0` 时生效，M=64 走 m0 += 4；
//                  * `ppl_check.py` 的块步长 `CHUNK` 实际取 `ids[i:i+CHUNK+1]` ⇒ forward 的
//                    **M = CHUNK+1**（默认 64 ⇒ M=65），与文档里"块长 63/M=64"也对不上；
//                    ⇒ 那份 PPL 既非内置 v3，也完全没覆盖 decode 的 M=1 路径；
//                  * 交付路径的证据是**误差界**：发布物 float64 差分 rel_rms 1.9e-7~4.3e-7
//                    (115 用例，含 padding/边界/NaN/inf)，与本文 L2 4.4e-07 一致
//                    ⇒ logit ~1e-6 ⇒ ppl ≲1e-6（0.0001%），比 +0.44% 小四个数量级
//                    ⇒ **+0.44% 不来自 v3 数值差异，其来源未解释**；
//                  * 若要实测交付路径：必须 M==1 逐 token decode 且走内置 kernel；
//                    另注意 8 token 贪心是超敏判据（逐位置一致率约 91%），不宜当质量判据。
//                码本未动、除求和顺序外逐位正确，这一点不变。
//
// The k order inside a 64-element group comes out scrambled, so the activation
// is pre-permuted once per layer; every output register still covers eight
// CONSECUTIVE k, hence A is loaded at the matching offset.
//
// Requires blocksize == 64 and K % 64 == 0.  Applied only for M == 1: for M > 1
// the existing m0 += 4 loop amortises the decode over four rows, which this
// one-row-at-a-time structure does not.  (An earlier attempt at reusing one
// decode across M rows was measured as a net loss above M=8 -- see the comment
// in gemv_4bit_inference_cpu_impl -- and this round independently reproduced
// that crossover.)
//
// 🔴 2026-09-27 【ARM64 构建修复】本段原先**没有任何守卫**，整组 AVX2 函数
//    （g_perm64 / ensure_perm64 / avx2_gemv_4bit_inference_v3_f32）在 ARM64 上
//    也会被无条件编译，于是 clang 报 `unknown type name '__m128i'` —— 在 Termux
//    上实测 20 个错误后停止。它唯一的使用点在 gemv_4bit_inference_cpu_impl 里，
//    而那个调用点**本来就在同款守卫内**（原 2205 行），所以这一段是单纯漏了守卫，
//    不是有意跨架构。补上后与文件里其余 AVX2 段（如 2784、3176）写法一致。
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif

// 🔴 2026-10-27 【数据竞争修复】原先这里是 `static int g_perm64[64]` + `g_perm64_ready`
//    的惰性初始化：`ensure_perm64()` 没有任何同步，多线程首次并发进 v3 时，一个线程
//    可能先看到 ready=true 再读到**半初始化**的表（C++ 内存模型下是数据竞争/UB；表内容
//    虽然确定，但"各线程只写相同值"属于侥幸，不构成正确性保证——编译器/CPU 都可能把
//    ready 的发布提前到填表完成之前）。现在改成**编译期常量表**：没有惰性初始化、
//    没有共享可写状态、没有发布顺序问题，v3 每次调用也少一个分支。
//    数值与原循环逐项一致（原循环：off = j<4 ? (h?32+j*4:j*4) : (h?48+(j-4)*4:16+(j-4)*4)，
//    写入 g_perm64[j*8+h*4+i] = off+i）。
static const int g_perm64[64] = {
    0,  1,  2,  3,  32, 33, 34, 35,
    4,  5,  6,  7,  36, 37, 38, 39,
    8,  9,  10, 11, 40, 41, 42, 43,
    12, 13, 14, 15, 44, 45, 46, 47,
    16, 17, 18, 19, 48, 49, 50, 51,
    20, 21, 22, 23, 52, 53, 54, 55,
    24, 25, 26, 27, 56, 57, 58, 59,
    28, 29, 30, 31, 60, 61, 62, 63,
};

// out[n] = sum_k A[k] * lut[nib(B[n,k/2])] * absmax[n, k/blocksize], for M == 1.
static void avx2_gemv_4bit_inference_v3_f32(
    const float* A, const unsigned char* B, const float* absmax, float* out,
    long long N, long long K, long long ldb, long long ldc, long long blocksize,
    const float* lut
) {
    const long long k2 = K >> 1;
    const long long bpr = K / blocksize;
    __m128i p0, p1, p2, p3;
    avx2_lut_planes(lut, p0, p1, p2, p3);
    const __m256i pl0 = _mm256_broadcastsi128_si256(p0);
    const __m256i pl1 = _mm256_broadcastsi128_si256(p1);
    const __m256i pl2 = _mm256_broadcastsi128_si256(p2);
    const __m256i pl3 = _mm256_broadcastsi128_si256(p3);
    const __m256i mask4 = _mm256_set1_epi8(0x0F);

    // Reusable per-thread scratch instead of malloc/free on every M==1 call
    // (a decode step calls this once per layer).
    static thread_local std::vector<float> ap_buf;
    if ((long long)ap_buf.size() < K)
        ap_buf.resize((size_t)K);
    float* ap = ap_buf.data();
    for (long long k = 0; k < K; k += 64) {
        for (int m = 0; m < 64; ++m)
            ap[k + m] = A[k + g_perm64[m]];
    }

    BNB_OMP_PARALLEL_FOR
    for (long long n = 0; n < N; ++n) {
        const unsigned char* wrow = B + n * ldb;
        const float* srow = absmax + n * bpr;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        long long k = 0, blk = 0;
        for (; k + 64 <= K; k += 64, ++blk) {
            const __m256 sv = _mm256_set1_ps(srow[blk]);
            const float* q = ap + k;
            const __m256i raw = _mm256_loadu_si256((const __m256i*)(wrow + (k >> 1)));
            const __m256i hin = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask4);
            const __m256i lon = _mm256_and_si256(raw, mask4);
            const __m256i ql = _mm256_unpacklo_epi8(hin, lon);   // k0..15  | k32..47
            const __m256i qh = _mm256_unpackhi_epi8(hin, lon);   // k16..31 | k48..63
            {
                const __m256i b0 = _mm256_shuffle_epi8(pl0, ql);
                const __m256i b1 = _mm256_shuffle_epi8(pl1, ql);
                const __m256i b2 = _mm256_shuffle_epi8(pl2, ql);
                const __m256i b3 = _mm256_shuffle_epi8(pl3, ql);
                const __m256i wl = _mm256_unpacklo_epi8(b0, b1);
                const __m256i xl = _mm256_unpacklo_epi8(b2, b3);
                const __m256i wh = _mm256_unpackhi_epi8(b0, b1);
                const __m256i xh = _mm256_unpackhi_epi8(b2, b3);
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(wl, xl)),
                                     _mm256_mul_ps(_mm256_loadu_ps(q + 0), sv), a0);
                a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(wl, xl)),
                                     _mm256_mul_ps(_mm256_loadu_ps(q + 8), sv), a1);
                a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(wh, xh)),
                                     _mm256_mul_ps(_mm256_loadu_ps(q + 16), sv), a2);
                a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(wh, xh)),
                                     _mm256_mul_ps(_mm256_loadu_ps(q + 24), sv), a3);
            }
            {
                const __m256i b0 = _mm256_shuffle_epi8(pl0, qh);
                const __m256i b1 = _mm256_shuffle_epi8(pl1, qh);
                const __m256i b2 = _mm256_shuffle_epi8(pl2, qh);
                const __m256i b3 = _mm256_shuffle_epi8(pl3, qh);
                const __m256i wl = _mm256_unpacklo_epi8(b0, b1);
                const __m256i xl = _mm256_unpacklo_epi8(b2, b3);
                const __m256i wh = _mm256_unpackhi_epi8(b0, b1);
                const __m256i xh = _mm256_unpackhi_epi8(b2, b3);
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(wl, xl)),
                                     _mm256_mul_ps(_mm256_loadu_ps(q + 32), sv), a0);
                a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(wl, xl)),
                                     _mm256_mul_ps(_mm256_loadu_ps(q + 40), sv), a1);
                a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(wh, xh)),
                                     _mm256_mul_ps(_mm256_loadu_ps(q + 48), sv), a2);
                a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(wh, xh)),
                                     _mm256_mul_ps(_mm256_loadu_ps(q + 56), sv), a3);
            }
        }
        // ldc is the stride between output ROWS (m).  With M == 1 there is a
        // single row, so the element for output column n is out[0*ldc + n].
        // Writing out[n * ldc] here overruns the buffer by a factor of ldc and
        // crashes natively with no Python traceback.
        out[n] = avx2_hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    }
}

// ---- v4 (2026-12-30): M == 1, integer dot (7-bit activation x 7-bit NF4 levels) ----
// v3 is bound by decode instructions (8 pshufb + 16 unpack + 8 mul + 8 fma per 64
// weights, ~7.7 GB/s effective).  v4 quantises the activation to signed 7-bit per
// 64-block, maps the 16 levels through a byte LUT, and computes the block dot with
// vpmaddubsw + vpmaddwd.  LUT-128 in [-127,127], q in [-63,63] => a pair sum is
// <= 2*255*63 = 32130 < 32767 (no int16 saturation).  Per-layer relative RMS error
// vs fp32 (random data): ~1.2-1.5%.
static void avx2_gemv_4bit_inference_v4_f32(
    const float* A, const unsigned char* B, const float* absmax, float* out,
    long long N, long long K, long long ldb, long long ldc, long long blocksize,
    const float* lut
) {
    (void)ldc;
    const int nb = (int)(K >> 6);
    std::vector<int8_t> aq((size_t)nb * 64);
    std::vector<float> sbuf(nb), cbuf(nb);
    int8_t* aqp = aq.data();
    for (int b = 0; b < nb; ++b) {
        const float* a = A + (size_t)b * 64;
        float amax = 0.f;
        for (int i = 0; i < 64; ++i) {
            const float v = std::fabs(a[i]);
            if (v > amax) amax = v;
        }
        const float inv = amax > 0.f ? 63.f / amax : 0.f;
        const float s = amax > 0.f ? amax / 63.f : 0.f;
        int32_t sq = 0;
        int8_t* dst = aqp + (size_t)b * 64;
        // Scrambled layout matching _mm256_unpacklo/hi_epi8(hi, lo) per 128-bit lane:
        // bytes [0..15]=A[0..15], [16..31]=A[32..47], [32..47]=A[16..31], [48..63]=A[48..63]
        for (int h = 0; h < 2; ++h) {
            const int s0 = h ? 16 : 0, d0 = h ? 32 : 0;
            const int s1 = h ? 48 : 32, d1 = h ? 48 : 16;
            for (int i = 0; i < 16; ++i) {
                long v = std::lrintf(a[s0 + i] * inv);
                if (v > 63) v = 63; if (v < -63) v = -63;
                dst[d0 + i] = (int8_t)v; sq += (int32_t)v;
                long v2 = std::lrintf(a[s1 + i] * inv);
                if (v2 > 63) v2 = 63; if (v2 < -63) v2 = -63;
                dst[d1 + i] = (int8_t)v2; sq += (int32_t)v2;
            }
        }
        // q ~ A/(amax/63); LUT-128 ~ level*127
        //   s_w * level * A = s_w * (amax/63) * q * (LUT-128)/127
        const float f = 1.f / 127.f;
        sbuf[b] = s * f;
        cbuf[b] = 128.f * (float)sq * s * f;
    }
    alignas(16) uint8_t wl[16];
    for (int i = 0; i < 16; ++i) {
        long v = std::lrintf(lut[i] * 127.f) + 128;
        if (v < 0) v = 0; if (v > 255) v = 255;
        wl[i] = (uint8_t)v;
    }
    const __m256i tbl = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)wl));
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    BNB_OMP_PARALLEL_FOR
    for (long long n = 0; n < N; ++n) {
        const unsigned char* wrow = B + n * ldb;
        const float* srow = absmax + n * nb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        float accs0 = 0.f, accs1 = 0.f;
        for (int b = 0; b < nb; ++b) {
            const __m256i raw = _mm256_loadu_si256((const __m256i*)(wrow + (size_t)b * 32));
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask4);
            const __m256i lo = _mm256_and_si256(raw, mask4);
            const __m256i q0 = _mm256_shuffle_epi8(tbl, _mm256_unpacklo_epi8(hi, lo));
            const __m256i q1 = _mm256_shuffle_epi8(tbl, _mm256_unpackhi_epi8(hi, lo));
            const __m256i a0 = _mm256_loadu_si256((const __m256i*)(aqp + (size_t)b * 64));
            const __m256i a1 = _mm256_loadu_si256((const __m256i*)(aqp + (size_t)b * 64 + 32));
            const __m256i t0 = _mm256_maddubs_epi16(q0, a0);
            const __m256i t1 = _mm256_maddubs_epi16(q1, a1);
            const __m256i s = _mm256_add_epi32(_mm256_madd_epi16(t0, ones),
                                               _mm256_madd_epi16(t1, ones));
            const float sw = srow[b];
            const __m256 f = _mm256_cvtepi32_ps(s);
            if (b & 1) {
                acc1 = _mm256_fmadd_ps(f, _mm256_set1_ps(sw * sbuf[b]), acc1);
                accs1 = std::fmaf(-sw, cbuf[b], accs1);
            } else {
                acc0 = _mm256_fmadd_ps(f, _mm256_set1_ps(sw * sbuf[b]), acc0);
                accs0 = std::fmaf(-sw, cbuf[b], accs0);
            }
        }
        out[n] = avx2_hsum(_mm256_add_ps(acc0, acc1)) + (accs0 + accs1);
    }
}

// ---- v5 (2026-12-30): M == 1, 16-bit exact-ish integer dot ----
// Weight LUT int16 = round(level*4095) (Q12), activation int16 = round(A*32767/amax)
// (Q15), vpmaddwd + vpaddd.  Lane sums 8 products: 8*4095*32767 = 1.07e9 < 2^31
// (no overflow).  Per-layer rel RMS vs fp32: ~1e-4 (vs 1.2e-2 for v4).
static void avx2_gemv_4bit_inference_v5_f32(
    const float* A, const unsigned char* B, const float* absmax, float* out,
    long long N, long long K, long long ldb, long long ldc, long long blocksize,
    const float* lut
) {
    (void)ldc; (void)blocksize;
    const int nb = (int)(K >> 6);
    std::vector<int16_t> act((size_t)nb * 64);
    std::vector<float> sbuf(nb);
    for (int b = 0; b < nb; ++b) {
        const float* a = A + (size_t)b * 64;
        float amax = 0.f;
        for (int i = 0; i < 64; ++i) { float v = std::fabs(a[i]); if (v > amax) amax = v; }
        const float inv = amax > 0.f ? 32767.f / amax : 0.f;
        sbuf[b] = (amax > 0.f ? amax / 32767.f : 0.f) / 4095.f;
        int16_t* dst = act.data() + (size_t)b * 64;
        // scrambled layout matching the int16 unpack order:
        // w0=[0..7|32..39], w1=[8..15|40..47], w2=[16..23|48..55], w3=[24..31|56..63]
        static const int lomap[4] = {0, 32, 8, 40};
        for (int j = 0; j < 4; ++j) {
            const int base = 16 * j;
            const int dlo = lomap[j], dhi = dlo + 16;
            for (int m = 0; m < 8; ++m) {
                long v = std::lrintf(a[base + m] * inv);
                if (v > 32767) v = 32767; if (v < -32767) v = -32767;
                dst[dlo + m] = (int16_t)v;
                long v2 = std::lrintf(a[base + 8 + m] * inv);
                if (v2 > 32767) v2 = 32767; if (v2 < -32767) v2 = -32767;
                dst[dhi + m] = (int16_t)v2;
            }
        }
    }
    alignas(16) uint8_t wlo8[16], whi8[16];
    for (int i = 0; i < 16; ++i) {
        long v = std::lrintf(lut[i] * 4095.f);
        if (v > 4095) v = 4095; if (v < -4095) v = -4095;
        const uint16_t uv = (uint16_t)(int16_t)v;
        wlo8[i] = (uint8_t)(uv & 0xFF); whi8[i] = (uint8_t)(uv >> 8);
    }
    const __m256i tbl_lo = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)wlo8));
    const __m256i tbl_hi = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)whi8));
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    BNB_OMP_PARALLEL_FOR
    for (long long n = 0; n < N; ++n) {
        const unsigned char* wrow = B + n * ldb;
        const float* srow = absmax + n * nb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const __m256i raw = _mm256_loadu_si256((const __m256i*)(wrow + (size_t)b * 32));
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask4);
            const __m256i lo = _mm256_and_si256(raw, mask4);
            const __m256i c0 = _mm256_unpacklo_epi8(hi, lo);
            const __m256i c1 = _mm256_unpackhi_epi8(hi, lo);
            const __m256i t0l = _mm256_shuffle_epi8(tbl_lo, c0);
            const __m256i t0h = _mm256_shuffle_epi8(tbl_hi, c0);
            const __m256i t1l = _mm256_shuffle_epi8(tbl_lo, c1);
            const __m256i t1h = _mm256_shuffle_epi8(tbl_hi, c1);
            const __m256i w0 = _mm256_unpacklo_epi8(t0l, t0h);
            const __m256i w1 = _mm256_unpackhi_epi8(t0l, t0h);
            const __m256i w2 = _mm256_unpacklo_epi8(t1l, t1h);
            const __m256i w3 = _mm256_unpackhi_epi8(t1l, t1h);
            const int16_t* ab = act.data() + (size_t)b * 64;
            const __m256i a0 = _mm256_loadu_si256((const __m256i*)(ab + 0));
            const __m256i a1 = _mm256_loadu_si256((const __m256i*)(ab + 16));
            const __m256i a2 = _mm256_loadu_si256((const __m256i*)(ab + 32));
            const __m256i a3 = _mm256_loadu_si256((const __m256i*)(ab + 48));
            const __m256i s = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_madd_epi16(w0, a0), _mm256_madd_epi16(w1, a1)),
                _mm256_add_epi32(_mm256_madd_epi16(w2, a2), _mm256_madd_epi16(w3, a3)));
            const float scale = srow[b] * sbuf[b];
            const __m256 f = _mm256_cvtepi32_ps(s);
            if (b & 1) acc1 = _mm256_fmadd_ps(f, _mm256_set1_ps(scale), acc1);
            else acc0 = _mm256_fmadd_ps(f, _mm256_set1_ps(scale), acc0);
        }
        out[n] = avx2_hsum(_mm256_add_ps(acc0, acc1));
    }
}

#if defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // AVX2 available (v3 M==1 GEMV group)

template <typename T>
void gemv_4bit_inference_cpu_impl(
    const T* A, const unsigned char* B, const float* absmax, T* out, long long M, long long N, long long K,
    long long lda, long long ldb, long long ldc, long long blocksize, int data_type
) {
    if (M <= 0 || N <= 0 || K <= 0 || blocksize <= 0)
        return;
    if (data_type != FP4 && data_type != NF4)
        return;
    // 🔴 2026-10-27 【标量回退的越界读】absmax 的行主索引是
    //     absmax[n * (K / blocksize) + k / blocksize]，用的是**截断除法**。K 不能被
    //     blocksize 整除时，最后一个不完整 block 的索引会多推进一格、读到本行之外的
    //     1 个 float（实测 K=4096、blocksize=48 时输出 1.6e+32，正好命中我们在 absmax
    //     尾部摆的 1e30 哨兵）。
    //     AVX2 快路本来就有 `K % blocksize == 0` 守卫（下面那行），但**标量回退没有**，
    //     于是"不整除"这个非法组合恰好被分派到最不设防的那条路上。这里在入口统一挡掉：
    //     C API 没有错误通道，契约就是 K 必须被 blocksize 整除（Python 层 quantize_4bit
    //     会保证这一点），不满足时不写出垃圾结果。
    if (K % blocksize != 0)
        return;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    // fast path assumes one scale broadcast covers each 8-element decode
    // group, i.e. blocksize is a multiple of 8; other blocks fall back to scalar
    if (has_avx2_cpu() && (K & 1) == 0 && K % blocksize == 0 && (blocksize & 7) == 0) {
        // ---- 大 M 分档：2026-09-22 实测【融合路径一直赢到 M=64】----
        // 我一度加过一条"权重行解码一次、对全部 M 行复用"的路径，实测【负优化】，已撤：
        //        M     融合     行复用   行/融合
        //        8    4.71     3.55     0.75x   （唯一赢的一格，但 M=8 用不到它）
        //       17    7.79    11.83     1.52x
        //       32   16.20    19.75     1.22x
        //       64   28.79    35.73     1.24x
        //       192  85.78   123.36     1.44x
        // 原因：行复用把权重解码从 O(M/4) 降到 O(1)，但代价是 A 被【每个输出列重读一次】
        //       ⇒ A 流量变成 O(N·M·K)。M=17、K=N=4096 时就是 1.14 GB，远比重新解码权重贵。
        // ⇒ 保留原融合路径，只把【Python 层的分档阈值】从 16 提到 64（那里才是真问题）。
        // 实测三方交叉点（K=N=4096）：
        //        M<=64 : 融合最快（M=17 时比 default 快 3.4x）
        //        M>=96 : default(反量化+oneDNN) 反超
        // ---- v3 (2026-09-22): M == 1, blocksize 64, K % 64 == 0 ----
        // Dual-lane 64-element decode with four independent accumulators.
        // 2.85x on the inner loop, 2.33x on the real GEMV, 1.65x end to end,
        // perplexity unchanged (+0.44%).  Restricted to M == 1 because the
        // m0 += 4 loop below amortises one decode over four rows.
        //
        // The guard must be `if constexpr`: a plain `if` still requires the
        // body to compile for every T, and A is const T* here (C2664).
        if constexpr (std::is_same<T, float>::value) {
            if (M == 1 && blocksize == 64 && K % 64 == 0 && N > 0 && lda == K) {
                const float* lut = (data_type == FP4) ? fp4_lut : nf4_lut;
                // opt-in while being validated on real models; read the env each call so a
                // single loaded model can A/B the kernels (getenv is ~0.1 us vs ms per layer).
                int m1_mode = 3;
                const char* e4 = std::getenv("BNB_NF4_M1_V4");
                if (e4 != nullptr && e4[0] != '\0' && e4[0] != '0') m1_mode = 4;
                const char* e5 = std::getenv("BNB_NF4_M1_V5");
                if (e5 != nullptr && e5[0] != '\0' && e5[0] != '0') m1_mode = 5;
                if (m1_mode == 4) {
                    avx2_gemv_4bit_inference_v4_f32(A, B, absmax, out, N, K, ldb, ldc,
                                                    blocksize, lut);
                } else if (m1_mode == 5) {
                    avx2_gemv_4bit_inference_v5_f32(A, B, absmax, out, N, K, ldb, ldc,
                                                    blocksize, lut);
                } else {
                    avx2_gemv_4bit_inference_v3_f32(A, B, absmax, out, N, K, ldb, ldc,
                                                    blocksize, lut);
                }
                return;
            }
        }
        if (data_type == FP4)
            avx2_gemv_4bit_inference<T, FP4>(A, B, absmax, out, M, N, K, lda, ldb, ldc, blocksize);
        else
            avx2_gemv_4bit_inference<T, NF4>(A, B, absmax, out, M, N, K, lda, ldb, ldc, blocksize);
        return;
    }
#endif
    if (data_type == FP4)
        scalar_gemv_4bit_inference<T, FP4>(A, B, absmax, out, M, N, K, lda, ldb, ldc, blocksize);
    else
        scalar_gemv_4bit_inference<T, NF4>(A, B, absmax, out, M, N, K, lda, ldb, ldc, blocksize);
}

} // namespace

// ---- public entry points for the fp16-weight GEMV ----
// W is a row-major fp16 weight matrix (N rows, each `ldb` elements => pass ldb = K),
// so there is no absmax/blocksize: fp16 IS the storage format, not a quantized code.
template <typename T>
static void gemv_fp16w_inference_cpu_impl(
    const T* A, const unsigned short* W, T* out, long long M, long long N, long long K,
    long long lda, long long ldb, long long ldc
) {
    if (M <= 0 || N <= 0 || K <= 0)
        return;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    if (has_avx2_cpu() && ldb >= K) {
        avx2_gemv_fp16w_inference<T>(A, W, out, M, N, K, lda, ldb, ldc);
        return;
    }
#endif
    BNB_OMP_PARALLEL_FOR
    for (long long n = 0; n < N; ++n) {
        const unsigned short* wrow = W + n * ldb;
        for (long long m = 0; m < M; ++m) {
            float acc = 0.0f;
            for (long long k = 0; k < K; ++k) {
                float w = fp16_to_float(wrow[k]);
                float xv;
                if constexpr (std::is_same<T, float>::value)
                    xv = A[m * lda + k];
                else if constexpr (std::is_same<T, bf16_t>::value)
                    xv = bf16_to_float(A[m * lda + k].v);
                else
                    xv = fp16_to_float(A[m * lda + k].v);
                acc += w * xv;
            }
            if constexpr (std::is_same<T, float>::value)
                out[m * ldc + n] = acc;
            else if constexpr (std::is_same<T, bf16_t>::value)
                out[m * ldc + n] = float_to_bf16(acc);
            else
                out[m * ldc + n] = float_to_fp16(acc);
        }
    }
}

void gemv_fp16w_inference_cpu_fp32(
    float* A, unsigned short* W, float* out, long long M, long long N, long long K,
    long long lda, long long ldb, long long ldc
) {
    gemv_fp16w_inference_cpu_impl<float>(A, W, out, M, N, K, lda, ldb, ldc);
}

void gemv_fp16w_inference_cpu_bf16(
    bf16_t* A, unsigned short* W, bf16_t* out, long long M, long long N, long long K,
    long long lda, long long ldb, long long ldc
) {
    gemv_fp16w_inference_cpu_impl<bf16_t>(A, W, out, M, N, K, lda, ldb, ldc);
}

void gemv_fp16w_inference_cpu_fp16(
    fp16_t* A, unsigned short* W, fp16_t* out, long long M, long long N, long long K,
    long long lda, long long ldb, long long ldc
) {
    gemv_fp16w_inference_cpu_impl<fp16_t>(A, W, out, M, N, K, lda, ldb, ldc);
}

void gemv_4bit_inference_cpu_fp32(
    float* A, unsigned char* B, const float* absmax, float* out, long long M, long long N, long long K,
    long long lda, long long ldb, long long ldc, long long blocksize, int data_type
) {
    gemv_4bit_inference_cpu_impl<float>(A, B, absmax, out, M, N, K, lda, ldb, ldc, blocksize, data_type);
}

void gemv_4bit_inference_cpu_bf16(
    bf16_t* A, unsigned char* B, const float* absmax, bf16_t* out, long long M, long long N, long long K,
    long long lda, long long ldb, long long ldc, long long blocksize, int data_type
) {
    gemv_4bit_inference_cpu_impl<bf16_t>(A, B, absmax, out, M, N, K, lda, ldb, ldc, blocksize, data_type);
}

void gemv_4bit_inference_cpu_fp16(
    fp16_t* A, unsigned char* B, const float* absmax, fp16_t* out, long long M, long long N, long long K,
    long long lda, long long ldb, long long ldc, long long blocksize, int data_type
) {
    gemv_4bit_inference_cpu_impl<fp16_t>(A, B, absmax, out, M, N, K, lda, ldb, ldc, blocksize, data_type);
}

void quantize_4bit_cpu(
    float* A, float* absmax, unsigned char* out, long long blocksize, long long m, long long n, int data_type
) {
    quantize_4bit_cpu_impl<float>(A, absmax, out, blocksize, m, n, data_type);
}

void quantize_4bit_cpu_bf16(
    bf16_t* A, float* absmax, unsigned char* out, long long blocksize, long long m, long long n, int data_type
) {
    quantize_4bit_cpu_impl<bf16_t>(A, absmax, out, blocksize, m, n, data_type);
}

void quantize_4bit_cpu_fp16(
    fp16_t* A, float* absmax, unsigned char* out, long long blocksize, long long m, long long n, int data_type
) {
    quantize_4bit_cpu_impl<fp16_t>(A, absmax, out, blocksize, m, n, data_type);
}

template <typename T>
void int8_vector_quant_cpu_impl(
    const T* A, int8_t* out, float* rowStats, float threshold, long long rows, long long cols
) {
    if (rows <= 0 || cols <= 0)
        return;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    if (has_avx2_cpu()) {
        avx2_int8_vector_quant<T>(A, out, rowStats, threshold, rows, cols);
        return;
    }
#endif
    const bool sparse = threshold > 0.0f;
    BNB_OMP_PARALLEL_FOR
    for (long long r = 0; r < rows; ++r) {
        const T* row = A + r * cols;
        const float am = scalar_absmax<T>(row, cols, threshold);
        rowStats[r] = am;
        int8_t* orow = out + r * cols;
        if (am == 0.0f) {
            std::memset(orow, 0, cols);
            continue;
        }
        const float scale = 127.0f / am;
        for (long long i = 0; i < cols; ++i) {
            float val;
            if constexpr (std::is_same<T, float>::value)
                val = row[i];
            else if constexpr (std::is_same<T, bf16_t>::value)
                val = bf16_to_float(row[i].v);
            else
                val = fp16_to_float(row[i].v);
            if (sparse && !(std::fabs(val) < threshold))
                orow[i] = 0;
            else
                orow[i] = static_cast<int8_t>(std::lrintf(val * scale));
        }
    }
}

void int8_vector_quant_cpu(
    float* A, int8_t* out, float* rowStats, float threshold, long long rows, long long cols
) {
    int8_vector_quant_cpu_impl<float>(A, out, rowStats, threshold, rows, cols);
}

void int8_vector_quant_cpu_bf16(
    bf16_t* A, int8_t* out, float* rowStats, float threshold, long long rows, long long cols
) {
    int8_vector_quant_cpu_impl<bf16_t>(A, out, rowStats, threshold, rows, cols);
}

void int8_vector_quant_cpu_fp16(
    fp16_t* A, int8_t* out, float* rowStats, float threshold, long long rows, long long cols
) {
    int8_vector_quant_cpu_impl<fp16_t>(A, out, rowStats, threshold, rows, cols);
}

// ============================================================================
// Fused blockwise 8-bit optimizer step (CPU port of kOptimizerStatic8bit{1,2}StateBlockwise)
// ============================================================================

namespace {

constexpr int kOptBlockSize = 256;

// Exact port of quantize_2D (kernels.cu): descent from pivot 127 with bracket
// tracking; exact-midpoint ties resolve to the descent pivot. signed_map
// selects the initial lower bound (-1 for the signed state1 codebook, 0 for
// the unsigned state2 codebook). NaN input walks down to pivot 0, matching
// CUDA (all ordered comparisons false).
static inline int opt_quant_nearest(const float* qmap, float x, bool signed_map) {
    int pivot = 127, lower_pivot = 0, upper_pivot = 255;
    float lower = signed_map ? -1.0f : 0.0f, upper = 1.0f;
    float val = qmap[pivot];
    for (int i = 64; i > 0; i >>= 1) {
        if (x > val) {
            lower_pivot = pivot;
            lower = val;
            pivot += i;
        } else {
            upper_pivot = pivot;
            upper = val;
            pivot -= i;
        }
        val = qmap[pivot];
    }
    if (x > val) {
        const float midpoint = (upper + val) * 0.5f;
        return x > midpoint ? upper_pivot : pivot;
    }
    const float midpoint = (lower + val) * 0.5f;
    return x < midpoint ? lower_pivot : pivot;
}

// CUDA sign fix: if the chosen code dequantizes with the wrong sign, step one
// index toward the requested sign. unsigned-char wraparound matches CUDA.
static inline unsigned char opt_sign_fix(const float* qmap, unsigned char c, float s) {
    if (std::signbit(qmap[c]) != std::signbit(s))
        c = (unsigned char)((int)c + (s > 0.0f ? 1 : -1));
    return c;
}

// Index of the qmap entry closest to zero (used for zero-absmax blocks).
static inline unsigned char opt_zero_code(const float* qmap) {
    int best = 0;
    float bestv = std::fabs(qmap[0]);
    for (int i = 1; i < 256; ++i) {
        const float v = std::fabs(qmap[i]);
        if (v < bestv) {
            bestv = v;
            best = i;
        }
    }
    return (unsigned char)best;
}

// ---------------------------------------------------------------------------
// Exact LUT accelerator for opt_quant_nearest.
//
// The descent's result is a step function of x: the walk only ever compares
// x against thresholds of the form qmap[i] (descent pivots), the initial
// bracket constants (-1 or 0, and 1), or 0.5*(bracket + qmap[j]) (terminal
// midpoints). Between consecutive thresholds the code is constant, so a
// 64K-bin fixed-point table over [-1.03, 1.03] can answer exactly: bins whose
// +-1 neighborhood (covering the index-rounding wobble of about 2^-6 bins)
// contains a jump are marked 0xFF and resolved through the exact descent at
// runtime. Table hits are therefore bit-identical to the descent by
// construction, including exact-midpoint ties; NaN/Inf/out-of-domain lanes
// never index the table.
// ---------------------------------------------------------------------------
static void build_opt_quant_lut(const float* qmap, bool signed_map, unsigned char* lut) {
    const float init_lower = signed_map ? -1.0f : 0.0f;
    std::vector<unsigned char> flagged(kLUTSize, 0);
    auto probe = [&](float t) {
        if (!std::isfinite(t))
            return;
        const float below = std::nextafterf(t, -std::numeric_limits<float>::infinity());
        const float above = std::nextafterf(t, std::numeric_limits<float>::infinity());
        if (opt_quant_nearest(qmap, below, signed_map) == opt_quant_nearest(qmap, above, signed_map))
            return; // not a jump
        int b = (int)std::lrintf(t * 32768.0f + 32768.0f);
        if (b < 0)
            b = 0;
        else if (b > kLUTSize - 1)
            b = kLUTSize - 1;
        flagged[b > 0 ? b - 1 : 0] = 1;
        flagged[b] = 1;
        flagged[b + 1 < kLUTSize ? b + 1 : kLUTSize - 1] = 1;
    };
    for (int i = 0; i < 256; ++i) {
        probe(qmap[i]);                       // descent pivot compares
        probe((init_lower + qmap[i]) * 0.5f); // terminal midpoint vs the initial lower bracket
        probe((1.0f + qmap[i]) * 0.5f);       // terminal midpoint vs the initial upper bracket
    }
    for (int i = 0; i < 256; ++i) // terminal midpoints between two codebook entries
        for (int j = i; j < 256; ++j)
            probe((qmap[i] + qmap[j]) * 0.5f);
    for (int b = 0; b < kLUTSize; ++b)
        lut[b] = flagged[b] ? 0xFF : (unsigned char)opt_quant_nearest(qmap, (float)(b - 32768) * (1.0f / 32768.0f), signed_map);
    for (int b = kLUTSize; b < kLUTSize + 4; ++b) // gather tail padding
        lut[b] = 0xFF;
}

// LUT answer for one lane; falls back to the exact descent for fallback bins
// and for anything outside the validated domain (|x| < 1.03, finite). The
// domain test also catches NaN, matching the AVX2 path's NLT_UQ compare.
static inline int opt_quant_fast(const float* qmap, const unsigned char* lut, float x, bool signed_map) {
    if (!(std::fabs(x) < 1.03f))
        return opt_quant_nearest(qmap, x, signed_map);
    int idx = (int)std::lrintf(x * 32768.0f + 32768.0f);
    if (idx < 0)
        idx = 0;
    else if (idx > kLUTSize - 1)
        idx = kLUTSize - 1;
    const unsigned char c = lut[idx];
    return c == 0xFF ? opt_quant_nearest(qmap, x, signed_map) : c;
}

// Cache mirroring LUTCache (shared_ptr pinning so a slot eviction can never
// tear a table under an active reader), keyed additionally by signedness.
struct OptLUTCache {
    std::shared_ptr<const LUTEntry> entries[kLUTCacheSlots];
    const float* cached_maps[kLUTCacheSlots] = {};
    bool cached_signed[kLUTCacheSlots] = {};
    float cached_fingerprints[kLUTCacheSlots][4] = {};
    int next_slot = 0;

    std::shared_ptr<const LUTEntry> get_lut(const float* qmap, bool signed_map) {
        const float fp[4] = {qmap[0], qmap[1], qmap[127], qmap[255]};
        for (int i = 0; i < kLUTCacheSlots; ++i) {
            if (cached_maps[i] == qmap && cached_signed[i] == signed_map && cached_fingerprints[i][0] == fp[0] &&
                cached_fingerprints[i][1] == fp[1] && cached_fingerprints[i][2] == fp[2] &&
                cached_fingerprints[i][3] == fp[3]) {
                return entries[i];
            }
        }
        auto entry = std::make_shared<LUTEntry>();
        build_opt_quant_lut(qmap, signed_map, entry->lut);
        const int slot = next_slot;
        next_slot = (next_slot + 1) % kLUTCacheSlots;
        entries[slot] = entry;
        cached_maps[slot] = qmap;
        cached_signed[slot] = signed_map;
        for (int j = 0; j < 4; ++j)
            cached_fingerprints[slot][j] = fp[j];
        return entry;
    }
};

static OptLUTCache g_opt_lut_cache;
static std::mutex g_opt_lut_mutex;

static std::shared_ptr<const LUTEntry> get_opt_lut(const float* qmap, bool signed_map) {
    std::lock_guard<std::mutex> lock(g_opt_lut_mutex);
    return g_opt_lut_cache.get_lut(qmap, signed_map);
}

struct OptParams {
    int optimizer_id;
    float beta1, beta2, beta3, alpha, eps, lr, weight_decay, gnorm_scale;
    int step;
    float correction1, correction2, step_size;
    bool skip_zeros;
};

// per-element scalar update; returns {s1, s2, s3, update_p (bool)}
struct OptElemResult {
    float s1, s2, s3;
    bool update_p;
};

template <typename T>
static inline OptElemResult opt_update_element(
    const OptParams& P, const float* qmap1, const float* qmap2, float am1, float am2, float am3,
    unsigned char c1, unsigned char c2, unsigned char c3, float g_raw, float p_val, bool one_state
) {
    OptElemResult r{0.0f, 0.0f, 0.0f, true};
    const float gv0 = g_raw * P.gnorm_scale;

    if (!one_state) { // 2-state family: adam / ademamix
        if (!std::isfinite(g_raw)) { // CUDA: NaN/Inf grads zero both states, leave p
            r.update_p = false;
            return r;
        }
        const float gv = gv0;
        float s2 = qmap2[c2] * am2;
        s2 = s2 * P.beta2 + (1.0f - P.beta2) * gv * gv;
        float s1 = qmap1[c1] * am1;
        s1 = s1 * P.beta1 + (1.0f - P.beta1) * gv;
        r.s1 = s1;
        r.s2 = s2;
        if (P.optimizer_id == bnb_cpu_opt_ademamix) {
            float s3 = qmap1[c3] * am3;
            s3 = s3 * P.beta3 + (1.0f - P.beta3) * gv;
            r.s3 = s3;
        }
        return r;
    }

    // 1-state family: momentum / lion / rmsprop / adagrad
    r.update_p = !P.skip_zeros || g_raw != 0.0f;
    float gv = gv0;
    float s1 = qmap1[c1] * am1;
    if (r.update_p) {
        if (P.weight_decay > 0.0f && P.optimizer_id != bnb_cpu_opt_lion)
            gv += p_val * P.weight_decay; // lion decays p inside opt_update_p instead
        switch (P.optimizer_id) {
        case bnb_cpu_opt_momentum:
            s1 = (P.step == 1) ? gv : s1 * P.beta1 + gv;
            break;
        case bnb_cpu_opt_lion:
            // CUDA stashes lr*sgn(...) in the g slot for the p update below
            r.s2 = P.lr * ((s1 * P.beta1 + (1.0f - P.beta1) * gv) > 0.0f ? 1.0f
                                                                        : ((s1 * P.beta1 + (1.0f - P.beta1) * gv) < 0.0f ? -1.0f : 0.0f));
            s1 = s1 * P.beta2 + (1.0f - P.beta2) * gv;
            break;
        case bnb_cpu_opt_rmsprop:
            s1 = s1 * P.beta1 + (1.0f - P.beta1) * (gv * gv); // CUDA: ((1-beta)*(g*g))
            break;
        case bnb_cpu_opt_adagrad:
            s1 = s1 + gv * gv;
            break;
        default:
            break;
        }
    }
    r.s1 = s1;
    r.s3 = g_raw; // 1-state: rmsprop/adagrad step p with the RAW grad (CUDA g_vals[j])
    return r;
}

// p update using the fresh states; mirrored by the AVX2 path
static inline float opt_update_p(
    const OptParams& P, int optimizer_id, float p_val, float s1, float s2, float s3, float g_val, bool one_state
) {
    if (one_state) {
        switch (optimizer_id) {
        case bnb_cpu_opt_momentum:
            return p_val - P.lr * s1;
        case bnb_cpu_opt_lion:
            if (P.weight_decay > 0.0f) // CUDA decays p first, then subtracts the signed step
                p_val *= 1.0f - P.lr * P.weight_decay;
            return p_val - s2; // s2 carries lr*sgn(momentum-interp)
        case bnb_cpu_opt_rmsprop:
        case bnb_cpu_opt_adagrad:
            return p_val - P.lr * (g_val / (std::sqrt(s1) + P.eps));
        default:
            return p_val;
        }
    }
    if (optimizer_id == bnb_cpu_opt_ademamix) {
        float pn = p_val - P.lr * ((s1 / P.correction1 + P.alpha * s3) / (std::sqrt(s2) / P.correction2 + P.eps));
        if (P.weight_decay > 0.0f)
            pn *= 1.0f - P.lr * P.weight_decay;
        return pn;
    }
    // adam: CUDA order = update first, then decay
    float pn = p_val + P.step_size * s1 / (std::sqrt(s2) + P.correction2 * P.eps);
    if (P.weight_decay > 0.0f)
        pn *= 1.0f - P.lr * P.weight_decay;
    return pn;
}

template <typename T>
static inline float opt_load(const void* base, long long i) {
    if constexpr (std::is_same<T, float>::value)
        return static_cast<const T*>(base)[i];
    else if constexpr (std::is_same<T, bf16_t>::value)
        return bf16_to_float(static_cast<const T*>(base)[i].v);
    else if constexpr (std::is_same<T, double>::value)
        return static_cast<float>(static_cast<const T*>(base)[i]);
    else
        return fp16_to_float(static_cast<const T*>(base)[i].v);
}

template <typename T>
static inline void opt_store(void* base, long long i, float v) {
    if constexpr (std::is_same<T, float>::value)
        static_cast<T*>(base)[i] = v;
    else if constexpr (std::is_same<T, bf16_t>::value)
        static_cast<T*>(base)[i] = float_to_bf16(v);
    else if constexpr (std::is_same<T, double>::value)
        static_cast<T*>(base)[i] = static_cast<double>(v);
    else
        static_cast<T*>(base)[i] = float_to_fp16(v);
}

// Scalar reference path (also used for tail blocks / no-AVX2 builds).
// Two sweeps per 256-block: (1) dequant + update + p store, parking the new
// states in stack buffers; (2) quantize the parked states with the fresh
// blockwise absmax. Zero heap traffic beyond the caller's arrays.
template <typename T>
static void optimizer_8bit_blockwise_scalar(
    const OptParams& P, const void* g, void* p, unsigned char* state1, unsigned char* state2, const float* qmap1,
    const float* qmap2, float* absmax1, float* absmax2, long long n
) {
    const bool one_state = state2 == nullptr;
    const bool ademamix = P.optimizer_id == bnb_cpu_opt_ademamix;
    const unsigned char zc1 = opt_zero_code(qmap1);
    const unsigned char zc2 = one_state ? 0 : opt_zero_code(qmap2);
    const long long blocks = (n + kOptBlockSize - 1) / kOptBlockSize;
    // exact requant LUTs, pinned for the whole call
    const std::shared_ptr<const LUTEntry> lut1 = get_opt_lut(qmap1, true);
    const std::shared_ptr<const LUTEntry> lut2 = one_state ? nullptr : get_opt_lut(qmap2, false);
    const unsigned char* const lut1p = lut1->lut;
    const unsigned char* const lut2p = one_state ? nullptr : lut2->lut;

    BNB_OMP_PARALLEL_FOR
    for (long long b = 0; b < blocks; ++b) {
        // per-iteration stack parking buffers: MUST live inside the loop body.
        // Declared at function scope they are shared by all OpenMP threads and
        // concurrent blocks trample each other's parked states (data race).
        float s1buf[kOptBlockSize], s2buf[kOptBlockSize], s3buf[kOptBlockSize];
        const long long begin = b * kOptBlockSize;
        const long long end = std::min(n, begin + kOptBlockSize);
        const int cnt = (int)(end - begin);
        const float am1 = absmax1[b];
        const float am2 = one_state ? 0.0f : absmax2[b];
        const float am3 = ademamix ? absmax1[blocks + b] : 0.0f;

        float n1 = 0.0f, n2 = 0.0f, n3 = 0.0f; // absmax of NEW states (NaN-ignoring, like fmaxf)
        for (int j = 0; j < cnt; ++j) {
            const long long i = begin + j;
            const float g_raw = opt_load<T>(g, i);
            const float p_val = opt_load<T>(p, i);
            const unsigned char c1 = state1[i];
            const unsigned char c2 = one_state ? 0 : state2[i];
            const unsigned char c3 = ademamix ? state1[n + i] : 0;
            OptElemResult r =
                opt_update_element<T>(P, qmap1, qmap2, am1, am2, am3, c1, c2, c3, g_raw, p_val, one_state);
            if (r.update_p) {
                const float g_wd = one_state ? r.s3 : g_raw;
                opt_store<T>(p, i, opt_update_p(P, P.optimizer_id, p_val, r.s1, r.s2, r.s3, g_wd, one_state));
            }
            s1buf[j] = r.s1;
            s2buf[j] = r.s2;
            s3buf[j] = r.s3;
            n1 = std::fmax(n1, std::isnan(r.s1) ? 0.0f : std::fabs(r.s1));
            n2 = std::fmax(n2, std::isnan(r.s2) ? 0.0f : std::fabs(r.s2));
            n3 = std::fmax(n3, std::isnan(r.s3) ? 0.0f : std::fabs(r.s3));
        }

        absmax1[b] = n1;
        if (!one_state)
            absmax2[b] = n2;
        if (ademamix)
            absmax1[blocks + b] = n3;

        const float inv1 = n1 > 0.0f ? 1.0f / n1 : 0.0f;
        const float inv2 = n2 > 0.0f ? 1.0f / n2 : 0.0f;
        const float inv3 = n3 > 0.0f ? 1.0f / n3 : 0.0f;
        for (int j = 0; j < cnt; ++j) {
            const long long i = begin + j;
            state1[i] = n1 > 0.0f
                            ? opt_sign_fix(qmap1, (unsigned char)opt_quant_fast(qmap1, lut1p, s1buf[j] * inv1, true),
                                           s1buf[j])
                            : zc1;
            if (!one_state)
                state2[i] = n2 > 0.0f ? (unsigned char)opt_quant_fast(qmap2, lut2p, s2buf[j] * inv2, false) : zc2;
            if (ademamix)
                state1[n + i] = n3 > 0.0f
                                    ? opt_sign_fix(qmap1,
                                                   (unsigned char)opt_quant_fast(qmap1, lut1p, s3buf[j] * inv3, true),
                                                   s3buf[j])
                                    : zc1;
        }
    }
}

} // namespace

#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif

namespace {

// Vectorized twin of opt_quant_nearest: the exact quantize_2D descent with
// bracket tracking, branchless. Same predicates -> bit-identical codes to the
// scalar path (and to CUDA, including exact-midpoint ties).
static inline __m256i avx2_opt_quant(const float* qmap, __m256 x, bool signed_map) {
    __m256i pivot = _mm256_set1_epi32(127);
    __m256i lp = _mm256_setzero_si256();
    __m256i up = _mm256_set1_epi32(255);
    __m256 lower = _mm256_set1_ps(signed_map ? -1.0f : 0.0f);
    __m256 upper = _mm256_set1_ps(1.0f);
    __m256 val = _mm256_i32gather_ps(qmap, pivot, 4);
    for (int i = 64; i > 0; i >>= 1) {
        const __m256 take = _mm256_cmp_ps(x, val, _CMP_GT_OQ);
        const __m256i vi = _mm256_set1_epi32(i);
        const __m256 pcast = _mm256_castsi256_ps(pivot);
        lp = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(lp), pcast, take));
        lower = _mm256_blendv_ps(lower, val, take);
        // scalar assigns up/upper only on the x<=val branch: blendv(val_or_pivot,
        // keep, take) == take ? keep : assign
        up = _mm256_castps_si256(_mm256_blendv_ps(pcast, _mm256_castsi256_ps(up), take));
        upper = _mm256_blendv_ps(val, upper, take);
        pivot = _mm256_castps_si256(_mm256_blendv_ps(
            _mm256_castsi256_ps(_mm256_sub_epi32(pivot, vi)), _mm256_castsi256_ps(_mm256_add_epi32(pivot, vi)), take));
        val = _mm256_i32gather_ps(qmap, pivot, 4);
    }
    const __m256 gt = _mm256_cmp_ps(x, val, _CMP_GT_OQ);
    const __m256 midU = _mm256_mul_ps(_mm256_add_ps(upper, val), _mm256_set1_ps(0.5f));
    const __m256 midL = _mm256_mul_ps(_mm256_add_ps(lower, val), _mm256_set1_ps(0.5f));
    const __m256 pcast = _mm256_castsi256_ps(pivot);
    const __m256 rU = _mm256_blendv_ps(
        pcast, _mm256_castsi256_ps(up), _mm256_cmp_ps(x, midU, _CMP_GT_OQ)); // x>val lanes
    const __m256 rL = _mm256_blendv_ps(
        pcast, _mm256_castsi256_ps(lp), _mm256_cmp_ps(x, midL, _CMP_LT_OQ)); // x<=val lanes
    return _mm256_castps_si256(_mm256_blendv_ps(rL, rU, gt));
}

// CUDA sign fix, vectorized. s = original (unnormalized) state value.
// AVX2 has no lane-granular integer blendv, so sign bits are expanded to full
// masks with srai and the byte-granular blendv_epi8 is used (lane-safe with
// all-ones/all-zero masks).
static inline __m256i avx2_opt_sign_fix(const float* qmap, __m256i idx, __m256 s) {
    const __m256 qc = _mm256_i32gather_ps(qmap, idx, 4);
    const __m256i ssign = _mm256_and_si256(_mm256_castps_si256(s), _mm256_set1_epi32((int)0x80000000));
    const __m256i csign = _mm256_and_si256(_mm256_castps_si256(qc), _mm256_set1_epi32((int)0x80000000));
    const __m256i mis = _mm256_srai_epi32(_mm256_xor_si256(ssign, csign), 31); // all-ones where signs differ
    const __m256 pos = _mm256_cmp_ps(s, _mm256_setzero_ps(), _CMP_GT_OQ);
    const __m256i delta = _mm256_blendv_epi8(_mm256_set1_epi32(-1), _mm256_set1_epi32(1), _mm256_castps_si256(pos));
    const __m256i apply = _mm256_blendv_epi8(_mm256_setzero_si256(), delta, mis);
    return _mm256_add_epi32(idx, apply);
}

static inline void avx2_opt_store8(unsigned char* dst, __m256i idx) {
    const __m256i v = _mm256_and_si256(idx, _mm256_set1_epi32(0xFF)); // uint8 wraparound
    __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_packus_epi32(lo, hi);
    lo = _mm_packus_epi16(lo, _mm_packus_epi16(lo, lo));
    _mm_storel_epi64((__m128i*)dst, lo);
}

// LUT fast path for the requantizer: one fixed-point index + one gather per
// vector instead of the 8 dependent-gather descent. Lanes in fallback bins
// (code 0xFF) or outside the validated domain (|x| >= 1.03, unordered/NaN -
// NLT_UQ covers both) resolve through the exact descent. Codes are
// bit-identical to avx2_opt_quant by construction (see build_opt_quant_lut).
static inline __m256i avx2_opt_quant_fast(
    const float* qmap, const unsigned char* lut, __m256 x, bool signed_map
) {
    const __m256 scale = _mm256_set1_ps(32768.0f);
    const __m256 fi = _mm256_add_ps(_mm256_mul_ps(x, scale), scale);
    __m256i idx = _mm256_cvtps_epi32(fi); // round-to-nearest-even, like lrintf
    idx = _mm256_max_epi32(_mm256_min_epi32(idx, _mm256_set1_epi32(kLUTSize - 1)), _mm256_set1_epi32(0));
    const __m256i code = _mm256_and_si256(
        _mm256_i32gather_epi32(reinterpret_cast<const int*>(lut), idx, 1), _mm256_set1_epi32(0xFF));
    const __m256 vabs = _mm256_and_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)));
    const __m256i slow = _mm256_or_si256(
        _mm256_cmpeq_epi32(code, _mm256_set1_epi32(0xFF)),
        _mm256_castps_si256(_mm256_cmp_ps(vabs, _mm256_set1_ps(1.03f), _CMP_NLT_UQ)));
    if (_mm256_movemask_ps(_mm256_castsi256_ps(slow)) == 0)
        return code;
    const __m256i exact = avx2_opt_quant(qmap, x, signed_map);
    return _mm256_blendv_epi8(code, exact, slow);
}

template <typename T>
static void optimizer_8bit_blockwise_avx2(
    const OptParams& P, const void* g, void* p, unsigned char* state1, unsigned char* state2, const float* qmap1,
    const float* qmap2, float* absmax1, float* absmax2, long long n
) {
    const bool one_state = state2 == nullptr;
    const bool ademamix = P.optimizer_id == bnb_cpu_opt_ademamix;
    const unsigned char zc1 = opt_zero_code(qmap1);
    const unsigned char zc2 = one_state ? 0 : opt_zero_code(qmap2);
    const long long blocks = (n + kOptBlockSize - 1) / kOptBlockSize;

    const __m256 vbeta1 = _mm256_set1_ps(P.beta1);
    const __m256 vbeta2 = _mm256_set1_ps(P.beta2);
    const __m256 vbeta3 = _mm256_set1_ps(P.beta3);
    const __m256 vlr = _mm256_set1_ps(P.lr);
    const __m256 veps = _mm256_set1_ps(P.eps);
    const __m256 valpha = _mm256_set1_ps(P.alpha);
    const __m256 vgscale = _mm256_set1_ps(P.gnorm_scale);
    const __m256 vc1 = _mm256_set1_ps(P.correction1);
    const __m256 vc2 = _mm256_set1_ps(P.correction2);
    const __m256 vstep = _mm256_set1_ps(P.step_size);
    const __m256 vwd = _mm256_set1_ps(1.0f - P.lr * P.weight_decay);
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)); // |x| for the absmax reduction
    const bool use_wd = P.weight_decay > 0.0f;
    // exact requant LUTs, pinned for the whole call (see avx2_opt_quant_fast)
    const std::shared_ptr<const LUTEntry> lut1 = get_opt_lut(qmap1, true);
    const std::shared_ptr<const LUTEntry> lut2 = one_state ? nullptr : get_opt_lut(qmap2, false);
    const unsigned char* const lut1p = lut1->lut;
    const unsigned char* const lut2p = one_state ? nullptr : lut2->lut;

    // ---- 非临时存储（NT store）分档，2026-09-22 ----
    // 参数 p 在本步写出、要到【下一步】才被读回，中间经过整个 forward/backward
    // ⇒ 它把 L3 挤出去是纯浪费。NT store 省掉 write-allocate 的 RFO 读，
    // 实测流式场景 1.4~1.55x，写主导的 dequantize 2.0~3.1x。
    // 但阈值必须【运行时发现】—— 输出小于 L3/2 时 NT 反而亏 30%（把还要用的数据踢出去了）。
    // 对齐要求 32 字节：kOptBlockSize=256 且 j 以 8 递增 ⇒ 块内偏移天然对齐，
    // 只需检查基址。仅在 fp32（4 字节）时启用，bf16/fp16 的 2 字节存储是另一套指令。
    const bool use_nt_p =
        (sizeof(T) == 4) && bnb_is_aligned_for_nt(p) &&
        ((size_t)n * sizeof(T) >= bnb_nt_threshold_bytes());

    BNB_OMP_PARALLEL_FOR
    for (long long b = 0; b < blocks; ++b) {
        // per-iteration stack parking buffers: MUST live inside the loop body
        // (function-scope arrays are shared across OpenMP threads -> data race).
        float s1buf[kOptBlockSize], s2buf[kOptBlockSize], s3buf[kOptBlockSize];
        const long long begin = b * kOptBlockSize;
        const long long end = std::min(n, begin + kOptBlockSize);
        const int cnt = (int)(end - begin);
        const int vec_end = cnt & ~7;
        const T* gp = static_cast<const T*>(g);
        T* pp = static_cast<T*>(p);
        const float am1 = absmax1[b];
        const float am2 = one_state ? 0.0f : absmax2[b];
        const float am3 = ademamix ? absmax1[blocks + b] : 0.0f;
        const __m256 vam1 = _mm256_set1_ps(am1);
        const __m256 vam2 = _mm256_set1_ps(am2);
        const __m256 vam3 = _mm256_set1_ps(am3);

        __m256 m1 = _mm256_setzero_ps(), m2 = _mm256_setzero_ps(), m3 = _mm256_setzero_ps();

        for (int j = 0; j < vec_end; j += 8) {
            const long long i = begin + j;
            const __m256 gf = avx2_load8<T>(gp + i);
            const __m256 pf = avx2_load8<T>(pp + i);
            const __m128i cb1 = _mm_loadl_epi64((const __m128i*)(state1 + i));
            const __m256i c1v = _mm256_cvtepu8_epi32(cb1);
            __m256 s1 = _mm256_mul_ps(_mm256_i32gather_ps(qmap1, c1v, 4), vam1);
            __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps(), gv = _mm256_mul_ps(gf, vgscale);

            __m256 pn;
            __m256 pkeep; // lanes that must keep the old p value

            if (!one_state) {
                const __m128i cb2 = _mm_loadl_epi64((const __m128i*)(state2 + i));
                const __m256i c2v = _mm256_cvtepu8_epi32(cb2);
                s2 = _mm256_mul_ps(_mm256_i32gather_ps(qmap2, c2v, 4), vam2);
                // CUDA association: s2 = s2*b2 + ((1-b2)*gv)*gv (left-assoc, NOT (1-b2)*(gv*gv))
                s2 = _mm256_add_ps(
                    _mm256_mul_ps(s2, vbeta2),
                    _mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f), vbeta2), gv), gv));
                s1 = _mm256_add_ps(
                    _mm256_mul_ps(s1, vbeta1), _mm256_mul_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f), vbeta1), gv));
                // CUDA: NaN/Inf grads zero both states and leave p untouched
                const __m256 abs_gf = _mm256_and_ps(gf, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)));
                const __m256 finite = _mm256_and_ps(
                    _mm256_cmp_ps(gf, gf, _CMP_ORD_Q),
                    _mm256_cmp_ps(abs_gf, _mm256_set1_ps(std::numeric_limits<float>::infinity()), _CMP_NEQ_UQ));
                const __m256 zero = _mm256_setzero_ps();
                s1 = _mm256_blendv_ps(zero, s1, finite);
                s2 = _mm256_blendv_ps(zero, s2, finite);
                if (ademamix) {
                    const __m256i c3v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(state1 + n + i)));
                    s3 = _mm256_mul_ps(_mm256_i32gather_ps(qmap1, c3v, 4), vam3);
                    s3 = _mm256_add_ps(
                        _mm256_mul_ps(s3, vbeta3), _mm256_mul_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f), vbeta3), gv));
                    s3 = _mm256_blendv_ps(zero, s3, finite);
                    const __m256 numer = _mm256_add_ps(_mm256_div_ps(s1, vc1), _mm256_mul_ps(valpha, s3));
                    const __m256 denom = _mm256_add_ps(_mm256_div_ps(_mm256_sqrt_ps(s2), vc2), veps);
                    // mul+sub (two roundings) to stay bit-identical to the scalar path
                    pn = _mm256_sub_ps(pf, _mm256_mul_ps(vlr, _mm256_div_ps(numer, denom)));
                    if (use_wd)
                        pn = _mm256_mul_ps(pn, vwd);
                } else {
                    pn = _mm256_add_ps(pf, _mm256_div_ps(_mm256_mul_ps(vstep, s1),
                                                         _mm256_add_ps(_mm256_sqrt_ps(s2), _mm256_mul_ps(vc2, veps))));
                    if (use_wd)
                        pn = _mm256_mul_ps(pn, vwd);
                }
                pkeep = finite;
            } else {
                const __m256 zero = _mm256_setzero_ps();
                const __m256 active =
                    P.skip_zeros ? _mm256_cmp_ps(gf, zero, _CMP_NEQ_UQ) : _mm256_cmp_ps(zero, zero, _CMP_EQ_OQ);
                const __m256 s1old = s1; // skipped lanes keep the dequantized state (CUDA semantics)
                __m256 gvw = gv;
                if (use_wd && P.optimizer_id != bnb_cpu_opt_lion)
                    gvw = _mm256_add_ps(gv, _mm256_mul_ps(pf, _mm256_set1_ps(P.weight_decay)));
                switch (P.optimizer_id) {
                case bnb_cpu_opt_momentum: {
                    const __m256 upd = _mm256_add_ps(_mm256_mul_ps(s1, vbeta1), gvw);
                    s1 = (P.step == 1) ? gvw : upd;
                    pn = _mm256_sub_ps(pf, _mm256_mul_ps(vlr, s1));
                    break;
                }
                case bnb_cpu_opt_lion: {
                    const __m256 interp = _mm256_add_ps(
                        _mm256_mul_ps(s1, vbeta1), _mm256_mul_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f), vbeta1), gvw));
                    const __m256 gt = _mm256_cmp_ps(interp, _mm256_setzero_ps(), _CMP_GT_OQ);
                    const __m256 lt = _mm256_cmp_ps(interp, _mm256_setzero_ps(), _CMP_LT_OQ);
                    const __m256 dir = _mm256_mul_ps(
                        vlr,
                        _mm256_sub_ps(_mm256_and_ps(gt, _mm256_set1_ps(1.0f)), _mm256_and_ps(lt, _mm256_set1_ps(1.0f))));
                    s2 = dir; // parked for the p update below
                    s1 = _mm256_add_ps(
                        _mm256_mul_ps(s1, vbeta2), _mm256_mul_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f), vbeta2), gvw));
                    __m256 pl = pf;
                    if (use_wd)
                        pl = _mm256_mul_ps(pl, vwd);
                    pn = _mm256_sub_ps(pl, dir);
                    break;
                }
                case bnb_cpu_opt_rmsprop:
                    s1 = _mm256_add_ps(
                        _mm256_mul_ps(s1, vbeta1),
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f), vbeta1), _mm256_mul_ps(gvw, gvw)));
                    // CUDA steps p with the RAW grad (g_vals[j]): no gnorm_scale, no wd fold
                    pn = _mm256_sub_ps(
                        pf, _mm256_mul_ps(vlr, _mm256_div_ps(gf, _mm256_add_ps(_mm256_sqrt_ps(s1), veps))));
                    break;
                case bnb_cpu_opt_adagrad:
                    s1 = _mm256_add_ps(s1, _mm256_mul_ps(gvw, gvw));
                    pn = _mm256_sub_ps(
                        pf, _mm256_mul_ps(vlr, _mm256_div_ps(gf, _mm256_add_ps(_mm256_sqrt_ps(s1), veps))));
                    break;
                default:
                    pn = pf;
                    break;
                }
                s1 = _mm256_blendv_ps(s1old, s1, active); // skipped lanes: state untouched
                pkeep = active;
            }

            // blendv(a, b, mask): mask lane set -> b. finite/active lanes take pn.
            // ⚠️ 2026-09-22 实测：这里【不能】用 NT store。本 kernel 上面刚读过 pf，
            // cache line 已在缓存里（RFO 早已付过）；普通 store 只是把该行标脏（延迟回写），
            // 而 NT store 会强制整行立刻刷到 DRAM ⇒ 流量反而更多。
            // 实测 n=40M：103.68 ms (2.31 GB/s) → 125.19 ms (1.92 GB/s)，【倒退 21%】。
            // NT 只在【输出纯写、此前未读同一地址】时才是净赚（见 dequantize 那处）。
            const __m256 pnew = _mm256_blendv_ps(pf, pn, pkeep);
            avx2_store8<T>(pp + i, pnew);
            _mm256_storeu_ps(s1buf + j, s1);
            _mm256_storeu_ps(s2buf + j, s2);
            _mm256_storeu_ps(s3buf + j, s3);
            // CUDA: absmax is over fabsf(state) (fmaxf chains ignore NaN). The abs
            // mask is NOT optional: without it a negative max-magnitude state
            // shrinks the block scale and garbles every code in the block.
            m1 = _mm256_max_ps(m1, avx2_abs_sanitized(_mm256_and_ps(s1, vabs)));
            m2 = _mm256_max_ps(m2, avx2_abs_sanitized(_mm256_and_ps(s2, vabs)));
            if (ademamix)
                m3 = _mm256_max_ps(m3, avx2_abs_sanitized(_mm256_and_ps(s3, vabs)));
        }

        // scalar tail
        for (int j = vec_end; j < cnt; ++j) {
            const long long i = begin + j;
            const float g_raw = opt_load<T>(g, i);
            const float p_val = opt_load<T>(p, i);
            const unsigned char c1 = state1[i];
            const unsigned char c2 = one_state ? 0 : state2[i];
            const unsigned char c3 = ademamix ? state1[n + i] : 0;
            OptElemResult r =
                opt_update_element<T>(P, qmap1, qmap2, am1, am2, am3, c1, c2, c3, g_raw, p_val, one_state);
            if (r.update_p) {
                const float g_wd = one_state ? r.s3 : g_raw;
                opt_store<T>(p, i, opt_update_p(P, P.optimizer_id, p_val, r.s1, r.s2, r.s3, g_wd, one_state));
            }
            s1buf[j] = r.s1;
            s2buf[j] = r.s2;
            s3buf[j] = r.s3;
        }
        // fold tail values into the block max
        for (int j = vec_end; j < cnt; ++j) {
            m1 = _mm256_max_ps(m1, _mm256_set1_ps(std::isnan(s1buf[j]) ? 0.0f : std::fabs(s1buf[j])));
            m2 = _mm256_max_ps(m2, _mm256_set1_ps(std::isnan(s2buf[j]) ? 0.0f : std::fabs(s2buf[j])));
            if (ademamix)
                m3 = _mm256_max_ps(m3, _mm256_set1_ps(std::isnan(s3buf[j]) ? 0.0f : std::fabs(s3buf[j])));
        }

        const float n1 = avx2_hmax(m1);
        const float n2 = avx2_hmax(m2);
        const float n3 = avx2_hmax(m3);
        absmax1[b] = n1;
        if (!one_state)
            absmax2[b] = n2;
        if (ademamix)
            absmax1[blocks + b] = n3;

        const float inv1 = n1 > 0.0f ? 1.0f / n1 : 0.0f;
        const float inv2 = n2 > 0.0f ? 1.0f / n2 : 0.0f;
        const float inv3 = n3 > 0.0f ? 1.0f / n3 : 0.0f;
        // Zero-absmax blocks (e.g. all-NaN grads) collapse to the zero code, like
        // the scalar path. Non-zero blocks are fully overwritten by the stores
        // below, so only the degenerate case needs the pre-fill.
        if (n1 <= 0.0f)
            std::memset(state1 + begin, zc1, cnt);
        if (!one_state && n2 <= 0.0f)
            std::memset(state2 + begin, zc2, cnt);
        if (ademamix && n3 <= 0.0f)
            std::memset(state1 + n + begin, zc1, cnt);

        for (int j = 0; j < vec_end; j += 8) {
            const long long i = begin + j;
            if (n1 > 0.0f) {
                const __m256 s1 = _mm256_loadu_ps(s1buf + j);
                __m256i c1 = avx2_opt_quant_fast(qmap1, lut1p, _mm256_mul_ps(s1, _mm256_set1_ps(inv1)), true);
                c1 = avx2_opt_sign_fix(qmap1, c1, s1);
                avx2_opt_store8(state1 + i, c1);
            }
            if (!one_state && n2 > 0.0f) {
                const __m256 x2 = _mm256_mul_ps(_mm256_loadu_ps(s2buf + j), _mm256_set1_ps(inv2));
                avx2_opt_store8(state2 + i, avx2_opt_quant_fast(qmap2, lut2p, x2, false));
            }
            if (ademamix && n3 > 0.0f) {
                const __m256 s3 = _mm256_loadu_ps(s3buf + j);
                __m256i c3 = avx2_opt_quant_fast(qmap1, lut1p, _mm256_mul_ps(s3, _mm256_set1_ps(inv3)), true);
                c3 = avx2_opt_sign_fix(qmap1, c3, s3);
                avx2_opt_store8(state1 + n + i, c3);
            }
        }
        // scalar tail quantize
        for (int j = vec_end; j < cnt; ++j) {
            const long long i = begin + j;
            if (n1 > 0.0f)
                state1[i] =
                    opt_sign_fix(qmap1, (unsigned char)opt_quant_nearest(qmap1, s1buf[j] * inv1, true), s1buf[j]);
            if (!one_state && n2 > 0.0f)
                state2[i] = (unsigned char)opt_quant_nearest(qmap2, s2buf[j] * inv2, false);
            if (ademamix && n3 > 0.0f)
                state1[n + i] =
                    opt_sign_fix(qmap1, (unsigned char)opt_quant_nearest(qmap1, s3buf[j] * inv3, true), s3buf[j]);
        }
        // ⚠️ 2026-09-22：NT store 在此 kernel 上实测【倒退 21%】，已撤销。
        // 原因见上面 p 的写入点：读-改-写模式下 cache line 已在缓存中，
        // 强制刷出只会增加流量。NT 的正确用武之地是【纯写】的输出。
        (void)use_nt_p;
    }
}

} // namespace

#if defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // AVX2 available

void optimizer_update_8bit_blockwise_cpu(
    int optimizer_id, void* g, void* p, unsigned char* state1, unsigned char* state2, float beta1, float beta2,
    float beta3, float alpha, float eps, int step, float lr, const float* qmap1, const float* qmap2,
    float* absmax1, float* absmax2, float weight_decay, float gnorm_scale, bool skip_zeros, long long n, int dtype
) {
    if (n <= 0 || g == nullptr || p == nullptr || state1 == nullptr || qmap1 == nullptr || absmax1 == nullptr)
        return;

    OptParams P;
    P.optimizer_id = optimizer_id;
    P.beta1 = beta1;
    P.beta2 = beta2;
    P.beta3 = beta3;
    P.alpha = alpha;
    P.eps = eps;
    P.lr = lr;
    P.weight_decay = weight_decay;
    P.gnorm_scale = gnorm_scale;
    P.step = step;
    P.skip_zeros = skip_zeros;
    P.correction1 = 1.0f - (float)std::pow((double)beta1, (double)step);
    P.correction2 = std::sqrt(1.0f - (float)std::pow((double)beta2, (double)step));
    P.step_size = -lr * P.correction2 / P.correction1;

    bool use_avx2 = false;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    use_avx2 = has_avx2_cpu();
#endif
    (void)use_avx2;

    switch (dtype) {
    case 0:
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
        if (use_avx2)
            optimizer_8bit_blockwise_avx2<float>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n);
        else
#endif
            optimizer_8bit_blockwise_scalar<float>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n);
        break;
    case 1:
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
        if (use_avx2)
            optimizer_8bit_blockwise_avx2<bf16_t>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n);
        else
#endif
            optimizer_8bit_blockwise_scalar<bf16_t>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n);
        break;
    case 2:
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
        if (use_avx2)
            optimizer_8bit_blockwise_avx2<fp16_t>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n);
        else
#endif
            optimizer_8bit_blockwise_scalar<fp16_t>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n);
        break;
    default:
        break;
    }
}

// =====================================================================
static inline unsigned char opt4_get(const unsigned char* s, long long i) {
    const unsigned char byte = s[i >> 1];
    return (i & 1) ? (unsigned char)(byte & 0x0F) : (unsigned char)(byte >> 4);
}

static inline void opt4_set(unsigned char* s, long long i, unsigned char code) {
    unsigned char& byte = s[i >> 1];
    if (i & 1)
        byte = (unsigned char)((byte & 0xF0) | (code & 0x0F));          // 奇数 -> 低半字节
    else
        byte = (unsigned char)((byte & 0x0F) | ((code & 0x0F) << 4));   // 偶数 -> 高半字节
}

// 16 级对称线性量化：code 0 ↔ -1，code 15 ↔ +1，中间步长 2/15
// 决策：用线性而不是 8-bit 的 create_dynamic_map()。只有 16 个码时非线性收益很小，
//   却要背上 :2458 附近记录的那个坑（硬编码表与量化器对不上 ⇒ 相对误差 ~100% ✗）。
//   线性可以逐项验证 ✓
// ⚠️ 取整【必须】用 std::lrintf。我试过"魔法数取整"（加 1.5*2^23 再减掉）来避开
//   库调用，结果【破坏了正确性】✗：50 步后状态码与参考完全不一致，参数出现 NaN。
//   原因：/fp:precise 下 (x+1)*7.5 + magic 可能被收缩成 FMA（中间不舍入），
//   于是 r - magic 会偏离一个 magic-ulp（=1.0）✗；且越界/NaN 输入没有守卫，
//   而 8-bit 那条路是用 CMP_NLT_UQ 兜住 NaN 的，我漏了 ✓。
//   而且它【没换来速度】：配对比较 0.250 → 0.232，在噪声内 ✓ ⇒ 已回退。
//   教训：用"看起来更快"的实现替换一个已验证的实现之前，先重跑正确性测试 ✓✓
//   —— 这次正是那个测试把它拦下来的 ✓
static constexpr float kOpt4InvLevels = 15.0f / 2.0f;
// 注：16 级对称【无法精确表示 0】（中间两码是 ∓1/15）⇒ 全零块写 code 8，
//     偏差 absmax/15，而那时 absmax 就是 0 ⇒ 偏差为 0 ✓

static inline unsigned char opt4_quant(float x) {
    if (!std::isfinite(x))      // 越界/NaN 兜底；8-bit 用 CMP_NLT_UQ 做同一件事
        return 8;               // 最靠近 0 的码
    int c = (int)std::lrintf((x + 1.0f) * kOpt4InvLevels);
    if (c < 0) c = 0;
    if (c > 15) c = 15;
    return (unsigned char)c;
}

// Unsigned 16-level map for the second moment v >= 0: code = rint(x * 15); 0 is zero.
static inline unsigned char opt4_quant_u(float x) {
    if (!std::isfinite(x)) return 1;
    int c = (int)std::lrintf(x * 15.0f);
    if (c < 1) c = 1;   // nonzero block never stores 0: sqrt(v)=0 would divide by eps
    if (c > 15) c = 15;
    return (unsigned char)c;
}

template <typename T, int BS>
static void optimizer_4bit_blockwise_scalar(
    const OptParams& P, const void* g, void* p, unsigned char* state1, unsigned char* state2,
    const float* qmap1, const float* qmap2, float* absmax1, float* absmax2, long long n
) {
    const bool one_state = state2 == nullptr;
    const bool ademamix = P.optimizer_id == bnb_cpu_opt_ademamix;
    const unsigned char zc1 = 8;   // +1/15，见上面的取舍说明
    const unsigned char zc2 = 0;   // unsigned v map: zero is code 0
    const long long blocks = (n + BS - 1) / BS;
    const long long half = (n + 1) >> 1;   // ademamix 第三个状态的字节数

    BNB_OMP_PARALLEL_FOR
    for (long long b = 0; b < blocks; ++b) {
        // 必须声明在循环体内：放函数作用域会被所有 OpenMP 线程共享，
        // 并发块互相践踏各自的暂存状态（数据竞态）。同 :2760 那条教训。
        float s1buf[BS], s2buf[BS], s3buf[BS];
        const long long begin = b * BS;
        const long long end = std::min(n, begin + BS);
        const int cnt = (int)(end - begin);
        const float am1 = absmax1[b];
        const float am2 = one_state ? 0.0f : absmax2[b];
        const float am3 = ademamix ? absmax1[blocks + b] : 0.0f;

        float n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;   // 新状态的块内 max|x|（NaN 记 0）
        // 【成对处理】—— 性能关键。
        // 逐元素 get/set 会对同一个字节做"读-改-写"，相邻两个元素之间产生
        // store-to-load forwarding 停顿，而且彻底阻断向量化：实测比 8-bit 版
        // 慢 4.6 倍（7.385 ms vs 1.591 ms，1M 参数）。改成一次读字节、拆两个码、
        // 算完再打包写一次之后，每个字节只碰一次。
        // 前提：块起点与块大小都是偶数（BS = 256 ✓，begin = b*256 ✓）
        // ⇒ 每个块内 i 的奇偶是固定的，且 j 为偶数时 i 必为偶数 ✓
        int j = 0;
        for (; j + 1 < cnt; j += 2) {
            const long long i = begin + j;
            const unsigned char b1 = state1[i >> 1];          // 一次读
            const unsigned char c1a = (unsigned char)(b1 >> 4);        // 偶数 -> 高
            const unsigned char c1b = (unsigned char)(b1 & 0x0F);      // 奇数 -> 低
            const unsigned char b2 = one_state ? 0 : state2[i >> 1];
            const unsigned char c2a = (unsigned char)(b2 >> 4);
            const unsigned char c2b = (unsigned char)(b2 & 0x0F);
            const unsigned char b3 = ademamix ? state1[half + (i >> 1)] : 0;
            const unsigned char c3a = (unsigned char)(b3 >> 4);
            const unsigned char c3b = (unsigned char)(b3 & 0x0F);

            const float g0 = opt_load<T>(g, i);
            const float g1 = opt_load<T>(g, i + 1);
            const float p0 = opt_load<T>(p, i);
            const float p1 = opt_load<T>(p, i + 1);

            OptElemResult ra = opt_update_element<T>(P, qmap1, qmap2, am1, am2, am3,
                                                     c1a, c2a, c3a, g0, p0, one_state);
            OptElemResult rb = opt_update_element<T>(P, qmap1, qmap2, am1, am2, am3,
                                                     c1b, c2b, c3b, g1, p1, one_state);
            if (ra.update_p) {
                const float gw = one_state ? ra.s3 : g0;
                opt_store<T>(p, i, opt_update_p(P, P.optimizer_id, p0, ra.s1, ra.s2,
                                                ra.s3, gw, one_state));
            }
            if (rb.update_p) {
                const float gw = one_state ? rb.s3 : g1;
                opt_store<T>(p, i + 1, opt_update_p(P, P.optimizer_id, p1, rb.s1, rb.s2,
                                                    rb.s3, gw, one_state));
            }
            s1buf[j] = ra.s1; s1buf[j + 1] = rb.s1;
            s2buf[j] = ra.s2; s2buf[j + 1] = rb.s2;
            s3buf[j] = ra.s3; s3buf[j + 1] = rb.s3;
            n1 = std::fmax(n1, std::fmax(std::isnan(ra.s1) ? 0.0f : std::fabs(ra.s1),
                                         std::isnan(rb.s1) ? 0.0f : std::fabs(rb.s1)));
            n2 = std::fmax(n2, std::fmax(std::isnan(ra.s2) ? 0.0f : std::fabs(ra.s2),
                                         std::isnan(rb.s2) ? 0.0f : std::fabs(rb.s2)));
            n3 = std::fmax(n3, std::fmax(std::isnan(ra.s3) ? 0.0f : std::fabs(ra.s3),
                                         std::isnan(rb.s3) ? 0.0f : std::fabs(rb.s3)));
        }
        for (; j < cnt; ++j) {   // 奇数长度块的尾巴（BS 是偶数，正常走不到）
            const long long i = begin + j;
            const float g_raw = opt_load<T>(g, i);
            const float p_val = opt_load<T>(p, i);
            const unsigned char c1 = opt4_get(state1, i);
            const unsigned char c2 = one_state ? 0 : opt4_get(state2, i);
            const unsigned char c3 = ademamix ? opt4_get(state1 + half, i) : 0;
            OptElemResult r = opt_update_element<T>(P, qmap1, qmap2, am1, am2, am3,
                                                    c1, c2, c3, g_raw, p_val, one_state);
            if (r.update_p) {
                const float g_wd = one_state ? r.s3 : g_raw;
                opt_store<T>(p, i, opt_update_p(P, P.optimizer_id, p_val, r.s1, r.s2,
                                                r.s3, g_wd, one_state));
            }
            s1buf[j] = r.s1; s2buf[j] = r.s2; s3buf[j] = r.s3;
            n1 = std::fmax(n1, std::isnan(r.s1) ? 0.0f : std::fabs(r.s1));
            n2 = std::fmax(n2, std::isnan(r.s2) ? 0.0f : std::fabs(r.s2));
            n3 = std::fmax(n3, std::isnan(r.s3) ? 0.0f : std::fabs(r.s3));
        }

        absmax1[b] = n1;
        if (!one_state) absmax2[b] = n2;
        if (ademamix) absmax1[blocks + b] = n3;

        const float inv1 = n1 > 0.0f ? 1.0f / n1 : 0.0f;
        const float inv2 = n2 > 0.0f ? 1.0f / n2 : 0.0f;
        const float inv3 = n3 > 0.0f ? 1.0f / n3 : 0.0f;
        // 同样是成对写回：两个码打包进一个字节，只写一次 ✓
        int j2 = 0;
        for (; j2 + 1 < cnt; j2 += 2) {
            const long long i = begin + j2;
            const unsigned char a1 = n1 > 0.0f ? opt4_quant(s1buf[j2] * inv1) : zc1;
            const unsigned char a2 = n1 > 0.0f ? opt4_quant(s1buf[j2 + 1] * inv1) : zc1;
            state1[i >> 1] = (unsigned char)((a1 << 4) | (a2 & 0x0F));
            if (!one_state) {
                const unsigned char b1 = n2 > 0.0f ? opt4_quant_u(s2buf[j2] * inv2) : zc2;
                const unsigned char b2 = n2 > 0.0f ? opt4_quant_u(s2buf[j2 + 1] * inv2) : zc2;
                state2[i >> 1] = (unsigned char)((b1 << 4) | (b2 & 0x0F));
            }
            if (ademamix) {
                const unsigned char c1 = n3 > 0.0f ? opt4_quant(s3buf[j2] * inv3) : zc1;
                const unsigned char c2 = n3 > 0.0f ? opt4_quant(s3buf[j2 + 1] * inv3) : zc1;
                state1[half + (i >> 1)] = (unsigned char)((c1 << 4) | (c2 & 0x0F));
            }
        }
        for (; j2 < cnt; ++j2) {
            const long long i = begin + j2;
            opt4_set(state1, i, n1 > 0.0f ? opt4_quant(s1buf[j2] * inv1) : zc1);
            if (!one_state)
                opt4_set(state2, i, n2 > 0.0f ? opt4_quant_u(s2buf[j2] * inv2) : zc2);
            if (ademamix)
                opt4_set(state1 + half, i, n3 > 0.0f ? opt4_quant(s3buf[j2] * inv3) : zc1);
        }
    }
}

#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif

// ---------------------------------------------------------------------
// 4-bit blockwise AVX2 内核
// ---------------------------------------------------------------------
// 不照抄 8-bit 的 AVX2 版（309 行）：那个复杂度来自 256 级非线性码表的 LUT +
// gather + 慢路径回退。我们的量化是 16 级线性，可以直接向量化，不需要 LUT。
//
// 范围：2 状态家族（adam / ademamix）用本函数；1 状态家族（momentum /
// lion / rmsprop / adagrad）用下面那个 avx2_one 版本。两条 AVX2 路径都必须
// 产出与标量路径【完全相同】的码字（回归：test_optimizer_4bit*_cpu/1state.py）。
//
// 正确性要求：AVX2 路径必须产出与标量路径【完全相同】的码字，
// 于是 test_optimizer_4bit_cpu.py 的"逐码一致"判据自动成为它的回归测试。
// 取整一致性：_mm256_cvtps_epi32 与 std::lrintf 在默认舍入模式下都是
// "最近、遇半取偶"；numpy 的 np.rint 也是 ⇒ 三者一致 ✓
template <typename T, int BS>
static void optimizer_4bit_blockwise_avx2(
    const OptParams& P, const void* g, void* p, unsigned char* state1, unsigned char* state2,
    const float* qmap1, const float* qmap2, float* absmax1, float* absmax2, long long n
) {
    const bool ademamix = P.optimizer_id == bnb_cpu_opt_ademamix;
    const unsigned char zc1 = 8;
    const unsigned char zc2 = 0;
    const long long blocks = (n + BS - 1) / BS;
    const long long half = (n + 1) >> 1;
    const __m256 vlev = _mm256_set1_ps(kOpt4InvLevels);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 two15 = _mm256_set1_ps(2.0f / 15.0f);
    const __m256 v_inv15 = _mm256_set1_ps(1.0f / 15.0f);
    const __m256 v15f = _mm256_set1_ps(15.0f);
    const __m256 vb1 = _mm256_set1_ps(P.beta1);
    const __m256 vb2 = _mm256_set1_ps(P.beta2);
    const __m256 vb3 = _mm256_set1_ps(P.beta3);
    const __m256 om1 = _mm256_set1_ps(1.0f - P.beta1);
    const __m256 om2 = _mm256_set1_ps(1.0f - P.beta2);
    const __m256 om3 = _mm256_set1_ps(1.0f - P.beta3);
    const __m256 vss = _mm256_set1_ps(P.step_size);
    const __m256 veps = _mm256_set1_ps(P.correction2 * P.eps);
    // AdEMAMix: scalar opt_update_p semantics
    //   p -= lr * ((m / c1 + alpha * s3) / (sqrt(v) / c2 + eps));  then p *= (1 - lr*wd)
    const __m256 vc1 = _mm256_set1_ps(P.correction1);
    const __m256 vc2 = _mm256_set1_ps(P.correction2);
    const __m256 vlr = _mm256_set1_ps(P.lr);
    const __m256 valpha = _mm256_set1_ps(P.alpha);
    const __m256 veps0 = _mm256_set1_ps(P.eps);
    const __m256 vwdecay = _mm256_set1_ps(1.0f - P.lr * P.weight_decay);
    const __m256i v15 = _mm256_set1_epi32(15);
    const __m256i vzi = _mm256_setzero_si256();
    const __m256 mask4 = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m128i m0f = _mm_set1_epi8(0x0F);   // 128 位：只用于 _mm_and_si128

    BNB_OMP_PARALLEL_FOR
    for (long long b = 0; b < blocks; ++b) {
        float s1buf[BS], s2buf[BS], s3buf[BS];
        const long long begin = b * BS;
        const long long end = std::min(n, begin + BS);
        const int cnt = (int)(end - begin);
        const float am1 = absmax1[b];
        const float am2 = absmax2[b];
        const float am3 = ademamix ? absmax1[blocks + b] : 0.0f;
        const __m256 vam1 = _mm256_set1_ps(am1);
        const __m256 vam2 = _mm256_set1_ps(am2);
        const __m256 vam3 = _mm256_set1_ps(am3);

        float n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
        // 向量累加器：每块只在最后归约一次，避免每 8 个元素做 3 次 store
        // 加 24 次标量 fmax（原实现那样）
        __m256 acc1 = _mm256_setzero_ps(), acc2 = _mm256_setzero_ps(),
               acc3 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= cnt; j += 8) {
            const long long i = begin + j;
            unsigned int w1, w2 = 0, w3 = 0;
            std::memcpy(&w1, state1 + (i >> 1), 4);
            std::memcpy(&w2, state2 + (i >> 1), 4);
            if (ademamix) std::memcpy(&w3, state1 + half + (i >> 1), 4);
            // nibble -> 8 个码（偶数下标在高半字节，与推理内核一致）
            __m256i c1 = _mm256_cvtepu8_epi32(_mm_unpacklo_epi8(
                _mm_and_si128(_mm_srli_epi16(_mm_cvtsi32_si128((int)w1), 4),
                              _mm_set1_epi8(0x0F)),
                _mm_and_si128(_mm_cvtsi32_si128((int)w1), _mm_set1_epi8(0x0F))));
            __m256i c2 = _mm256_cvtepu8_epi32(_mm_unpacklo_epi8(
                _mm_and_si128(_mm_srli_epi16(_mm_cvtsi32_si128((int)w2), 4),
                              _mm_set1_epi8(0x0F)),
                _mm_and_si128(_mm_cvtsi32_si128((int)w2), _mm_set1_epi8(0x0F))));
            __m256i c3 = vzi;
            if (ademamix)
                c3 = _mm256_cvtepu8_epi32(_mm_unpacklo_epi8(
                    _mm_and_si128(_mm_srli_epi16(_mm_cvtsi32_si128((int)w3), 4),
                                  _mm_set1_epi8(0x0F)),
                    _mm_and_si128(_mm_cvtsi32_si128((int)w3), _mm_set1_epi8(0x0F))));
            // 解量化：code*(2/15) - 1，再乘块 absmax
            __m256 m = _mm256_mul_ps(_mm256_sub_ps(
                _mm256_mul_ps(_mm256_cvtepi32_ps(c1), two15), vone), vam1);
            __m256 v = _mm256_mul_ps(
                _mm256_mul_ps(_mm256_cvtepi32_ps(c2), v_inv15), vam2);   // unsigned v: code * (1/15)
            __m256 s3 = ademamix ? _mm256_mul_ps(_mm256_sub_ps(
                _mm256_mul_ps(_mm256_cvtepi32_ps(c3), two15), vone), vam3) : _mm256_castsi256_ps(vzi);
            // 梯度与参数（fp32/bf16/fp16 统一走标量载入再打包）
            __m256 gv, pv;
            if constexpr (std::is_same<T, float>::value) {
                // fp32 直接向量化载入（bf16/fp16 需要转换，仍走标量）
                gv = _mm256_mul_ps(_mm256_loadu_ps(static_cast<const float*>(g) + i),
                                   _mm256_set1_ps(P.gnorm_scale));
                pv = _mm256_loadu_ps(static_cast<const float*>(p) + i);
            } else {
                float gt[8], pt[8];
                for (int q = 0; q < 8; ++q) {
                    gt[q] = opt_load<T>(g, i + q) * P.gnorm_scale;
                    pt[q] = opt_load<T>(p, i + q);
                }
                gv = _mm256_loadu_ps(gt);
                pv = _mm256_loadu_ps(pt);
            }
            // NaN/Inf 梯度：标量路径会保留 p、清零状态（见 opt_update_element）。
            // 这里为保持与标量【逐码一致】，遇到非有限值时整组退回标量处理。
            const __m256 finite = _mm256_cmp_ps(_mm256_mul_ps(gv, gv),
                                                _mm256_set1_ps(3.4e38f), _CMP_LE_OQ);
            if (_mm256_movemask_ps(finite) != 0xFF) {
                for (int q = 0; q < 8; ++q) {
                    const long long ii = i + q;
                    const float gr = opt_load<T>(g, ii);
                    const float pvv = opt_load<T>(p, ii);
                    OptElemResult r = opt_update_element<T>(
                        P, qmap1, qmap2, am1, am2, am3, opt4_get(state1, ii),
                        opt4_get(state2, ii), ademamix ? opt4_get(state1 + half, ii) : 0,
                        gr, pvv, false);
                    if (r.update_p)
                        opt_store<T>(p, ii, opt_update_p(P, P.optimizer_id, pvv, r.s1, r.s2,
                                                         r.s3, gr, false));
                    s1buf[j + q] = r.s1; s2buf[j + q] = r.s2; s3buf[j + q] = r.s3;
                    n1 = std::fmax(n1, std::isnan(r.s1) ? 0.0f : std::fabs(r.s1));
                    n2 = std::fmax(n2, std::isnan(r.s2) ? 0.0f : std::fabs(r.s2));
                    n3 = std::fmax(n3, std::isnan(r.s3) ? 0.0f : std::fabs(r.s3));
                }
                continue;
            }
            v = _mm256_add_ps(_mm256_mul_ps(v, vb2), _mm256_mul_ps(om2, _mm256_mul_ps(gv, gv)));
            m = _mm256_add_ps(_mm256_mul_ps(m, vb1), _mm256_mul_ps(om1, gv));
            if (ademamix) s3 = _mm256_add_ps(_mm256_mul_ps(s3, vb3), _mm256_mul_ps(om3, gv));
            __m256 pn;
            if (ademamix) {
                // FIX 2026-12-27: this vector path used the Adam formula for AdEMAMix and
                // ignored alpha / the slow EMA s3 (only the scalar tail was correct).
                // Use the same maths as the scalar opt_update_p.
                __m256 numer = _mm256_add_ps(_mm256_div_ps(m, vc1), _mm256_mul_ps(valpha, s3));
                __m256 denom = _mm256_add_ps(_mm256_div_ps(_mm256_sqrt_ps(v), vc2), veps0);
                pn = _mm256_sub_ps(pv, _mm256_mul_ps(vlr, _mm256_div_ps(numer, denom)));
            } else {
                pn = _mm256_add_ps(pv, _mm256_mul_ps(vss,
                    _mm256_div_ps(m, _mm256_add_ps(_mm256_sqrt_ps(v), veps))));
            }
            if (P.weight_decay > 0.0f)
                pn = _mm256_mul_ps(pn, vwdecay);
            if constexpr (std::is_same<T, float>::value) {
                _mm256_storeu_ps(static_cast<float*>(p) + i, pn);
            } else {
                float ot[8];
                _mm256_storeu_ps(ot, pn);
                for (int q = 0; q < 8; ++q) opt_store<T>(p, i + q, ot[q]);
            }
            _mm256_storeu_ps(s1buf + j, m);
            _mm256_storeu_ps(s2buf + j, v);
            if (ademamix) _mm256_storeu_ps(s3buf + j, s3);
            acc1 = _mm256_max_ps(acc1, _mm256_and_ps(m, mask4));
            acc2 = _mm256_max_ps(acc2, _mm256_and_ps(v, mask4));
            if (ademamix) acc3 = _mm256_max_ps(acc3, _mm256_and_ps(s3, mask4));
        }
        for (; j < cnt; ++j) {   // 尾巴：走标量，保证与标量路径同码
            const long long i = begin + j;
            const float g_raw = opt_load<T>(g, i);
            const float p_val = opt_load<T>(p, i);
            OptElemResult r = opt_update_element<T>(
                P, qmap1, qmap2, am1, am2, am3, opt4_get(state1, i), opt4_get(state2, i),
                ademamix ? opt4_get(state1 + half, i) : 0, g_raw, p_val, false);
            if (r.update_p)
                opt_store<T>(p, i, opt_update_p(P, P.optimizer_id, p_val, r.s1, r.s2,
                                                r.s3, g_raw, false));
            s1buf[j] = r.s1; s2buf[j] = r.s2; s3buf[j] = r.s3;
            n1 = std::fmax(n1, std::isnan(r.s1) ? 0.0f : std::fabs(r.s1));
            n2 = std::fmax(n2, std::isnan(r.s2) ? 0.0f : std::fabs(r.s2));
            n3 = std::fmax(n3, std::isnan(r.s3) ? 0.0f : std::fabs(r.s3));
        }

        {   // 每块归约一次（配合上面的向量累加器）
            float t[8];
            _mm256_storeu_ps(t, acc1);
            for (int q = 0; q < 8; ++q) n1 = std::fmax(n1, t[q]);
            _mm256_storeu_ps(t, acc2);
            for (int q = 0; q < 8; ++q) n2 = std::fmax(n2, t[q]);
            if (ademamix) {
                _mm256_storeu_ps(t, acc3);
                for (int q = 0; q < 8; ++q) n3 = std::fmax(n3, t[q]);
            }
        }
        absmax1[b] = n1;
        absmax2[b] = n2;
        if (ademamix) absmax1[blocks + b] = n3;

        const __m256 vin1 = _mm256_set1_ps(n1 > 0.0f ? 1.0f / n1 : 0.0f);
        const __m256 vin2 = _mm256_set1_ps(n2 > 0.0f ? 1.0f / n2 : 0.0f);
        const __m256 vin3 = _mm256_set1_ps(n3 > 0.0f ? 1.0f / n3 : 0.0f);
        int j2 = 0;
        for (; j2 + 8 <= cnt; j2 += 8) {
            const long long i = begin + j2;
            __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_add_ps(
                _mm256_mul_ps(_mm256_loadu_ps(s1buf + j2), vin1), vone), vlev));
            q1 = _mm256_min_epi32(_mm256_max_epi32(q1, vzi), v15);
            __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(
                _mm256_mul_ps(_mm256_loadu_ps(s2buf + j2), vin2), v15f));   // unsigned v: rint(x * 15)
            q2 = _mm256_min_epi32(_mm256_max_epi32(q2, vzi), v15);
            if (n2 > 0.0f) q2 = _mm256_max_epi32(q2, _mm256_set1_epi32(1));   // no zero code in a nonzero block
            __m128i b1 = _mm_packus_epi16(
                _mm_packus_epi32(_mm256_castsi256_si128(q1),
                                 _mm256_extracti128_si256(q1, 1)), _mm_setzero_si128());
            __m128i b2 = _mm_packus_epi16(
                _mm_packus_epi32(_mm256_castsi256_si128(q2),
                                 _mm256_extracti128_si256(q2, 1)), _mm_setzero_si128());
            // 打包成 (c0<<4|c1),(c2<<4|c3)... ：偶数下标在高半字节
            __m128i ev1 = _mm_and_si128(_mm_srli_epi16(b1, 8), m0f);
            __m128i od1 = _mm_and_si128(b1, m0f);
            __m128i pk1 = _mm_or_si128(_mm_slli_epi16(od1, 4), ev1);
            pk1 = _mm_shuffle_epi8(pk1, _mm_setr_epi8(0,2,4,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1));
            // ↑ 不能用 _mm_packus_epi16：它是【无符号饱和】到 8 位，而
            //   此时每个 16 位通道是 0x1232 这种（高字节未清零）⇒ 全饱和成 255 ✗
            //   用 pshufb 显式取字节 0,2,4,6 才是对的（test_pack.c 候选 B ✓）
            std::memcpy(state1 + (i >> 1), &pk1, 4);
            __m128i ev2 = _mm_and_si128(_mm_srli_epi16(b2, 8), m0f);
            __m128i od2 = _mm_and_si128(b2, m0f);
            __m128i pk2 = _mm_or_si128(_mm_slli_epi16(od2, 4), ev2);
            pk2 = _mm_shuffle_epi8(pk2, _mm_setr_epi8(0,2,4,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1));
            // ↑ 不能用 _mm_packus_epi16：它是【无符号饱和】到 8 位，而
            //   此时每个 16 位通道是 0x1232 这种（高字节未清零）⇒ 全饱和成 255 ✗
            //   用 pshufb 显式取字节 0,2,4,6 才是对的（test_pack.c 候选 B ✓）
            std::memcpy(state2 + (i >> 1), &pk2, 4);
            if (ademamix) {
                __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_add_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(s3buf + j2), vin3), vone), vlev));
                q3 = _mm256_min_epi32(_mm256_max_epi32(q3, vzi), v15);
                __m128i b3 = _mm_packus_epi16(
                    _mm_packus_epi32(_mm256_castsi256_si128(q3),
                                     _mm256_extracti128_si256(q3, 1)), _mm_setzero_si128());
                __m128i ev3 = _mm_and_si128(_mm_srli_epi16(b3, 8), m0f);
                __m128i od3 = _mm_and_si128(b3, m0f);
                __m128i pk3 = _mm_or_si128(_mm_slli_epi16(od3, 4), ev3);
                pk3 = _mm_shuffle_epi8(pk3, _mm_setr_epi8(0,2,4,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1));
            // ↑ 不能用 _mm_packus_epi16：它是【无符号饱和】到 8 位，而
            //   此时每个 16 位通道是 0x1232 这种（高字节未清零）⇒ 全饱和成 255 ✗
            //   用 pshufb 显式取字节 0,2,4,6 才是对的（test_pack.c 候选 B ✓）
            std::memcpy(state1 + half + (i >> 1), &pk3, 4);
            }
        }
        for (; j2 < cnt; ++j2) {   // 尾巴：标量，同码
            const long long i = begin + j2;
            opt4_set(state1, i, n1 > 0.0f ? opt4_quant(s1buf[j2] * (n1 > 0.0f ? 1.0f / n1 : 0.0f)) : zc1);
            opt4_set(state2, i, n2 > 0.0f ? opt4_quant_u(s2buf[j2] * (n2 > 0.0f ? 1.0f / n2 : 0.0f)) : zc2);
            if (ademamix)
                opt4_set(state1 + half, i, n3 > 0.0f ? opt4_quant(s3buf[j2] * (n3 > 0.0f ? 1.0f / n3 : 0.0f)) : zc1);
        }
    }
}


// ---------------------------------------------------------------------
// 4-bit blockwise AVX2 kernel -- 1-state families
//   momentum / lion / rmsprop / adagrad  (state2 == nullptr)
// Same nibble layout / 16-level code table as the 2-state kernel above.
// ---------------------------------------------------------------------
template <typename T, int BS>
static void optimizer_4bit_blockwise_avx2_one(
    const OptParams& P, const void* g, void* p, unsigned char* state1,
    const float* qmap1, float* absmax1, long long n
) {
    const int oid = P.optimizer_id;
    const bool is_mom = oid == bnb_cpu_opt_momentum;
    const bool is_lion = oid == bnb_cpu_opt_lion;
    const bool is_rms = oid == bnb_cpu_opt_rmsprop;
    const bool is_adagrad = oid == bnb_cpu_opt_adagrad;
    const bool use_wd = P.weight_decay > 0.0f && !is_lion;
    const bool skip = P.skip_zeros;
    const long long blocks = (n + BS - 1) / BS;

    const __m256 vlev = _mm256_set1_ps(kOpt4InvLevels);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 two15 = _mm256_set1_ps(2.0f / 15.0f);
    const __m256 vb1 = _mm256_set1_ps(P.beta1);
    const __m256 vb2 = _mm256_set1_ps(P.beta2);
    const __m256 om1 = _mm256_set1_ps(1.0f - P.beta1);
    const __m256 om2 = _mm256_set1_ps(1.0f - P.beta2);
    const __m256 vlr = _mm256_set1_ps(P.lr);
    const __m256 veps = _mm256_set1_ps(P.eps);
    const __m256 vgn = _mm256_set1_ps(P.gnorm_scale);
    const __m256 vwd = _mm256_set1_ps(P.weight_decay);
    const __m256 vdecay = _mm256_set1_ps(1.0f - P.lr * P.weight_decay);
    const __m256 vneg = _mm256_set1_ps(-1.0f);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256i v15 = _mm256_set1_epi32(15);
    const __m256i vzi = _mm256_setzero_si256();
    const __m256 mask4 = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const unsigned char zc1 = 8;

    BNB_OMP_PARALLEL_FOR
    for (long long b = 0; b < blocks; ++b) {
        float s1buf[BS];
        const long long begin = b * BS;
        const long long end = std::min(n, begin + BS);
        const int cnt = (int)(end - begin);
        const float am1 = absmax1[b];
        const __m256 vam1 = _mm256_set1_ps(am1);

        float n1 = 0.0f;
        __m256 acc1 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= cnt; j += 8) {
            const long long i = begin + j;
            unsigned int w1;
            std::memcpy(&w1, state1 + (i >> 1), 4);
            __m256i c1 = _mm256_cvtepu8_epi32(_mm_unpacklo_epi8(
                _mm_and_si128(_mm_srli_epi16(_mm_cvtsi32_si128((int)w1), 4),
                              _mm_set1_epi8(0x0F)),
                _mm_and_si128(_mm_cvtsi32_si128((int)w1), _mm_set1_epi8(0x0F))));
            __m256 s1 = _mm256_mul_ps(_mm256_sub_ps(
                _mm256_mul_ps(_mm256_cvtepi32_ps(c1), two15), vone), vam1);

            __m256 gv, pv;
            if constexpr (std::is_same<T, float>::value) {
                gv = _mm256_loadu_ps(static_cast<const float*>(g) + i);
                pv = _mm256_loadu_ps(static_cast<const float*>(p) + i);
            } else {
                float gt[8], pt[8];
                for (int q = 0; q < 8; ++q) {
                    gt[q] = opt_load<T>(g, i + q);
                    pt[q] = opt_load<T>(p, i + q);
                }
                gv = _mm256_loadu_ps(gt);
                pv = _mm256_loadu_ps(pt);
            }
            const __m256 gv0 = _mm256_mul_ps(gv, vgn);
            __m256 gused = gv0;
            if (use_wd) gused = _mm256_add_ps(gused, _mm256_mul_ps(pv, vwd));

            __m256 s1new = s1;
            __m256 s2v = vzero;
            if (is_mom) {
                if (P.step == 1) s1new = gused;
                else s1new = _mm256_add_ps(_mm256_mul_ps(s1, vb1), gused);
            } else if (is_lion) {
                __m256 interp = _mm256_add_ps(_mm256_mul_ps(s1, vb1), _mm256_mul_ps(om1, gv0));
                __m256 pos = _mm256_cmp_ps(interp, vzero, _CMP_GT_OQ);
                __m256 neg = _mm256_cmp_ps(interp, vzero, _CMP_LT_OQ);
                __m256 signv = _mm256_add_ps(_mm256_and_ps(pos, vone), _mm256_and_ps(neg, vneg));
                s2v = _mm256_mul_ps(vlr, signv);
                s1new = _mm256_add_ps(_mm256_mul_ps(s1, vb2), _mm256_mul_ps(om2, gv0));
            } else if (is_rms) {
                __m256 gg = _mm256_mul_ps(gused, gused);
                s1new = _mm256_add_ps(_mm256_mul_ps(s1, vb1), _mm256_mul_ps(om1, gg));
            } else if (is_adagrad) {
                s1new = _mm256_add_ps(s1, _mm256_mul_ps(gused, gused));
            }

            __m256 pnew = pv;
            if (is_mom) {
                pnew = _mm256_sub_ps(pv, _mm256_mul_ps(vlr, s1new));
            } else if (is_lion) {
                if (P.weight_decay > 0.0f) pnew = _mm256_mul_ps(pv, vdecay);
                pnew = _mm256_sub_ps(pnew, s2v);
            } else if (is_rms || is_adagrad) {
                __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(s1new), veps);
                pnew = _mm256_sub_ps(pv, _mm256_mul_ps(vlr, _mm256_div_ps(gv, denom)));
            }

            if (skip) {
                __m256 upd = _mm256_cmp_ps(gv, vzero, _CMP_NEQ_OQ);
                s1new = _mm256_blendv_ps(s1, s1new, upd);
                pnew = _mm256_blendv_ps(pv, pnew, upd);
            }

            if constexpr (std::is_same<T, float>::value) {
                _mm256_storeu_ps(static_cast<float*>(p) + i, pnew);
            } else {
                float ot[8];
                _mm256_storeu_ps(ot, pnew);
                for (int q = 0; q < 8; ++q) opt_store<T>(p, i + q, ot[q]);
            }
            _mm256_storeu_ps(s1buf + j, s1new);
            acc1 = _mm256_max_ps(acc1, _mm256_and_ps(s1new, mask4));
        }
        for (; j < cnt; ++j) {   // tail: scalar, same codes
            const long long i = begin + j;
            const float g_raw = opt_load<T>(g, i);
            const float p_val = opt_load<T>(p, i);
            OptElemResult r = opt_update_element<T>(
                P, qmap1, qmap1, am1, 0.0f, 0.0f, opt4_get(state1, i), 0, 0,
                g_raw, p_val, true);
            if (r.update_p)
                opt_store<T>(p, i, opt_update_p(P, P.optimizer_id, p_val, r.s1, r.s2,
                                                r.s3, r.s3, true));
            s1buf[j] = r.s1;
            n1 = std::fmax(n1, std::isnan(r.s1) ? 0.0f : std::fabs(r.s1));
        }
        {
            float t[8];
            _mm256_storeu_ps(t, acc1);
            for (int q = 0; q < 8; ++q) n1 = std::fmax(n1, t[q]);
        }

        absmax1[b] = n1;
        const __m256 vin1 = _mm256_set1_ps(n1 > 0.0f ? 1.0f / n1 : 0.0f);
        int j2 = 0;
        for (; j2 + 8 <= cnt; j2 += 8) {
            const long long i = begin + j2;
            __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_add_ps(
                _mm256_mul_ps(_mm256_loadu_ps(s1buf + j2), vin1), vone), vlev));
            q1 = _mm256_min_epi32(_mm256_max_epi32(q1, vzi), v15);
            __m128i b1 = _mm_packus_epi16(
                _mm_packus_epi32(_mm256_castsi256_si128(q1),
                                 _mm256_extracti128_si256(q1, 1)), _mm_setzero_si128());
            __m128i ev1 = _mm_and_si128(_mm_srli_epi16(b1, 8), m0f);
            __m128i od1 = _mm_and_si128(b1, m0f);
            __m128i pk1 = _mm_or_si128(_mm_slli_epi16(od1, 4), ev1);
            pk1 = _mm_shuffle_epi8(pk1, _mm_setr_epi8(0,2,4,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1));
            std::memcpy(state1 + (i >> 1), &pk1, 4);
        }
        for (; j2 < cnt; ++j2) {
            const long long i = begin + j2;
            opt4_set(state1, i, n1 > 0.0f ? opt4_quant(s1buf[j2] * (1.0f / n1)) : zc1);
        }
    }
}

#if defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // AVX2 available

// suiseiko Happy birthday 2026,11,13
//   （原句来自 _bnb_cpu_snapshot_0922 的旧快照；那份不含 4-bit 优化器，
//     所以抄到这里——才是真正参与编译、且真在跑 4-bit 的文件。）
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
template <typename T, int BS>
static inline void bnb_opt4_bs_call(
    const OptParams& P, const void* g, void* p, unsigned char* state1, unsigned char* state2,
    const float* qmap1, const float* qmap2, float* absmax1, float* absmax2, long long n, bool use_avx2
) {
    if (use_avx2) {
        if (state2 != nullptr)
            optimizer_4bit_blockwise_avx2<T, BS>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n);
        else
            optimizer_4bit_blockwise_avx2_one<T, BS>(P, g, p, state1, qmap1, absmax1, n);
    } else {
        optimizer_4bit_blockwise_scalar<T, BS>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n);
    }
}
#else
template <typename T, int BS>
static inline void bnb_opt4_bs_call(
    const OptParams& P, const void* g, void* p, unsigned char* state1, unsigned char* state2,
    const float* qmap1, const float* qmap2, float* absmax1, float* absmax2, long long n, bool use_avx2
) {
    (void)use_avx2;
    optimizer_4bit_blockwise_scalar<T, BS>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n);
}
#endif

template <typename T>
static inline void bnb_opt4_dispatch_bs(
    const OptParams& P, const void* g, void* p, unsigned char* state1, unsigned char* state2,
    const float* qmap1, const float* qmap2, float* absmax1, float* absmax2, long long n,
    int blocksize, bool use_avx2
) {
    switch (blocksize) {
    case 64: bnb_opt4_bs_call<T, 64>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n, use_avx2); break;
    case 128: bnb_opt4_bs_call<T, 128>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n, use_avx2); break;
    case 256: bnb_opt4_bs_call<T, 256>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n, use_avx2); break;
    case 512: bnb_opt4_bs_call<T, 512>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n, use_avx2); break;
    case 1024: bnb_opt4_bs_call<T, 1024>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n, use_avx2); break;
    default: break;
    }
}

void optimizer_update_4bit_blockwise_cpu(
    int optimizer_id, void* g, void* p, unsigned char* state1, unsigned char* state2, float beta1,
    float beta2, float beta3, float alpha, float eps, int step, float lr, const float* qmap1,
    const float* qmap2, float* absmax1, float* absmax2, float weight_decay, float gnorm_scale,
    bool skip_zeros, long long n, int dtype, int blocksize
) {
    if (n <= 0 || g == nullptr || p == nullptr || state1 == nullptr || qmap1 == nullptr ||
        absmax1 == nullptr)
        return;

    OptParams P;
    P.optimizer_id = optimizer_id;
    P.beta1 = beta1;
    P.beta2 = beta2;
    P.beta3 = beta3;
    P.alpha = alpha;
    P.eps = eps;
    P.lr = lr;
    P.weight_decay = weight_decay;
    P.gnorm_scale = gnorm_scale;
    P.step = step;
    P.skip_zeros = skip_zeros;
    P.correction1 = 1.0f - (float)std::pow((double)beta1, (double)step);
    P.correction2 = std::sqrt(1.0f - (float)std::pow((double)beta2, (double)step));
    P.step_size = -lr * P.correction2 / P.correction1;

    bool use_avx2 = false;
#if BNB_AVX2_CODE && (defined(__AVX2__) || defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__)))
    // both 2-state (adam/ademamix) and 1-state (momentum/lion/rmsprop/adagrad) have AVX2 twins now
    use_avx2 = has_avx2_cpu();
#endif
    (void)use_avx2;

    switch (dtype) {
    case 0:
        bnb_opt4_dispatch_bs<float>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n, blocksize, use_avx2);
        break;
    case 1:
        bnb_opt4_dispatch_bs<bf16_t>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n, blocksize, use_avx2);
        break;
    case 2:
        bnb_opt4_dispatch_bs<fp16_t>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n, blocksize, use_avx2);
        break;
    case 3:
        bnb_opt4_dispatch_bs<double>(P, g, p, state1, state2, qmap1, qmap2, absmax1, absmax2, n, blocksize, use_avx2);
        break;
    default:
        break;
    }
}

// fused 8-bit blockwise-dequant GEMM: out[M,N] = A[M,K] @ dequant8(B[N,K])
// ---------------------------------------------------------------------
// 🔴 2026-09-23 修了一个【正确性 bug】。
//    这里原来硬编码「线性码表」：w = (code*(2/255) - 1) * s，即假设
//    code[i] = 2*i/255 - 1。但 quantize_blockwise 默认用的是
//    create_dynamic_map()——一张【非线性的 256 项表】（动态指数+尾数）：
//        for i in 0..6: scale = 10^(i-6); 在 [0.1,1] 上取 2^i 个中点，
//        分别加正负 —— 合计 254 项，再补 0.0 与 1.0 = 256 项。
//    两者完全不同（线性斜坡步长约 0.0078，动态表前几项步长约 0.014）。
//    ⇒ 融合内核算出的结果与量化器【对不上】，实测相对误差约 100%。
//    修法：把码表作为参数传进来（256 float = 1 KB，常驻 L1），不再硬编码。
//    这是 AVX2 机器上 8bit 冻结线性层「不落地 fp32 权重」的基元。
// =====================================================================
//
// 🔴 2026-09-27 【ARM64 构建修复】与上面的 v3 GEMV 组同一个缺陷：这一段
//    （avx2_u8_to_f32_8 / avx2_u8_code_8 / avx2_gemm8_block_n /
//    avx2_gemm8_inference_f32）也没有守卫，ARM64 上会被无条件编译。
//    它唯一的使用点在 gemm_8bit_inference_cpu_fp32 的守卫块内，所以同样是漏了。
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif
static inline __m256 avx2_u8_to_f32_8(const unsigned char* p) {
    const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));   // 8 x u8
    const __m256i w = _mm256_cvtepu8_epi32(b);                               // 8 x i32
    return _mm256_cvtepi32_ps(w);                                            // 8 x f32
}

// 8 个 u8 码 -> 8 个 fp32（查表）。码表 1 KB，常驻 L1。
static inline __m256 avx2_u8_code_8(const unsigned char* p, const float* code) {
    return _mm256_set_ps(code[p[7]], code[p[6]], code[p[5]], code[p[4]],
                         code[p[3]], code[p[2]], code[p[1]], code[p[0]]);
}

static inline void avx2_gemm8_block_n(
    const float* A, const unsigned char* B, const float* absmax, float* out,
    long long K, long long lda, long long ldb, long long ldc, long long blocksize,
    long long m_begin, long long m_end, long long n
) {
    const float inv255 = 2.0f / 255.0f;
    const unsigned char* wrow = B + n * ldb;
    const float* srow = absmax + n * ((K + blocksize - 1) / blocksize);
    for (long long m0 = m_begin; m0 < m_end; m0 += 4) {
        const long long mcnt = std::min(4LL, m_end - m0);
        __m256 acc[4];
        for (long long j = 0; j < mcnt; ++j) acc[j] = _mm256_setzero_ps();
        long long next_scale = blocksize;
        long long kbi = 0;
        long long k = 0;
        for (; k + 16 <= K; k += 16) {
            while (k >= next_scale) { ++kbi; next_scale += blocksize; }
            const float s0 = srow[kbi];
            while (k + 8 >= next_scale) { ++kbi; next_scale += blocksize; }
            const float s1 = srow[kbi];
            const __m256 wv0 = _mm256_fmadd_ps(avx2_u8_to_f32_8(wrow + k), _mm256_set1_ps(s0 * inv255), _mm256_set1_ps(-s0));
            const __m256 wv1 = _mm256_fmadd_ps(avx2_u8_to_f32_8(wrow + k + 8), _mm256_set1_ps(s1 * inv255), _mm256_set1_ps(-s1));
            for (long long j = 0; j < mcnt; ++j) {
                const float* xr = A + (m0 + j) * lda + k;
                acc[j] = _mm256_fmadd_ps(wv0, avx2_load8(xr), acc[j]);
                acc[j] = _mm256_fmadd_ps(wv1, avx2_load8(xr + 8), acc[j]);
            }
        }
        for (; k + 8 <= K; k += 8) {
            while (k >= next_scale) { ++kbi; next_scale += blocksize; }
            const float s = srow[kbi];
            const __m256 wv = _mm256_fmadd_ps(avx2_u8_to_f32_8(wrow + k), _mm256_set1_ps(s * inv255), _mm256_set1_ps(-s));
            for (long long j = 0; j < mcnt; ++j) {
                acc[j] = _mm256_fmadd_ps(wv, avx2_load8(A + (m0 + j) * lda + k), acc[j]);
            }
        }
        float totals[4];
        for (long long j = 0; j < mcnt; ++j) totals[j] = avx2_hsum(acc[j]);
        for (long long kt = k; kt < K; ++kt) {
            const float w = (wrow[kt] * inv255 - 1.0f) * srow[kt / blocksize];
            for (long long j = 0; j < mcnt; ++j) totals[j] += w * A[(m0 + j) * lda + kt];
        }
        for (long long j = 0; j < mcnt; ++j) out[(m0 + j) * ldc + n] = totals[j];
    }
}

static void avx2_gemm8_inference_f32(
    const float* A, const unsigned char* B, const float* absmax, float* out,
    long long M, long long N, long long K,
    long long lda, long long ldb, long long ldc, long long blocksize
) {
    long long MB = 128;
    if (K > 0) {
        long long target = (256LL * 1024LL) / (K * 4LL);
        if (target < 16) target = 16;
        if (target > 128) target = 128;
        MB = (target / 4) * 4;
        if (MB < 4) MB = 4;
    }
    if (M > MB) {
        BNB_OMP_PARALLEL_FOR
        for (long long mb = 0; mb < M; mb += MB) {
            const long long mend = std::min(mb + MB, M);
            for (long long n = 0; n < N; ++n)
                avx2_gemm8_block_n(A, B, absmax, out, K, lda, ldb, ldc, blocksize, mb, mend, n);
        }
    } else {
        BNB_OMP_PARALLEL_FOR
        for (long long n = 0; n < N; ++n)
            avx2_gemm8_block_n(A, B, absmax, out, K, lda, ldb, ldc, blocksize, 0, M, n);
    }
}

#if defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // AVX2 available (fused 8-bit dequant GEMM group)

static void scalar_gemm8_inference_f32(
    const float* A, const unsigned char* B, const float* absmax, float* out,
    long long M, long long N, long long K,
    long long lda, long long ldb, long long ldc, long long blocksize
) {
    const float inv255 = 2.0f / 255.0f;
    BNB_OMP_PARALLEL_FOR
    for (long long n = 0; n < N; ++n) {
        const unsigned char* wrow = B + n * ldb;
        const float* srow = absmax + n * ((K + blocksize - 1) / blocksize);
        for (long long m = 0; m < M; ++m) {
            float total = 0.0f;
            for (long long k = 0; k < K; ++k)
                total += A[m * lda + k] * (wrow[k] * inv255 - 1.0f) * srow[k / blocksize];
            out[m * ldc + n] = total;
        }
    }
}

void gemm_8bit_inference_cpu_fp32(
    const float* A, const unsigned char* B, const float* absmax, float* out,
    long long M, long long N, long long K,
    long long lda, long long ldb, long long ldc, long long blocksize
) {
    if (M <= 0 || N <= 0 || K <= 0 || blocksize <= 0)
        return;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    if (has_avx2_cpu() && (blocksize & 7) == 0) {
        avx2_gemm8_inference_f32(A, B, absmax, out, M, N, K, lda, ldb, ldc, blocksize);
        return;
    }
#endif
    scalar_gemm8_inference_f32(A, B, absmax, out, M, N, K, lda, ldb, ldc, blocksize);
}

// ============================================================================
// Fused elementwise kernels for CPU training  (added 2026-09-18)
// ----------------------------------------------------------------------------
// Motivation (measured on R5-4500U, 30.49M AR model, batch=8 T=256):
//   Training step 2.819 s splits into GEMM 63.6% / elementwise 20.8% /
//   attention 7.6% / copy 2.8% / other 5.0%.  The GEMM part runs at
//   198.5 GFLOPS vs a 215 GFLOPS same-shape pure-GEMM baseline (= 92%,
//   effectively saturated), so the ONLY remaining headroom is the
//   elementwise block, which burns 20.8% of the step for <5% of the FLOPs.
//
//   PyTorch's eager RMSNorm expands to SIX aten ops per call:
//       pow -> mean -> add(eps) -> rsqrt -> mul(x) -> mul(weight)
//   and a transformer block calls it twice => 120 extra dispatches per
//   forward, each with its own intermediate tensor allocation.  SwiGLU adds
//   silu + mul.  Fusing each chain into one kernel removes the dispatch cost
//   and the intermediate traffic.
//
// All kernels: row-major fp32, optional AVX2 path (auto-detected) with a
// byte-identical scalar fallback.  Threaded with OpenMP over rows.
// ============================================================================

// ---------------------------------------------------------------------------
// RMSNorm forward:  out = (x + res) / sqrt(mean((x+res)^2) + eps) * weight
//   x      [M, D] fp32
//   res    [M, D] or NULL      (residual added BEFORE the norm)
//   weight [D]    or NULL      (NULL => no learnable scale)
//   out    [M, D]
//   xs     [M]    optional     (saves 1/rms per row for the backward)
// Returns the number of rows processed.
// ---------------------------------------------------------------------------
long long fused_rmsnorm_fwd_cpu(
    const float* x, const float* res, const float* weight, float* out, float* xs,
    long long M, long long D, float eps
) {
    if (M <= 0 || D <= 0) {
        return 0;
    }
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    const bool use_avx = has_avx2_cpu();
#else
    const bool use_avx = false;
#endif
    // NT store 分档（2026-10-05）：本核心里 out 【只写一次】，可上 NT。
    // 前提是去掉"h=x+res 暂存进 out"的老写法 —— 那种写法 out 被写两次、读一次
    //（流量 20 B/元素：读x4+写h4+读h4+写out4+读w4），而必要流量只有 12 B。
    // 行只有 D*4 = 8 KB（D=2048）⇒ 第一趟读过的 x+res 仍在 L1d(32KB)/L2，
    // 第二趟重取是缓存命中：多付一次 res 的 4B 读，省掉 out 的一读一写 8B。
    // 实测（同进程两实现对比、输出逐位相同）：16k×2048 上 0.029s → 0.018s = 1.61x。
    // 旧记录此处写"有效带宽 18.74 → 30.09 GB/s（实测上限 35.5 的 85%）"：那个 35.5 GB/s 分母
    // 后经独立测量作废（本机上限：读约 25、NT 写 22~25 GB/s），且名义 B/元素不等于 DRAM 流量
    //（第二趟是缓存命中）。故只保留绝对时间与比值，不再给该口径的百分比。
    // NT 开关：**按总足迹**判，不是按 out 字节数。这个核还流式读 x（和 res），这些读会把 out 的
    // 行从 L3 里驱逐掉 ⇒ 常规写照样付 RFO 的 DRAM 读。决定胜负的是 x+res+out 的总足迹与每 CCX L3
    // （本机 4 MiB）的关系：
    //     实测（thr0/thr2/thr16/thr20000 四构建，交错、hot、21 次中位、单线程、D=2048）：
    //       1 MiB 0.95~1.07x（等价）   2 MiB 1.79~1.82x   3 MiB 1.55x   4 MiB 1.45x
    //       8 MiB 1.49x  12 MiB 1.44x  16 MiB 1.47x      32 MiB 1.46x
    //     out=1 MiB ⇒ 足迹 3 MiB < 4 MiB ⇒ 全驻留 ⇒ NT 无益；out=2 MiB ⇒ 足迹 6 MiB ⇒ 溢出 ⇒ NT 赢。
    // 纯写核不能用这个判据（同一份数据在纯写下 4 MiB 会退化到 0.23~0.89x）——它们仍走
    // bnb_nt_threshold_bytes() 的 16 MiB 全局保守阈值，见 cpu_cache.h。
    const size_t out_bytes = (size_t)M * (size_t)D * sizeof(float);
    const size_t footprint = out_bytes * (res ? 3u : 2u);   // x (+ res) + out
#if defined(BNB_NT_FORCE_OFF)
    // 仅供 A/B：把这个核的 NT 彻底关掉，作为控制臂（判据本身不受 BNB_NT_THRESHOLD_MB 影响）
    const bool use_nt = false;
#else
    const bool use_nt = bnb_is_aligned_for_nt(out) && bnb_nt_stream_worth(footprint);
#endif
#if defined(_OPENMP)
#pragma omp parallel
#endif
    {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
    for (long long i = 0; i < M; ++i) {
        const float* xr = x + i * D;
        const float* rr = res ? (res + i * D) : nullptr;
        float* orow = out + i * D;
        double acc = 0.0;
        long long j = 0;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
        if (use_avx) {
            // 第一趟：只累加 Σ(x+res)²，不碰 out
            for (; j + 8 <= D; j += 8) {
                __m256 xv = _mm256_loadu_ps(xr + j);
                if (rr) {
                    xv = _mm256_add_ps(xv, _mm256_loadu_ps(rr + j));
                }
                __m256 sq = _mm256_mul_ps(xv, xv);
                // horizontal sum of 8 lanes
                __m128 lo = _mm256_castps256_ps128(sq);
                __m128 hi = _mm256_extractf128_ps(sq, 1);
                __m128 s4 = _mm_add_ps(lo, hi);
                __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
                acc += static_cast<double>(_mm_cvtss_f32(s1));
            }
        }
#endif
        for (; j < D; ++j) {
            const float h = xr[j] + (rr ? rr[j] : 0.0f);
            acc += static_cast<double>(h) * static_cast<double>(h);
        }
        const float mean = static_cast<float>(acc / static_cast<double>(D));
        const float r = 1.0f / std::sqrt(mean + eps);   // 1/rms
        if (xs) {
            xs[i] = r;
        }
        j = 0;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
        if (use_avx) {
            const __m256 rv = _mm256_set1_ps(r);
            for (; j + 8 <= D; j += 8) {
                // 第二趟：重取 x+res（缓存命中），out 只写这一次
                __m256 h = _mm256_loadu_ps(xr + j);
                if (rr) {
                    h = _mm256_add_ps(h, _mm256_loadu_ps(rr + j));
                }
                __m256 y = _mm256_mul_ps(h, rv);
                if (weight) {
                    y = _mm256_mul_ps(y, _mm256_loadu_ps(weight + j));
                }
                if (use_nt) {
                    _mm256_stream_ps(orow + j, y);
                } else {
                    _mm256_storeu_ps(orow + j, y);
                }
            }
        }
#endif
        for (; j < D; ++j) {
            float y = (xr[j] + (rr ? rr[j] : 0.0f)) * r;
            if (weight) {
                y *= weight[j];
            }
            orow[j] = y;
        }
    }
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    if (use_nt) {
        _mm_sfence();   // NT 是弱序；每线程一次即可（行间不需要）—— x86-only intrinsic
    }
#endif
    }   // omp parallel
    return M;
}

// ---------------------------------------------------------------------------
// RMSNorm backward.
//   r = 1/rms = xs[i] (saved by the forward)
//   dx_j = dy_j * w_j * r  -  (r^3 * x_j / D) * sum_i (dy_i * w_i * x_i)
//   dw_j = sum_i dy_i * x_j * r
//   x      [M, D]  the input that was normalised (x + res)
//   dout   [M, D]
//   xs     [M]     1/rms per row
//   dx     [M, D] or NULL
//   dw     [D]     or NULL (accumulated, caller zeroes it)
// ---------------------------------------------------------------------------
long long fused_rmsnorm_bwd_cpu(
    const float* x, const float* weight, const float* dout, const float* xs,
    float* dx, float* dw, long long M, long long D
) {
    if (M <= 0 || D <= 0) {
        return 0;
    }
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    const bool use_avx = has_avx2_cpu();
#else
    const bool use_avx = false;
#endif
    const float invD = 1.0f / static_cast<float>(D);
    // dw accumulation across OpenMP threads needs a per-thread copy; the
    // straightforward loop below is therefore kept serial-safe by using a
    // deterministic row-block reduction guarded by a critical section.
    //
    // 2026-09-22 修复（外部 review 指出）：线程数原来【硬编码 64】，
    //   · 实际线程数 > 64 时，tid >= 64 的线程会被折叠到最后一个槽 ⇒ dw 数据竞争
    //   · 且无论如何都分配 64*D 个 double（D=4096 时是 2 MB 白占）
    // 下面的 omp parallel for 没有 num_threads 子句 ⇒ omp_get_max_threads()
    // 就是实际使用的上限。
    // 关于 dw_acc 用 double 累加、最后才 cast 回 float（review 提出的疑问）：
    //   这不是随手写的 —— dw 是【跨 M 行、再跨线程】的双重归约。
    //   M 可达数万行，float 累加在这种规模下会丢有效位；用 double 让归约与
    //   行顺序、线程数无关（同一输入在不同 OMP_NUM_THREADS 下得到更接近的结果）。
    //   最终写回 dw 是 float（对外类型如此），但归约过程用 double。
    // 下面用 omp_get_max_threads() 而不是硬编码：见本段注释开头的修复说明。
    int tid_max = 1;
#if defined(_OPENMP)
    tid_max = omp_get_max_threads();
    if (tid_max < 1)
        tid_max = 1;
#endif
    std::vector<double> dw_acc;
    if (dw) {
        dw_acc.assign(static_cast<size_t>(D) * static_cast<size_t>(tid_max), 0.0);
    }
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < M; ++i) {
        const float* xr = x + i * D;
        const float* dr = dout + i * D;
        float* dxr = dx ? (dx + i * D) : nullptr;
        const float r = xs[i];
        const float r3 = r * r * r;
        // s = sum_j dy_j * w_j * x_j
        double s = 0.0;
        long long j = 0;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
        if (use_avx) {
            __m256 acc = _mm256_setzero_ps();
            for (; j + 8 <= D; j += 8) {
                __m256 dy = _mm256_loadu_ps(dr + j);
                __m256 xv = _mm256_loadu_ps(xr + j);
                if (weight) {
                    dy = _mm256_mul_ps(dy, _mm256_loadu_ps(weight + j));
                }
                acc = _mm256_add_ps(acc, _mm256_mul_ps(dy, xv));
            }
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
            s = static_cast<double>(_mm_cvtss_f32(s1));
        }
#endif
        for (; j < D; ++j) {
            const float dy = dr[j] * (weight ? weight[j] : 1.0f);
            s += static_cast<double>(dy) * static_cast<double>(xr[j]);
        }
        const float coef = r3 * static_cast<float>(s) * invD;
        j = 0;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
        if (use_avx) {
            const __m256 rv = _mm256_set1_ps(r);
            const __m256 cv = _mm256_set1_ps(coef);
            for (; j + 8 <= D; j += 8) {
                __m256 xv = _mm256_loadu_ps(xr + j);
                __m256 dy = _mm256_loadu_ps(dr + j);
                __m256 w = weight ? _mm256_loadu_ps(weight + j) : _mm256_set1_ps(1.0f);
                // dx = dy*w*r - coef*x
                __m256 d = _mm256_sub_ps(_mm256_mul_ps(_mm256_mul_ps(dy, w), rv),
                                         _mm256_mul_ps(cv, xv));
                if (dxr) {
                    _mm256_storeu_ps(dxr + j, d);
                }
            }
        }
#endif
        for (; j < D; ++j) {
            const float dy = dr[j] * (weight ? weight[j] : 1.0f);
            if (dxr) {
                dxr[j] = dy * r - coef * xr[j];
            }
        }
        if (dw) {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            if (tid >= tid_max) {
                tid = tid_max - 1;
            }
            double* dwr = dw_acc.data() + static_cast<size_t>(tid) * D;
            const float rq = r;
            for (long long j2 = 0; j2 < D; ++j2) {
                dwr[j2] += static_cast<double>(dr[j2]) * static_cast<double>(xr[j2]) * rq;
            }
        }
    }
    if (dw) {
        for (long long j = 0; j < D; ++j) {
            double a = 0.0;
            for (int t = 0; t < tid_max; ++t) {
                a += dw_acc[static_cast<size_t>(t) * D + j];
            }
            dw[j] = static_cast<float>(a);
        }
    }
    return M;
}

// ---------------------------------------------------------------------------
// SwiGLU forward:  out = silu(gate) * up          silu(v) = v * sigmoid(v)
// ---------------------------------------------------------------------------
long long fused_swiglu_fwd_cpu(const float* gate, const float* up, float* out, long long n) {
    if (n <= 0) {
        return 0;
    }
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    const bool use_avx = has_avx2_cpu();
#else
    const bool use_avx = false;
#endif
    // NT store 分档（2026-09-22）：out 纯写、读 gate+up 8B / 写 out 4B
    // ⇒ 有 RFO 时 16B/元素，无 RFO 时 12B/元素（省 25%）。
    // 实测本算子跑到天花板的 70~72%（17.4~18.0 GB/s）⇒ 确实是访存受限，NT 有戏。
    // 对齐：i 以 8 递增，只需 out 基址 32B 对齐。
    const bool use_nt = bnb_is_aligned_for_nt(out) &&
                        ((size_t)n * sizeof(float) >= bnb_nt_threshold_bytes());
    long long i = 0;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    if (use_avx) {
        for (; i + 8 <= n; i += 8) {
            const __m256 g = _mm256_loadu_ps(gate + i);
            // sigmoid(g) = 1/(1+exp(-g))
            const __m256 ng = _mm256_sub_ps(_mm256_setzero_ps(), g);
            // no AVX2 exp intrinsic; use the scalar path per lane (still one pass,
            // no intermediate tensor) -- exp is cheap relative to the memory traffic
            alignas(32) float gv[8], nv[8];
            _mm256_store_ps(gv, g);
            _mm256_store_ps(nv, ng);
            alignas(32) float s[8];
            for (int k = 0; k < 8; ++k) {
                s[k] = gv[k] / (1.0f + std::exp(nv[k]));
            }
            const __m256 silu = _mm256_load_ps(s);
            const __m256 u = _mm256_loadu_ps(up + i);
            const __m256 v = _mm256_mul_ps(silu, u);
            if (use_nt)
                _mm256_stream_ps(out + i, v);
            else
                _mm256_storeu_ps(out + i, v);
        }
        if (use_nt)
            _mm_sfence();
    }
#endif
    for (; i < n; ++i) {
        const float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
    return n;
}

// ---------------------------------------------------------------------------
// SwiGLU backward.
//   dgate = dout * up * silu'(gate)
//   dup   = dout * silu(gate)
//   silu'(v) = sigmoid(v) * (1 + v * (1 - sigmoid(v)))
// ---------------------------------------------------------------------------
long long fused_swiglu_bwd_cpu(
    const float* gate, const float* up, const float* dout, float* dgate, float* dup, long long n
) {
    if (n <= 0) {
        return 0;
    }
    for (long long i = 0; i < n; ++i) {
        const float g = gate[i];
        const float sg = 1.0f / (1.0f + std::exp(-g));
        const float silu = g * sg;
        const float dsilu = sg * (1.0f + g * (1.0f - sg));
        const float d = dout[i];
        if (dgate) {
            dgate[i] = d * up[i] * dsilu;
        }
        if (dup) {
            dup[i] = d * silu;
        }
    }
    return n;
}

// ---------------------------------------------------------------------------
// Fused residual + LayerScale:  out = x + scale * y
//   x     [M, D]
//   y     [M, D]
//   scale [D] or NULL (NULL => plain add)
// ---------------------------------------------------------------------------
long long fused_add_scale_cpu(
    const float* x, const float* y, const float* scale, float* out, long long M, long long D
) {
    const long long n = M * D;
    if (n <= 0) {
        return 0;
    }
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    const bool use_avx = has_avx2_cpu();
#else
    const bool use_avx = false;
#endif
    if (scale == nullptr) {
        for (long long i = 0; i < n; ++i) {
            out[i] = x[i] + y[i];
        }
        return n;
    }
    // NT store 分档（2026-09-22）：out 纯写，读 x+y 8B / 写 out 4B ⇒ 省 4B/16B = 25% 流量。
    // 同 fused_swiglu_fwd 的模式（那个实测稳定 1.09x）。
    const bool use_nt = bnb_is_aligned_for_nt(out) &&
                        ((size_t)n * sizeof(float) >= bnb_nt_threshold_bytes());
    long long i = 0;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    if (use_avx) {
        for (; i + 8 <= n; i += 8) {
            const long long j = i % D;
            if (j + 8 <= D) {
                const __m256 s = _mm256_loadu_ps(scale + j);
                const __m256 xv = _mm256_loadu_ps(x + i);
                const __m256 yv = _mm256_loadu_ps(y + i);
                const __m256 v = _mm256_add_ps(xv, _mm256_mul_ps(s, yv));
                if (use_nt)
                    _mm256_stream_ps(out + i, v);
                else
                    _mm256_storeu_ps(out + i, v);
            } else {
                for (long long k = i; k < i + 8; ++k) {
                    out[k] = x[k] + scale[k % D] * y[k];
                }
            }
        }
        // NT store 后需要 fence（一次，摊到 n 个元素上可忽略）
        if (use_nt)
            _mm_sfence();
    }
#endif
    for (; i < n; ++i) {
        out[i] = x[i] + scale[i % D] * y[i];
    }
    return n;
}

// ============================================================================
// Fused elementwise kernels — v2 (2026-09-18)
// ----------------------------------------------------------------------------
// v1 的三条实测结论（bench_fused_e2e2.py）:
//   RMSNorm  融合  ⇒ +3.5%  ✅（6 个算子，值得）
//   SwiGLU   融合  ⇒ -6.5%  ❌ 两个根因：
//        ① 模型里 chunk(2,-1) 是【非连续视图】 ⇒ v1 做了两次 11 MB 的 contiguous 拷贝
//        ② v1 的 backward 是纯标量循环（没 AVX2），而 eager silu_backward 是向量化的
//   残差融合 融合  ⇒ -7.4%  ❌（只有 2 个算子，ctypes 调用开销不划算）
//
// v2 的改动：
//   1. SwiGLU 前向/反向支持【任意 stride】（直接吃 chunk 出来的视图，零拷贝）
//   2. SwiGLU 反向向量化（AVX2）
//   3. 全部算子提供 __restrict 提示 + 更紧凑的内循环
// ============================================================================

// ---------------------------------------------------------------------------
// Strided SwiGLU forward:  out[i,j] = silu(gate[i,j]) * up[i,j]
//   gate  基址，行步长 gs0，列步长 gs1（chunk 出来的是 gs0=2H, gs1=1）
//   up    同理
//   out   连续 (os0=D, os1=1)
// 这样可以直接吃 w12(x).chunk(2,-1) 的两个视图，零拷贝。
// ---------------------------------------------------------------------------
long long fused_swiglu_strided_fwd_cpu(
    const float* gate, long long gs0, long long gs1,
    const float* up, long long us0, long long us1,
    float* out, long long os0, long long M, long long D
) {
    if (M <= 0 || D <= 0) {
        return 0;
    }
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    const bool use_avx = has_avx2_cpu();
#else
    const bool use_avx = false;
#endif
    const bool g_cont = (gs1 == 1);
    const bool u_cont = (us1 == 1);
    const bool o_cont = true;
    BNB_OMP_PARALLEL_FOR
    for (long long i = 0; i < M; ++i) {
        const float* g = gate + i * gs0;
        const float* u = up + i * us0;
        float* o = out + i * os0;
        long long j = 0;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
        if (use_avx) {
            for (; j + 8 <= D; j += 8) {
                __m256 gv, uv;
                if (g_cont && u_cont) {
                    gv = _mm256_loadu_ps(g + j);
                    uv = _mm256_loadu_ps(u + j);
                } else {   // arbitrary column stride: scalar gather, then same vector math
                    alignas(32) float ga[8], ua[8];
                    for (int k = 0; k < 8; ++k) {
                        ga[k] = g[(j + k) * gs1];
                        ua[k] = u[(j + k) * us1];
                    }
                    gv = _mm256_load_ps(ga);
                    uv = _mm256_load_ps(ua);
                }
                // sigmoid(g) = 1/(1+exp(-g))，逐 lane 标量 exp（内存受限，exp 不是瓶颈）
                alignas(32) float gv_a[8];
                _mm256_store_ps(gv_a, gv);
                alignas(32) float silu_a[8];
                for (int k = 0; k < 8; ++k) {
                    const float v = gv_a[k];
                    silu_a[k] = v / (1.0f + std::exp(-v));
                }
                const __m256 silu = _mm256_load_ps(silu_a);
                _mm256_storeu_ps(o + j, _mm256_mul_ps(silu, uv));
            }
        }
#endif
        for (; j < D; ++j) {
            const float gv = g[j * gs1];
            const float uv = u[j * us1];
            o[j] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
    }
    return M;
}

// ---------------------------------------------------------------------------
// Strided SwiGLU backward (vectorised).
//   dgate = dout * up * silu'(gate)
//   dup   = dout * silu(gate)
// ---------------------------------------------------------------------------
long long fused_swiglu_strided_bwd_cpu(
    const float* gate, long long gs0, long long gs1,
    const float* up, long long us0, long long us1,
    const float* dout, long long ds0, long long ds1,
    float* dgate, long long dg0, long long dg1,
    float* dup, long long du0, long long du1,
    long long M, long long D
) {
    if (M <= 0 || D <= 0) {
        return 0;
    }
    const bool all_cont = (gs1 == 1 && us1 == 1 && ds1 == 1 && dg1 == 1 && du1 == 1);
    BNB_OMP_PARALLEL_FOR
    for (long long i = 0; i < M; ++i) {
        const float* g = gate + i * gs0;
        const float* u = up + i * us0;
        const float* d = dout + i * ds0;
        float* dg = dgate + i * dg0;
        float* du = dup + i * du0;
        long long j = 0;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
        if (has_avx2_cpu()) {
            for (; j + 8 <= D; j += 8) {
                __m256 gv, uv, dv;
                if (all_cont) {
                    gv = _mm256_loadu_ps(g + j);
                    uv = _mm256_loadu_ps(u + j);
                    dv = _mm256_loadu_ps(d + j);
                } else {   // arbitrary column stride: scalar gather, then same vector math
                    alignas(32) float ga[8], ua[8], da[8];
                    for (int k = 0; k < 8; ++k) {
                        ga[k] = g[(j + k) * gs1];
                        ua[k] = u[(j + k) * us1];
                        da[k] = d[(j + k) * ds1];
                    }
                    gv = _mm256_load_ps(ga);
                    uv = _mm256_load_ps(ua);
                    dv = _mm256_load_ps(da);
                }
                alignas(32) float ga[8];
                _mm256_store_ps(ga, gv);
                alignas(32) float silu_a[8];
                alignas(32) float dsilu_a[8];
                for (int k = 0; k < 8; ++k) {
                    const float v = ga[k];
                    const float sg = 1.0f / (1.0f + std::exp(-v));
                    silu_a[k] = v * sg;
                    dsilu_a[k] = sg * (1.0f + v * (1.0f - sg));
                }
                const __m256 silu = _mm256_load_ps(silu_a);
                const __m256 dsilu = _mm256_load_ps(dsilu_a);
                const __m256 dgv = _mm256_mul_ps(_mm256_mul_ps(dv, uv), dsilu);   // dgate = d * u * dsilu
                const __m256 duv = _mm256_mul_ps(dv, silu);                        // dup   = d * silu
                if (all_cont) {
                    if (dgate) _mm256_storeu_ps(dg + j, dgv);
                    if (dup) _mm256_storeu_ps(du + j, duv);
                } else {
                    alignas(32) float dga[8], dua[8];
                    _mm256_store_ps(dga, dgv);
                    _mm256_store_ps(dua, duv);
                    if (dgate)
                        for (int k = 0; k < 8; ++k) dg[(j + k) * dg1] = dga[k];
                    if (dup)
                        for (int k = 0; k < 8; ++k) du[(j + k) * du1] = dua[k];
                }
            }
        }
#endif
        for (; j < D; ++j) {
            const float gv = g[j * gs1];
            const float uv = u[j * us1];
            const float dv = d[j * ds1];
            const float sg = 1.0f / (1.0f + std::exp(-gv));
            const float silu = gv * sg;
            const float dsilu = sg * (1.0f + gv * (1.0f - sg));
            if (dgate) {
                dg[j * dg1] = dv * uv * dsilu;
            }
            if (dup) {
                du[j * du1] = dv * silu;
            }
        }
    }
    return M;
}

// ---------------------------------------------------------------------------
// 融合【残差加 + LayerScale + 下一个 RMSNorm】的输入准备
//
//   h = x + scale * y            (残差 + LayerScale)
//   out = h                       (直接就是下一个 norm 的输入)
//
// 单看这两个算子不值得融合（ctypes 开销 > 收益），但把它和后面的
// fused_rmsnorm 串起来用就可以省一次中间张量的往返。
// 这里提供的是 in-place 版本（out == x 允许），省一次分配。
// ---------------------------------------------------------------------------
long long fused_add_scale_inplace_cpu(
    float* x, const float* y, const float* scale, long long M, long long D
) {
    const long long n = M * D;
    if (n <= 0) {
        return 0;
    }
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    const bool use_avx = has_avx2_cpu();
#else
    const bool use_avx = false;
#endif
    if (scale == nullptr) {
        BNB_OMP_PARALLEL_FOR
        for (long long i = 0; i < n; ++i) {
            x[i] += y[i];
        }
        return n;
    }
    // 按行并行，行内连续 —— 避免 v1 里每个 8 元素块做一次 i%D 取模
    BNB_OMP_PARALLEL_FOR
    for (long long i = 0; i < M; ++i) {
        float* xr = x + i * D;
        const float* yr = y + i * D;
        long long j = 0;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
        if (use_avx) {
            for (; j + 8 <= D; j += 8) {
                const __m256 s = _mm256_loadu_ps(scale + j);
                const __m256 xv = _mm256_loadu_ps(xr + j);
                const __m256 yv = _mm256_loadu_ps(yr + j);
                _mm256_storeu_ps(xr + j, _mm256_add_ps(xv, _mm256_mul_ps(s, yv)));
            }
        }
#endif
        for (; j < D; ++j) {
            xr[j] += scale[j] * yr[j];
        }
    }
    return M;
}

// ---------------------------------------------------------------------------
// 融合【残差 + LayerScale + RMSNorm】——一次调用完成
//   h   = x + scale * y
//   out = h / sqrt(mean(h^2)+eps) * weight
//   h_out (可选) 保存 h，供后续残差用
// 这一条链是 6+2 = 8 个算子，融合才划算。
// ---------------------------------------------------------------------------
long long fused_add_scale_rmsnorm_cpu(
    float* x, const float* y, const float* scale,
    const float* weight, float* out, float* xs, long long M, long long D, float eps
) {
    if (M <= 0 || D <= 0) {
        return 0;
    }
    // 第一步：in-place 残差 + LayerScale
    fused_add_scale_inplace_cpu(x, y, scale, M, D);
    // 第二步：对 x 做 RMSNorm（x 现在就是 h），res 传 NULL
    return fused_rmsnorm_fwd_cpu(x, nullptr, weight, out, xs, M, D, eps);
}

// ---------------------------------------------------------------------------
// 2-/3-bit blockwise dequantization (research prototype, see q3bit_proto.py).
// The scalar reference is cross-checked against the vector paths by selftest_cpu.
// ---------------------------------------------------------------------------
static inline float bnb_q3bit_value(int code, float scale, float amax) {
    return (float)code * scale - amax;
}

void dequantize_3bit_scalar_cpu(const unsigned char* packed, const float* absmax, float* out,
                                long long n_blocks, long long block) {
    for (long long b = 0; b < n_blocks; ++b) {
        const unsigned char* p = packed + b * (block / 8) * 3;
        const float amax = absmax[b];
        const float scale = amax / 3.5f;
        float* dst = out + b * block;
        for (long long g = 0; g < block; g += 8) {
            const unsigned char* q = p + (g / 8) * 3;
            unsigned v = (unsigned)q[0] | ((unsigned)q[1] << 8) | ((unsigned)q[2] << 16);
            for (int j = 0; j < 8; ++j) {
                dst[g + j] = bnb_q3bit_value((int)((v >> (3 * j)) & 7), scale, amax);
            }
        }
    }
}

void dequantize_2bit_scalar_cpu(const unsigned char* packed, const float* absmax, float* out,
                                long long n_blocks, long long block) {
    for (long long b = 0; b < n_blocks; ++b) {
        const unsigned char* p = packed + b * (block / 4);
        const float amax = absmax[b];
        const float scale = amax / 1.5f;
        float* dst = out + b * block;
        for (long long g = 0; g < block; g += 8) {
            const unsigned char* q = p + (g / 4);
            unsigned v = (unsigned)q[0] | ((unsigned)q[1] << 8);
            for (int j = 0; j < 8; ++j) {
                dst[g + j] = bnb_q3bit_value((int)((v >> (2 * j)) & 3), scale, amax);
            }
        }
    }
}

#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
static inline void bnb_dequant_3bit_avx2(const unsigned char* packed, const float* absmax,
                                         float* out, long long n_blocks, long long block) {
    for (long long b = 0; b < n_blocks; ++b) {
        const unsigned char* p = packed + b * (block / 8) * 3;
        const float amax = absmax[b];
        const float scale = amax / 3.5f;
        const __m256 vs = _mm256_set1_ps(scale);
        const __m256 va = _mm256_set1_ps(amax);
        float* dst = out + b * block;
        for (long long g = 0; g < block; g += 8) {
            const unsigned char* q = p + (g / 8) * 3;
            unsigned v = (unsigned)q[0] | ((unsigned)q[1] << 8) | ((unsigned)q[2] << 16);
            __m256i codes = _mm256_setr_epi32(
                (int)(v & 7), (int)((v >> 3) & 7), (int)((v >> 6) & 7), (int)((v >> 9) & 7),
                (int)((v >> 12) & 7), (int)((v >> 15) & 7), (int)((v >> 18) & 7),
                (int)((v >> 21) & 7));
            __m256 f = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(codes), vs), va);
            _mm256_storeu_ps(dst + g, f);
        }
    }
}

static inline void bnb_dequant_2bit_avx2(const unsigned char* packed, const float* absmax,
                                         float* out, long long n_blocks, long long block) {
    for (long long b = 0; b < n_blocks; ++b) {
        const unsigned char* p = packed + b * (block / 4);
        const float amax = absmax[b];
        const float scale = amax / 1.5f;
        const __m256 vs = _mm256_set1_ps(scale);
        const __m256 va = _mm256_set1_ps(amax);
        float* dst = out + b * block;
        for (long long g = 0; g < block; g += 8) {
            const unsigned char* q = p + (g / 4);
            unsigned v = (unsigned)q[0] | ((unsigned)q[1] << 8);
            __m256i codes = _mm256_setr_epi32(
                (int)(v & 3), (int)((v >> 2) & 3), (int)((v >> 4) & 3), (int)((v >> 6) & 3),
                (int)((v >> 8) & 3), (int)((v >> 10) & 3), (int)((v >> 12) & 3),
                (int)((v >> 14) & 3));
            __m256 f = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(codes), vs), va);
            _mm256_storeu_ps(dst + g, f);
        }
    }
}
#endif

#if defined(_M_ARM64) || defined(__aarch64__)
static inline void bnb_dequant_3bit_neon(const unsigned char* packed, const float* absmax,
                                         float* out, long long n_blocks, long long block) {
    for (long long b = 0; b < n_blocks; ++b) {
        const unsigned char* p = packed + b * (block / 8) * 3;
        const float amax = absmax[b];
        const float scale = amax / 3.5f;
        const float32x4_t vs = vdupq_n_f32(scale);
        const float32x4_t va = vdupq_n_f32(amax);
        float* dst = out + b * block;
        for (long long g = 0; g < block; g += 8) {
            const unsigned char* q = p + (g / 8) * 3;
            unsigned v = (unsigned)q[0] | ((unsigned)q[1] << 8) | ((unsigned)q[2] << 16);
            uint32_t codes[8];
            for (int j = 0; j < 8; ++j) codes[j] = (v >> (3 * j)) & 7;
            float32x4_t c0 = vcvtq_f32_u32(vld1q_u32(codes));
            float32x4_t c1 = vcvtq_f32_u32(vld1q_u32(codes + 4));
            vst1q_f32(dst + g, vsubq_f32(vmulq_f32(c0, vs), va));
            vst1q_f32(dst + g + 4, vsubq_f32(vmulq_f32(c1, vs), va));
        }
    }
}

static inline void bnb_dequant_2bit_neon(const unsigned char* packed, const float* absmax,
                                         float* out, long long n_blocks, long long block) {
    for (long long b = 0; b < n_blocks; ++b) {
        const unsigned char* p = packed + b * (block / 4);
        const float amax = absmax[b];
        const float scale = amax / 1.5f;
        const float32x4_t vs = vdupq_n_f32(scale);
        const float32x4_t va = vdupq_n_f32(amax);
        float* dst = out + b * block;
        for (long long g = 0; g < block; g += 8) {
            const unsigned char* q = p + (g / 4);
            unsigned v = (unsigned)q[0] | ((unsigned)q[1] << 8);
            uint32_t codes[8];
            for (int j = 0; j < 8; ++j) codes[j] = (v >> (2 * j)) & 3;
            float32x4_t c0 = vcvtq_f32_u32(vld1q_u32(codes));
            float32x4_t c1 = vcvtq_f32_u32(vld1q_u32(codes + 4));
            vst1q_f32(dst + g, vsubq_f32(vmulq_f32(c0, vs), va));
            vst1q_f32(dst + g + 4, vsubq_f32(vmulq_f32(c1, vs), va));
        }
    }
}
#endif

void dequantize_3bit_cpu(const unsigned char* packed, const float* absmax, float* out,
                         long long n_blocks, long long block) {
#if defined(_M_ARM64) || defined(__aarch64__)
    bnb_dequant_3bit_neon(packed, absmax, out, n_blocks, block);
#elif BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    bnb_dequant_3bit_avx2(packed, absmax, out, n_blocks, block);
#else
    dequantize_3bit_scalar_cpu(packed, absmax, out, n_blocks, block);
#endif
}

void dequantize_2bit_cpu(const unsigned char* packed, const float* absmax, float* out,
                         long long n_blocks, long long block) {
#if defined(_M_ARM64) || defined(__aarch64__)
    bnb_dequant_2bit_neon(packed, absmax, out, n_blocks, block);
#elif BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    bnb_dequant_2bit_avx2(packed, absmax, out, n_blocks, block);
#else
    dequantize_2bit_scalar_cpu(packed, absmax, out, n_blocks, block);
#endif
}

// ---------------------------------------------------------------------------
// Fused 3-bit dequant + GEMM (research prototype promoted to csrc).
// C[M,N] = A[M,K] @ dequant(B)[N,K]^T. B is packed per row: nblocks blocks of
// `block` elements (block % 8 == 0), each block block/8*3 bytes plus one fp32 absmax.
// A B-row tile is dequantized into a small buffer (L2-resident) and the dot products run
// from there, so the full fp32 table (e.g. 0.95 GB lm_head) is never materialized.
// ---------------------------------------------------------------------------
static inline void bnb_q3bit_dot(const float* a, const float* b, int K, float* out) {
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
    // 4 independent accumulators over k: a single acc was FMA-latency bound
    // (4 cycles per 8 elements = 2048 cycles for K=4096).
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 32 <= K; k += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 16), _mm256_loadu_ps(b + k + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 24), _mm256_loadu_ps(b + k + 24), a3);
    }
    for (; k + 8 <= K; k += 8) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), a0);
    }
    const __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    float total = _mm_cvtss_f32(sums);
    for (; k < K; ++k) total += a[k] * b[k];
    *out = total;
#else
    float total = 0.0f;
    for (int k = 0; k < K; ++k) total += a[k] * b[k];
    *out = total;
#endif
}

static void bnb_q3bit_gemm_worker(const float* A, int M, const unsigned char* packed,
                                  const float* absmax, float* C, int N, int K, int block,
                                  int ntile, int row_start, int row_end) {
    const int nblocks = K / block;
    const int row_stride = (block / 8) * 3;
    // Reuse the per-thread scratch when the OpenMP pool calls us again (saves
    // a malloc/free + page faults on every q3bit call).
    static thread_local std::vector<float> buf;
    buf.resize((size_t)ntile * K);
    for (int n0 = row_start; n0 < row_end; n0 += ntile) {
        const int nt = std::min(ntile, row_end - n0);
        for (int t = 0; t < nt; ++t) {
            const unsigned char* prow = packed + (size_t)(n0 + t) * nblocks * row_stride;
            const float* amax_row = absmax + (size_t)(n0 + t) * nblocks;
            float* dst = buf.data() + (size_t)t * K;
            for (int b = 0; b < nblocks; ++b) {
                dequantize_3bit_cpu(prow + (size_t)b * row_stride, amax_row + b,
                                    dst + (size_t)b * block, 1, block);
            }
        }
        for (int m = 0; m < M; ++m) {
            const float* arow = A + (size_t)m * K;
            float* crow = C + (size_t)m * N + n0;
            for (int t = 0; t < nt; ++t) {
                bnb_q3bit_dot(arow, buf.data() + (size_t)t * K, K, crow + t);
            }
        }
    }
}

void q3bit_gemm_cpu(const float* A, int M, const unsigned char* packed, const float* absmax,
                    float* C, int N, int K, int block, int nthreads, int ntile) {
    if (!A || !packed || !absmax || !C || M <= 0 || N <= 0 || K <= 0 || block <= 0 ||
        (block % 8) != 0 || (K % block) != 0) {
        return;
    }
    if (ntile <= 0) ntile = 64;
    if (nthreads <= 0) {
        nthreads = (int)std::thread::hardware_concurrency();
        if (nthreads <= 0) nthreads = 1;
    }
#if defined(HAS_OPENMP) || defined(_OPENMP)
    // OpenMP reuses its thread pool: no std::thread create/join per call.
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int th = 0; th < nthreads; ++th) {
        const int row_start = (int)((long long)N * th / nthreads);
        const int row_end = (int)((long long)N * (th + 1) / nthreads);
        if (row_start < row_end)
            bnb_q3bit_gemm_worker(A, M, packed, absmax, C, N, K, block,
                                  ntile, row_start, row_end);
    }
#else
    std::vector<std::thread> threads;
    threads.reserve((size_t)nthreads);
    for (int th = 0; th < nthreads; ++th) {
        const int row_start = (int)((long long)N * th / nthreads);
        const int row_end = (int)((long long)N * (th + 1) / nthreads);
        if (row_start >= row_end) continue;
        threads.emplace_back(bnb_q3bit_gemm_worker, A, M, packed, absmax, C, N, K, block,
                             ntile, row_start, row_end);
    }
    for (auto& th : threads) th.join();
#endif
}

// ---------------------------------------------------------------------------
// Transposed variant for training backward: dX[M,K] = dY[M,N] @ dequant(B)[N,K].
// Each thread accumulates a private dX (M*K floats, small) over its B-row range; the
// partials are summed at the end, so there is no locking in the hot loop.
// ---------------------------------------------------------------------------
struct BnbQ3GemmTCtx {
    const float* dY;
    const unsigned char* packed;
    const float* absmax;
    int M, N, K, block, ntile, row_start, row_end, row_stride;
};

static void bnb_q3bit_gemm_t_worker(const BnbQ3GemmTCtx* ctx, float* part) {
    const int nblocks = ctx->K / ctx->block;
    static thread_local std::vector<float> buf;
    buf.resize((size_t)ctx->ntile * ctx->K);
    for (size_t i = 0; i < (size_t)ctx->M * ctx->K; ++i) part[i] = 0.0f;
    for (int n0 = ctx->row_start; n0 < ctx->row_end; n0 += ctx->ntile) {
        const int nt = std::min(ctx->ntile, ctx->row_end - n0);
        for (int t = 0; t < nt; ++t) {
            const unsigned char* prow = ctx->packed +
                (size_t)(n0 + t) * nblocks * ctx->row_stride;
            const float* amax_row = ctx->absmax + (size_t)(n0 + t) * nblocks;
            float* dst = buf.data() + (size_t)t * ctx->K;
            for (int b = 0; b < nblocks; ++b) {
                dequantize_3bit_cpu(prow + (size_t)b * ctx->row_stride, amax_row + b,
                                    dst + (size_t)b * ctx->block, 1, ctx->block);
            }
        }
        for (int m = 0; m < ctx->M; ++m) {
            float* dxrow = part + (size_t)m * ctx->K;
            const float* dyrow = ctx->dY + (size_t)m * ctx->N + n0;
            int t = 0;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
            // Register-block over 8 t rows: the old loop did load+fma+store of
            // dxrow for every (t, k) pair. Now dxrow is touched once per 8 rows
            // (2 vectors x 8 k-values in registers), cutting its traffic 8x.
            if (ctx->M >= 4) {   // M=1/2: the old per-t loop was faster (measured)
            for (; t + 8 <= nt; t += 8) {
                const float* dyt = dyrow + t;
                // Hoist the 8 broadcasts + row pointers out of the k loops
                // (re-broadcasting inside every k chunk cost more than it saved at small M).
                const __m256 v0 = _mm256_set1_ps(dyt[0]), v1 = _mm256_set1_ps(dyt[1]);
                const __m256 v2 = _mm256_set1_ps(dyt[2]), v3 = _mm256_set1_ps(dyt[3]);
                const __m256 v4 = _mm256_set1_ps(dyt[4]), v5 = _mm256_set1_ps(dyt[5]);
                const __m256 v6 = _mm256_set1_ps(dyt[6]), v7 = _mm256_set1_ps(dyt[7]);
                const float* b0 = buf.data() + (size_t)(t + 0) * ctx->K;
                const float* b1 = buf.data() + (size_t)(t + 1) * ctx->K;
                const float* b2 = buf.data() + (size_t)(t + 2) * ctx->K;
                const float* b3 = buf.data() + (size_t)(t + 3) * ctx->K;
                const float* b4 = buf.data() + (size_t)(t + 4) * ctx->K;
                const float* b5 = buf.data() + (size_t)(t + 5) * ctx->K;
                const float* b6 = buf.data() + (size_t)(t + 6) * ctx->K;
                const float* b7 = buf.data() + (size_t)(t + 7) * ctx->K;
                int k = 0;
                for (; k + 16 <= ctx->K; k += 16) {
                    __m256 a0 = _mm256_loadu_ps(dxrow + k);
                    __m256 a1 = _mm256_loadu_ps(dxrow + k + 8);
                    a0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(b0 + k), a0);
                    a1 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(b0 + k + 8), a1);
                    a0 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(b1 + k), a0);
                    a1 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(b1 + k + 8), a1);
                    a0 = _mm256_fmadd_ps(v2, _mm256_loadu_ps(b2 + k), a0);
                    a1 = _mm256_fmadd_ps(v2, _mm256_loadu_ps(b2 + k + 8), a1);
                    a0 = _mm256_fmadd_ps(v3, _mm256_loadu_ps(b3 + k), a0);
                    a1 = _mm256_fmadd_ps(v3, _mm256_loadu_ps(b3 + k + 8), a1);
                    a0 = _mm256_fmadd_ps(v4, _mm256_loadu_ps(b4 + k), a0);
                    a1 = _mm256_fmadd_ps(v4, _mm256_loadu_ps(b4 + k + 8), a1);
                    a0 = _mm256_fmadd_ps(v5, _mm256_loadu_ps(b5 + k), a0);
                    a1 = _mm256_fmadd_ps(v5, _mm256_loadu_ps(b5 + k + 8), a1);
                    a0 = _mm256_fmadd_ps(v6, _mm256_loadu_ps(b6 + k), a0);
                    a1 = _mm256_fmadd_ps(v6, _mm256_loadu_ps(b6 + k + 8), a1);
                    a0 = _mm256_fmadd_ps(v7, _mm256_loadu_ps(b7 + k), a0);
                    a1 = _mm256_fmadd_ps(v7, _mm256_loadu_ps(b7 + k + 8), a1);
                    _mm256_storeu_ps(dxrow + k, a0);
                    _mm256_storeu_ps(dxrow + k + 8, a1);
                }
                for (; k + 8 <= ctx->K; k += 8) {
                    __m256 a0 = _mm256_loadu_ps(dxrow + k);
                    a0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(b0 + k), a0);
                    a0 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(b1 + k), a0);
                    a0 = _mm256_fmadd_ps(v2, _mm256_loadu_ps(b2 + k), a0);
                    a0 = _mm256_fmadd_ps(v3, _mm256_loadu_ps(b3 + k), a0);
                    a0 = _mm256_fmadd_ps(v4, _mm256_loadu_ps(b4 + k), a0);
                    a0 = _mm256_fmadd_ps(v5, _mm256_loadu_ps(b5 + k), a0);
                    a0 = _mm256_fmadd_ps(v6, _mm256_loadu_ps(b6 + k), a0);
                    a0 = _mm256_fmadd_ps(v7, _mm256_loadu_ps(b7 + k), a0);
                    _mm256_storeu_ps(dxrow + k, a0);
                }
                for (; k < ctx->K; ++k) {
                    float acc = dxrow[k];
                    acc += dyt[0] * b0[k]; acc += dyt[1] * b1[k]; acc += dyt[2] * b2[k]; acc += dyt[3] * b3[k];
                    acc += dyt[4] * b4[k]; acc += dyt[5] * b5[k]; acc += dyt[6] * b6[k]; acc += dyt[7] * b7[k];
                    dxrow[k] = acc;
                }
            }
            }   // ctx->M >= 4
#endif
            for (; t < nt; ++t) {
                const float s = dyrow[t];
                const float* brow = buf.data() + (size_t)t * ctx->K;
#if BNB_AVX2_CODE && (defined(__AVX2__) || (defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))))
                int k = 0;
                const __m256 vs = _mm256_set1_ps(s);
                for (; k + 8 <= ctx->K; k += 8) {
                    __m256 acc = _mm256_loadu_ps(dxrow + k);
                    acc = _mm256_fmadd_ps(vs, _mm256_loadu_ps(brow + k), acc);
                    _mm256_storeu_ps(dxrow + k, acc);
                }
                for (; k < ctx->K; ++k) dxrow[k] += s * brow[k];
#else
                for (int k = 0; k < ctx->K; ++k) dxrow[k] += s * brow[k];
#endif
            }
        }
    }
}

void q3bit_gemm_t_cpu(const float* dY, int M, const unsigned char* packed,
                      const float* absmax, float* dX, int N, int K, int block,
                      int nthreads, int ntile) {
    if (!dY || !packed || !absmax || !dX || M <= 0 || N <= 0 || K <= 0 || block <= 0 ||
        (block % 8) != 0 || (K % block) != 0) {
        return;
    }
    if (ntile <= 0) ntile = 64;
    if (nthreads <= 0) {
        nthreads = (int)std::thread::hardware_concurrency();
        if (nthreads <= 0) nthreads = 1;
    }
    const int row_stride = (block / 8) * 3;
    std::vector<std::vector<float>> partials((size_t)nthreads);
    std::vector<BnbQ3GemmTCtx> ctxs((size_t)nthreads);
#if defined(HAS_OPENMP) || defined(_OPENMP)
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int t = 0; t < nthreads; ++t) {
        const int row_start = (int)((long long)N * t / nthreads);
        const int row_end = (int)((long long)N * (t + 1) / nthreads);
        if (row_start >= row_end) continue;
        partials[t].assign((size_t)M * K, 0.0f);
        ctxs[t] = BnbQ3GemmTCtx{dY, packed, absmax, M, N, K, block, ntile, row_start,
                                row_end, row_stride};
        bnb_q3bit_gemm_t_worker(&ctxs[t], partials[t].data());
    }
#else
    std::vector<std::thread> threads;
    threads.reserve((size_t)nthreads);
    for (int t = 0; t < nthreads; ++t) {
        const int row_start = (int)((long long)N * t / nthreads);
        const int row_end = (int)((long long)N * (t + 1) / nthreads);
        if (row_start >= row_end) continue;
        partials[t].assign((size_t)M * K, 0.0f);
        ctxs[t] = BnbQ3GemmTCtx{dY, packed, absmax, M, N, K, block, ntile, row_start,
                                row_end, row_stride};
        threads.emplace_back(bnb_q3bit_gemm_t_worker, &ctxs[t], partials[t].data());
    }
    for (auto& th : threads) th.join();
#endif
    for (size_t i = 0; i < (size_t)M * K; ++i) dX[i] = 0.0f;
    for (auto& part : partials) {
        for (size_t i = 0; i < (size_t)M * K; ++i) dX[i] += part[i];
    }
}

void q3bit_gemm_t_ref_cpu(const float* dY, int M, const unsigned char* packed,
                          const float* absmax, float* dX, int N, int K, int block) {
    const int nblocks = K / block;
    const int row_stride = (block / 8) * 3;
    for (int i = 0; i < M * K; ++i) dX[i] = 0.0f;
    for (int n = 0; n < N; ++n) {
        const unsigned char* prow = packed + (size_t)n * nblocks * row_stride;
        const float* amax_row = absmax + (size_t)n * nblocks;
        for (int m = 0; m < M; ++m) {
            const float s = dY[(size_t)m * N + n];
            float* dxrow = dX + (size_t)m * K;
            for (int b = 0; b < nblocks; ++b) {
                const float amax = amax_row[b];
                const float scale = amax / 3.5f;
                const unsigned char* p = prow + (size_t)b * row_stride;
                for (int i = 0; i < block; i += 8) {
                    const unsigned char* q = p + (i / 8) * 3;
                    unsigned v = (unsigned)q[0] | ((unsigned)q[1] << 8) | ((unsigned)q[2] << 16);
                    for (int j = 0; j < 8; ++j) {
                        int code = (int)((v >> (3 * j)) & 7);
                        dxrow[b * block + i + j] += s * ((float)code * scale - amax);
                    }
                }
            }
        }
    }
}

void q3bit_gemm_ref_cpu(const float* A, int M, const unsigned char* packed,
                        const float* absmax, float* C, int N, int K, int block) {
    const int nblocks = K / block;
    const int row_stride = (block / 8) * 3;
    for (int n = 0; n < N; ++n) {
        for (int m = 0; m < M; ++m) {
            float sum = 0.0f;
            for (int b = 0; b < nblocks; ++b) {
                const unsigned char* prow = packed + (size_t)n * nblocks * row_stride +
                                            (size_t)b * row_stride;
                const float amax = absmax[(size_t)n * nblocks + b];
                const float scale = amax / 3.5f;
                for (int i = 0; i < block; i += 8) {
                    const unsigned char* q = prow + (i / 8) * 3;
                    unsigned v = (unsigned)q[0] | ((unsigned)q[1] << 8) | ((unsigned)q[2] << 16);
                    for (int j = 0; j < 8; ++j) {
                        int code = (int)((v >> (3 * j)) & 7);
                        float bv = (float)code * scale - amax;
                        sum += A[(size_t)m * K + b * block + i + j] * bv;
                    }
                }
            }
            C[(size_t)m * N + n] = sum;
        }
    }
}
