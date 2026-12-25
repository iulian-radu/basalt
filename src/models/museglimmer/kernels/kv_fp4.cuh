// src/models/museglimmer/kernels/kv_fp4.cuh - the NVFP4 KV cache's rows (KvType::N4), as Meta publishes it for the global
// layers: groups of 16 channels, each an E4M3 scale (the group's largest |value| / 6, rounded to nearest E4M3) and E2M1
// codes rounded to nearest (ties to even) against the decoded scale, no tensor scale. A code's value times its scale is
// exact in fp16, so decoding to fp16 rounds nothing. The format's layout is kernels.hpp's kv_cell_bytes. Device inlines.
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace basalt::models::museglimmer {

/// The E4M3 scale byte of a group of 16 whose largest magnitude is `amax`: amax / 6 to nearest, at least the smallest
/// positive E4M3 (2^-9, so an all-zero group's scale is a valid divisor).
__device__ __forceinline__ uint32_t kv4_scale_code(float amax) {
    return (uint32_t) __nv_cvt_float_to_fp8(fmaxf(amax, 6.0f * 0.001953125f) / 6.0f, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float kv4_scale_value(uint32_t code) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) code, __NV_E4M3)));
}

/// The E2M1 code (magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6 as 0..7, bit 3 the sign) nearest `v`, ties to the even code; |v| is
/// at most 6.
__device__ __forceinline__ uint32_t kv4_code(float v) {
    const float a = fabsf(v);
    uint32_t m;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return m | ((__float_as_uint(v) >> 31) << 3);
}

/// Two channels from one E2M1 code byte (low nibble first) and a packed fp16 scale pair `sc2`, as an fp16 pair.
__device__ __forceinline__ unsigned kv4_decode2(uint32_t code_byte, unsigned sc2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned out;
    asm("{\n"
        ".reg .b8 b;\n"
        ".reg .b32 t;\n"
        "cvt.u8.u32 b, %1;\n"
        "cvt.rn.f16x2.e2m1x2 t, b;\n"
        "mul.rn.f16x2 %0, t, %2;\n"
        "}\n"
        : "=r"(out)
        : "r"(code_byte), "r"(sc2));
    return out;
#else
    // Branchless bitwise E2M1 -> FP16 (zero local memory / stack frame):
    // m=0: 0x0000 (0.0); m=1: 0x3800 (0.5); m=2..7: 0x3800 + (m << 9) (1.0, 1.5, 2.0, 3.0, 4.0, 6.0).
    auto e2m1_to_f16 = [](uint32_t c) -> unsigned short {
        const uint32_t m = c & 7u;
        const uint32_t mag = m == 0u ? 0u : (0x3800u + ((m >= 2u ? m : 0u) << 9));
        return (unsigned short) (mag | ((c & 8u) << 12));
    };
    const __half2 t = __halves2half2(__ushort_as_half(e2m1_to_f16(code_byte & 15u)),
                                     __ushort_as_half(e2m1_to_f16((code_byte >> 4) & 15u)));
    const __half2 s = __halves2half2(__ushort_as_half((unsigned short) sc2),
                                     __ushort_as_half((unsigned short) (sc2 >> 16)));
    const __half2_raw r = __hmul2(t, s);
    return (unsigned) r.x | ((unsigned) r.y << 16);
#endif
}

/// Eight channels from four code bytes (channel 2i in byte i's low nibble) and their group's scale byte, as four fp16 pairs.
__device__ __forceinline__ uint4 kv4_decode8(uint32_t codes, uint32_t scale_code) {
    const unsigned short sh = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) scale_code, __NV_E4M3).x;
    const unsigned sc2 = (unsigned) sh | ((unsigned) sh << 16);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 t3, b3;\n"
        "mul.rn.f16x2 %0, t0, %5;\n"
        "mul.rn.f16x2 %1, t1, %5;\n"
        "mul.rn.f16x2 %2, t2, %5;\n"
        "mul.rn.f16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "r"(codes), "r"(sc2));
    return out;
#else
    return make_uint4(kv4_decode2(codes & 0xffu, sc2), kv4_decode2((codes >> 8) & 0xffu, sc2),
                      kv4_decode2((codes >> 16) & 0xffu, sc2), kv4_decode2((codes >> 24) & 0xffu, sc2));
#endif
}

}  // namespace basalt::models::museglimmer
