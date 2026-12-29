#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace blasst {

using bf16x4 = short __attribute__((ext_vector_type(4)));
using fp32x2 = float __attribute__((ext_vector_type(2)));
using fp32x4 = float __attribute__((ext_vector_type(4)));
using fp32x16 = float __attribute__((ext_vector_type(16)));

static constexpr float kLog2E = 1.44269504088896340736f;
static constexpr float kNegInfF = -std::numeric_limits<float>::infinity();

__device__ __forceinline__ fp32x4 mfma_16x16x16_bf16(bf16x4 a, bf16x4 b, fp32x4 c) {
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0);
}

__device__ __forceinline__ fp32x16 mfma_32x32x8_bf16(bf16x4 a, bf16x4 b, fp32x16 c) {
    return __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(a, b, c, 0, 0, 0);
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
}

__device__ __forceinline__ uint16_t float_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

__device__ __forceinline__ bf16x4 pack_4floats_to_bf16x4(float f0, float f1, float f2, float f3) {
    union {
        bf16x4 bf4;
        uint16_t h[4];
    } conv;
    conv.h[0] = float_to_bf16_rne(f0);
    conv.h[1] = float_to_bf16_rne(f1);
    conv.h[2] = float_to_bf16_rne(f2);
    conv.h[3] = float_to_bf16_rne(f3);
    return conv.bf4;
}

__device__ __forceinline__ bf16x4 pack_fp32x4_to_bf16x4(fp32x4 v) {
    return pack_4floats_to_bf16x4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ void transpose_4x2_bf16(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3, uint2& col0, uint2& col1) {
    col0.x = __builtin_amdgcn_perm(r1, r0, 0x05040100u);
    col0.y = __builtin_amdgcn_perm(r3, r2, 0x05040100u);
    col1.x = __builtin_amdgcn_perm(r1, r0, 0x07060302u);
    col1.y = __builtin_amdgcn_perm(r3, r2, 0x07060302u);
}

__device__ __forceinline__ uint2 bf16x4_to_uint2(bf16x4 v) {
    union {
        bf16x4 bf4;
        uint2 u2;
    } conv;
    conv.bf4 = v;
    return conv.u2;
}

__device__ __forceinline__ bf16x4 uint2_to_bf16x4(uint2 u) {
    union {
        uint2 u2;
        bf16x4 bf4;
    } conv;
    conv.u2 = u;
    return conv.bf4;
}

__device__ __forceinline__ uint2 pack_fp32x4_to_uint2(fp32x4 v) {
    return bf16x4_to_uint2(pack_fp32x4_to_bf16x4(v));
}

__device__ __forceinline__ uint32_t float2_to_bf16x2_pos(float f0, float f1) {
    const uint32_t u0 = __float_as_uint(f0) + 0x8000u;
    const uint32_t u1 = __float_as_uint(f1) + 0x8000u;
    return __builtin_amdgcn_perm(u1, u0, 0x07060302u);
}

__device__ __forceinline__ uint2 pack_4floats_to_uint2_pos(
    float f0, float f1, float f2, float f3) {
    return make_uint2(float2_to_bf16x2_pos(f0, f1), float2_to_bf16x2_pos(f2, f3));
}

__device__ __forceinline__ bf16x4 pack_4floats_to_bf16x4_pos(
    float f0, float f1, float f2, float f3) {
    return uint2_to_bf16x4(pack_4floats_to_uint2_pos(f0, f1, f2, f3));
}

__device__ __forceinline__ uint32_t float2_to_bf16x2_trunc(float f0, float f1) {
    return __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
}

__device__ __forceinline__ bf16x4 pack_4floats_to_bf16x4_trunc(
    float f0, float f1, float f2, float f3) {
    return uint2_to_bf16x4(
        make_uint2(float2_to_bf16x2_trunc(f0, f1), float2_to_bf16x2_trunc(f2, f3)));
}

__device__ __forceinline__ void atomic_add_i64(int64_t* ptr, int64_t val) {
    atomicAdd(reinterpret_cast<unsigned long long*>(ptr), static_cast<unsigned long long>(val));
}

}  // namespace blasst
