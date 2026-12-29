#pragma once

#include "blasst_common.cuh"

namespace blasst {

static constexpr int kPrefillHeadDim = 128;
static constexpr int kPrefillThreads = 256;

// Shifted-Trunc (v47): pre-shift exp2 argument by log2(1 + ln(2)/256) so bf16
// truncation has ~0 systematic bias (exact 1.0 on peak, ~2x lower error than raw trunc)
// while epilogue uses kTruncShiftScale / l_soft to cancel the scale factor from l_soft.
static constexpr float kTruncShiftScale = 1.002710f;
static constexpr float kTruncShiftLog2 = 0.00390441f;

// P2: sparse prefill uniformly uses the 2-barrier speculative-V pipeline with
// dedicated K/V LDS buffers (32 KB) and fused_softmax_pv_bc32; each wave votes on
// its own (vote_rows = 32) and skips softmax + P.V.
#ifndef BLASST_PREFILL_SPARSE_SCHED
#define BLASST_PREFILL_SPARSE_SCHED 1
#endif

struct PrefillSmem {
    uint4 k[64][16];
    uint4 v[128][8];
};

__device__ __forceinline__ void load_kv_tile_full(
    const uint16_t* __restrict__ base_ptr,
    int64_t kv_stride,
    int j,
    int kv_k0,
    uint4 dst[4]) {
    const int k_base = j * 64 + kv_k0;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        dst[r] = *reinterpret_cast<const uint4*>(
            base_ptr + static_cast<int64_t>(k_base + r) * kv_stride);
    }
}

__device__ __forceinline__ void load_kv_tile(
    const uint16_t* __restrict__ base_ptr,
    int64_t kv_stride,
    int j,
    int kv_k0,
    int L,
    uint4 dst[4]) {
    const int k_base = j * 64 + kv_k0;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int k_abs = k_base + r;
        if (k_abs < L) {
            dst[r] = *reinterpret_cast<const uint4*>(
                base_ptr + static_cast<int64_t>(k_abs) * kv_stride);
        } else {
            dst[r] = make_uint4(0, 0, 0, 0);
        }
    }
}

__device__ __forceinline__ void store_k_to_lds(
    const uint4 k_reg[4], uint4 (&k_lds)[64][16], int kv_k0, int kv_col16) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = kv_k0 + r;
        k_lds[row][kv_col16 ^ (row & 7)] = k_reg[r];
    }
}

template <int R0>
__device__ __forceinline__ void store_vt_pair(
    uint2* v_u2_base,
    int base_col16,
    int v_half,
    uint32_t r0,
    uint32_t r1,
    uint32_t r2,
    uint32_t r3) {
    uint2 c0, c1;
    transpose_4x2_bf16(r0, r1, r2, r3, c0, c1);
    v_u2_base[(R0 + 0) * 16 + (((base_col16 ^ (R0 + 0)) << 1) | v_half)] = c0;
    v_u2_base[(R0 + 1) * 16 + (((base_col16 ^ (R0 + 1)) << 1) | v_half)] = c1;
}

__device__ __forceinline__ void store_vt_to_lds(
    const uint4 v_reg[4], uint4 (&v_lds)[128][8], int c4_perm, int kv_d0) {
    uint2* v_u2_base = reinterpret_cast<uint2*>(&v_lds[kv_d0][0]);
    const int v_col16 = c4_perm >> 1;
    // Toggle v_half by kv_d0[6] (= kv_col16[3]) so lanes 0..7 and 8..15 hit
    // complementary 16-bank halves of LDS -> 0 bank conflicts on ds_write_b64.
    const int v_half = (c4_perm & 1) ^ (kv_d0 >> 6);
    const int base_col16 = v_col16 ^ ((kv_d0 >> 3) & 7);

    store_vt_pair<0>(v_u2_base, base_col16, v_half, v_reg[0].x, v_reg[1].x, v_reg[2].x, v_reg[3].x);
    store_vt_pair<2>(v_u2_base, base_col16, v_half, v_reg[0].y, v_reg[1].y, v_reg[2].y, v_reg[3].y);
    store_vt_pair<4>(v_u2_base, base_col16, v_half, v_reg[0].z, v_reg[1].z, v_reg[2].z, v_reg[3].z);
    store_vt_pair<6>(v_u2_base, base_col16, v_half, v_reg[0].w, v_reg[1].w, v_reg[2].w, v_reg[3].w);
}

__device__ __forceinline__ bf16x4 vlds_lo_bf16x4(const uint4& vu, int d_blk) {
    return uint2_to_bf16x4(d_blk < 2 ? make_uint2(vu.x, vu.y) : make_uint2(vu.z, vu.w));
}

__device__ __forceinline__ bf16x4 vlds_hi_bf16x4(const uint4& vu, int d_blk) {
    return uint2_to_bf16x4(d_blk < 2 ? make_uint2(vu.z, vu.w) : make_uint2(vu.x, vu.y));
}

__device__ __forceinline__ void scale_fp32x16(fp32x16& v, float s) {
    const fp32x2 vs = {s, s};
    #pragma unroll
    for (int i = 0; i < 16; i += 2) {
        const fp32x2 p = fp32x2{v[i], v[i + 1]} * vs;
        v[i] = p[0];
        v[i + 1] = p[1];
    }
}

template <bool IS_FULL_CAUSAL, bool USE_SCHED = IS_FULL_CAUSAL>
__device__ __forceinline__ void compute_qk_tile(
    const bf16x4 q_reg[16],
    const uint4 (&k_lds)[64][16],
    int lane_id,
    int lane_half,
    float scale_log2,
    int q_row,
    int j,
    int L,
    fp32x16 s_acc[2],
    float& mt) {
    #pragma unroll
    for (int k_tile = 0; k_tile < 2; ++k_tile) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_acc[k_tile][i] = 0.0f;
        }
    }

    const int swiz_k = lane_id & 7;
    uint4 ku0 = k_lds[lane_id][lane_half ^ swiz_k];
    uint4 ku1 = k_lds[32 + lane_id][lane_half ^ swiz_k];
    #pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
        const bf16x4 q_lo = q_reg[dp * 2 + 0];
        const bf16x4 q_hi = q_reg[dp * 2 + 1];
        s_acc[0] = mfma_32x32x8_bf16(
            uint2_to_bf16x4(make_uint2(ku0.x, ku0.y)), q_lo, s_acc[0]);
        s_acc[1] = mfma_32x32x8_bf16(
            uint2_to_bf16x4(make_uint2(ku1.x, ku1.y)), q_lo, s_acc[1]);
        const uint2 ku0_hi = make_uint2(ku0.z, ku0.w);
        const uint2 ku1_hi = make_uint2(ku1.z, ku1.w);
        if (dp + 1 < 8) {
            const int nxt_col16 = ((dp + 1) * 2 + lane_half) ^ swiz_k;
            ku0 = k_lds[lane_id][nxt_col16];
            if constexpr (USE_SCHED) {
                __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);
            }
            s_acc[0] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku0_hi), q_hi, s_acc[0]);
            if constexpr (USE_SCHED) {
                __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
            }
            ku1 = k_lds[32 + lane_id][nxt_col16];
            if constexpr (USE_SCHED) {
                __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);
            }
            s_acc[1] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku1_hi), q_hi, s_acc[1]);
            if constexpr (USE_SCHED) {
                __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
            }
        } else {
            s_acc[0] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku0_hi), q_hi, s_acc[0]);
            s_acc[1] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku1_hi), q_hi, s_acc[1]);
        }
    }

    float m0 = kNegInfF, m1 = kNegInfF, m2 = kNegInfF, m3 = kNegInfF;
    if constexpr (IS_FULL_CAUSAL) {
        #pragma unroll
        for (int k_tile = 0; k_tile < 2; ++k_tile) {
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                m0 = fmaxf(m0, s_acc[k_tile][blk * 4 + 0]);
                m1 = fmaxf(m1, s_acc[k_tile][blk * 4 + 1]);
                m2 = fmaxf(m2, s_acc[k_tile][blk * 4 + 2]);
                m3 = fmaxf(m3, s_acc[k_tile][blk * 4 + 3]);
            }
        }
        float mt_raw = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 32));
        mt = mt_raw * scale_log2;
    } else {
        #pragma unroll
        for (int k_tile = 0; k_tile < 2; ++k_tile) {
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const int k_base = j * 64 + k_tile * 32 + blk * 8 + lane_half * 4;
                const float v0 = (q_row < L && k_base + 0 <= q_row) ? s_acc[k_tile][blk * 4 + 0] : kNegInfF;
                const float v1 = (q_row < L && k_base + 1 <= q_row) ? s_acc[k_tile][blk * 4 + 1] : kNegInfF;
                const float v2 = (q_row < L && k_base + 2 <= q_row) ? s_acc[k_tile][blk * 4 + 2] : kNegInfF;
                const float v3 = (q_row < L && k_base + 3 <= q_row) ? s_acc[k_tile][blk * 4 + 3] : kNegInfF;
                s_acc[k_tile][blk * 4 + 0] = v0;
                s_acc[k_tile][blk * 4 + 1] = v1;
                s_acc[k_tile][blk * 4 + 2] = v2;
                s_acc[k_tile][blk * 4 + 3] = v3;
                m0 = fmaxf(m0, v0);
                m1 = fmaxf(m1, v1);
                m2 = fmaxf(m2, v2);
                m3 = fmaxf(m3, v3);
            }
        }
    float mt_raw = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 32));
    mt = (mt_raw == kNegInfF) ? kNegInfF : (mt_raw * scale_log2);
}
}

__device__ __forceinline__ void compute_qk_tile_with_vt(
    const bf16x4 q_reg[16],
    const uint4 (&k_lds)[64][16],
    const uint4 v_reg[4],
    uint4 (&v_lds)[128][8],
    int c4_perm,
    int kv_d0,
    int lane_id,
    int lane_half,
    float scale_log2,
    fp32x16 s_acc[2],
    float& mt) {
    #pragma unroll
    for (int k_tile = 0; k_tile < 2; ++k_tile) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_acc[k_tile][i] = 0.0f;
        }
    }

    const int swiz_k = lane_id & 7;
    uint4 ku0 = k_lds[lane_id][lane_half ^ swiz_k];
    uint4 ku1 = k_lds[32 + lane_id][lane_half ^ swiz_k];
    #pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
        const bf16x4 q_lo = q_reg[dp * 2 + 0];
        const bf16x4 q_hi = q_reg[dp * 2 + 1];
        if (dp + 1 < 8) {
            s_acc[0] = mfma_32x32x8_bf16(
                uint2_to_bf16x4(make_uint2(ku0.x, ku0.y)), q_lo, s_acc[0]);
            s_acc[1] = mfma_32x32x8_bf16(
                uint2_to_bf16x4(make_uint2(ku1.x, ku1.y)), q_lo, s_acc[1]);
            const uint2 ku0_hi = make_uint2(ku0.z, ku0.w);
            const uint2 ku1_hi = make_uint2(ku1.z, ku1.w);
            const int nxt_col16 = ((dp + 1) * 2 + lane_half) ^ swiz_k;
            ku0 = k_lds[lane_id][nxt_col16];
            __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);
            s_acc[0] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku0_hi), q_hi, s_acc[0]);
            __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
            ku1 = k_lds[32 + lane_id][nxt_col16];
            __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);
            s_acc[1] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku1_hi), q_hi, s_acc[1]);
            __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
        } else {
            s_acc[0] = mfma_32x32x8_bf16(
                uint2_to_bf16x4(make_uint2(ku0.x, ku0.y)), q_lo, s_acc[0]);
            s_acc[1] = mfma_32x32x8_bf16(
                uint2_to_bf16x4(make_uint2(ku1.x, ku1.y)), q_lo, s_acc[1]);
            const uint2 ku0_hi = make_uint2(ku0.z, ku0.w);
            const uint2 ku1_hi = make_uint2(ku1.z, ku1.w);
            store_vt_to_lds(v_reg, v_lds, c4_perm, kv_d0);
            s_acc[0] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku0_hi), q_hi, s_acc[0]);
            s_acc[1] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku1_hi), q_hi, s_acc[1]);
        }
    }

    float m0 = kNegInfF, m1 = kNegInfF, m2 = kNegInfF, m3 = kNegInfF;
    #pragma unroll
    for (int k_tile = 0; k_tile < 2; ++k_tile) {
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            m0 = fmaxf(m0, s_acc[k_tile][blk * 4 + 0]);
            m1 = fmaxf(m1, s_acc[k_tile][blk * 4 + 1]);
            m2 = fmaxf(m2, s_acc[k_tile][blk * 4 + 2]);
            m3 = fmaxf(m3, s_acc[k_tile][blk * 4 + 3]);
        }
    }
    float mt_raw = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 32));
    mt = mt_raw * scale_log2;
}

template <bool IS_FULL_CAUSAL>
__device__ __forceinline__ void compute_softmax_p(
    const fp32x16 s_acc[2],
    float mt,
    float scale_log2,
    float& m_soft,
    float& l_soft,
    fp32x16 o_acc[4],
    bf16x4 p_frag[2][4]) {
    const float m_new = fmaxf(m_soft, mt);
    if (__any(m_new > m_soft)) {
        const float alpha = (m_soft == kNegInfF) ? 0.0f : fast_exp2f(m_soft - m_new);
        l_soft *= alpha;
        #pragma unroll
        for (int d_blk = 0; d_blk < 4; ++d_blk) {
            scale_fp32x16(o_acc[d_blk], alpha);
        }
        m_soft = m_new;
    }

    float l0 = 0.0f, l1 = 0.0f;
    if constexpr (IS_FULL_CAUSAL) {
        const fp32x2 v_scale = {scale_log2, scale_log2};
        const float neg_m = kTruncShiftLog2 - m_soft;
        const fp32x2 v_neg_m = {neg_m, neg_m};
        fp32x2 vl = {0.0f, 0.0f};
        #pragma unroll
        for (int k_tile = 0; k_tile < 2; ++k_tile) {
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const fp32x2 s01 = {s_acc[k_tile][blk * 4 + 0], s_acc[k_tile][blk * 4 + 1]};
                const fp32x2 s23 = {s_acc[k_tile][blk * 4 + 2], s_acc[k_tile][blk * 4 + 3]};
                const fp32x2 x01 = s01 * v_scale + v_neg_m;
                const fp32x2 x23 = s23 * v_scale + v_neg_m;
                const float p0 = fast_exp2f(x01[0]);
                const float p1 = fast_exp2f(x01[1]);
                const float p2 = fast_exp2f(x23[0]);
                const float p3 = fast_exp2f(x23[1]);
                vl += fp32x2{p0, p1} + fp32x2{p2, p3};
                p_frag[k_tile][blk] = pack_4floats_to_bf16x4_trunc(p0, p1, p2, p3);
            }
        }
        l0 = vl[0];
        l1 = vl[1];
    } else {
        const float neg_m = kTruncShiftLog2 - m_soft;
        #pragma unroll
        for (int k_tile = 0; k_tile < 2; ++k_tile) {
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const float s0 = s_acc[k_tile][blk * 4 + 0];
                const float s1 = s_acc[k_tile][blk * 4 + 1];
                const float s2 = s_acc[k_tile][blk * 4 + 2];
                const float s3 = s_acc[k_tile][blk * 4 + 3];
                const float p0 =
                    (s0 == kNegInfF) ? 0.0f : fast_exp2f(fmaf(s0, scale_log2, neg_m));
                const float p1 =
                    (s1 == kNegInfF) ? 0.0f : fast_exp2f(fmaf(s1, scale_log2, neg_m));
                const float p2 =
                    (s2 == kNegInfF) ? 0.0f : fast_exp2f(fmaf(s2, scale_log2, neg_m));
                const float p3 =
                    (s3 == kNegInfF) ? 0.0f : fast_exp2f(fmaf(s3, scale_log2, neg_m));
                l0 += p0 + p1;
                l1 += p2 + p3;
                p_frag[k_tile][blk] = pack_4floats_to_bf16x4_trunc(p0, p1, p2, p3);
            }
        }
    }
    float l_tile = l0 + l1;
    l_tile += __shfl_xor(l_tile, 32);
    l_soft += l_tile;
}

template <bool OVERLAP>
__device__ __forceinline__ void compute_pv_tile(
    const uint4 (&v_lds)[128][8],
    const bf16x4 p_frag[2][4],
    int lane_id,
    int lane_half,
    fp32x16 o_acc[4]) {
    if constexpr (OVERLAP) {
        // Preload kp = 0, then overlap kp + 1 LDS reads behind the second half's 4 MFMAs
        // while keeping vu[4] at 16 VGPRs and interleaving o_acc[0..3] round-robin.
        uint4 vu[4];
        #pragma unroll
        for (int d_blk = 0; d_blk < 4; ++d_blk) {
            const int row = d_blk * 32 + lane_id;
            const int swiz = (row & 7) ^ ((row >> 3) & 7);
            vu[d_blk] = v_lds[row][lane_half ^ swiz];
        }

        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            const int k_tile = kp >> 1;
            const int bp = kp & 1;
            const bf16x4 p0 = p_frag[k_tile][2 * bp + 0];
            const bf16x4 p1 = p_frag[k_tile][2 * bp + 1];

            #pragma unroll
            for (int d_blk = 0; d_blk < 4; ++d_blk) {
                o_acc[d_blk] =
                    mfma_32x32x8_bf16(vlds_lo_bf16x4(vu[d_blk], d_blk), p0, o_acc[d_blk]);
            }

            #pragma unroll
            for (int d_blk = 0; d_blk < 4; ++d_blk) {
                const bf16x4 hi = vlds_hi_bf16x4(vu[d_blk], d_blk);
                if (kp + 1 < 4) {
                    const int nxt_col16 = (kp + 1) * 2 + lane_half;
                    const int row = d_blk * 32 + lane_id;
                    const int swiz = (row & 7) ^ ((row >> 3) & 7);
                    vu[d_blk] = v_lds[row][nxt_col16 ^ swiz];
                    __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);
                }
                o_acc[d_blk] = mfma_32x32x8_bf16(hi, p1, o_acc[d_blk]);
                if (kp + 1 < 4) {
                    __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
                }
            }
        }
    } else {
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            const int k_tile = kp >> 1;
            const int bp = kp & 1;
            const int base_col16 = kp * 2 + lane_half;
            const bf16x4 p0 = p_frag[k_tile][2 * bp + 0];
            const bf16x4 p1 = p_frag[k_tile][2 * bp + 1];

            uint4 vu[4];
            #pragma unroll
            for (int d_blk = 0; d_blk < 4; ++d_blk) {
                const int row = d_blk * 32 + lane_id;
                const int swiz = (row & 7) ^ ((row >> 3) & 7);
                vu[d_blk] = v_lds[row][base_col16 ^ swiz];
            }
            #pragma unroll
            for (int d_blk = 0; d_blk < 4; ++d_blk) {
                o_acc[d_blk] =
                    mfma_32x32x8_bf16(vlds_lo_bf16x4(vu[d_blk], d_blk), p0, o_acc[d_blk]);
            }
            #pragma unroll
            for (int d_blk = 0; d_blk < 4; ++d_blk) {
                o_acc[d_blk] =
                    mfma_32x32x8_bf16(vlds_hi_bf16x4(vu[d_blk], d_blk), p1, o_acc[d_blk]);
            }
        }
    }
}

__device__ __forceinline__ void compute_pv_tile_with_k(
    const uint4 (&v_lds)[128][8],
    const bf16x4 p_frag[2][4],
    const uint4 k_reg[4],
    uint4 (&k_lds)[64][16],
    int kv_k0,
    int kv_col16,
    int lane_id,
    int lane_half,
    fp32x16 o_acc[4]) {
    uint4 vu[4];
    #pragma unroll
    for (int d_blk = 0; d_blk < 4; ++d_blk) {
        const int row = d_blk * 32 + lane_id;
        const int swiz = (row & 7) ^ ((row >> 3) & 7);
        vu[d_blk] = v_lds[row][lane_half ^ swiz];
    }

    #pragma unroll
    for (int kp = 0; kp < 4; ++kp) {
        const int k_tile = kp >> 1;
        const int bp = kp & 1;
        const bf16x4 p0 = p_frag[k_tile][2 * bp + 0];
        const bf16x4 p1 = p_frag[k_tile][2 * bp + 1];

        #pragma unroll
        for (int d_blk = 0; d_blk < 4; ++d_blk) {
            o_acc[d_blk] = mfma_32x32x8_bf16(vlds_lo_bf16x4(vu[d_blk], d_blk), p0, o_acc[d_blk]);
        }

        if (kp == 3) {
            store_k_to_lds(k_reg, k_lds, kv_k0, kv_col16);
        }

        #pragma unroll
        for (int d_blk = 0; d_blk < 4; ++d_blk) {
            const bf16x4 hi = vlds_hi_bf16x4(vu[d_blk], d_blk);
            if (kp + 1 < 4) {
                const int nxt_col16 = (kp + 1) * 2 + lane_half;
                const int row = d_blk * 32 + lane_id;
                const int swiz = (row & 7) ^ ((row >> 3) & 7);
                vu[d_blk] = v_lds[row][nxt_col16 ^ swiz];
                __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);
            }
            o_acc[d_blk] = mfma_32x32x8_bf16(hi, p1, o_acc[d_blk]);
            if (kp + 1 < 4) {
                __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
            }
        }
    }
}

__device__ __forceinline__ void compute_qk_tile_bc32(
    const bf16x4 q_reg[16],
    const uint4 (&k_lds)[64][16],
    int lane_id,
    int lane_half,
    float scale_log2,
    int q_row,
    int j,
    int L,
    fp32x16 s_acc[2],
    float& mt0,
    float& mt1) {
    #pragma unroll
    for (int k_tile = 0; k_tile < 2; ++k_tile) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_acc[k_tile][i] = 0.0f;
        }
    }

    const int swiz_k = lane_id & 7;
    uint4 ku0 = k_lds[lane_id][lane_half ^ swiz_k];
    uint4 ku1 = k_lds[32 + lane_id][lane_half ^ swiz_k];
    #pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
        const bf16x4 q_lo = q_reg[dp * 2 + 0];
        const bf16x4 q_hi = q_reg[dp * 2 + 1];
        s_acc[0] = mfma_32x32x8_bf16(
            uint2_to_bf16x4(make_uint2(ku0.x, ku0.y)), q_lo, s_acc[0]);
        s_acc[1] = mfma_32x32x8_bf16(
            uint2_to_bf16x4(make_uint2(ku1.x, ku1.y)), q_lo, s_acc[1]);
        const uint2 ku0_hi = make_uint2(ku0.z, ku0.w);
        const uint2 ku1_hi = make_uint2(ku1.z, ku1.w);
        if (dp + 1 < 8) {
            const int nxt_col16 = ((dp + 1) * 2 + lane_half) ^ swiz_k;
            ku0 = k_lds[lane_id][nxt_col16];
            s_acc[0] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku0_hi), q_hi, s_acc[0]);
            ku1 = k_lds[32 + lane_id][nxt_col16];
            s_acc[1] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku1_hi), q_hi, s_acc[1]);
        } else {
            s_acc[0] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku0_hi), q_hi, s_acc[0]);
            s_acc[1] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku1_hi), q_hi, s_acc[1]);
        }
    }

    float mt_sub[2];
    #pragma unroll
    for (int k_tile = 0; k_tile < 2; ++k_tile) {
        float m0 = kNegInfF, m1 = kNegInfF, m2 = kNegInfF, m3 = kNegInfF;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int k_base = j * 64 + k_tile * 32 + blk * 8 + lane_half * 4;
            const float v0 =
                (q_row < L && k_base + 0 <= q_row) ? s_acc[k_tile][blk * 4 + 0] : kNegInfF;
            const float v1 =
                (q_row < L && k_base + 1 <= q_row) ? s_acc[k_tile][blk * 4 + 1] : kNegInfF;
            const float v2 =
                (q_row < L && k_base + 2 <= q_row) ? s_acc[k_tile][blk * 4 + 2] : kNegInfF;
            const float v3 =
                (q_row < L && k_base + 3 <= q_row) ? s_acc[k_tile][blk * 4 + 3] : kNegInfF;
            s_acc[k_tile][blk * 4 + 0] = v0;
            s_acc[k_tile][blk * 4 + 1] = v1;
            s_acc[k_tile][blk * 4 + 2] = v2;
            s_acc[k_tile][blk * 4 + 3] = v3;
            m0 = fmaxf(m0, v0);
            m1 = fmaxf(m1, v1);
            m2 = fmaxf(m2, v2);
            m3 = fmaxf(m3, v3);
        }
        float mt_raw = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 32));
        mt_sub[k_tile] = (mt_raw == kNegInfF) ? kNegInfF : (mt_raw * scale_log2);
    }
    mt0 = mt_sub[0];
    mt1 = mt_sub[1];
}

template <bool USE_SCHED>
__device__ __forceinline__ void compute_qk_tile_bc32_vt_kload(
    const bf16x4 q_reg[16],
    const uint4 (&k_lds)[64][16],
    uint4 kv_reg[4],
    uint4 (&v_lds)[128][8],
    const uint16_t* __restrict__ k_base_ptr,
    int64_t kv_stride,
    int j_next,
    int kv_k0,
    int c4_perm,
    int kv_d0,
    int lane_id,
    int lane_half,
    fp32x16 s_acc[2],
    float& mt0_raw,
    float& mt1_raw) {
    #pragma unroll
    for (int k_tile = 0; k_tile < 2; ++k_tile) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_acc[k_tile][i] = 0.0f;
        }
    }

    const int swiz_k = lane_id & 7;
    uint4 ku0 = k_lds[lane_id][lane_half ^ swiz_k];
    uint4 ku1 = k_lds[32 + lane_id][lane_half ^ swiz_k];
    #pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
        if (dp == 3) {
            store_vt_to_lds(kv_reg, v_lds, c4_perm, kv_d0);
        }
        if (dp == 4) {
            load_kv_tile_full(k_base_ptr, kv_stride, j_next, kv_k0, kv_reg);
        }
        const bf16x4 q_lo = q_reg[dp * 2 + 0];
        const bf16x4 q_hi = q_reg[dp * 2 + 1];
        if (dp + 1 < 8) {
            s_acc[0] = mfma_32x32x8_bf16(
                uint2_to_bf16x4(make_uint2(ku0.x, ku0.y)), q_lo, s_acc[0]);
            s_acc[1] = mfma_32x32x8_bf16(
                uint2_to_bf16x4(make_uint2(ku1.x, ku1.y)), q_lo, s_acc[1]);
            const uint2 ku0_hi = make_uint2(ku0.z, ku0.w);
            const uint2 ku1_hi = make_uint2(ku1.z, ku1.w);
            const int nxt_col16 = ((dp + 1) * 2 + lane_half) ^ swiz_k;
            ku0 = k_lds[lane_id][nxt_col16];
            if constexpr (USE_SCHED) {
                __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);
            }
            s_acc[0] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku0_hi), q_hi, s_acc[0]);
            if constexpr (USE_SCHED) {
                __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
            }
            ku1 = k_lds[32 + lane_id][nxt_col16];
            if constexpr (USE_SCHED) {
                __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);
            }
            s_acc[1] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku1_hi), q_hi, s_acc[1]);
            if constexpr (USE_SCHED) {
                __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
            }
        } else {
            s_acc[0] = mfma_32x32x8_bf16(
                uint2_to_bf16x4(make_uint2(ku0.x, ku0.y)), q_lo, s_acc[0]);
            s_acc[1] = mfma_32x32x8_bf16(
                uint2_to_bf16x4(make_uint2(ku1.x, ku1.y)), q_lo, s_acc[1]);
            const uint2 ku0_hi = make_uint2(ku0.z, ku0.w);
            const uint2 ku1_hi = make_uint2(ku1.z, ku1.w);
            s_acc[0] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku0_hi), q_hi, s_acc[0]);
            s_acc[1] = mfma_32x32x8_bf16(uint2_to_bf16x4(ku1_hi), q_hi, s_acc[1]);
        }
    }

    float mt_sub[2];
    #pragma unroll
    for (int k_tile = 0; k_tile < 2; ++k_tile) {
        float m0 = kNegInfF, m1 = kNegInfF, m2 = kNegInfF, m3 = kNegInfF;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            m0 = fmaxf(m0, s_acc[k_tile][blk * 4 + 0]);
            m1 = fmaxf(m1, s_acc[k_tile][blk * 4 + 1]);
            m2 = fmaxf(m2, s_acc[k_tile][blk * 4 + 2]);
            m3 = fmaxf(m3, s_acc[k_tile][blk * 4 + 3]);
        }
        float mt_raw = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 32));
        mt_sub[k_tile] = mt_raw;
    }
    mt0_raw = mt_sub[0];
    mt1_raw = mt_sub[1];
}

__device__ __forceinline__ void compute_softmax_p_bc32(
    const fp32x16 s_acc[2],
    float mt0,
    float mt1,
    uint32_t keep_bits,
    float scale_log2,
    float& m_soft,
    float& l_soft,
    fp32x16 o_acc[4],
    bf16x4 p_frag[2][4]) {
    float mt_kept = kNegInfF;
    if (keep_bits & 1u) {
        mt_kept = fmaxf(mt_kept, mt0);
    }
    if (keep_bits & 2u) {
        mt_kept = fmaxf(mt_kept, mt1);
    }
    const float m_new = fmaxf(m_soft, mt_kept);
    if (__any(m_new > m_soft)) {
        const float alpha = (m_soft == kNegInfF) ? 0.0f : fast_exp2f(m_soft - m_new);
        l_soft *= alpha;
        #pragma unroll
        for (int d_blk = 0; d_blk < 4; ++d_blk) {
            scale_fp32x16(o_acc[d_blk], alpha);
        }
        m_soft = m_new;
    }

    float l0 = 0.0f, l1 = 0.0f;
    const float neg_m = kTruncShiftLog2 - m_soft;
    #pragma unroll
    for (int k_tile = 0; k_tile < 2; ++k_tile) {
        if ((keep_bits >> k_tile) & 1u) {
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const float s0 = s_acc[k_tile][blk * 4 + 0];
                const float s1 = s_acc[k_tile][blk * 4 + 1];
                const float s2 = s_acc[k_tile][blk * 4 + 2];
                const float s3 = s_acc[k_tile][blk * 4 + 3];
                const float p0 =
                    (s0 == kNegInfF) ? 0.0f : fast_exp2f(fmaf(s0, scale_log2, neg_m));
                const float p1 =
                    (s1 == kNegInfF) ? 0.0f : fast_exp2f(fmaf(s1, scale_log2, neg_m));
                const float p2 =
                    (s2 == kNegInfF) ? 0.0f : fast_exp2f(fmaf(s2, scale_log2, neg_m));
                const float p3 =
                    (s3 == kNegInfF) ? 0.0f : fast_exp2f(fmaf(s3, scale_log2, neg_m));
                l0 += p0 + p1;
                l1 += p2 + p3;
                p_frag[k_tile][blk] = pack_4floats_to_bf16x4_trunc(p0, p1, p2, p3);
            }
        }
    }
    float l_tile = l0 + l1;
    l_tile += __shfl_xor(l_tile, 32);
    l_soft += l_tile;
}

__device__ __forceinline__ void compute_pv_tile_bc32(
    const uint4 (&v_lds)[128][8],
    const bf16x4 p_frag[2][4],
    uint32_t keep_bits,
    int lane_id,
    int lane_half,
    fp32x16 o_acc[4]) {
    #pragma unroll
    for (int k_tile = 0; k_tile < 2; ++k_tile) {
        if (((keep_bits >> k_tile) & 1u) == 0u) {
            continue;
        }
        #pragma unroll
        for (int bp = 0; bp < 2; ++bp) {
            const int kp = k_tile * 2 + bp;
            const int base_col16 = kp * 2 + lane_half;
            const bf16x4 p0 = p_frag[k_tile][2 * bp + 0];
            const bf16x4 p1 = p_frag[k_tile][2 * bp + 1];

            #pragma unroll
            for (int d_pair = 0; d_pair < 2; ++d_pair) {
                const int d0 = d_pair * 2;
                const int d1 = d0 + 1;
                const int row0 = d0 * 32 + lane_id;
                const int row1 = d1 * 32 + lane_id;
                const int swiz0 = (row0 & 7) ^ ((row0 >> 3) & 7);
                const int swiz1 = (row1 & 7) ^ ((row1 >> 3) & 7);
                const uint4 vu0 = v_lds[row0][base_col16 ^ swiz0];
                const uint4 vu1 = v_lds[row1][base_col16 ^ swiz1];
                o_acc[d0] = mfma_32x32x8_bf16(vlds_lo_bf16x4(vu0, d0), p0, o_acc[d0]);
                o_acc[d1] = mfma_32x32x8_bf16(vlds_lo_bf16x4(vu1, d1), p0, o_acc[d1]);
                o_acc[d0] = mfma_32x32x8_bf16(vlds_hi_bf16x4(vu0, d0), p1, o_acc[d0]);
                o_acc[d1] = mfma_32x32x8_bf16(vlds_hi_bf16x4(vu1, d1), p1, o_acc[d1]);
            }
        }
    }
}

__device__ __forceinline__ void fused_softmax_pv_bc32(
    const fp32x16 s_acc[2],
    float mt0_raw,
    float mt1_raw,
    uint32_t keep_bits,
    float scale_log2,
    const uint4 (&v_lds)[128][8],
    int lane_id,
    int lane_half,
    float& m_soft,
    float& l_soft,
    fp32x16 o_acc[4]) {
    float mt_kept_raw = kNegInfF;
    if (keep_bits & 1u) {
        mt_kept_raw = fmaxf(mt_kept_raw, mt0_raw);
    }
    if (keep_bits & 2u) {
        mt_kept_raw = fmaxf(mt_kept_raw, mt1_raw);
    }
    const float mt_kept = (mt_kept_raw == kNegInfF) ? kNegInfF : (mt_kept_raw * scale_log2);
    const float m_new = fmaxf(m_soft, mt_kept);
    if (__any(m_new > m_soft)) {
        const float alpha = (m_soft == kNegInfF) ? 0.0f : fast_exp2f(m_soft - m_new);
        l_soft *= alpha;
        #pragma unroll
        for (int d_blk = 0; d_blk < 4; ++d_blk) {
            scale_fp32x16(o_acc[d_blk], alpha);
        }
        m_soft = m_new;
    }

    const fp32x2 v_scale = {scale_log2, scale_log2};
    const float neg_m = kTruncShiftLog2 - m_soft;
    const fp32x2 v_neg_m = {neg_m, neg_m};
    fp32x2 vl = {0.0f, 0.0f};

    #pragma unroll
    for (int k_tile = 0; k_tile < 2; ++k_tile) {
        if (((keep_bits >> k_tile) & 1u) == 0u) {
            continue;
        }
        uint4 vu[4];
        #pragma unroll
        for (int d_blk = 0; d_blk < 4; ++d_blk) {
            const int row = d_blk * 32 + lane_id;
            const int swiz = (row & 7) ^ ((row >> 3) & 7);
            vu[d_blk] = v_lds[row][(k_tile * 4 + lane_half) ^ swiz];
        }

        bf16x4 p0, p1;
        {
            const fp32x2 x01 = fp32x2{s_acc[k_tile][0], s_acc[k_tile][1]} * v_scale + v_neg_m;
            const fp32x2 x23 = fp32x2{s_acc[k_tile][2], s_acc[k_tile][3]} * v_scale + v_neg_m;
            const fp32x2 x45 = fp32x2{s_acc[k_tile][4], s_acc[k_tile][5]} * v_scale + v_neg_m;
            const fp32x2 x67 = fp32x2{s_acc[k_tile][6], s_acc[k_tile][7]} * v_scale + v_neg_m;
            const float f0 = fast_exp2f(x01[0]);
            const float f1 = fast_exp2f(x01[1]);
            const float f2 = fast_exp2f(x23[0]);
            const float f3 = fast_exp2f(x23[1]);
            const float f4 = fast_exp2f(x45[0]);
            const float f5 = fast_exp2f(x45[1]);
            const float f6 = fast_exp2f(x67[0]);
            const float f7 = fast_exp2f(x67[1]);
            vl += fp32x2{f0, f1} + fp32x2{f2, f3};
            vl += fp32x2{f4, f5} + fp32x2{f6, f7};
            p0 = pack_4floats_to_bf16x4_trunc(f0, f1, f2, f3);
            p1 = pack_4floats_to_bf16x4_trunc(f4, f5, f6, f7);
        }

        bf16x4 nxt_p0, nxt_p1;
        {
            const fp32x2 x01 = fp32x2{s_acc[k_tile][8], s_acc[k_tile][9]} * v_scale + v_neg_m;
            const fp32x2 x23 = fp32x2{s_acc[k_tile][10], s_acc[k_tile][11]} * v_scale + v_neg_m;
            const fp32x2 x45 = fp32x2{s_acc[k_tile][12], s_acc[k_tile][13]} * v_scale + v_neg_m;
            const fp32x2 x67 = fp32x2{s_acc[k_tile][14], s_acc[k_tile][15]} * v_scale + v_neg_m;

            o_acc[0] = mfma_32x32x8_bf16(vlds_lo_bf16x4(vu[0], 0), p0, o_acc[0]);
            const float f0 = fast_exp2f(x01[0]);
            const float f1 = fast_exp2f(x01[1]);
            o_acc[1] = mfma_32x32x8_bf16(vlds_lo_bf16x4(vu[1], 1), p0, o_acc[1]);
            const float f2 = fast_exp2f(x23[0]);
            const float f3 = fast_exp2f(x23[1]);
            o_acc[2] = mfma_32x32x8_bf16(vlds_lo_bf16x4(vu[2], 2), p0, o_acc[2]);
            const float f4 = fast_exp2f(x45[0]);
            const float f5 = fast_exp2f(x45[1]);
            o_acc[3] = mfma_32x32x8_bf16(vlds_lo_bf16x4(vu[3], 3), p0, o_acc[3]);
            const float f6 = fast_exp2f(x67[0]);
            const float f7 = fast_exp2f(x67[1]);

            vl += fp32x2{f0, f1} + fp32x2{f2, f3};
            vl += fp32x2{f4, f5} + fp32x2{f6, f7};
            nxt_p0 = pack_4floats_to_bf16x4_trunc(f0, f1, f2, f3);
            nxt_p1 = pack_4floats_to_bf16x4_trunc(f4, f5, f6, f7);
        }

        #pragma unroll
        for (int d_blk = 0; d_blk < 4; ++d_blk) {
            const bf16x4 hi = vlds_hi_bf16x4(vu[d_blk], d_blk);
            const int nxt_col16 = (k_tile * 2 + 1) * 2 + lane_half;
            const int row = d_blk * 32 + lane_id;
            const int swiz = (row & 7) ^ ((row >> 3) & 7);
            vu[d_blk] = v_lds[row][nxt_col16 ^ swiz];
            __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);
            o_acc[d_blk] = mfma_32x32x8_bf16(hi, p1, o_acc[d_blk]);
            __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
        }

        #pragma unroll
        for (int d_blk = 0; d_blk < 4; ++d_blk) {
            o_acc[d_blk] =
                mfma_32x32x8_bf16(vlds_lo_bf16x4(vu[d_blk], d_blk), nxt_p0, o_acc[d_blk]);
        }
        #pragma unroll
        for (int d_blk = 0; d_blk < 4; ++d_blk) {
            o_acc[d_blk] =
                mfma_32x32x8_bf16(vlds_hi_bf16x4(vu[d_blk], d_blk), nxt_p1, o_acc[d_blk]);
        }
    }

    float l_tile = vl[0] + vl[1];
    l_tile += __shfl_xor(l_tile, 32);
    l_soft += l_tile;
}

template <bool IS_DENSE, bool STATS, bool BC32 = true>
__global__ __launch_bounds__(256, 2) void blasst_prefill_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out,
    int64_t* __restrict__ stats,
    int L,
    int Hq,
    int Hkv,
    int G,
    int num_q_blocks,
    int q_chunk,
    float scale_log2,
    float log2_lambda) {
    int h_q, h_kv, b, q_block;
    if (q_chunk > 0 && Hkv > 1) {
        const int num_chunks = (num_q_blocks + q_chunk - 1) / q_chunk;
        const int bz = static_cast<int>(blockIdx.z);
        b = bz / num_chunks;
        const int chunk_idx = bz - b * num_chunks;
        const int chunk = (num_chunks - 1) - chunk_idx;
        h_kv = static_cast<int>(blockIdx.y);
        const int bx = static_cast<int>(blockIdx.x);
        const int local_q = bx / G;
        const int g_idx = bx - local_q * G;
        h_q = h_kv * G + g_idx;
        q_block = chunk * q_chunk + (q_chunk - 1 - local_q);
        if (q_block >= num_q_blocks) {
            return;
        }
    } else if (static_cast<int>(gridDim.x) == G && Hkv > 1) {
        const int bh = static_cast<int>(blockIdx.z);
        b = bh / Hkv;
        h_kv = bh - b * Hkv;
        h_q = h_kv * G + static_cast<int>(blockIdx.x);
        q_block = (num_q_blocks - 1) - static_cast<int>(blockIdx.y);
    } else {
        h_q = static_cast<int>(blockIdx.x);
        b = static_cast<int>(blockIdx.z);
        h_kv = h_q / G;
        q_block = (num_q_blocks - 1) - static_cast<int>(blockIdx.y);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int lane_id = lane & 31;
    const int lane_half = lane >> 5;

    const int r0 = q_block * 128;
    const int r_wg_end = min(L, r0 + 128);
    const int j_end = (r_wg_end + 63) >> 6;
    if (r_wg_end <= r0 || j_end <= 0) {
        return;
    }

    // All tiles j in [0, j_full) have j*64+63 < r0 <= r_wave and r_wave+32 <= r0+128 <= L,
    // so every lane in all 4 waves is strictly interior and non-causal-masked.
    const int j_full = (r0 + 128 <= L) ? (r0 >> 6) : 0;

    const int r_wave = r0 + wave_id * 32;
    const int r_wave_end = min(L, r_wave + 32);
    const int q_row = r_wave + lane_id;

    __shared__ PrefillSmem smem;

    // Load Q [32, 128] using 8 x uint4 coalesced loads, stored as 16 x bf16x4
    bf16x4 q_reg[16];
    if (q_row < L) {
        const uint16_t* q_ptr =
            q + ((static_cast<int64_t>(b) * L + q_row) * Hq + h_q) * kPrefillHeadDim;
        #pragma unroll
        for (int dp = 0; dp < 8; ++dp) {
            const uint4 qv = *reinterpret_cast<const uint4*>(q_ptr + dp * 16 + lane_half * 8);
            q_reg[dp * 2 + 0] = uint2_to_bf16x4(make_uint2(qv.x, qv.y));
            q_reg[dp * 2 + 1] = uint2_to_bf16x4(make_uint2(qv.z, qv.w));
        }
    } else {
        const uint2 zero2 = make_uint2(0, 0);
        #pragma unroll
        for (int dp = 0; dp < 16; ++dp) {
            q_reg[dp] = uint2_to_bf16x4(zero2);
        }
    }

    fp32x16 o_acc[4];
    #pragma unroll
    for (int d_blk = 0; d_blk < 4; ++d_blk) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_acc[d_blk][i] = 0.0f;
        }
    }

    float m_vote = kNegInfF;
    float m_soft = kNegInfF;
    float l_soft = 0.0f;
    int64_t local_skipped = 0;
    int64_t local_total = 0;

    const int c4 = tid >> 4;
    const int c4_perm = (c4 & 12) | ((c4 & 1) << 1) | ((c4 & 2) >> 1);
    const int kv_k0 = c4 * 4;
    const int kv_col16 = tid & 15;
    const int kv_d0 = kv_col16 * 8;
    const int64_t kv_stride = static_cast<int64_t>(Hkv) * kPrefillHeadDim;
    const int64_t kv_head_off =
        (static_cast<int64_t>(b) * L * Hkv + h_kv) * kPrefillHeadDim + kv_d0;
    const uint16_t* k_base_ptr = k + kv_head_off;
    const uint16_t* v_base_ptr = v + kv_head_off;

    if constexpr (IS_DENSE) {
        // 2-barrier double-overlapped loop with dedicated K and V LDS buffers (32 KB exact)
        // Handoff invariant into Diagonal Epilogue:
        // smem.k holds K[j_full], kv_reg holds V[j_full], and __syncthreads() has completed.
        uint4 kv_reg[4];
        load_kv_tile(k_base_ptr, kv_stride, 0, kv_k0, L, kv_reg);
        store_k_to_lds(kv_reg, smem.k, kv_k0, kv_col16);
        load_kv_tile(v_base_ptr, kv_stride, 0, kv_k0, L, kv_reg);
        __syncthreads();

        // Phase 1: Full-causal loop — overlap V[j] load under QK and K[j+1] load under PV
        for (int j = 0; j < j_full; ++j) {
            fp32x16 s_acc[2];
            float mt;
            compute_qk_tile_with_vt(q_reg, smem.k, kv_reg, smem.v, c4_perm, kv_d0, lane_id,
                                    lane_half, scale_log2, s_acc, mt);
            load_kv_tile_full(k_base_ptr, kv_stride, j + 1, kv_k0, kv_reg);

            bf16x4 p_frag[2][4];
            compute_softmax_p<true>(s_acc, mt, scale_log2, m_soft, l_soft, o_acc, p_frag);
            if constexpr (STATS) {
                if (lane == 0) {
                    local_total += BC32 ? 64 : 32;
                }
            }

            __syncthreads();

            compute_pv_tile_with_k(smem.v, p_frag, kv_reg, smem.k, kv_k0, kv_col16, lane_id,
                                   lane_half, o_acc);
            load_kv_tile_full(v_base_ptr, kv_stride, j + 1, kv_k0, kv_reg);

            __syncthreads();
        }

        // Phase 2: Diagonal / tail epilogue (j = j_full .. j_end - 1)
        for (int j = j_full; j < j_end; ++j) {
            store_vt_to_lds(kv_reg, smem.v, c4_perm, kv_d0);
            if (j + 1 < j_end) {
                load_kv_tile(k_base_ptr, kv_stride, j + 1, kv_k0, L, kv_reg);
            }

            const bool wave_has_valid = (j * 64 < r_wave_end);
            bf16x4 p_frag[2][4];
            if (wave_has_valid) {
                fp32x16 s_acc[2];
                float mt;
                compute_qk_tile<false>(q_reg, smem.k, lane_id, lane_half, scale_log2, q_row, j, L,
                                       s_acc, mt);
                compute_softmax_p<false>(s_acc, mt, scale_log2, m_soft, l_soft, o_acc, p_frag);
                if constexpr (STATS) {
                    if (lane == 0) {
                        if constexpr (BC32) {
                            local_total += max(0, r_wave_end - max(r_wave, j * 64)) +
                                           max(0, r_wave_end - max(r_wave, j * 64 + 32));
                        } else {
                            local_total += max(0, r_wave_end - max(r_wave, j * 64));
                        }
                    }
                }
            }

            __syncthreads();

            if (j + 1 < j_end) {
                store_k_to_lds(kv_reg, smem.k, kv_k0, kv_col16);
                load_kv_tile(v_base_ptr, kv_stride, j + 1, kv_k0, L, kv_reg);
            }

            if (wave_has_valid) {
                compute_pv_tile<false>(smem.v, p_frag, lane_id, lane_half, o_acc);
            }

            if (j + 1 < j_end) {
                __syncthreads();
            }
        }
    } else {
        constexpr bool kSched = (BLASST_PREFILL_SPARSE_SCHED != 0);
        // Same handoff invariant as the dense path:
        // smem.k holds K[j_full], kv_reg holds V[j_full], and __syncthreads() has completed.
        uint4 kv_reg[4];
        load_kv_tile(k_base_ptr, kv_stride, 0, kv_k0, L, kv_reg);
        store_k_to_lds(kv_reg, smem.k, kv_k0, kv_col16);
        load_kv_tile(v_base_ptr, kv_stride, 0, kv_k0, L, kv_reg);
        __syncthreads();

        if constexpr (BC32) {
            // Phase 1: full-causal tiles, Bc = 32, vote directly in raw logit space (skip scale_log2)
            const float thr_raw = log2_lambda / scale_log2;
            for (int j = 0; j < j_full; ++j) {
                fp32x16 s_acc[2];
                float mt0, mt1;
                __builtin_amdgcn_s_setprio(1);
                compute_qk_tile_bc32_vt_kload<kSched>(q_reg, smem.k, kv_reg, smem.v, k_base_ptr,
                                                      kv_stride, j + 1, kv_k0, c4_perm, kv_d0,
                                                      lane_id, lane_half, s_acc, mt0, mt1);

                m_vote = fmaxf(m_vote, mt0);
                const bool skip0 = (__ballot((mt0 - m_vote) < thr_raw) == ~0ULL);
                m_vote = fmaxf(m_vote, mt1);
                const bool skip1 = (__ballot((mt1 - m_vote) < thr_raw) == ~0ULL);
                const uint32_t keep_bits = (skip0 ? 0u : 1u) | (skip1 ? 0u : 2u);
                if constexpr (STATS) {
                    if (lane == 0) {
                        local_total += 64;
                        if (skip0) local_skipped += 32;
                        if (skip1) local_skipped += 32;
                    }
                }
                __builtin_amdgcn_s_setprio(0);

                __syncthreads();

                if (keep_bits != 0u) {
                    __builtin_amdgcn_s_setprio(1);
                    fused_softmax_pv_bc32(s_acc, mt0, mt1, keep_bits, scale_log2, smem.v,
                                          lane_id, lane_half, m_soft, l_soft, o_acc);
                    __builtin_amdgcn_s_setprio(0);
                }

                store_k_to_lds(kv_reg, smem.k, kv_k0, kv_col16);
                load_kv_tile_full(v_base_ptr, kv_stride, j + 1, kv_k0, kv_reg);

                __syncthreads();
            }
            // Convert Phase 1 raw m_vote to scaled log2 units for Phase 2.
            m_vote = (m_vote == kNegInfF) ? kNegInfF : (m_vote * scale_log2);

            // Phase 2: diagonal / tail epilogue (j = j_full .. j_end - 1)
            for (int j = j_full; j < j_end; ++j) {
                store_vt_to_lds(kv_reg, smem.v, c4_perm, kv_d0);
                if (j + 1 < j_end) {
                    load_kv_tile(k_base_ptr, kv_stride, j + 1, kv_k0, L, kv_reg);
                }

                const bool wave_has_valid = (j * 64 < r_wave_end);
                uint32_t keep_bits = 0u;
                bf16x4 p_frag[2][4];
                if (wave_has_valid) {
                    fp32x16 s_acc[2];
                    float mt0, mt1;
                    compute_qk_tile_bc32(q_reg, smem.k, lane_id, lane_half, scale_log2, q_row, j,
                                         L, s_acc, mt0, mt1);

                    const bool row_valid0 = (q_row < L) && (j * 64 <= q_row);
                    m_vote = fmaxf(m_vote, mt0);
                    const bool skip0 =
                        (__ballot((!row_valid0) || ((mt0 - m_vote) < log2_lambda)) == ~0ULL);

                    const bool row_valid1 = (q_row < L) && (j * 64 + 32 <= q_row);
                    m_vote = fmaxf(m_vote, mt1);
                    const bool skip1 =
                        (__ballot((!row_valid1) || ((mt1 - m_vote) < log2_lambda)) == ~0ULL);

                    keep_bits = (skip0 ? 0u : 1u) | (skip1 ? 0u : 2u);
                    if constexpr (STATS) {
                        if (lane == 0) {
                            const int vr0 = max(0, r_wave_end - max(r_wave, j * 64));
                            const int vr1 = max(0, r_wave_end - max(r_wave, j * 64 + 32));
                            local_total += vr0 + vr1;
                            if (skip0) local_skipped += vr0;
                            if (skip1) local_skipped += vr1;
                        }
                    }
                    if (keep_bits != 0u) {
                        compute_softmax_p_bc32(s_acc, mt0, mt1, keep_bits, scale_log2, m_soft,
                                               l_soft, o_acc, p_frag);
                    }
                }

                __syncthreads();

                if (j + 1 < j_end) {
                    store_k_to_lds(kv_reg, smem.k, kv_k0, kv_col16);
                    load_kv_tile(v_base_ptr, kv_stride, j + 1, kv_k0, L, kv_reg);
                }

                if (keep_bits != 0u) {
                    compute_pv_tile_bc32(smem.v, p_frag, keep_bits, lane_id, lane_half, o_acc);
                }

                if (j + 1 < j_end) {
                    __syncthreads();
                }
            }
        } else {
            // Bc = 64 fallback for small contexts (L < 8192)
            for (int j = 0; j < j_full; ++j) {
                fp32x16 s_acc[2];
                float mt;
                compute_qk_tile<true, kSched>(q_reg, smem.k, lane_id, lane_half, scale_log2, q_row,
                                              j, L, s_acc, mt);

                store_vt_to_lds(kv_reg, smem.v, c4_perm, kv_d0);
                load_kv_tile_full(k_base_ptr, kv_stride, j + 1, kv_k0, kv_reg);

                m_vote = fmaxf(m_vote, mt);
                const bool row_skip = ((mt - m_vote) < log2_lambda);
                const bool wave_skip = (__ballot(row_skip) == ~0ULL);
                if constexpr (STATS) {
                    if (lane == 0) {
                        local_total += 32;
                        if (wave_skip) {
                            local_skipped += 32;
                        }
                    }
                }

                bf16x4 p_frag[2][4];
                if (!wave_skip) {
                    compute_softmax_p<true>(s_acc, mt, scale_log2, m_soft, l_soft, o_acc, p_frag);
                }

                __syncthreads();

                if (!wave_skip) {
                    compute_pv_tile<true>(smem.v, p_frag, lane_id, lane_half, o_acc);
                }

                store_k_to_lds(kv_reg, smem.k, kv_k0, kv_col16);
                load_kv_tile_full(v_base_ptr, kv_stride, j + 1, kv_k0, kv_reg);

                __syncthreads();
            }

            for (int j = j_full; j < j_end; ++j) {
                store_vt_to_lds(kv_reg, smem.v, c4_perm, kv_d0);
                if (j + 1 < j_end) {
                    load_kv_tile(k_base_ptr, kv_stride, j + 1, kv_k0, L, kv_reg);
                }

                const bool wave_has_valid = (j * 64 < r_wave_end);
                bool wave_skip = true;
                bf16x4 p_frag[2][4];
                if (wave_has_valid) {
                    fp32x16 s_acc[2];
                    float mt;
                    compute_qk_tile<false>(q_reg, smem.k, lane_id, lane_half, scale_log2, q_row, j,
                                           L, s_acc, mt);
                    const bool row_valid = (q_row < L) && (j * 64 <= q_row);
                    m_vote = fmaxf(m_vote, mt);
                    const bool row_skip = (!row_valid) || ((mt - m_vote) < log2_lambda);
                    wave_skip = (__ballot(row_skip) == ~0ULL);
                    if constexpr (STATS) {
                        if (lane == 0) {
                            const int valid_rows = max(0, r_wave_end - max(r_wave, j * 64));
                            local_total += valid_rows;
                            if (wave_skip) {
                                local_skipped += valid_rows;
                            }
                        }
                    }
                    if (!wave_skip) {
                        compute_softmax_p<false>(s_acc, mt, scale_log2, m_soft, l_soft, o_acc,
                                                 p_frag);
                    }
                }

                __syncthreads();

                if (j + 1 < j_end) {
                    store_k_to_lds(kv_reg, smem.k, kv_k0, kv_col16);
                    load_kv_tile(v_base_ptr, kv_stride, j + 1, kv_k0, L, kv_reg);
                }

                if (!wave_skip) {
                    compute_pv_tile<false>(smem.v, p_frag, lane_id, lane_half, o_acc);
                }

                if (j + 1 < j_end) {
                    __syncthreads();
                }
            }
        }
    }

    if constexpr (STATS) {
        if (lane == 0) {
            atomic_add_i64(stats + 0, local_skipped);
            atomic_add_i64(stats + 1, local_total);
        }
    }

    if (q_row < L) {
        const float inv_l = (l_soft > 0.0f) ? (kTruncShiftScale / l_soft) : 0.0f;
        uint16_t* out_row =
            out + ((static_cast<int64_t>(b) * L + q_row) * Hq + h_q) * kPrefillHeadDim;
        #pragma unroll
        for (int d_blk = 0; d_blk < 4; ++d_blk) {
            scale_fp32x16(o_acc[d_blk], inv_l);
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const int idx = blk * 4;
                const bf16x4 out_bf = pack_4floats_to_bf16x4(
                    o_acc[d_blk][idx + 0],
                    o_acc[d_blk][idx + 1],
                    o_acc[d_blk][idx + 2],
                    o_acc[d_blk][idx + 3]);
                *reinterpret_cast<uint2*>(out_row + d_blk * 32 + blk * 8 + lane_half * 4) =
                    bf16x4_to_uint2(out_bf);
            }
        }
    }
}

}  // namespace blasst
