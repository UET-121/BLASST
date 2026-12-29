#pragma once

#include "blasst_common.cuh"

namespace blasst {

static constexpr int kDecodePageSize = 64;
static constexpr int kDecodeHeadDim = 128;
static constexpr int kDecodeThreads = 256;

union DecodeWaveKv {
    uint4 u4[16][8];
    uint2 u2[16][16];
    uint4 v4[16][4];
    uint32_t v32[16][16];
    uint16_t v[16][36];
};

__device__ __forceinline__ int load_page_scalar(
    const int32_t* __restrict__ block_tables, int64_t bt_base, int page_idx) {
    const int idx = __builtin_amdgcn_readfirstlane(page_idx);
    return __builtin_amdgcn_readfirstlane(__ldg(block_tables + bt_base + idx));
}

__device__ __forceinline__ void load_decode_k_tile_full(
    const uint16_t* __restrict__ k_cache,
    int page_id,
    int Hkv,
    int h_kv,
    int t_w,
    int t_sub,
    int d_vec,
    uint4 k_reg[4]) {
    const int tok_in_page = (t_w & 3) * 16 + t_sub;
    const int64_t tok_stride = static_cast<int64_t>(Hkv) * kDecodeHeadDim;
    const uint16_t* base =
        k_cache +
        ((static_cast<int64_t>(page_id) * kDecodePageSize + tok_in_page) * Hkv + h_kv) *
            kDecodeHeadDim +
        d_vec * 8;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        k_reg[r] =
            *reinterpret_cast<const uint4*>(base + static_cast<int64_t>(r * 4) * tok_stride);
    }
}

__device__ __forceinline__ void load_decode_k_tile_page(
    const uint16_t* __restrict__ k_cache,
    int page_id,
    int Hkv,
    int seq_len,
    int h_kv,
    int t_w,
    int t_sub,
    int d_vec,
    uint4 k_reg[4]) {
    const int tok_in_page = (t_w & 3) * 16;
    const int tok_abs_base = t_w * 16;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int tok_local = r * 4 + t_sub;
        if (tok_abs_base + tok_local < seq_len) {
            const int64_t k_off =
                ((static_cast<int64_t>(page_id) * kDecodePageSize + tok_in_page + tok_local) *
                     Hkv +
                 h_kv) *
                    kDecodeHeadDim +
                d_vec * 8;
            k_reg[r] = *reinterpret_cast<const uint4*>(k_cache + k_off);
        } else {
            k_reg[r] = make_uint4(0, 0, 0, 0);
        }
    }
}

__device__ __forceinline__ void load_decode_k_tile(
    const uint16_t* __restrict__ k_cache,
    const int32_t* __restrict__ block_tables,
    int b,
    int max_pages,
    int Hkv,
    int seq_len,
    int h_kv,
    int t_w,
    int t_sub,
    int d_vec,
    uint4 k_reg[4]) {
    const int page_id = block_tables[static_cast<int64_t>(b) * max_pages + (t_w >> 2)];
    load_decode_k_tile_page(k_cache, page_id, Hkv, seq_len, h_kv, t_w, t_sub, d_vec, k_reg);
}

template <bool ZBC>
__device__ __forceinline__ void decode_qk_half0(
    const uint4 k_reg[4],
    const bf16x4 q_reg[8],
    DecodeWaveKv& kv_lds,
    int k_t_sub,
    int k_d_vec,
    int lane_row,
    int lane_grp,
    fp32x4& s_acc) {
    const int swiz_row = lane_row & 7;
    if constexpr (ZBC) {
        if (k_d_vec < 8) {
            const int col4_0 = k_d_vec ^ k_t_sub;
            const int col4_1 = col4_0 ^ 4;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int tok = r * 4 + k_t_sub;
                const int col4 = (r & 1) ? col4_1 : col4_0;
                if (r < 2) {
                    kv_lds.u4[tok][col4] = k_reg[r];
                } else {
                    const int u2_base = col4 << 1;
                    kv_lds.u2[tok][u2_base] = make_uint2(k_reg[r].z, k_reg[r].w);
                    kv_lds.u2[tok][u2_base + 1] = make_uint2(k_reg[r].x, k_reg[r].y);
                }
            }
        }
        asm volatile("" ::: "memory");
        const int base_u2 =
            (((lane_grp >> 1) ^ swiz_row) << 1) | ((lane_grp & 1) ^ (lane_row >> 3));
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint2 ku = kv_lds.u2[lane_row][base_u2 ^ (c << 2)];
            s_acc = mfma_16x16x16_bf16(uint2_to_bf16x4(ku), q_reg[c], s_acc);
        }
    } else {
        if (k_d_vec < 8) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int tok = r * 4 + k_t_sub;
                kv_lds.u4[tok][k_d_vec ^ (tok & 7)] = k_reg[r];
            }
        }
        asm volatile("" ::: "memory");
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int col16 = c * 2 + (lane_grp >> 1);
            const int phys_u2 = ((col16 ^ swiz_row) << 1) | (lane_grp & 1);
            const uint2 ku = kv_lds.u2[lane_row][phys_u2];
            s_acc = mfma_16x16x16_bf16(uint2_to_bf16x4(ku), q_reg[c], s_acc);
        }
    }
}

template <bool ZBC>
__device__ __forceinline__ void decode_qk_half1_store(
    const uint4 k_reg[4], DecodeWaveKv& kv_lds, int k_t_sub, int k_d_vec) {
    asm volatile("" ::: "memory");
    if (k_d_vec >= 8) {
        if constexpr (ZBC) {
            const int col4_0 = (k_d_vec - 8) ^ k_t_sub;
            const int col4_1 = col4_0 ^ 4;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int tok = r * 4 + k_t_sub;
                const int col4 = (r & 1) ? col4_1 : col4_0;
                if (r < 2) {
                    kv_lds.u4[tok][col4] = k_reg[r];
                } else {
                    const int u2_base = col4 << 1;
                    kv_lds.u2[tok][u2_base] = make_uint2(k_reg[r].z, k_reg[r].w);
                    kv_lds.u2[tok][u2_base + 1] = make_uint2(k_reg[r].x, k_reg[r].y);
                }
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int tok = r * 4 + k_t_sub;
                kv_lds.u4[tok][(k_d_vec - 8) ^ (tok & 7)] = k_reg[r];
            }
        }
    }
}

template <bool ZBC>
__device__ __forceinline__ void decode_qk_half1_mfma(
    const bf16x4 q_reg[8],
    const DecodeWaveKv& kv_lds,
    int lane_row,
    int lane_grp,
    fp32x4& s_acc) {
    const int swiz_row = lane_row & 7;
    asm volatile("" ::: "memory");
    if constexpr (ZBC) {
        const int base_u2 =
            (((lane_grp >> 1) ^ swiz_row) << 1) | ((lane_grp & 1) ^ (lane_row >> 3));
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint2 ku = kv_lds.u2[lane_row][base_u2 ^ (c << 2)];
            s_acc = mfma_16x16x16_bf16(uint2_to_bf16x4(ku), q_reg[4 + c], s_acc);
        }
    } else {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int col16 = c * 2 + (lane_grp >> 1);
            const int phys_u2 = ((col16 ^ swiz_row) << 1) | (lane_grp & 1);
            const uint2 ku = kv_lds.u2[lane_row][phys_u2];
            s_acc = mfma_16x16x16_bf16(uint2_to_bf16x4(ku), q_reg[4 + c], s_acc);
        }
    }
}

template <bool ZBC>
__device__ __forceinline__ void decode_qk_wave_lds(
    const uint4 k_reg[4],
    const bf16x4 q_reg[8],
    DecodeWaveKv& kv_lds,
    int k_t_sub,
    int k_d_vec,
    int lane_row,
    int lane_grp,
    fp32x4& s_acc) {
    decode_qk_half0<ZBC>(k_reg, q_reg, kv_lds, k_t_sub, k_d_vec, lane_row, lane_grp, s_acc);
    decode_qk_half1_store<ZBC>(k_reg, kv_lds, k_t_sub, k_d_vec);
    decode_qk_half1_mfma<ZBC>(q_reg, kv_lds, lane_row, lane_grp, s_acc);
}

__device__ __forceinline__ void decode_pv_tile_lds(
    uint4 v_tile,
    uint2 p_u2,
    DecodeWaveKv& kv_lds,
    int v_t_sub,
    int v_d_vec,
    int lane_row,
    int lane_grp,
    fp32x4& o_acc0,
    fp32x4& o_acc1) {
    const int v_col4 = v_d_vec ^ ((v_t_sub & 4) >> 1);
    kv_lds.v4[v_t_sub][v_col4] = v_tile;

    const bf16x4 p_frag = uint2_to_bf16x4(p_u2);
    const uint32_t perm_sel = (lane_row & 1) ? 0x07060302u : 0x05040100u;
    const int v_tok0 = lane_grp * 4;
    const int col32_lo = lane_row >> 1;
    const int g_odd = lane_grp & 1;

    #pragma unroll
    for (int d_sub = 0; d_sub < 2; ++d_sub) {
        const int col32 = ((d_sub ^ g_odd) << 3) | col32_lo;
        const uint32_t u0 = kv_lds.v32[v_tok0 + 0][col32];
        const uint32_t u1 = kv_lds.v32[v_tok0 + 1][col32];
        const uint32_t u2 = kv_lds.v32[v_tok0 + 2][col32];
        const uint32_t u3 = kv_lds.v32[v_tok0 + 3][col32];
        const uint2 v_u2 = make_uint2(
            __builtin_amdgcn_perm(u1, u0, perm_sel),
            __builtin_amdgcn_perm(u3, u2, perm_sel));
        if (d_sub == 0) {
            o_acc0 = mfma_16x16x16_bf16(uint2_to_bf16x4(v_u2), p_frag, o_acc0);
        } else {
            o_acc1 = mfma_16x16x16_bf16(uint2_to_bf16x4(v_u2), p_frag, o_acc1);
        }
    }
}

// Zero-overhead occupancy LDS pad: unused when OCC==4 (stripped by LLVM),
// +4096 B at OCC==3 (3 WGs/CU) on 64 KB gfx90a LDS.
template <int OCC>
struct DecodeOccPad {};
template <>
struct DecodeOccPad<3> {
    uint32_t p[1024];
};

// ---------------------------------------------------------------------------
// Dense Decode Kernel (exact v23 OPT=2 loop + FP16 normalized partials).
// Intentionally keeps VGPR wave_id/seq_len and inline block_tables[...] inside
// the V loop so the 4 waves serialize V loads into lockstep 256B HBM bursts.
// ---------------------------------------------------------------------------
template <bool STATS, bool PF16>
__global__ __launch_bounds__(256, 4) void blasst_decode_dense_v23_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    uint16_t* __restrict__ out,
    float* __restrict__ partial_O,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int64_t* __restrict__ stats,
    int Hq,
    int Hkv,
    int G,
    int max_pages,
    int num_splits,
    float scale_log2) {
    const int h_kv = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;

    const int seq_len = seq_lens[b];
    const int T_b = (seq_len + 15) >> 4;
    const int tps = (T_b + num_splits - 1) / num_splits;
    const int t_start = split_id * tps;
    const int t_end = min(t_start + tps, T_b);

    if (t_start >= t_end) {
        if (num_splits > 1) {
            if (wave_id == 0 && lane < G) {
                const int64_t h_q = static_cast<int64_t>(h_kv) * G + lane;
                const int64_t idx = (static_cast<int64_t>(b) * Hq + h_q) * num_splits + split_id;
                partial_m[idx] = kNegInfF;
                partial_l[idx] = 0.0f;
            }
        } else if (lane_row < G) {
            const int64_t h_q = static_cast<int64_t>(h_kv) * G + lane_row;
            const int64_t out_base = (static_cast<int64_t>(b) * Hq + h_q) * kDecodeHeadDim;
            const int d_slice = wave_id * 32;
            const uint2 zero2 = make_uint2(0, 0);
            *reinterpret_cast<uint2*>(out + out_base + d_slice + lane_grp * 4) = zero2;
            *reinterpret_cast<uint2*>(out + out_base + d_slice + 16 + lane_grp * 4) = zero2;
        }
        return;
    }

    // Total LDS = 8192 + 4096 + 512 + 512 = 13312 B (4 WGs/CU on gfx90a)
    __shared__ DecodeWaveKv lds_kv[4];
    __shared__ uint2 lds_P[2][4][64];
    __shared__ float lds_mtile[2][4][16];
    __shared__ float lds_l[2][4][16];

    bf16x4 q_reg[8];
    if (lane_row < G) {
        const int64_t h_q = static_cast<int64_t>(h_kv) * G + lane_row;
        const uint16_t* q_ptr = q + (static_cast<int64_t>(b) * Hq + h_q) * kDecodeHeadDim;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint2 u = *reinterpret_cast<const uint2*>(q_ptr + c * 16 + lane_grp * 4);
            q_reg[c] = uint2_to_bf16x4(u);
        }
    } else {
        const uint2 zero2 = make_uint2(0, 0);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            q_reg[c] = uint2_to_bf16x4(zero2);
        }
    }

    fp32x4 o_acc[2] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float m_soft = kNegInfF;
    float l_soft = 0.0f;
    int64_t local_total = 0;

    const int k_t_sub = lane >> 4;
    const int k_d_vec = lane & 15;
    const int d_slice = wave_id * 32;
    const int v_t_sub = lane >> 2;
    const int v_d_vec = lane & 3;
    const int v_d_off = d_slice + v_d_vec * 8;

    uint4 k_reg[4];
    if (t_start + wave_id < t_end) {
        load_decode_k_tile(k_cache, block_tables, b, max_pages, Hkv, seq_len, h_kv,
                           t_start + wave_id, k_t_sub, k_d_vec, k_reg);
    }

    const int64_t bt_base = static_cast<int64_t>(b) * max_pages;
    int iter = 0;
    for (int t_base = t_start; t_base < t_end; t_base += 4, ++iter) {
        const int slot = iter & 1;
        const int t_w = t_base + wave_id;
        const bool t_valid = (t_w < t_end);
        const int tok_abs_base = t_w * 16;

        uint4 v_reg[4];
        #pragma unroll
        for (int tw = 0; tw < 4; ++tw) {
            const int t_tw = t_base + tw;
            if (t_tw < t_end) {
                const int tok_abs = t_tw * 16 + v_t_sub;
                if (tok_abs < seq_len) {
                    const int page_tw = block_tables[bt_base + (t_tw >> 2)];
                    const int tok_in_page_tw = (t_tw & 3) * 16 + v_t_sub;
                    const int64_t v_off =
                        ((static_cast<int64_t>(page_tw) * kDecodePageSize + tok_in_page_tw) *
                             Hkv +
                         h_kv) *
                            kDecodeHeadDim +
                        v_d_off;
                    v_reg[tw] = *reinterpret_cast<const uint4*>(v_cache + v_off);
                } else {
                    v_reg[tw] = make_uint4(0, 0, 0, 0);
                }
            }
        }

        fp32x4 s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
        float mt_w = kNegInfF;

        if (t_valid) {
            decode_qk_half0<false>(k_reg, q_reg, lds_kv[wave_id], k_t_sub, k_d_vec, lane_row,
                                   lane_grp, s_acc);
            decode_qk_half1_store<false>(k_reg, lds_kv[wave_id], k_t_sub, k_d_vec);
        }
        if (t_base + 4 + wave_id < t_end) {
            load_decode_k_tile(k_cache, block_tables, b, max_pages, Hkv, seq_len, h_kv,
                               t_base + 4 + wave_id, k_t_sub, k_d_vec, k_reg);
        }
        if (t_valid) {
            decode_qk_half1_mfma<false>(q_reg, lds_kv[wave_id], lane_row, lane_grp, s_acc);
            if (tok_abs_base + 15 < seq_len) {
                float mt_raw = fmaxf(fmaxf(s_acc[0], s_acc[1]), fmaxf(s_acc[2], s_acc[3]));
                mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 16));
                mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 32));
                mt_w = mt_raw * scale_log2;
            } else {
                float mt_raw = kNegInfF;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int k_abs = tok_abs_base + lane_grp * 4 + i;
                    const float val = (k_abs < seq_len) ? s_acc[i] : kNegInfF;
                    s_acc[i] = val;
                    mt_raw = fmaxf(mt_raw, val);
                }
                mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 16));
                mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 32));
                mt_w = (mt_raw == kNegInfF) ? kNegInfF : (mt_raw * scale_log2);
            }
        }

        if (lane < 16) {
            lds_mtile[slot][wave_id][lane] = mt_w;
        }

        __syncthreads();

        float m_new = m_soft;
        #pragma unroll
        for (int tw = 0; tw < 4; ++tw) {
            if (t_base + tw >= t_end) {
                break;
            }
            m_new = fmaxf(m_new, lds_mtile[slot][tw][lane_row]);
            if constexpr (STATS) {
                if (wave_id == 0 && lane == 0) {
                    local_total += G;
                }
            }
        }

        if (__any(m_new > m_soft)) {
            const float alpha = (m_soft == kNegInfF) ? 0.0f : fast_exp2f(m_soft - m_new);
            l_soft *= alpha;
            o_acc[0] *= alpha;
            o_acc[1] *= alpha;
            m_soft = m_new;
        }

        if (t_valid) {
            fp32x4 p_f;
            if (tok_abs_base + 15 < seq_len) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    p_f[i] = fast_exp2f(fmaf(s_acc[i], scale_log2, -m_soft));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    p_f[i] = (s_acc[i] == kNegInfF)
                                 ? 0.0f
                                 : fast_exp2f(fmaf(s_acc[i], scale_log2, -m_soft));
                }
            }
            float lw = (p_f[0] + p_f[1]) + (p_f[2] + p_f[3]);
            lw += __shfl_xor(lw, 16);
            lw += __shfl_xor(lw, 32);
            if (lane < 16) {
                lds_l[slot][wave_id][lane] = lw;
            }
            lds_P[slot][wave_id][lane] =
                pack_4floats_to_uint2_pos(p_f[0], p_f[1], p_f[2], p_f[3]);
        }

        __syncthreads();

        #pragma unroll
        for (int tw = 0; tw < 4; ++tw) {
            if (t_base + tw < t_end) {
                l_soft += lds_l[slot][tw][lane_row];

                *reinterpret_cast<uint2*>(&lds_kv[wave_id].v[v_t_sub][v_d_vec * 8]) =
                    make_uint2(v_reg[tw].x, v_reg[tw].y);
                *reinterpret_cast<uint2*>(&lds_kv[wave_id].v[v_t_sub][v_d_vec * 8 + 4]) =
                    make_uint2(v_reg[tw].z, v_reg[tw].w);

                const bf16x4 p_frag = uint2_to_bf16x4(lds_P[slot][tw][lane]);
                #pragma unroll
                for (int d_sub = 0; d_sub < 2; ++d_sub) {
                    union {
                        bf16x4 bf4;
                        uint16_t h[4];
                    } v_frag;
                    const int d_col = d_sub * 16 + lane_row;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        v_frag.h[i] = lds_kv[wave_id].v[lane_grp * 4 + i][d_col];
                    }
                    o_acc[d_sub] = mfma_16x16x16_bf16(v_frag.bf4, p_frag, o_acc[d_sub]);
                }
            }
        }
    }

    if constexpr (STATS) {
        if (wave_id == 0 && lane == 0) {
            atomic_add_i64(stats + 0, 0);
            atomic_add_i64(stats + 1, local_total);
        }
    }

    if (lane_row < G) {
        const int64_t h_q = static_cast<int64_t>(h_kv) * G + lane_row;
        if (num_splits == 1) {
            const float inv_l = (l_soft > 0.0f) ? (1.0f / l_soft) : 0.0f;
            const int64_t out_base = (static_cast<int64_t>(b) * Hq + h_q) * kDecodeHeadDim;
            #pragma unroll
            for (int d_sub = 0; d_sub < 2; ++d_sub) {
                const fp32x4 scaled = o_acc[d_sub] * inv_l;
                *reinterpret_cast<uint2*>(out + out_base + d_slice + d_sub * 16 + lane_grp * 4) =
                    pack_fp32x4_to_uint2(scaled);
            }
        } else {
            const int64_t bh_split = (static_cast<int64_t>(b) * Hq + h_q) * num_splits + split_id;
            const int64_t o_base = bh_split * kDecodeHeadDim;
            if constexpr (PF16) {
                const float inv_l = (l_soft > 0.0f) ? (1.0f / l_soft) : 0.0f;
                uint16_t* pO16 = reinterpret_cast<uint16_t*>(partial_O);
                #pragma unroll
                for (int d_sub = 0; d_sub < 2; ++d_sub) {
                    union {
                        _Float16 h[4];
                        uint2 u2;
                    } cv;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        cv.h[i] = static_cast<_Float16>(o_acc[d_sub][i] * inv_l);
                    }
                    *reinterpret_cast<uint2*>(pO16 + o_base + d_slice + d_sub * 16 + lane_grp * 4) =
                        cv.u2;
                }
            } else {
                #pragma unroll
                for (int d_sub = 0; d_sub < 2; ++d_sub) {
                    *reinterpret_cast<float4*>(partial_O + o_base + d_slice + d_sub * 16 +
                                               lane_grp * 4) =
                        make_float4(o_acc[d_sub][0], o_acc[d_sub][1], o_acc[d_sub][2],
                                    o_acc[d_sub][3]);
                }
            }
            if (wave_id == 0 && lane_grp == 0) {
                partial_m[bh_split] = m_soft;
                partial_l[bh_split] = l_soft;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Sparse Decode Kernel (software-pipelined: score batch n+1 while V(n) loads).
// ---------------------------------------------------------------------------
template <bool STATS, bool PF16, int OCC = 4>
__global__ __launch_bounds__(256, OCC) void blasst_decode_stage1_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    uint16_t* __restrict__ out,
    float* __restrict__ partial_O,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int64_t* __restrict__ stats,
    int Hq,
    int Hkv,
    int G,
    int max_pages,
    int num_splits,
    int launch_mode,
    float scale_log2,
    double threshold_a) {
    int split_id, h_kv, b;
    if (launch_mode == 1) {
        h_kv = static_cast<int>(blockIdx.x);
        b = static_cast<int>(blockIdx.y);
        split_id = (num_splits - 1) - static_cast<int>(blockIdx.z);
    } else if (launch_mode == 3) {
        h_kv = static_cast<int>(blockIdx.x);
        b = static_cast<int>(blockIdx.y);
        split_id = static_cast<int>(blockIdx.z);
    } else if (launch_mode == 4) {
        h_kv = static_cast<int>(blockIdx.x);
        split_id = (num_splits - 1) - static_cast<int>(blockIdx.y);
        b = static_cast<int>(blockIdx.z);
    } else if (launch_mode == 5) {
        h_kv = static_cast<int>(blockIdx.x);
        split_id = static_cast<int>(blockIdx.y);
        b = static_cast<int>(blockIdx.z);
    } else if (launch_mode == 2) {
        split_id = (num_splits - 1) - static_cast<int>(blockIdx.x);
        h_kv = static_cast<int>(blockIdx.y);
        b = static_cast<int>(blockIdx.z);
    } else {
        split_id = static_cast<int>(blockIdx.x);
        h_kv = static_cast<int>(blockIdx.y);
        b = static_cast<int>(blockIdx.z);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;

    const int seq_len = __builtin_amdgcn_readfirstlane(seq_lens[b]);
    const int T_b = (seq_len + 15) >> 4;
    const int tps = (T_b + num_splits - 1) / num_splits;
    const int t_start = split_id * tps;
    const int t_end = min(t_start + tps, T_b);
    const int t_full_limit = min(t_end, seq_len >> 4);

    if (t_start >= t_end) {
        if (num_splits > 1) {
            if (wave_id == 0 && lane < G) {
                const int64_t h_q = static_cast<int64_t>(h_kv) * G + lane;
                const int64_t idx = (static_cast<int64_t>(b) * Hq + h_q) * num_splits + split_id;
                partial_m[idx] = kNegInfF;
                partial_l[idx] = 0.0f;
            }
        } else if (lane_row < G) {
            const int64_t h_q = static_cast<int64_t>(h_kv) * G + lane_row;
            const int64_t out_base = (static_cast<int64_t>(b) * Hq + h_q) * kDecodeHeadDim;
            const int d_slice = wave_id * 32;
            const uint2 zero2 = make_uint2(0, 0);
            *reinterpret_cast<uint2*>(out + out_base + d_slice + lane_grp * 4) = zero2;
            *reinterpret_cast<uint2*>(out + out_base + d_slice + 16 + lane_grp * 4) = zero2;
        }
        return;
    }

    const bool seq_dense = (threshold_a <= 0.0) || (threshold_a >= static_cast<double>(seq_len));
    const float log2_lambda =
        seq_dense ? kNegInfF : static_cast<float>(log2(threshold_a / static_cast<double>(seq_len)));

    // Total LDS = 8192 + 4096 + 512 + 512 + 64 = 13376 B (4 WGs/CU on gfx90a; +4096 B for OCC=3)
    __shared__ DecodeWaveKv lds_kv[4];
    __shared__ uint2 lds_P[2][4][64];
    __shared__ float lds_mtile[2][4][16];
    __shared__ float lds_l[2][4][16];
    __shared__ float lds_seed[16];
    __shared__ DecodeOccPad<OCC> lds_occ_pad;
    if constexpr (OCC == 3) {
        if (tid == 0 && num_splits < 0) {
            lds_occ_pad.p[1023] = 0u;
        }
    }

    bf16x4 q_reg[8];
    if (lane_row < G) {
        const int64_t h_q = static_cast<int64_t>(h_kv) * G + lane_row;
        const uint16_t* q_ptr = q + (static_cast<int64_t>(b) * Hq + h_q) * kDecodeHeadDim;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint2 u = *reinterpret_cast<const uint2*>(q_ptr + c * 16 + lane_grp * 4);
            q_reg[c] = uint2_to_bf16x4(u);
        }
    } else {
        const uint2 zero2 = make_uint2(0, 0);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            q_reg[c] = uint2_to_bf16x4(zero2);
        }
    }

    fp32x4 o_acc[2] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float m_vote = kNegInfF;
    float m_soft = kNegInfF;
    float l_soft = 0.0f;
    int64_t local_skipped = 0;
    int64_t local_total = 0;

    const int k_t_sub = lane >> 4;
    const int k_d_vec = lane & 15;
    const int64_t bt_base = static_cast<int64_t>(b) * max_pages;

    // Seed running max from tile 0 (attention sinks) for split > 0
    if (num_splits > 1 && split_id > 0 && !seq_dense) {
        if (wave_id == 0) {
            uint4 k0_reg[4];
            const int p0_seed = load_page_scalar(block_tables, bt_base, 0);
            fp32x4 s0 = {0.0f, 0.0f, 0.0f, 0.0f};
            load_decode_k_tile_page(k_cache, p0_seed, Hkv, seq_len, h_kv, 0, k_t_sub, k_d_vec,
                                    k0_reg);
            decode_qk_wave_lds<true>(k0_reg, q_reg, lds_kv[0], k_t_sub, k_d_vec, lane_row,
                                     lane_grp, s0);
            float mt0_raw = kNegInfF;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k_abs = lane_grp * 4 + i;
                const float val = (k_abs < seq_len) ? s0[i] : kNegInfF;
                mt0_raw = fmaxf(mt0_raw, val);
            }
            mt0_raw = fmaxf(mt0_raw, __shfl_xor(mt0_raw, 16));
            mt0_raw = fmaxf(mt0_raw, __shfl_xor(mt0_raw, 32));
            if (lane < 16) {
                lds_seed[lane] = (mt0_raw == kNegInfF) ? kNegInfF : (mt0_raw * scale_log2);
            }
        }
        __syncthreads();

        m_vote = lds_seed[lane_row];
    }

    const int d_slice = wave_id * 32;
    const int v_t_sub = lane >> 2;
    const int v_d_vec = lane & 3;
    const int v_d_off = d_slice + v_d_vec * 8;

    uint4 k_reg[4];
    if (t_start + wave_id < t_end) {
        const int t0 = t_start + wave_id;
        const int p0 = load_page_scalar(block_tables, bt_base, t0 >> 2);
        if (t0 < t_full_limit) {
            load_decode_k_tile_full(k_cache, p0, Hkv, h_kv, t0, k_t_sub, k_d_vec, k_reg);
        } else {
            load_decode_k_tile_page(k_cache, p0, Hkv, seq_len, h_kv, t0, k_t_sub, k_d_vec, k_reg);
        }
    }

    auto qk_batch = [&](int tb, int mslot, fp32x4& s) __attribute__((always_inline)) {
        asm volatile("" ::: "memory");
        const int t_w = tb + wave_id;
        const bool tv = (t_w < t_end);
        const int tok_base = t_w * 16;
        s = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
        float mt_w = kNegInfF;
        if (tv) {
            decode_qk_half0<true>(k_reg, q_reg, lds_kv[wave_id], k_t_sub, k_d_vec, lane_row,
                                  lane_grp, s);
            decode_qk_half1_store<true>(k_reg, lds_kv[wave_id], k_t_sub, k_d_vec);
        }
        const int t_nxt = tb + 4 + wave_id;
        if (t_nxt < t_end) {
            const int k_page = load_page_scalar(block_tables, bt_base, t_nxt >> 2);
            if (t_nxt < t_full_limit) {
                load_decode_k_tile_full(k_cache, k_page, Hkv, h_kv, t_nxt, k_t_sub, k_d_vec, k_reg);
            } else {
                load_decode_k_tile_page(k_cache, k_page, Hkv, seq_len, h_kv, t_nxt, k_t_sub,
                                        k_d_vec, k_reg);
            }
        }
        if (tv) {
            decode_qk_half1_mfma<true>(q_reg, lds_kv[wave_id], lane_row, lane_grp, s);
            if (tok_base + 15 < seq_len) {
                float mt_raw = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
                mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 16));
                mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 32));
                mt_w = mt_raw * scale_log2;
            } else {
                float mt_raw = kNegInfF;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int k_abs = tok_base + lane_grp * 4 + i;
                    const float val = (k_abs < seq_len) ? s[i] : kNegInfF;
                    s[i] = val;
                    mt_raw = fmaxf(mt_raw, val);
                }
                mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 16));
                mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 32));
                mt_w = (mt_raw == kNegInfF) ? kNegInfF : (mt_raw * scale_log2);
            }
        }
        if (lane < 16) {
            lds_mtile[mslot][wave_id][lane] = mt_w;
        }
    };

    fp32x4 s_cur;
    qk_batch(t_start, 0, s_cur);
    __syncthreads();

    int iter = 0;
    int t_base = t_start;
    const int64_t tok_stride = static_cast<int64_t>(Hkv) * kDecodeHeadDim;
    const int64_t page_stride = static_cast<int64_t>(kDecodePageSize) * tok_stride;
    const uint16_t* k_head_base =
        k_cache + (static_cast<int64_t>(k_t_sub) * Hkv + h_kv) * kDecodeHeadDim + k_d_vec * 8;
    const uint16_t* v_head_base =
        v_cache + (static_cast<int64_t>(v_t_sub) * Hkv + h_kv) * kDecodeHeadDim + v_d_off;

    // Interior full-batch fast path: all tiles in n, n+1, n+2 are strictly < t_full_limit.
    for (; t_base + 12 <= t_full_limit; t_base += 4, ++iter) {
        const int slot = iter & 1;

        uint32_t keep_mask = 0;
        float m_new = m_soft;
        #pragma unroll
        for (int tw = 0; tw < 4; ++tw) {
            const float mt_tw = lds_mtile[slot][tw][lane_row];
            m_vote = fmaxf(m_vote, mt_tw);
            const bool head_skip =
                (!seq_dense) && ((lane_row >= G) || ((mt_tw - m_vote) < log2_lambda));
            const uint64_t bmask = __ballot(head_skip);
            const bool tile_skip = ((bmask & 0xFFFFULL) == 0xFFFFULL);
            if (!tile_skip) {
                keep_mask |= (1u << tw);
                m_new = fmaxf(m_new, mt_tw);
            }
        }
        if constexpr (STATS) {
            if (wave_id == 0 && lane == 0) {
                local_total += 4 * G;
                local_skipped += (4 - __popc(keep_mask)) * G;
            }
        }
        const uint32_t km = __builtin_amdgcn_readfirstlane(keep_mask);

        fp32x4 s_next = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
        decode_qk_half0<true>(k_reg, q_reg, lds_kv[wave_id], k_t_sub, k_d_vec, lane_row, lane_grp,
                              s_next);
        decode_qk_half1_store<true>(k_reg, lds_kv[wave_id], k_t_sub, k_d_vec);

        const int t_k = t_base + 8 + wave_id;
        const int k_page = load_page_scalar(block_tables, bt_base, t_k >> 2);

        uint4 v_reg[4];
        if (km != 0u) {
            const int p0_idx = t_base >> 2;
            const int p1_idx = (t_base + 3) >> 2;
            const int page0 = load_page_scalar(block_tables, bt_base, p0_idx);
            const uint16_t* v_p0 = v_head_base + static_cast<int64_t>(page0) * page_stride;
            if (p0_idx == p1_idx) {
                const int sub0 = (t_base & 3) * 16;
                #pragma unroll
                for (int tw = 0; tw < 4; ++tw) {
                    if ((km >> tw) & 1u) {
                        v_reg[tw] = *reinterpret_cast<const uint4*>(
                            v_p0 + static_cast<int64_t>(sub0 + tw * 16) * tok_stride);
                    }
                }
            } else {
                const int page1 = load_page_scalar(block_tables, bt_base, p1_idx);
                const uint16_t* v_p1 = v_head_base + static_cast<int64_t>(page1) * page_stride;
                #pragma unroll
                for (int tw = 0; tw < 4; ++tw) {
                    if ((km >> tw) & 1u) {
                        const int t_tw = t_base + tw;
                        const uint16_t* vp = ((t_tw >> 2) == p0_idx) ? v_p0 : v_p1;
                        v_reg[tw] = *reinterpret_cast<const uint4*>(
                            vp + static_cast<int64_t>((t_tw & 3) * 16) * tok_stride);
                    }
                }
            }
        }

        const uint16_t* k_ptr =
            k_head_base + static_cast<int64_t>(k_page) * page_stride +
            static_cast<int64_t>((t_k & 3) * 16) * tok_stride;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            k_reg[r] = *reinterpret_cast<const uint4*>(
                k_ptr + static_cast<int64_t>(r * 4) * tok_stride);
        }
        decode_qk_half1_mfma<true>(q_reg, lds_kv[wave_id], lane_row, lane_grp, s_next);
        {
            float mt_raw = fmaxf(fmaxf(s_next[0], s_next[1]), fmaxf(s_next[2], s_next[3]));
            mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 16));
            mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 32));
            if (lane < 16) {
                lds_mtile[slot ^ 1][wave_id][lane] = mt_raw * scale_log2;
            }
        }

        if (km != 0u) {
            if (__any(m_new > m_soft)) {
                const float alpha = (m_soft == kNegInfF) ? 0.0f : fast_exp2f(m_soft - m_new);
                l_soft *= alpha;
                o_acc[0] *= alpha;
                o_acc[1] *= alpha;
                m_soft = m_new;
            }
            if ((km >> wave_id) & 1u) {
                fp32x4 p_f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    p_f[i] = fast_exp2f(fmaf(s_cur[i], scale_log2, -m_soft));
                }
                float lw = (p_f[0] + p_f[1]) + (p_f[2] + p_f[3]);
                lw += __shfl_xor(lw, 16);
                lw += __shfl_xor(lw, 32);
                if (lane < 16) {
                    lds_l[slot][wave_id][lane] = lw;
                }
                lds_P[slot][wave_id][lane] =
                    pack_4floats_to_uint2_pos(p_f[0], p_f[1], p_f[2], p_f[3]);
            }
        }

        __syncthreads();

        if (km != 0u) {
            #pragma unroll
            for (int tw = 0; tw < 4; ++tw) {
                if ((km >> tw) & 1u) {
                    l_soft += lds_l[slot][tw][lane_row];

                    decode_pv_tile_lds(v_reg[tw], lds_P[slot][tw][lane], lds_kv[wave_id],
                                       v_t_sub, v_d_vec, lane_row, lane_grp, o_acc[0], o_acc[1]);
                }
            }
        }
        s_cur = s_next;
    }

    // Masked tail loop
    for (; t_base < t_end; t_base += 4, ++iter) {
        const int slot = iter & 1;
        const int tok_abs_base = (t_base + wave_id) * 16;

        uint32_t keep_mask = 0;
        float m_new = m_soft;
        #pragma unroll
        for (int tw = 0; tw < 4; ++tw) {
            if (t_base + tw >= t_end) {
                break;
            }
            const float mt_tw = lds_mtile[slot][tw][lane_row];
            m_vote = fmaxf(m_vote, mt_tw);
            const bool head_skip =
                (!seq_dense) && ((lane_row >= G) || ((mt_tw - m_vote) < log2_lambda));
            const uint64_t bmask = __ballot(head_skip);
            const bool tile_skip = ((bmask & 0xFFFFULL) == 0xFFFFULL);
            if constexpr (STATS) {
                if (wave_id == 0 && lane == 0) {
                    local_total += G;
                    if (tile_skip) {
                        local_skipped += G;
                    }
                }
            }
            if (!tile_skip) {
                keep_mask |= (1u << tw);
                m_new = fmaxf(m_new, mt_tw);
            }
        }
        const uint32_t km = __builtin_amdgcn_readfirstlane(keep_mask);

        fp32x4 s_next = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
        const int t_next_w = t_base + 4 + wave_id;
        const bool tv_next = (t_next_w < t_end);
        if (tv_next) {
            decode_qk_half0<true>(k_reg, q_reg, lds_kv[wave_id], k_t_sub, k_d_vec, lane_row,
                                  lane_grp, s_next);
            decode_qk_half1_store<true>(k_reg, lds_kv[wave_id], k_t_sub, k_d_vec);
        }

        uint4 v_reg[4];
        if (km != 0u) {
            const int p0_idx = t_base >> 2;
            const int p1_idx = min(t_base + 3, t_end - 1) >> 2;
            const int page0 = load_page_scalar(block_tables, bt_base, p0_idx);
            const int page1 =
                (p1_idx != p0_idx) ? load_page_scalar(block_tables, bt_base, p1_idx) : page0;
            #pragma unroll
            for (int tw = 0; tw < 4; ++tw) {
                if ((km >> tw) & 1u) {
                    const int t_tw = t_base + tw;
                    const int tok_abs = t_tw * 16 + v_t_sub;
                    if (tok_abs < seq_len) {
                        const int page_tw = ((t_tw >> 2) == p0_idx) ? page0 : page1;
                        const int tok_in_page_tw = (t_tw & 3) * 16 + v_t_sub;
                        const int64_t v_off =
                            ((static_cast<int64_t>(page_tw) * kDecodePageSize + tok_in_page_tw) *
                                 Hkv +
                             h_kv) *
                                kDecodeHeadDim +
                            v_d_off;
                        v_reg[tw] = *reinterpret_cast<const uint4*>(v_cache + v_off);
                    } else {
                        v_reg[tw] = make_uint4(0, 0, 0, 0);
                    }
                }
            }
        }

        const int tk2 = t_base + 8 + wave_id;
        if (tk2 < t_end) {
            const int kp2 = load_page_scalar(block_tables, bt_base, tk2 >> 2);
            if (tk2 < t_full_limit) {
                load_decode_k_tile_full(k_cache, kp2, Hkv, h_kv, tk2, k_t_sub, k_d_vec, k_reg);
            } else {
                load_decode_k_tile_page(k_cache, kp2, Hkv, seq_len, h_kv, tk2, k_t_sub, k_d_vec,
                                        k_reg);
            }
        }

        if (t_base + 4 < t_end) {
            float mt_w = kNegInfF;
            if (tv_next) {
                decode_qk_half1_mfma<true>(q_reg, lds_kv[wave_id], lane_row, lane_grp, s_next);
                const int tok_next_base = t_next_w * 16;
                if (tok_next_base + 15 < seq_len) {
                    float mt_raw =
                        fmaxf(fmaxf(s_next[0], s_next[1]), fmaxf(s_next[2], s_next[3]));
                    mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 16));
                    mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 32));
                    mt_w = mt_raw * scale_log2;
                } else {
                    float mt_raw = kNegInfF;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int k_abs = tok_next_base + lane_grp * 4 + i;
                        const float val = (k_abs < seq_len) ? s_next[i] : kNegInfF;
                        s_next[i] = val;
                        mt_raw = fmaxf(mt_raw, val);
                    }
                    mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 16));
                    mt_raw = fmaxf(mt_raw, __shfl_xor(mt_raw, 32));
                    mt_w = (mt_raw == kNegInfF) ? kNegInfF : (mt_raw * scale_log2);
                }
            }
            if (lane < 16) {
                lds_mtile[slot ^ 1][wave_id][lane] = mt_w;
            }
        }

        if (km != 0u) {
            if (__any(m_new > m_soft)) {
                const float alpha = (m_soft == kNegInfF) ? 0.0f : fast_exp2f(m_soft - m_new);
                l_soft *= alpha;
                o_acc[0] *= alpha;
                o_acc[1] *= alpha;
                m_soft = m_new;
            }

            if ((km >> wave_id) & 1u) {
                fp32x4 p_f;
                if (tok_abs_base + 15 < seq_len) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        p_f[i] = fast_exp2f(fmaf(s_cur[i], scale_log2, -m_soft));
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        p_f[i] = (s_cur[i] == kNegInfF)
                                     ? 0.0f
                                     : fast_exp2f(fmaf(s_cur[i], scale_log2, -m_soft));
                    }
                }
                float lw = (p_f[0] + p_f[1]) + (p_f[2] + p_f[3]);
                lw += __shfl_xor(lw, 16);
                lw += __shfl_xor(lw, 32);
                if (lane < 16) {
                    lds_l[slot][wave_id][lane] = lw;
                }
                lds_P[slot][wave_id][lane] =
                    pack_4floats_to_uint2_pos(p_f[0], p_f[1], p_f[2], p_f[3]);
            }
        }

        __syncthreads();

        if (km != 0u) {
            #pragma unroll
            for (int tw = 0; tw < 4; ++tw) {
                if ((km >> tw) & 1u) {
                    l_soft += lds_l[slot][tw][lane_row];

                    decode_pv_tile_lds(v_reg[tw], lds_P[slot][tw][lane], lds_kv[wave_id],
                                       v_t_sub, v_d_vec, lane_row, lane_grp, o_acc[0], o_acc[1]);
                }
            }
        }
        s_cur = s_next;
    }

    if constexpr (STATS) {
        if (wave_id == 0 && lane == 0) {
            atomic_add_i64(stats + 0, local_skipped);
            atomic_add_i64(stats + 1, local_total);
        }
    }

    if (lane_row < G) {
        const int64_t h_q = static_cast<int64_t>(h_kv) * G + lane_row;
        if (num_splits == 1) {
            const float inv_l = (l_soft > 0.0f) ? (1.0f / l_soft) : 0.0f;
            const int64_t out_base = (static_cast<int64_t>(b) * Hq + h_q) * kDecodeHeadDim;
            #pragma unroll
            for (int d_sub = 0; d_sub < 2; ++d_sub) {
                const fp32x4 scaled = o_acc[d_sub] * inv_l;
                *reinterpret_cast<uint2*>(out + out_base + d_slice + d_sub * 16 + lane_grp * 4) =
                    pack_fp32x4_to_uint2(scaled);
            }
        } else {
            const int64_t bh_split = (static_cast<int64_t>(b) * Hq + h_q) * num_splits + split_id;
            const int64_t o_base = bh_split * kDecodeHeadDim;
            if constexpr (PF16) {
                const float inv_l = (l_soft > 0.0f) ? (1.0f / l_soft) : 0.0f;
                uint16_t* pO16 = reinterpret_cast<uint16_t*>(partial_O);
                #pragma unroll
                for (int d_sub = 0; d_sub < 2; ++d_sub) {
                    union {
                        _Float16 h[4];
                        uint2 u2;
                    } cv;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        cv.h[i] = static_cast<_Float16>(o_acc[d_sub][i] * inv_l);
                    }
                    *reinterpret_cast<uint2*>(pO16 + o_base + d_slice + d_sub * 16 + lane_grp * 4) =
                        cv.u2;
                }
            } else {
                #pragma unroll
                for (int d_sub = 0; d_sub < 2; ++d_sub) {
                    *reinterpret_cast<float4*>(partial_O + o_base + d_slice + d_sub * 16 +
                                               lane_grp * 4) =
                        make_float4(o_acc[d_sub][0], o_acc[d_sub][1], o_acc[d_sub][2],
                                    o_acc[d_sub][3]);
                }
            }
            if (wave_id == 0 && lane_grp == 0) {
                partial_m[bh_split] = m_soft;
                partial_l[bh_split] = l_soft;
            }
        }
    }
}

template <bool PF16>
__global__ void blasst_decode_reduce_kernel(
    const float* __restrict__ partial_O,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    uint16_t* __restrict__ out,
    int num_splits) {
    const int bh = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x) * 2;
    const int64_t ml_base = static_cast<int64_t>(bh) * num_splits;

    if constexpr (PF16) {
        if (num_splits <= 64) {
            const int lane = static_cast<int>(threadIdx.x);
            const float my_l = (lane < num_splits) ? partial_l[ml_base + lane] : 0.0f;
            const bool my_valid = (my_l > 0.0f);
            const float my_m = my_valid ? partial_m[ml_base + lane] : kNegInfF;

            float m_global = my_m;
            m_global = fmaxf(m_global, __shfl_xor(m_global, 1));
            m_global = fmaxf(m_global, __shfl_xor(m_global, 2));
            m_global = fmaxf(m_global, __shfl_xor(m_global, 4));
            m_global = fmaxf(m_global, __shfl_xor(m_global, 8));
            m_global = fmaxf(m_global, __shfl_xor(m_global, 16));
            m_global = fmaxf(m_global, __shfl_xor(m_global, 32));

            float l_acc = 0.0f;
            float o_acc0 = 0.0f;
            float o_acc1 = 0.0f;

            if (m_global != kNegInfF) {
                const float my_a = my_valid ? fast_exp2f(my_m - m_global) : 0.0f;
                const float my_w = my_l * my_a;
                l_acc = my_w;
                l_acc += __shfl_xor(l_acc, 1);
                l_acc += __shfl_xor(l_acc, 2);
                l_acc += __shfl_xor(l_acc, 4);
                l_acc += __shfl_xor(l_acc, 8);
                l_acc += __shfl_xor(l_acc, 16);
                l_acc += __shfl_xor(l_acc, 32);

                const uint16_t* pO16 = reinterpret_cast<const uint16_t*>(partial_O) + d;
                auto acc_one = [&](uint32_t u, float w) {
                    union {
                        uint32_t u;
                        _Float16 h[2];
                    } cv;
                    cv.u = u;
                    o_acc0 = fmaf(static_cast<float>(cv.h[0]), w, o_acc0);
                    o_acc1 = fmaf(static_cast<float>(cv.h[1]), w, o_acc1);
                };
                uint64_t active_mask = __ballot(my_valid);
                while (active_mask != 0ULL) {
                    int s[8];
                    uint32_t u[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (active_mask != 0ULL) {
                            s[k] = __ffsll(static_cast<unsigned long long>(active_mask)) - 1;
                            active_mask &= active_mask - 1ULL;
                            u[k] = *reinterpret_cast<const uint32_t*>(
                                pO16 + (ml_base + s[k]) * kDecodeHeadDim);
                        } else {
                            s[k] = -1;
                            u[k] = 0;
                        }
                    }
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (s[k] >= 0) {
                            acc_one(u[k], __shfl(my_w, s[k]));
                        }
                    }
                }
            }

            const float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
            const uint32_t packed =
                static_cast<uint32_t>(float_to_bf16_rne(o_acc0 * inv_l)) |
                (static_cast<uint32_t>(float_to_bf16_rne(o_acc1 * inv_l)) << 16);
            *reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(bh) * kDecodeHeadDim + d) =
                packed;
            return;
        }
    }

    float m_global = kNegInfF;
    for (int s = 0; s < num_splits; ++s) {
        if (partial_l[ml_base + s] > 0.0f) {
            m_global = fmaxf(m_global, partial_m[ml_base + s]);
        }
    }

    float l_acc = 0.0f;
    float o_acc0 = 0.0f;
    float o_acc1 = 0.0f;

    if (m_global != kNegInfF) {
        for (int s = 0; s < num_splits; ++s) {
            const float ls = partial_l[ml_base + s];
            if (ls <= 0.0f) {
                continue;
            }
            const float a = fast_exp2f(partial_m[ml_base + s] - m_global);
            l_acc = fmaf(ls, a, l_acc);
            if constexpr (PF16) {
                union {
                    uint32_t u;
                    _Float16 h[2];
                } cv;
                cv.u = *reinterpret_cast<const uint32_t*>(
                    reinterpret_cast<const uint16_t*>(partial_O) +
                    (ml_base + s) * kDecodeHeadDim + d);
                const float w = ls * a;
                o_acc0 = fmaf(static_cast<float>(cv.h[0]), w, o_acc0);
                o_acc1 = fmaf(static_cast<float>(cv.h[1]), w, o_acc1);
            } else {
                const float2 os =
                    *reinterpret_cast<const float2*>(partial_O + (ml_base + s) * kDecodeHeadDim + d);
                o_acc0 = fmaf(os.x, a, o_acc0);
                o_acc1 = fmaf(os.y, a, o_acc1);
            }
        }
    }

    const float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    const uint32_t packed =
        static_cast<uint32_t>(float_to_bf16_rne(o_acc0 * inv_l)) |
        (static_cast<uint32_t>(float_to_bf16_rne(o_acc1 * inv_l)) << 16);
    *reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(bh) * kDecodeHeadDim + d) = packed;
}

}  // namespace blasst
