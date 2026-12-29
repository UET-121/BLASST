// Final Project: Sparse Attention with BLASST -- STARTER CODE
//
// This file is the libtorch twin of baselines/torch_blasst.py. It is correct and
// exactly as fast as the official PyTorch baseline: it computes every tile and
// then masks the skipped ones.
//
// YOUR JOB: replace the bodies of blasst_decode() and blasst_prefill() with HIP
// kernels that really skip work. Rules:
//   * Only edit files in csrc/. setup.py compiles every csrc/*.cpp, so you may add
//     more .cpp files and headers (#include them). Keep exactly one PYBIND11_MODULE.
//   * No 3rd-party kernels or libraries (AITER, CK, rocBLAS, torch ops ...).
//     torch::empty / torch::empty_like / torch::zeros are the only torch calls allowed.
//   * blasst_config() must describe what your kernels actually do. The grader
//     emulates exactly that configuration (see blasst_ref.py for the semantics).
//   * If `stats` is given, add (#skipped row-tiles, #total row-tiles) into it.
//     It is None in timed runs: keep the counting off the hot path.

#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

#include "blasst_common.cuh"
#include "decode_kernel.cuh"
#include "prefill_kernel.cuh"

using torch::Tensor;

// ---------------------------------------------------------------------------
// Configuration: what granularity your kernels skip at. Keep it in sync!
// ---------------------------------------------------------------------------
static constexpr int64_t kDecodeBc = 16;
static constexpr bool kDecodeGroupHeads = true;
static constexpr bool kDecodeSeedFirstTile = true;
static constexpr int64_t kPrefillBr = 128;
static constexpr int64_t kPrefillVoteRows = 32;

static int64_t prefill_bc(int64_t L) {
    return (L >= 8192) ? 32 : 64;
}

// Decode & Prefill defaults:
//   PF16 = true (proven in exp_v23)
//   LAUNCH = -1 (auto: (Hkv >= 8) ? 5 : ((ns >= 16) ? 4 : 2), proven in exp_v55)
static constexpr bool kDecodePf16Default = true;
static constexpr int kDecodeLaunchDefault = -1;

// MI250 GCD (gfx90a) architectural parameters for generalized launch policies
static constexpr int64_t kNumCUs = 104;
static constexpr int64_t kDecodeWgsPerCu = 4;                    // vgpr~116-122, lds~13.3 KB -> 4 WGs/CU
static constexpr int64_t kDecodeCap = kNumCUs * kDecodeWgsPerCu; // 416
static constexpr int64_t kDecodeSparseOcc3Cap = kNumCUs * 3;     // 312 (3 WGs/CU)
static constexpr int64_t kDecodeSparseMaxTokensPerSplit = 2560;  // bound sparse straggler tail

// Experiment hooks (NOT used by the grader unless the env var is set):
//   BLASST_DECODE_NS=<n>            force num_splits for decode
//   BLASST_DECODE_DENSE_NS=<n>      override num_splits specifically for dense decode
//   BLASST_DECODE_NS_SCALE=<k>      multiply the heuristic num_splits by k (capped at T/16)
//   BLASST_DECODE_PF16=0|1          use fp16 normalized partials (default 1)
//   BLASST_DECODE_LAUNCH=-1|0..5   sparse decode grid ordering (-1 = auto: (Hkv>=8)?5:((ns>=16)?4:2))
//   BLASST_DECODE_S1_OCC=-1|3|4     stage1 target WGs/CU (-1 = auto: (B*Hkv*ns>416)?3:4)
//   BLASST_PREFILL_GRID_HKV=-1|0|1  h_kv-outer prefill grid (-1 = auto: G>=8 && num_q_blocks>=128)
//   BLASST_PREFILL_Q_CHUNK=-1|0|k   2D chunked swizzle (-1 = auto: 3 for sparse G<8 && Hkv>=8 && nqb>=64)
static int64_t env_int(const char* name, int64_t dflt) {
    const char* s = std::getenv(name);
    if (s == nullptr || *s == '\0') return dflt;
    return static_cast<int64_t>(std::strtoll(s, nullptr, 10));
}

static int64_t decode_num_splits_heur(int64_t B, int64_t Hq, int64_t Hkv, int64_t L, bool for_dense);

static int64_t decode_num_splits(int64_t B, int64_t Hq, int64_t Hkv, int64_t L,
                                 bool for_dense = false) {
    const int64_t env_ns = env_int("BLASST_DECODE_NS", 0);
    const int64_t forced = for_dense ? env_int("BLASST_DECODE_DENSE_NS", env_ns) : env_ns;
    if (forced > 0) return forced;
    int64_t ns = decode_num_splits_heur(B, Hq, Hkv, L, for_dense);
    const int64_t scale = env_int("BLASST_DECODE_NS_SCALE", 1);
    if (scale > 1 && ns > 1) {
        const int64_t T = ((L + 63) / 64) * (64 / kDecodeBc);
        ns = std::max<int64_t>(1, std::min<int64_t>(ns * scale, T / 16));
    }
    return ns;
}

static int64_t decode_num_splits_heur(int64_t B, int64_t Hq, int64_t Hkv, int64_t L,
                                      bool for_dense) {
    const int64_t num_pages = (L + 63) / 64;
    const int64_t T = num_pages * (64 / kDecodeBc);
    const int64_t base_wgs = B * Hkv;
    if (base_wgs <= 0 || T <= 16) return 1;
    const int64_t max_ns = std::min<int64_t>(64, std::max<int64_t>(1, T / 32));

    int64_t min_ns = 1;
    if (!for_dense) {
        const int64_t max_tok =
            (Hq / Hkv <= 4) ? ((L >= 32768) ? 1280 : 1664) : kDecodeSparseMaxTokensPerSplit;
        min_ns = std::min<int64_t>(max_ns, (L + max_tok - 1) / max_tok);
    } else if (Hq / Hkv <= 4 && L >= 32768) {
        min_ns = std::min<int64_t>(max_ns, (L + 1279) / 1280);
    }
    const int64_t cap =
        (!for_dense && base_wgs * min_ns > kDecodeCap) ? kDecodeSparseOcc3Cap : kDecodeCap;

    int64_t best_ns = min_ns;
    double best_score = -1.0;
    for (int64_t ns = min_ns; ns <= max_ns; ++ns) {
        const int64_t wgs = base_wgs * ns;
        const int64_t rounds = (wgs + cap - 1) / cap;
        const double eff = static_cast<double>(wgs) / static_cast<double>(rounds * cap);
        const double overhead =
            1.0 +
            (3.0 * static_cast<double>(Hq / Hkv) * static_cast<double>(ns - 1)) /
                static_cast<double>(std::max<int64_t>(L, 1)) +
            0.0015 * static_cast<double>(ns - 1);
        const double score = eff / overhead;
        if (score > best_score + 1e-9) {
            best_score = score;
            best_ns = ns;
        }
    }
    return best_ns;
}

py::dict blasst_config(int64_t B, int64_t Hq, int64_t Hkv, int64_t L) {
    py::dict dec, pre, cfg;
    dec["Bc"] = kDecodeBc;
    dec["group_heads"] = kDecodeGroupHeads;
    dec["num_splits"] = decode_num_splits(B, Hq, Hkv, L, /*for_dense=*/false);
    dec["seed_first_tile"] = kDecodeSeedFirstTile;
    pre["Br"] = kPrefillBr;
    pre["Bc"] = prefill_bc(L);
    pre["vote_rows"] = kPrefillVoteRows;
    cfg["decode"] = dec;
    cfg["prefill"] = pre;
    return cfg;
}

// ---------------------------------------------------------------------------
// Decode: q [B, Hq, D], k/v_cache [num_pages, page, Hkv, D], block_tables [B, max_pages]
// ---------------------------------------------------------------------------
template <bool IS_DENSE, bool STATS, bool PF16>
static void launch_decode(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    const Tensor& block_tables,
    const Tensor& seq_lens,
    Tensor& out,
    int64_t B,
    int64_t Hq,
    int64_t Hkv,
    int64_t G,
    int64_t max_pages,
    int64_t ns,
    int launch_mode,
    int s1_occ,
    float scale_log2,
    double threshold_scale_factor,
    int64_t* stats_ptr,
    hipStream_t stream) {
    float* partial_O_ptr = nullptr;
    float* partial_m_ptr = nullptr;
    float* partial_l_ptr = nullptr;
    Tensor partial_O, partial_m, partial_l;
    if (ns > 1) {
        auto fopts = q.options().dtype(torch::kFloat);
        auto oopts = q.options().dtype(PF16 ? torch::kHalf : torch::kFloat);
        partial_O = torch::empty({B, Hq, ns, blasst::kDecodeHeadDim}, oopts);
        partial_m = torch::empty({B, Hq, ns}, fopts);
        partial_l = torch::empty({B, Hq, ns}, fopts);
        partial_O_ptr = reinterpret_cast<float*>(partial_O.data_ptr());
        partial_m_ptr = partial_m.data_ptr<float>();
        partial_l_ptr = partial_l.data_ptr<float>();
    }

    const dim3 block(blasst::kDecodeThreads);

    if constexpr (IS_DENSE) {
        const dim3 grid(static_cast<unsigned int>(Hkv),
                        static_cast<unsigned int>(ns),
                        static_cast<unsigned int>(B));
        blasst::blasst_decode_dense_v23_kernel<STATS, PF16>
            <<<grid, block, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(q.data_ptr()),
                reinterpret_cast<const uint16_t*>(k_cache.data_ptr()),
                reinterpret_cast<const uint16_t*>(v_cache.data_ptr()),
                block_tables.data_ptr<int32_t>(),
                seq_lens.data_ptr<int32_t>(),
                reinterpret_cast<uint16_t*>(out.data_ptr()),
                partial_O_ptr,
                partial_m_ptr,
                partial_l_ptr,
                stats_ptr,
                static_cast<int>(Hq),
                static_cast<int>(Hkv),
                static_cast<int>(G),
                static_cast<int>(max_pages),
                static_cast<int>(ns),
                scale_log2);
    } else {
        const dim3 grid = (launch_mode == 1 || launch_mode == 3)
                              ? dim3(static_cast<unsigned int>(Hkv),
                                     static_cast<unsigned int>(B),
                                     static_cast<unsigned int>(ns))
                              : (launch_mode == 4 || launch_mode == 5)
                                    ? dim3(static_cast<unsigned int>(Hkv),
                                           static_cast<unsigned int>(ns),
                                           static_cast<unsigned int>(B))
                                    : dim3(static_cast<unsigned int>(ns),
                                           static_cast<unsigned int>(Hkv),
                                           static_cast<unsigned int>(B));
        if constexpr (PF16) {
            if (s1_occ == 3) {
                blasst::blasst_decode_stage1_kernel<STATS, true, 3>
                    <<<grid, block, 0, stream>>>(
                        reinterpret_cast<const uint16_t*>(q.data_ptr()),
                        reinterpret_cast<const uint16_t*>(k_cache.data_ptr()),
                        reinterpret_cast<const uint16_t*>(v_cache.data_ptr()),
                        block_tables.data_ptr<int32_t>(),
                        seq_lens.data_ptr<int32_t>(),
                        reinterpret_cast<uint16_t*>(out.data_ptr()),
                        partial_O_ptr,
                        partial_m_ptr,
                        partial_l_ptr,
                        stats_ptr,
                        static_cast<int>(Hq),
                        static_cast<int>(Hkv),
                        static_cast<int>(G),
                        static_cast<int>(max_pages),
                        static_cast<int>(ns),
                        launch_mode,
                        scale_log2,
                        threshold_scale_factor);
            } else {
                blasst::blasst_decode_stage1_kernel<STATS, true, 4>
                    <<<grid, block, 0, stream>>>(
                        reinterpret_cast<const uint16_t*>(q.data_ptr()),
                        reinterpret_cast<const uint16_t*>(k_cache.data_ptr()),
                        reinterpret_cast<const uint16_t*>(v_cache.data_ptr()),
                        block_tables.data_ptr<int32_t>(),
                        seq_lens.data_ptr<int32_t>(),
                        reinterpret_cast<uint16_t*>(out.data_ptr()),
                        partial_O_ptr,
                        partial_m_ptr,
                        partial_l_ptr,
                        stats_ptr,
                        static_cast<int>(Hq),
                        static_cast<int>(Hkv),
                        static_cast<int>(G),
                        static_cast<int>(max_pages),
                        static_cast<int>(ns),
                        launch_mode,
                        scale_log2,
                        threshold_scale_factor);
            }
        } else {
            blasst::blasst_decode_stage1_kernel<STATS, false, 4>
                <<<grid, block, 0, stream>>>(
                    reinterpret_cast<const uint16_t*>(q.data_ptr()),
                    reinterpret_cast<const uint16_t*>(k_cache.data_ptr()),
                    reinterpret_cast<const uint16_t*>(v_cache.data_ptr()),
                    block_tables.data_ptr<int32_t>(),
                    seq_lens.data_ptr<int32_t>(),
                    reinterpret_cast<uint16_t*>(out.data_ptr()),
                    partial_O_ptr,
                    partial_m_ptr,
                    partial_l_ptr,
                    stats_ptr,
                    static_cast<int>(Hq),
                    static_cast<int>(Hkv),
                    static_cast<int>(G),
                    static_cast<int>(max_pages),
                    static_cast<int>(ns),
                    launch_mode,
                    scale_log2,
                    threshold_scale_factor);
        }
    }

    if (ns > 1) {
        const dim3 r_grid(static_cast<unsigned int>(B * Hq));
        const dim3 r_block(blasst::kDecodeHeadDim / 2);
        blasst::blasst_decode_reduce_kernel<PF16><<<r_grid, r_block, 0, stream>>>(
            partial_O_ptr,
            partial_m_ptr,
            partial_l_ptr,
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            static_cast<int>(ns));
    }
}

Tensor blasst_decode(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
                     const Tensor& block_tables, const Tensor& seq_lens, double scale,
                     double threshold_scale_factor, c10::optional<Tensor> stats) {
    TORCH_CHECK(q.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda() &&
                    block_tables.is_cuda() && seq_lens.is_cuda(),
                "blasst_decode expects GPU tensors");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 &&
                    k_cache.scalar_type() == torch::kBFloat16 &&
                    v_cache.scalar_type() == torch::kBFloat16,
                "blasst_decode expects BF16 q/k_cache/v_cache");
    TORCH_CHECK(block_tables.scalar_type() == torch::kInt32 &&
                    seq_lens.scalar_type() == torch::kInt32,
                "blasst_decode expects int32 block_tables and seq_lens");
    TORCH_CHECK(q.is_contiguous() && k_cache.is_contiguous() && v_cache.is_contiguous() &&
                    block_tables.is_contiguous() && seq_lens.is_contiguous(),
                "blasst_decode expects contiguous tensors");

    const int64_t B = q.size(0), Hq = q.size(1), D = q.size(2);
    const int64_t P = k_cache.size(1), Hkv = k_cache.size(2), G = Hq / Hkv;
    const int64_t max_pages = block_tables.size(1);
    const int64_t Lmax = max_pages * P;
    TORCH_CHECK(D == blasst::kDecodeHeadDim, "blasst_decode requires D == 128");
    TORCH_CHECK(P == blasst::kDecodePageSize, "blasst_decode requires page_size == 64");
    TORCH_CHECK(Hq % Hkv == 0 && G >= 1 && G <= 16, "blasst_decode requires 1 <= Hq/Hkv <= 16");

    const bool is_dense = (threshold_scale_factor == 0.0);
    const int64_t ns = decode_num_splits(B, Hq, Hkv, Lmax, /*for_dense=*/is_dense);
    Tensor out = torch::empty_like(q);

    int64_t* stats_ptr = nullptr;
    if (stats.has_value()) {
        TORCH_CHECK(stats->is_cuda() && stats->scalar_type() == torch::kInt64 &&
                        stats->is_contiguous() && stats->numel() == 2,
                    "stats must be contiguous int64[2] on GPU");
        stats_ptr = stats->data_ptr<int64_t>();
    }

    const float scale_log2 = static_cast<float>(scale * static_cast<double>(blasst::kLog2E));
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    const bool pf16 = env_int("BLASST_DECODE_PF16", kDecodePf16Default ? 1 : 0) != 0;
    const int s1_occ_env = static_cast<int>(env_int("BLASST_DECODE_S1_OCC", -1));
    const int s1_occ = (s1_occ_env > 0) ? s1_occ_env : ((B * Hkv * ns > kDecodeCap) ? 3 : 4);
    const int launch_env = static_cast<int>(env_int("BLASST_DECODE_LAUNCH", kDecodeLaunchDefault));
    const int launch_mode =
        (launch_env >= 0) ? launch_env : ((Hkv >= 8) ? 5 : ((ns >= 16) ? 4 : 2));

#define BLASST_LAUNCH_DECODE(DENSE, ST, P16)                                                \
    launch_decode<DENSE, ST, P16>(q, k_cache, v_cache, block_tables, seq_lens, out,         \
                                  B, Hq, Hkv, G, max_pages, ns, launch_mode, s1_occ,        \
                                  scale_log2, threshold_scale_factor,                       \
                                  ST ? stats_ptr : nullptr, stream)
#define BLASST_LAUNCH_DECODE_OPT(DENSE, ST) \
    if (pf16) {                             \
        BLASST_LAUNCH_DECODE(DENSE, ST, true);  \
    } else {                                \
        BLASST_LAUNCH_DECODE(DENSE, ST, false); \
    }

    if (is_dense) {
        if (stats.has_value()) {
            BLASST_LAUNCH_DECODE_OPT(true, true);
        } else {
            BLASST_LAUNCH_DECODE_OPT(true, false);
        }
    } else {
        if (stats.has_value()) {
            BLASST_LAUNCH_DECODE_OPT(false, true);
        } else {
            BLASST_LAUNCH_DECODE_OPT(false, false);
        }
    }
#undef BLASST_LAUNCH_DECODE_OPT
#undef BLASST_LAUNCH_DECODE

    return out;
}

// ---------------------------------------------------------------------------
// Prefill (causal, contiguous): q [B, L, Hq, D], k/v [B, L, Hkv, D]
// ---------------------------------------------------------------------------
template <bool IS_DENSE, bool STATS, bool BC32 = true>
static void launch_prefill(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int64_t B,
    int64_t L,
    int64_t Hq,
    int64_t Hkv,
    int64_t G,
    int64_t num_q_blocks,
    int64_t q_chunk,
    float scale_log2,
    float log2_lambda,
    bool grid_hkv,
    int64_t* stats_ptr,
    hipStream_t stream) {
    const int64_t eff_q_chunk =
        (q_chunk > 0 && Hkv > 1) ? std::min<int64_t>(q_chunk, num_q_blocks) : 0;
    const dim3 grid =
        (eff_q_chunk > 0)
            ? dim3(static_cast<unsigned int>(G * eff_q_chunk),
                   static_cast<unsigned int>(Hkv),
                   static_cast<unsigned int>(B * ((num_q_blocks + eff_q_chunk - 1) / eff_q_chunk)))
            : ((grid_hkv && Hkv > 1)
                   ? dim3(static_cast<unsigned int>(G),
                          static_cast<unsigned int>(num_q_blocks),
                          static_cast<unsigned int>(B * Hkv))
                   : dim3(static_cast<unsigned int>(Hq),
                          static_cast<unsigned int>(num_q_blocks),
                          static_cast<unsigned int>(B)));
    const dim3 block(blasst::kPrefillThreads);

    blasst::blasst_prefill_kernel<IS_DENSE, STATS, BC32><<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(q.data_ptr()),
        reinterpret_cast<const uint16_t*>(k.data_ptr()),
        reinterpret_cast<const uint16_t*>(v.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        stats_ptr,
        static_cast<int>(L),
        static_cast<int>(Hq),
        static_cast<int>(Hkv),
        static_cast<int>(G),
        static_cast<int>(num_q_blocks),
        static_cast<int>(eff_q_chunk),
        scale_log2,
        log2_lambda);
}

Tensor blasst_prefill(const Tensor& q, const Tensor& k, const Tensor& v, double scale,
                      double threshold_scale_factor, c10::optional<Tensor> stats) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(),
                "blasst_prefill expects GPU tensors");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 &&
                    k.scalar_type() == torch::kBFloat16 &&
                    v.scalar_type() == torch::kBFloat16,
                "blasst_prefill expects BF16 q/k/v");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "blasst_prefill expects contiguous tensors");

    const int64_t B = q.size(0), L = q.size(1), Hq = q.size(2), D = q.size(3);
    const int64_t Hkv = k.size(2), G = Hq / Hkv;
    TORCH_CHECK(D == blasst::kPrefillHeadDim, "blasst_prefill requires D == 128");
    TORCH_CHECK(Hq % Hkv == 0 && G >= 1, "blasst_prefill requires Hq divisible by Hkv");

    Tensor out = torch::empty_like(q);
    if (L <= 0) {
        return out;
    }

    int64_t* stats_ptr = nullptr;
    if (stats.has_value()) {
        TORCH_CHECK(stats->is_cuda() && stats->scalar_type() == torch::kInt64 &&
                        stats->is_contiguous() && stats->numel() == 2,
                    "stats must be contiguous int64[2] on GPU");
        stats_ptr = stats->data_ptr<int64_t>();
    }

    const int64_t num_q_blocks = (L + kPrefillBr - 1) / kPrefillBr;
    const bool is_dense =
        (threshold_scale_factor <= 0.0) || (threshold_scale_factor >= static_cast<double>(L));
    const float scale_log2 = static_cast<float>(scale * static_cast<double>(blasst::kLog2E));
    const float log2_lambda =
        is_dense
            ? blasst::kNegInfF
            : static_cast<float>(std::log2(threshold_scale_factor / static_cast<double>(L)));
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    const int grid_hkv_env = static_cast<int>(env_int("BLASST_PREFILL_GRID_HKV", -1));
    const bool grid_hkv =
        (grid_hkv_env < 0) ? (G >= 8 && num_q_blocks >= 128) : (grid_hkv_env != 0);
    const int64_t q_chunk_env = env_int("BLASST_PREFILL_Q_CHUNK", -1);
    const int64_t q_chunk =
        (q_chunk_env >= 0) ? q_chunk_env
                           : ((!is_dense && G < 8 && Hkv >= 8 && num_q_blocks >= 64) ? 3 : 0);
    const bool use_bc32 = (prefill_bc(L) == 32);

#define BLASST_LAUNCH_PREFILL(DENSE, ST, BC)                                    \
    launch_prefill<DENSE, ST, BC>(q, k, v, out, B, L, Hq, Hkv, G, num_q_blocks, \
                                  q_chunk, scale_log2, log2_lambda, grid_hkv,   \
                                  ST ? stats_ptr : nullptr, stream)

    if (is_dense) {
        if (stats.has_value()) {
            if (use_bc32) {
                BLASST_LAUNCH_PREFILL(true, true, true);
            } else {
                BLASST_LAUNCH_PREFILL(true, true, false);
            }
        } else {
            if (use_bc32) {
                BLASST_LAUNCH_PREFILL(true, false, true);
            } else {
                BLASST_LAUNCH_PREFILL(true, false, false);
            }
        }
    } else {
        if (stats.has_value()) {
            if (use_bc32) {
                BLASST_LAUNCH_PREFILL(false, true, true);
            } else {
                BLASST_LAUNCH_PREFILL(false, true, false);
            }
        } else {
            if (use_bc32) {
                BLASST_LAUNCH_PREFILL(false, false, true);
            } else {
                BLASST_LAUNCH_PREFILL(false, false, false);
            }
        }
    }
#undef BLASST_LAUNCH_PREFILL

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode", &blasst_decode, "BLASST decode over paged KV",
          py::arg("q"), py::arg("k_cache"), py::arg("v_cache"), py::arg("block_tables"),
          py::arg("seq_lens"), py::arg("scale"), py::arg("threshold_scale_factor"),
          py::arg("stats") = py::none());
    m.def("prefill", &blasst_prefill, "BLASST causal prefill",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("scale"),
          py::arg("threshold_scale_factor"), py::arg("stats") = py::none());
    m.def("config", &blasst_config, "Skip granularity of this implementation",
          py::arg("B"), py::arg("Hq"), py::arg("Hkv"), py::arg("L"));
}
