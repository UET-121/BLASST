# Phân tích kiến trúc & tối ưu hóa cụm kernel BLASST trên 1 GCD AMD MI250 (`gfx90a`)

Tài liệu này diễn giải kiến trúc phần cứng – phần mềm của cụm kernel trong thư mục `csrc/` và cách cụm kernel tận dụng kiến thức từ các bài giảng PDF (Lecture 0 → Lecture 11) để tối ưu hóa trên **1 GCD của AMD Instinct MI250 (`gfx90a`)**.

---

## 1. Đặc tả phần cứng mục tiêu: 1 GCD AMD MI250 (CDNA2 / `gfx90a`)

Từ [Lecture 3_ Basic GPU Architecture.pdf](Lecture%203_%20Basic%20GPU%20Architecture.pdf) (slides 25–27), [GETP_Lecture6_CUDA_Memory.pdf](GETP_Lecture6_CUDA_Memory.pdf) (slides 3–9) và [Lecture 11_ GPU Advanced Topics.pdf](Lecture%2011_%20GPU%20Advanced%20Topics.pdf) (slides 3–7), một card MI250 gồm 2 GCD (208 CU, 128 GB HBM2e, 3.2 TB/s). Khi chạy trên **1 GCD** (tương đương 1 MI210):

- **Tài nguyên tính toán:** **104 Compute Units (CUs)** (`kNumCUs = 104` tại [csrc/blasst.cpp](csrc/blasst.cpp#L53)), mỗi CU có **4 × 16-wide SIMD** (64 Stream Processors) và **4 Matrix Core Units (MFMA)** → tổng 416 Matrix Cores, đạt đỉnh **181.0 TFLOPS BF16/FP16** (1024 FLOPs/cycle/CU).
- **Mô hình thực thi SIMT:** Đơn vị thực thi lock-step là **Wavefront = 64 lanes** (gấp đôi Warp 32 của NVIDIA), không có independent thread scheduling.
- **Tập thanh ghi phân tách:** **VGPRs** (vector, riêng từng lane), **SGPRs** (scalar, dùng chung toàn wavefront trên Scalar Unit), và **AGPRs** (accumulator cho MFMA).
- **Phân cấp bộ nhớ & NUMA:**
  - **LDS (Local Data Share):** **64 KB/CU** tách biệt hoàn toàn với Vector L1 cache, chia thành **32 banks × 4 bytes** (phục vụ 32 lanes/cycle → 1 wavefront 64 lanes chạy trong 2 pass 32-lane).
  - **L1/L2 & HBM2e:** Vector L1 + Scalar L1 theo CU, L2 cache dùng chung toàn GCD, **64 GB HBM2e** cục bộ (~1.6 TB/s), kích thước cache line **64 B**. Chạy trọn trong 1 GCD giúp đảm bảo **NUMA locality** (tránh giao tiếp chậm qua Infinity Fabric/XGMI sang GCD còn lại).

---

## 2. Kiến trúc tổng thể của cụm kernel BLASST (`csrc/`)

Cụm kernel được thiết kế theo mô hình **Host (CPU/PyTorch C++ extension) – Device (HIP kernels)** không phụ thuộc thư viện ngoài (`rocBLAS`, `CK`, `AITER`), gồm 4 file:
- [csrc/blasst.cpp](csrc/blasst.cpp): Host dispatcher, mô hình heuristic chọn cấu hình launch, cấp phát tensor trung gian/output và binding `PYBIND11_MODULE`.
- [csrc/blasst_common.cuh](csrc/blasst_common.cuh): Các nguyên thủy mức phần cứng (MFMA intrinsics, `v_exp_f32`, `v_perm_b32`, chuyển vị 4×2 BF16, ép kiểu FP32↔BF16).
- [csrc/decode_kernel.cuh](csrc/decode_kernel.cuh): Cụm kernel giải mã **Paged KV Attention** theo kiến trúc **2-stage Split-KV**.
- [csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh): Kernel **Causal FlashAttention + BLASST** một tầng.

### 2.1. Kiến trúc cụm Decode (Memory-bound — Paged KV, GQA `1 ≤ G ≤ 16`, `D = 128`, `page = 64`, `Bc = 16`)

Vì pha Decode chỉ có 1 query token cho mỗi chuỗi (cường độ tính toán thấp, nghẽn băng thông HBM), hệ thống sử dụng kiến trúc **Split-KV 2 tầng** để khai thác đủ 104 CU trên GCD:

1. **Stage 1 — Sparse Decode ([blasst_decode_stage1_kernel](csrc/decode_kernel.cuh#L570-L1138)):**
   - **Work-group (WG):** `256 threads = 4 wavefronts` (`__launch_bounds__(256, OCC)` với `OCC ∈ {3, 4}`). Mỗi WG xử lý 1 cặp `(b, h_kv, split_id)` và **gộp toàn bộ `G ≤ 16` query heads** cùng dùng chung 1 `h_kv` (`kDecodeGroupHeads = true`) để tải K/V một lần duy nhất.
   - **Attention Sink Seeding (`kDecodeSeedFirstTile = true`):** Tại [csrc/decode_kernel.cuh](csrc/decode_kernel.cuh#L695-L720), với `split_id > 0`, wave 0 tính trước $Q \cdot K^T$ của tile 0 (vùng attention sink) để khởi tạo ngưỡng `m_vote`, giúp các split phía sau loại bỏ (skip) mạnh các tile yếu ngay từ vòng đầu.
   - **Phân công 4 wavefront theo 2 pha trong mỗi batch 4 tiles (`4 × 16 = 64 tokens = 1 page`):**
     - *Pha QK & Voting:* 4 wavefront mỗi wave phụ trách **1 tile K (16 token)**, dùng `mfma_16x16x16_bf16` tính ma trận điểm $16 \times 16$ (`G` heads × 16 keys), rút gọn max trên wavefront bằng `__shfl_xor(..., 16/32)` rồi ghi vào `lds_mtile`. Cả nhóm `G` head biểu quyết đồng thời bằng `__ballot(head_skip)` trên 16 lane đầu (`0xFFFFULL`); một tile chỉ bị bỏ qua khi **tất cả** các head trong nhóm đều dưới ngưỡng $\log_2 \lambda$.
     - *Pha Softmax & PV (chỉ chạy cho tile không bị skip theo `keep_mask`):* 4 wavefront chuyển sang chia chiều `D = 128` thành **4 lát `d_slice = wave_id * 32`** (mỗi wave tích lũy `o_acc[0..1]` tương ứng $2 \times 16$ cột qua `mfma_16x16x16_bf16`). Các tile bị skip hoàn toàn **không tải `v_cache` từ HBM** và bỏ qua cả `exp2` lẫn $P \cdot V$.
   - **Software Pipelining:** Ở vòng lặp chính không biên ([csrc/decode_kernel.cuh](csrc/decode_kernel.cuh#L799-L921)), GPU chồng lấn việc **tính $Q \cdot K^T$ của batch `n+1`** và **nạp trước $K$ của batch `n+2`** ngay trong lúc **nạp $V$ của batch `n`**.
2. **Stage 1 — Dense Decode ([blasst_decode_dense_v23_kernel](csrc/decode_kernel.cuh#L272-L565)):**
   - Nhánh chuyên biệt khi `threshold_scale_factor == 0.0`, loại bỏ hoàn toàn logic voting/skipping và tối ưu vòng tải V thành các burst 256 B đồng nhịp từ HBM.
3. **Stage 2 — Reduction ([blasst_decode_reduce_kernel](csrc/decode_kernel.cuh#L1140-L1270)):**
   - Chạy khi `num_splits > 1`. Mỗi WG có đúng **64 threads = 1 wavefront** cho mỗi `(b, h_q)`, mỗi lane giữ 2 chiều `d` (`64 × 2 = 128`).
   - Toàn bộ quá trình tìm `m_global` và cộng dồn `l_acc` thực hiện trong thanh ghi qua 6 bước `__shfl_xor` (1, 2, 4, 8, 16, 32), lọc các split hợp lệ bằng `__ballot` + `__ffsll`, đọc theo lô 8 split (`u[8]`) để ẩn độ trễ HBM, rồi xuất `out` BF16. Đặc biệt, tensor trung gian `partial_O` được lưu dạng **FP16 đã chuẩn hóa (`PF16 = true`)** nhằm giảm 50% dung lượng ghi/đọc HBM giữa hai stage.

### 2.2. Kiến trúc cụm Prefill (Compute-bound — Causal Contiguous, `D = 128`, `Br = 128`, `Bc = 32/64`)

Tại [blasst_prefill_kernel](csrc/prefill_kernel.cuh#L881-L1297):
- **Work-group:** `256 threads = 4 wavefronts`, `__launch_bounds__(256, 2)` (2 WGs/CU).
- **Phân hoạch 2D:**
  - Mỗi WG xử lý **1 khối `Br = 128` hàng Query**, chia đều cho 4 wavefront → **mỗi wavefront sở hữu 32 hàng Q** (`q_reg[16]` = 32×128 BF16 nằm cố định trên thanh ghi, `o_acc[4]` = 32×128 FP32 nằm cố định trên AGPR/VGPR).
  - Cả 4 wavefront hợp tác tải chung từng khối **64 token K và V** vào 2 vùng LDS tách biệt (`PrefillSmem`: `k[64][16]` = 16 KB + `v[128][8]` = 16 KB = **đúng 32 KB/WG**).
  - Dùng **`mfma_32x32x8_bf16`** (khớp chính xác 32 hàng/wavefront), chia khối 64 cột thành 2 sub-tile 32 cột. Khi `L >= 8192` (`BC32 = true`), mỗi wavefront tự biểu quyết độc lập ở độ mịn `vote_rows = 32, Bc = 32` (`skip0`, `skip1` qua `__ballot(...) == ~0ULL`) để bỏ qua Softmax và $P \cdot V$.
- **Tách 2 pha (Phase 1 Full-Causal vs. Phase 2 Diagonal/Tail):** Các khối `j < j_full` nằm hoàn toàn dưới đường chéo causal ([csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L940)) chạy trên fast-path không có nhánh kiểm tra biên/mask, dùng **2-barrier double-overlapped pipeline** (nạp *speculative* $V[j]$ và chuyển vị $V^T$ vào `smem.v` trong lúc tính $Q \cdot K^T[j]$; nạp $K[j+1]$ ngay trong vòng $Q \cdot K^T$ hoặc $P \cdot V$), đồng thời hợp nhất Softmax + PV trong [fused_softmax_pv_bc32](csrc/prefill_kernel.cuh#L757-L879).

---

## 3. Cách cụm kernel tận dụng kiến thức từ các file Lecture PDF để tối ưu hóa

### 3.1. Phân tích Roofline, đặc tính Prefill vs. Decode & Định luật Amdahl
> *Nguồn:* [Lecture 0_ Course Introduction.pdf](Lecture%200_%20Course%20Introduction.pdf) (slides 17, 20, 26–29), [Lecture 4_ CUDA Basics.pdf](Lecture%204_%20CUDA%20Basics.pdf) (slides 20–21).

- **Thiết kế khác biệt theo Roofline (Memory-bound vs. Compute-bound):**
  - Như slide 20 của Lecture 0 chỉ ra, **Decode là memory-bound** (chủ yếu di chuyển KV cache) còn **Prefill là compute-bound** (nhân ma trận mật độ cao). Do đó, cụm kernel không dùng một thiết kế chung:
    - *Decode* tập trung nâng **Arithmetic Intensity** và cắt giảm lượng byte qua HBM: gộp `G` query heads dùng chung 1 lần đọc K/V, nhảy qua hoàn toàn lệnh tải `v_cache` cho các tile bị skip, dùng `PF16` cho `partial_O` (giảm một nửa traffic HBM).
    - *Prefill* tập trung chạm **Compute Roof (181 TFLOPS MFMA)**: sử dụng tile lớn `128×64` + `mfma_32x32x8_bf16`, ẩn hoàn toàn độ trễ tải HBM/LDS phía sau MFMA, và loại bỏ nút cổ chai VALU của Softmax bằng `v_exp_f32` cùng thủ thuật `Shifted-Trunc` ([csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L10-L14)).
- **Ứng dụng Định luật Amdahl (tập trung vào nút cổ chai còn lại):**
  - Khi BLASST loại bỏ phần lớn phép tính $P \cdot V$ và tải $V$, các phần **không thể skip** ($Q \cdot K^T$, tải $K$, straggler tails, và phép cộng gộp split) trở thành giới hạn tốc độ chính. Cụm kernel xử lý trực tiếp từng điểm nghẽn này:
    - Tối ưu cực đại $Q \cdot K^T$ (0 bank-conflict, vote thẳng trong không gian raw logit bằng `thr_raw = log2_lambda / scale_log2` tại [csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L1082) để bỏ phép nhân `scale_log2` khi vote).
    - Chống **straggler (đuôi chậm)** trong Causal Prefill bằng cách **đảo ngược thứ tự lập lịch `q_block = (num_q_blocks - 1) - blockIdx.y`** ([csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L917-L922)) để các block dài nhất ở cuối chuỗi được cấp phát lên 104 CU trước; còn trong Sparse Decode giới hạn số token tối đa mỗi split (`kDecodeSparseMaxTokensPerSplit = 2560`, hoặc `1280/1664` khi `G ≤ 4` tại [csrc/blasst.cpp](csrc/blasst.cpp#L57-L105)).

### 3.2. Kiến trúc CDNA2, Wavefront-64 & MFMA Compiler Intrinsics
> *Nguồn:* [Lecture 3_ Basic GPU Architecture.pdf](Lecture%203_%20Basic%20GPU%20Architecture.pdf) (slides 18, 25–27), [Lecture 11_ GPU Advanced Topics.pdf](Lecture%2011_%20GPU%20Advanced%20Topics.pdf) (slides 3–9).

- **Tận dụng Matrix Core qua LLVM Intrinsics:** Thay vì viết assembly thuần hay dùng phép nhân scalar trên ALU (chỉ đạt ~22.6 TFLOPS FP32), cả hai kernel gọi thẳng compiler intrinsics của `hip-clang`/LLVM tại [csrc/blasst_common.cuh](csrc/blasst_common.cuh#L19-L25):
  - `__builtin_amdgcn_mfma_f32_16x16x16bf16_1k` (32 cycles, 1024 FLOPs/cycle/CU) cho Decode: kích thước $16 \times 16 \times 16$ khớp tự nhiên với tối đa `G = 16` query heads và `Bc = 16` token/tile.
  - `__builtin_amdgcn_mfma_f32_32x32x8bf16_1k` (64 cycles, 1024 FLOPs/cycle/CU) cho Prefill: kích thước $32 \times 32 \times 8$ khớp `vote_rows = 32`, tăng tỷ lệ tái sử dụng dữ liệu trong thanh ghi và giảm một nửa băng thông đọc LDS trên mỗi FLOP so với dạng $16 \times 16$.
- **Lập trình gốc theo Wavefront-64 (không giả định Warp-32):**
  - Tách chỉ số theo `wave_id = tid >> 6`, `lane = tid & 63`.
  - Dùng `__ballot(...)` trả về mặt nạ 64-bit (`uint64_t`, so sánh với `~0ULL` ở Prefill và `0xFFFFULL` ở Decode) và dùng `__shfl_xor(..., 32)` làm bước giảm cuối cùng của wavefront 64 lanes.

### 3.3. Phân cấp bộ nhớ, Scalar Unit (SGPR) & Kiểm soát Register Spilling
> *Nguồn:* [GETP_Lecture6_CUDA_Memory.pdf](GETP_Lecture6_CUDA_Memory.pdf) (slides 3–7, 20).

- **Giữ dữ liệu nóng ở tầng cao nhất (Registers):** Trong suốt vòng lặp qua hàng trăm/ngàn tile K/V, các biến nóng nhất (`q_reg`, `o_acc`, `s_acc`, `m_soft`, `l_soft`, `m_vote`) được giữ 100% trong VGPR/AGPR (độ trễ ~1 cycle) thay vì đưa ra LDS hay HBM.
- **Khai thác Scalar Unit (SGPR) đặc thù của AMD:** Khác với NVIDIA chỉ có vector unit, CDNA2 có Scalar Unit tính giá trị đồng nhất đúng **1 lần cho cả 64 lanes**. Cụm Decode khai thác triệt để bằng `__builtin_amdgcn_readfirstlane` cho `wave_id`, `seq_len`, `keep_mask` và tra cứu bảng trang trong [load_page_scalar](csrc/decode_kernel.cuh#L19-L23) kết hợp `__ldg` (đường đọc read-only cache — Lecture 6 slide 4), giúp giảm áp lực VGPR và tránh 64 lane tính lặp địa chỉ trang.
- **Chống Register Spilling (xuống Scratch DRAM):** Dùng `__launch_bounds__(256, OCC)` ([csrc/decode_kernel.cuh](csrc/decode_kernel.cuh#L273), [csrc/decode_kernel.cuh](csrc/decode_kernel.cuh#L571), [csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L882)) — đúng khuyến nghị của Lecture 6 slide 5 & 20 trên HIP — đồng thời giữ bộ đệm tạm `vu[4]` trong Prefill ở mức tối thiểu 16 VGPRs ([csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L371)) để không bao giờ tràn thanh ghi sang off-chip scratch memory.

### 3.4. Tối ưu LDS 64 KB & Triệt tiêu Bank Conflicts (32 banks × 4 bytes)
> *Nguồn:* [GETP_Lecture6_CUDA_Memory.pdf](GETP_Lecture6_CUDA_Memory.pdf) (slides 9–12).

- **Đóng gói vừa khít 64 KB LDS/CU (tách biệt L1 trên AMD):**
  - *Decode:* Dùng `union DecodeWaveKv` ([csrc/decode_kernel.cuh](csrc/decode_kernel.cuh#L11-L17)) để dùng chung vùng LDS cho cả pha K và pha V. Tổng LDS là **13,312 B** (dense) / **13,376 B** (sparse) → vừa khít **4 WGs/CU** ($4 \times 13.38\text{ KB} \approx 53.5\text{ KB} < 64\text{ KB}$).
  - *Prefill:* `PrefillSmem` gồm `k[64][16]` (16 KB) + `v[128][8]` (16 KB) = **đúng 32 KB/WG** → vừa khít **2 WGs/CU** ($2 \times 32\text{ KB} = 64\text{ KB}$).
- **Kỹ thuật 0-Bank-Conflict (ZBC) cho từng pass 32-lane:**
  - *XOR Swizzling:*
    - Trong [decode_qk_half0](csrc/decode_kernel.cuh#L104-L128) và [decode_qk_half1_mfma](csrc/decode_kernel.cuh#L188-L194): XOR chỉ số cột theo hàng (`k_d_vec ^ k_t_sub`, `col4 ^ 4`, đảo cặp `uint2` cho `r >= 2`) và đọc bằng `base_u2 ^ (c << 2)` → loại bỏ hoàn toàn bank conflict ở cả lệnh ghi và đọc.
    - Trong [decode_pv_tile_lds](csrc/decode_kernel.cuh#L231-L249): XOR swizzle `v_d_vec ^ ((v_t_sub & 4) >> 1)` khi ghi `v4` và `((d_sub ^ g_odd) << 3) | col32_lo` khi đọc `v32`.
    - Trong [store_k_to_lds](csrc/prefill_kernel.cuh#L62-L69) và [store_vt_to_lds](csrc/prefill_kernel.cuh#L86-L99): ngoài XOR theo hàng (`kv_col16 ^ (row & 7)`), `store_vt_to_lds` còn đảo bit `v_half = (c4_perm & 1) ^ (kv_d0 >> 6)` để lanes `0..7` và `8..15` ghi vào 2 nửa 16-bank bù nhau → **0 bank conflicts trên `ds_write_b64` lẫn `ds_read_b128`**.
  - *Padding cổ điển:* Trong nhánh dense v23 (`DecodeWaveKv::v[16][36]` tại [csrc/decode_kernel.cuh](csrc/decode_kernel.cuh#L16)), đệm chiều cột từ 32 lên 36 phần tử `uint16_t` (+8 bytes = lệch 2 banks giữa các hàng) để đọc theo cột không bị dồn vào cùng 1 bank.

### 3.5. Global Memory Coalescing, Alignment 64 B & Vectorized Access
> *Nguồn:* [GETP_Lecture6_CUDA_Memory.pdf](GETP_Lecture6_CUDA_Memory.pdf) (slides 14–15), [Lecture 11_ GPU Advanced Topics.pdf](Lecture%2011_%20GPU%20Advanced%20Topics.pdf) (slide 12).

- Vì `D = 128` BF16 tương ứng **256 bytes/token/head** (bội số chẵn đúng 4 lần cache line 64 B của CDNA2), mọi truy cập HBM đều được căn chỉnh tự nhiên và vector hóa ở độ rộng tối đa **`uint4` (16 B = 8 BF16)** hoặc **`uint2` (8 B = 4 BF16)**:
  - *Decode K load* ([load_decode_k_tile_full](csrc/decode_kernel.cuh#L25-L46)): 16 lane kề nhau (`d_vec = lane & 15`) tải liền mạch `16 × 16 B = 256 B` của cùng 1 token → coalescing 100%, không lãng phí bất kỳ byte nào trong cache line 64 B.
  - *Prefill Q/K/V load* ([load_kv_tile_full](csrc/prefill_kernel.cuh#L28-L40), [csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L954-L958)): 16 thread liên tiếp (`kv_col16 = tid & 15`) tải trọn vẹn 1 hàng 256 B trong 1 lần coalesced access.
  - *Decode Reduce* ([blasst_decode_reduce_kernel](csrc/decode_kernel.cuh#L1200-L1221)): 64 lane liên tiếp đọc trọn 256 B (`64 × uint32_t`) của 1 hàng FP16 `partial_O` và ghi trọn 256 B `out` BF16.

### 3.6. Mô hình thực thi SIMT: Lock-step, Giảm Branch Divergence, Occupancy & Cache Contention
> *Nguồn:* [Lecture 5_ CUDA Execution Model.pdf](Lecture%205_%20CUDA%20Execution%20Model.pdf) (slides 9–15), [Lecture 11_ GPU Advanced Topics.pdf](Lecture%2011_%20GPU%20Advanced%20Topics.pdf) (slides 10–15).

- **Tránh Branch Divergence bằng đường đi tách biệt & Uniform Branching:**
  - Tách riêng **vòng lặp nội bộ không biên (fast path)** khỏi **vòng lặp đuôi có mask** ở cả Decode (`t_base + 12 <= t_full_limit` tại [csrc/decode_kernel.cuh](csrc/decode_kernel.cuh#L799)) và Prefill (`j < j_full` tại [csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L1004), [csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L1083)), loại bỏ điều kiện `if (tok < seq_len)` và `if (k <= q_row)` khỏi phần lớn thời gian chạy.
  - Dùng `__ballot(...)` kết hợp `__builtin_amdgcn_readfirstlane` để nhánh skip (`if (km != 0u)`, `if (keep_bits != 0u)`) và nhánh rescale (`if (__any(m_new > m_soft))`) đều là **nhánh đồng nhất toàn wavefront** → không gây phân kỳ (serialization) trong wavefront.
- **Khai thác Lock-step Execution của AMD Wavefront:** Vì 64 lanes trong 1 wavefront chạy lock-step tuyệt đối (Lecture 5 slide 14, Lecture 6 slide 13), trong Decode mỗi wavefront dùng vùng `lds_kv[wave_id]` riêng nên **không cần `__syncthreads()`** giữa bước ghi và đọc LDS nội bộ wave (chỉ cần compiler barrier `asm volatile("" ::: "memory")`).
- **Nghịch lý Occupancy vs. Cache Contention (Lecture 5 slide 15 & Lecture 11 slides 11, 13):**
  - *"Occupancy cao hơn không phải lúc nào cũng nhanh hơn vì gây tranh chấp cache (cache contention)."*
  - Cụm kernel áp dụng trực tiếp định lý này tại **2 chỗ then chốt**:
    1. **Điều chỉnh Occupancy động `OCC = 3` trong Sparse Decode:** Khi tổng số WG vượt sức chứa 4 WGs/CU (`B * Hkv * ns > 416` tại [csrc/blasst.cpp](csrc/blasst.cpp#L338)), host tự động chuyển sang bản `OCC = 3` dùng `DecodeOccPad<3>` (+4096 B LDS tại [csrc/decode_kernel.cuh](csrc/decode_kernel.cuh#L258-L265)) để chủ động giới hạn còn **3 WGs/CU** (312 slots). Việc này giảm áp lực tranh chấp L1/L2 cache cho KV cache và cấp thêm VGPR cho mỗi wavefront.
    2. **2D Grid Swizzling tăng L2 Hit Rate:** Trong Prefill ([csrc/blasst.cpp](csrc/blasst.cpp#L397-L408), [csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L897-L923)), hai chế độ `grid_hkv` và `q_chunk = 3` gom các WG có chung `h_kv` và các `q_block` gần nhau vào cùng thời điểm thực thi trên 104 CU để tái sử dụng K/V ngay trong L2 cache của GCD, thay vì để các head khác nhau đẩy KV cache ra khỏi L2. Tương tự, Decode chọn `launch_mode` (0..5) theo `Hkv` và `ns` ([csrc/blasst.cpp](csrc/blasst.cpp#L340-L341)).
- **Đánh đổi Work-group Size (5 yếu tố ở Lecture 11 slides 10–15):**
  - Chọn `256 threads/WG` (4 wavefronts) là điểm cân bằng tối ưu: đủ nhỏ để giữ chi phí `__syncthreads()` thấp và cân bằng tải tốt giữa các WG, nhưng đủ lớn để đạt coalescing 256 B hoàn hảo và chia sẻ hiệu quả khối K/V trong LDS.
  - Ở `blasst_decode_reduce_kernel`, dùng đúng `64 threads` (1 wavefront) để tối thiểu hóa số bước reduction (6 bước shuffle, không cần LDS/barrier — Lecture 11 slide 14).
  - Trong `decode_num_splits_heur` ([csrc/blasst.cpp](csrc/blasst.cpp#L90-L127)), hàm mục tiêu `score = eff / overhead` cân bằng trực tiếp giữa **tăng số WG để tận dụng 104 CU & cân bằng tải** với **overhead khi chia quá nhiều WG** (Lecture 11 slide 15).

### 3.7. Pipelining, ILP, Speculative Execution & Kernel-level Prefetching
> *Nguồn:* [Lecture 1+2_ Basic Computer Architecture.pdf](Lecture%201+2_%20Basic%20Computer%20Architecture.pdf) (slides 23–34), [Lecture 8_ Unified Memory and Prefetching.pdf](Lecture%208_%20Unified%20Memory%20and%20Prefetching.pdf) (slides 7–12).

- **Tránh Unified Memory page-fault overhead:** Kiểm tra nghiêm ngặt `is_cuda()` để đảm bảo tensor nằm sẵn trên HBM, tránh hoàn toàn chi phí di chuyển trang theo yêu cầu (Lecture 8 slides 7–8).
- **Kernel-level Prefetching hai tầng (Register + Shared Memory — Lecture 8 slides 11–12):**
  - *Register Prefetching:* Nạp sẵn `k_reg[4]` của vòng kế tiếp vào thanh ghi trong khi Matrix Core đang nhân tile hiện tại ([csrc/decode_kernel.cuh](csrc/decode_kernel.cuh#L750-L759), [csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L601-L603)), và tải trước thanh ghi `ku0, ku1` / `vu[0..3]` từ LDS ngay trước lượt MFMA kế tiếp ([csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L152-L169), [csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L396-L406)).
  - *Shared-Memory Double Buffering:* Dùng ping-pong buffer `lds_P[2]`, `lds_mtile[2]`, `lds_l[2]` theo `slot = iter & 1` trong Decode, và tách riêng `smem.k` / `smem.v` trong Prefill để ghi trước dữ liệu của bước sau mà không phá dữ liệu bước đang tính.
- **Phá Data/Structural Hazards & Tăng ILP:**
  - Xoay vòng 4 accumulator độc lập `o_acc[0..3]` trong Prefill để phá chuỗi phụ thuộc RAW của MFMA.
  - Trong [fused_softmax_pv_bc32](csrc/prefill_kernel.cuh#L833-L845), xen kẽ từng lệnh `mfma_32x32x8_bf16` (chạy trên Matrix Core) với các lệnh `fast_exp2f` (chạy trên VALU/SFU) cho nửa sau `nxt_p0/nxt_p1` để khai thác song song giữa hai đơn vị phần cứng khác nhau.
- **Speculative Execution (mức phần mềm):** Trong Sparse Prefill ([csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L16-L18), [csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L598-L600)), kernel nạp và chuyển vị trước $V[j]$ vào LDS song song với $Q \cdot K^T[j]$ trước khi biết kết quả vote, giúp ẩn độ trễ HBM của $V$ hoàn toàn khi tile được giữ lại.
- **Loop Permutation & Data Layout:** Chuyển vị $V \to V^T$ bằng lệnh byte-permute phần cứng ngay lúc lưu vào LDS ([store_vt_to_lds](csrc/prefill_kernel.cuh#L86-L99)) để lúc tính $P \cdot V$, các lane đọc theo mẫu liên tục/không xung đột thay vì stride lớn.

### 3.8. Tối ưu hóa trình biên dịch (LLVM / `hip-clang`)
> *Nguồn:* [Lecture 1+2_ Basic Computer Architecture.pdf](Lecture%201+2_%20Basic%20Computer%20Architecture.pdf) (slides 30–32), [Lecture 9_ Compilers.pdf](Lecture%209_%20Compilers.pdf) (slides 6–13).

- **Gỡ bỏ 2 Optimization Blockers kinh điển (Lecture 9 slides 6–7, 12):**
  1. *Memory Aliasing:* Toàn bộ tham số con trỏ đầu vào/ra đều gắn **`__restrict__`**, đảm bảo với LLVM các vùng nhớ không chồng lấn để cho phép lập lịch lại lệnh tải và giữ giá trị trên thanh ghi.
  2. *Function Call Overhead:* Mọi hàm con đều gắn **`__device__ __forceinline__`** (và lambda `qk_batch` gắn `__attribute__((always_inline))`) giúp triệt tiêu lời gọi hàm và tối ưu xuyên suốt toàn thân vòng lặp.
- **Eliminating Unneeded Memory References & Code Motion (Lecture 9 slides 9–12):** Giống bước chuyển `combine3 → combine4`, mọi biến cộng dồn (`o_acc`, `l_soft`, `m_soft`, `local_total`, `local_skipped`) chỉ cập nhật trên thanh ghi rồi ghi ra HBM đúng 1 lần ở epilogue; các biểu thức bất biến vòng lặp (`tok_stride`, `page_stride`, `k_head_base`, `v_head_base`, `kv_stride`, `thr_raw`) đều được đưa ra ngoài vòng `for`.
- **Loop Unrolling (`#pragma unroll`) & Template Specialization:** Toàn bộ vòng lặp kích thước hằng (`4`, `8`, `16`) được bung vòng để giảm nhánh điều khiển và giúp compiler ánh xạ mảng cục bộ (`q_reg[16]`, `k_reg[4]`, `o_acc[4]`) thành thanh ghi thuần túy; đồng thời dùng `template <bool IS_DENSE, bool STATS, ...>` + `if constexpr` để loại bỏ dead-code (như đếm `stats`) ngay lúc biên dịch, tránh phình code size / áp lực instruction cache (nhược điểm được cảnh báo ở Lecture 9 slide 13).
- **Điều khiển trực tiếp backend LLVM (Instruction Scheduling & Intrinsics):**
  - `__builtin_amdgcn_sched_group_barrier(0x0100, 1, 0)` (DS read) và `0x0008` (MFMA) tại [csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L156-L169), [csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L401-L406), [csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L859-L861) ép trình lập lịch lệnh xen kẽ đều đặn 1 lệnh đọc LDS với 1 lệnh MFMA.
  - `__builtin_amdgcn_s_setprio(1/0)` ([csrc/prefill_kernel.cuh](csrc/prefill_kernel.cuh#L1086-L1111)) tăng độ ưu tiên cấp phát lệnh cho wavefront đang ở vùng MFMA trọng yếu.
  - `asm("v_exp_f32 %0, %1" ...)` và `__builtin_amdgcn_perm` ([csrc/blasst_common.cuh](csrc/blasst_common.cuh#L27-L31), [csrc/blasst_common.cuh](csrc/blasst_common.cuh#L58-L112)) ánh xạ trực tiếp xuống 1 lệnh phần cứng duy nhất cho `exp2`, chuyển vị 4×2 BF16 và đóng gói FP32→BF16.

### 3.9. Đồng bộ hóa, Atomics & Bất đồng bộ qua HIP Stream
> *Nguồn:* [Lecture 4_ CUDA Basics.pdf](Lecture%204_%20CUDA%20Basics.pdf) (slides 14–15), [GETP_Lecture6_CUDA_Memory.pdf](GETP_Lecture6_CUDA_Memory.pdf) (slide 13), [Lecture 7_ CUDA Streams.pdf](Lecture%207_%20CUDA%20Streams.pdf) (slides 3–6).

- **Giảm thiểu `__syncthreads()` (`s_barrier`):** Prefill chỉ tốn **2 barrier/vòng lặp** (nhờ 2 buffer `smem.k` và `smem.v` tách biệt); Decode chỉ đồng bộ ở ranh giới batch 4 tiles.
- **Tránh hoàn toàn BF16/FP16 Atomics:** Lecture 6 slide 13 nhấn mạnh trên MI200+, `atomicAdd` cho FP16/BF16 không được hỗ trợ phần cứng (chậm do phải mô phỏng CAS). Do đó, cụm Decode dùng hẳn tầng `blasst_decode_reduce_kernel` để gộp các split thay vì dùng atomic ghi đè vào `out`. Lệnh `atomic_add_i64` ([csrc/blasst_common.cuh](csrc/blasst_common.cuh#L114-L116)) chỉ xuất hiện ở nhánh `STATS = true` (tắt trong timed runs) và chỉ gọi 1 lần mỗi WG/wavefront ở cuối kernel.
- **Thực thi bất đồng bộ theo FIFO Stream:** Cả `blasst_decode` và `blasst_prefill` lấy stream hiện tại của PyTorch qua `c10::hip::getCurrentHIPStream().stream()` ([csrc/blasst.cpp](csrc/blasst.cpp#L335), [csrc/blasst.cpp](csrc/blasst.cpp#L464)). Nhờ tính chất FIFO trong cùng 1 stream (Lecture 7 slide 5), chuỗi `stage1 → reduce` thực thi đúng thứ tự trên GPU mà **không cần `hipDeviceSynchronize()`**, cho phép CPU tiếp tục công việc bất đồng bộ.

### 3.10. GPU Software Stack: Custom Operator, Mixed Precision, Workspace & Heuristic Selection
> *Nguồn:* [Lecture 10_ GPU Software Stack.pdf](Lecture%2010_%20GPU%20Software%20Stack.pdf) (slides 5–6, 14, 18–19, 27–28, 40–41).

- **Vị trí trong ngăn xếp phần mềm ROCm/PyTorch:** Thay vì gọi các thư viện đóng gói (`rocBLAS`, `MIOpen`, `AITER`), cụm kernel tự đóng vai trò một **fused AI operator** ở tầng HIP/ROCm kết nối lên PyTorch qua `torch/extension.h` + `pybind11`.
- **Mixed-Precision Matrix Core:** Lưu trữ/nhân ma trận ở **BF16 (16-bit)** nhưng tích lũy và tính Softmax ở **FP32 (32-bit)** (tương tự cơ chế FP16 input / FP32 computeType ở Lecture 10 slide 28). Riêng Prefill bổ sung hiệu chỉnh `kTruncShiftScale / kTruncShiftLog2` để khử sai số hệ thống khi cắt đuôi FP32→BF16 bằng 1 lệnh `v_perm_b32`.
- **Workspace & Heuristic Selection:** Tương tự mô hình workspace của `cuDNN` (slide 41) và chọn thuật toán theo mô hình heuristic `cudnnGet*` (slide 40), [csrc/blasst.cpp](csrc/blasst.cpp#L76-L127) cấp phát workspace `partial_O/m/l` khi `ns > 1` và dùng các hàm heuristic tính nhanh trên CPU (`decode_num_splits_heur`, `prefill_bc`, `launch_mode`, `s1_occ`, `grid_hkv`, `q_chunk`) để thích ứng động theo `(B, Hq, Hkv, L)` trên 1 GCD MI250.

---

## 4. Bảng tổng hợp ánh xạ Bài giảng → Tối ưu trong `csrc/`

| Bài giảng (PDF) | Kiến thức cốt lõi | Cách áp dụng cụ thể trong cụm kernel `csrc/` |
| :--- | :--- | :--- |
| [Lecture 0](Lecture%200_%20Course%20Introduction.pdf) & [Lecture 4](Lecture%204_%20CUDA%20Basics.pdf) | Roofline (Memory vs. Compute bound), Prefill/Decode, Amdahl's Law | Tách kiến trúc Decode (GQA group heads, `PF16`, skip tải V) vs. Prefill (tối đa MFMA); đảo `q_block` và giới hạn token/split để xử lý straggler; tối ưu đường QK không skip được. |
| [Lecture 1+2](Lecture%201+2_%20Basic%20Computer%20Architecture.pdf) | Pipelining, Data/Structural Hazards, ILP, Speculative Execution, Loop Unrolling/Permutation | Xoay vòng `o_acc[0..3]`, xen kẽ MFMA với `v_exp_f32` (`fused_softmax_pv_bc32`); nạp speculative $V[j]$ ở Prefill; `#pragma unroll`; chuyển vị $V \to V^T$ và swizzle trục grid. |
| [Lecture 3](Lecture%203_%20Basic%20GPU%20Architecture.pdf) & [Lecture 11](Lecture%2011_%20GPU%20Advanced%20Topics.pdf) | CDNA2 MI250 (104 CU/GCD, NUMA, Wavefront 64), MFMA Intrinsics, 5 yếu tố Work-group Size | `kNumCUs = 104`; dùng `__builtin_amdgcn_mfma_f32_16x16x16bf16_1k` & `32x32x8bf16_1k`; `__ballot` 64-bit & `__shfl_xor(..., 32)`; hạ `OCC=3` + 2D grid swizzle giảm L1/L2 cache contention; 256 threads/WG (64 threads cho Reduce). |
| [Lecture 5](Lecture%205_%20CUDA%20Execution%20Model.pdf) | Lock-step Execution, Latency Hiding, Occupancy, Branch Divergence | Tách Interior fast-path vs. Masked tail; nhánh uniform (`__ballot` + `readfirstlane`, `__any`); bỏ barrier nội bộ wavefront nhờ lock-step; `__launch_bounds__` và `s_setprio`. |
| [Lecture 6](GETP_Lecture6_CUDA_Memory.pdf) | Memory Hierarchy, VGPR/SGPR/AGPR, LDS 64 KB & Bank Conflicts, Coalescing 64 B, Atomics | Giữ `q_reg`/`o_acc` trên registers; `readfirstlane` + `__ldg` cho Scalar Unit; XOR swizzle (`ZBC`, `store_vt_to_lds`) & padding (`v[16][36]`) đạt 0 bank conflicts; vectorized `uint4`/`uint2` coalescing 256 B; tránh FP16/BF16 atomics nhờ Reduce kernel. |
| [Lecture 7](Lecture%207_%20CUDA%20Streams.pdf) | Asynchronous FIFO Streams | Launch toàn bộ chuỗi `stage1 → reduce` vào `c10::hip::getCurrentHIPStream()` không cần `hipDeviceSynchronize()`. |
| [Lecture 8](Lecture%208_%20Unified%20Memory%20and%20Prefetching.pdf) | Tránh page-fault UM; Register & Shared-Memory Prefetching | Dữ liệu resident trên HBM; prefetch `k_reg`/`v_reg` & `ku`/`vu` vào thanh ghi; double buffering `lds_P[2]`/`lds_mtile[2]` (Decode) và tách `smem.k`/`smem.v` (Prefill). |
| [Lecture 9](Lecture%209_%20Compilers.pdf) | Optimization Blockers (Aliasing, Calls), Code Motion, LLVM Scheduling | `__restrict__`, `__forceinline__`, hoist strides/bases, tích lũy trên thanh ghi; `sched_group_barrier`, `v_exp_f32`, `v_perm_b32`, `if constexpr` tách nhánh `STATS`/`IS_DENSE`. |
| [Lecture 10](Lecture%2010_%20GPU%20Software%20Stack.pdf) | GPU Software Stack, Mixed Precision, Workspace, Heuristic Algorithm Selection | Fused HIP PyTorch extension; BF16 input + FP32 accumulate; cấp phát workspace `partial_*`; heuristic chọn `num_splits`, `Bc`, `launch_mode`, `s1_occ`, `q_chunk`. |
