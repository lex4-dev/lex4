"""Trellis-L14 v3 (v44/v45) 7-tier unique-expert decode, BF16 MMA, and cooperative SMEM FP8 MMA."""
from __future__ import annotations

TRELLIS_V3_SRC = r"""
// ---------------------------------------------------------------------------
// 6. Lexicon v4.4 ("Lex4 v3") High-Precision 7-Tier Trellis-L14 Kernels (2.0..5.0 bpw)
//    - Fresh Steele-Vigna LCG multiplier 0xD1342543 (+ 0x9E3779B1 Weyl add)
//    - Exact 256-entry BF16 Gaussian LUT (512 B, zero FP8 snapping!)
//    - Decode (T <= 16): Zero-Spill Unique-Expert Batched Trellis GEMM (7 tiers, FP32 LUT!)
//    - Prefill (T > 16): Direct Blackwell PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
//      (Full BF16 x BF16 Tensor Core MMA — ZERO activation FP8 quant, ZERO weight FP8 snap!)
// ---------------------------------------------------------------------------
namespace {

struct TrellisPtrs7 {
    const uint64_t *p0_0, *p0_1, *p0_2, *p0_3, *p0_4, *p0_5, *p0_6;
    const __half   *sc_0, *sc_1, *sc_2, *sc_3, *sc_4, *sc_5, *sc_6;
};

__device__ __forceinline__ const uint64_t* sel_p0_7(const TrellisPtrs7& tp, int tier) {
    return (tier == 0) ? tp.p0_0 : (tier == 1) ? tp.p0_1 : (tier == 2) ? tp.p0_2
         : (tier == 3) ? tp.p0_3 : (tier == 4) ? tp.p0_4 : (tier == 5) ? tp.p0_5 : tp.p0_6;
}
__device__ __forceinline__ const __half* sel_sc_7(const TrellisPtrs7& tp, int tier) {
    return (tier == 0) ? tp.sc_0 : (tier == 1) ? tp.sc_1 : (tier == 2) ? tp.sc_2
         : (tier == 3) ? tp.sc_3 : (tier == 4) ? tp.sc_4 : (tier == 5) ? tp.sc_5 : tp.sc_6;
}

TrellisPtrs7 make_tp7_v44(const std::vector<torch::Tensor>& p0s, const std::vector<torch::Tensor>& wscs) {
    TORCH_CHECK(p0s.size() >= 7 && wscs.size() >= 7, "Lex4 v3 requires 7 tier pools");
    TrellisPtrs7 tp{};
    tp.p0_0 = reinterpret_cast<const uint64_t*>(p0s[0].data_ptr());
    tp.p0_1 = reinterpret_cast<const uint64_t*>(p0s[1].data_ptr());
    tp.p0_2 = reinterpret_cast<const uint64_t*>(p0s[2].data_ptr());
    tp.p0_3 = reinterpret_cast<const uint64_t*>(p0s[3].data_ptr());
    tp.p0_4 = reinterpret_cast<const uint64_t*>(p0s[4].data_ptr());
    tp.p0_5 = reinterpret_cast<const uint64_t*>(p0s[5].data_ptr());
    tp.p0_6 = reinterpret_cast<const uint64_t*>(p0s[6].data_ptr());
    tp.sc_0 = reinterpret_cast<const __half*>(wscs[0].data_ptr());
    tp.sc_1 = reinterpret_cast<const __half*>(wscs[1].data_ptr());
    tp.sc_2 = reinterpret_cast<const __half*>(wscs[2].data_ptr());
    tp.sc_3 = reinterpret_cast<const __half*>(wscs[3].data_ptr());
    tp.sc_4 = reinterpret_cast<const __half*>(wscs[4].data_ptr());
    tp.sc_5 = reinterpret_cast<const __half*>(wscs[5].data_ptr());
    tp.sc_6 = reinterpret_cast<const __half*>(wscs[6].data_ptr());
    return tp;
}

template <int B_STEP, int M_BLK>
__device__ __forceinline__ void trellis_v3_dot128_zspill_v44(
    const uint64_t (*smem_B_buf)[128], int rn,
    const float2 (*smem_x2)[64],
    const float* __restrict__ smem_glut,
    float (&acc)[M_BLK], int mlen_active)
{
    constexpr int W32 = 2 * B_STEP;
    constexpr uint32_t MULT = 0xD1342543u;
    constexpr uint32_t ADD  = 0x9E3779B1u;
    uint64_t q0 = smem_B_buf[0][rn];
    uint32_t w_lo = static_cast<uint32_t>(q0);
    uint32_t w_hi = static_cast<uint32_t>(q0 >> 32);
    uint64_t q_next = 0ull;
    int cur_wi = 0;

    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        const int t = 63 - i;
        const int bit_off = i * B_STEP;
        const int wi = bit_off >> 5;
        const int sh = bit_off & 31;
        if (wi != cur_wi) {
            w_lo = w_hi;
            if ((wi + 1) < W32) {
                int j = (wi + 1) >> 1;
                if (((wi + 1) & 1) == 0) {
                    q_next = smem_B_buf[j][rn];
                    w_hi = static_cast<uint32_t>(q_next);
                } else {
                    w_hi = static_cast<uint32_t>(q_next >> 32);
                }
            } else {
                w_hi = 0u;
            }
            cur_wi = wi;
        }
        uint32_t s = __funnelshift_r(w_lo, w_hi, sh) & 0x3FFFu;
        uint32_t u = s * MULT + ADD;
        float w0 = smem_glut[u >> 24];
        float w1 = smem_glut[(u >> 16) & 0xFFu];
        #pragma unroll
        for (int m = 0; m < M_BLK; ++m) {
            if (m < mlen_active) {
                float2 xv = smem_x2[m][t];
                acc[m] = fmaf(w0, xv.x, acc[m]);
                acc[m] = fmaf(w1, xv.y, acc[m]);
            }
        }
    }
}

template <int B_STEP, int M_BLK, int MAX_B_STEP = 10>
__device__ __forceinline__ void loop_zspill_tier_v3_v44(
    const __nv_bfloat16* __restrict__ a_ptr,
    const uint64_t* __restrict__ p0_base,
    uint64_t (*smem_B)[MAX_B_STEP][128],
    float2 (*smem_x2)[8][64],
    const int32_t* __restrict__ smem_ma,
    const float*   __restrict__ smem_glut,
    float (&acc)[M_BLK], int mlen, int n0, int N, int K, int k_beg, int k_end)
{
    constexpr int W64 = B_STEP;
    constexpr int B_CHUNKS = W64 * 64;
    const int tid = threadIdx.x;
    const int gn  = n0 + tid;
    const bool n_valid = (gn < N);
    const int total_pairs = mlen * 64;
    const uint64_t l2_evict_pol = make_evict_first_policy_v43();

    auto load_stage = [&](int k128, int buf) {
        const uint64_t* pk = p0_base + (int64_t)k128 * W64 * N;
        #pragma unroll
        for (int idx = tid; idx < B_CHUNKS; idx += 128) {
            int j = idx >> 6;
            int rn2 = (idx & 63) << 1;
            int g = n0 + rn2;
            uint64_t* dst = &smem_B[buf][j][rn2];
            if (g + 1 < N) cp_async_cg_16b_evict_v43(dst, pk + (int64_t)j * N + g, l2_evict_pol);
            else { dst[0] = (g < N) ? pk[(int64_t)j * N + g] : 0ull; dst[1] = 0ull; }
        }
        cp_async_commit();
        int k_off = k128 << 7;
        for (int idx = tid; idx < total_pairs; idx += 128) {
            int m = idx >> 6;
            int p = idx & 63;
            __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(a_ptr + (int64_t)smem_ma[m] * K + k_off + (p << 1));
            smem_x2[buf][m][p] = __bfloat1622float2(b2);
        }
    };

    load_stage(k_beg, 0);
    int buf = 0;
    for (int k128 = k_beg; k128 < k_end; ++k128) {
        if (k128 + 1 < k_end) { load_stage(k128 + 1, buf ^ 1); cp_async_wait<1>(); }
        else                  { cp_async_wait<0>(); }
        __syncthreads();
        if (n_valid) {
            trellis_v3_dot128_zspill_v44<B_STEP, M_BLK>(smem_B[buf], tid, smem_x2[buf], smem_glut, acc, mlen);
        }
        __syncthreads();
        buf ^= 1;
    }
}

template <bool GATHER_A, bool SCALE_OUT, bool REDUCE_TOK, int SPLIT_K, int MAX_B_STEP = 10>
__global__ void __launch_bounds__(128, (MAX_B_STEP <= 7) ? 4 : 3)
v44_trellis_v3_unique_decode_gemm_kernel(
    const __nv_bfloat16* __restrict__ a_ptr,
    TrellisPtrs7 tp,
    const float*   __restrict__ g_lut_f32,
    const int32_t* __restrict__ u_tier,
    const int32_t* __restrict__ u_loc,
    const int32_t* __restrict__ u_m0,
    const int32_t* __restrict__ u_mlen,
    const int32_t* __restrict__ n_tasks,
    const int32_t* __restrict__ sorted_tok,
    const float*   __restrict__ sorted_w,
    void*          __restrict__ out_ptr,
    int M_tot_stride, int N, int K)
{
    const int u = blockIdx.z;
    if (u >= n_tasks[0]) return;
    const int tier = u_tier[u];
    const int loc  = u_loc[u];
    const int m0   = u_m0[u];
    const int mlen = u_mlen[u];
    const int tid  = threadIdx.x;
    const int n0   = blockIdx.x * 128;
    const int gn   = n0 + tid;
    const int pid_k = blockIdx.y;

    __shared__ float smem_glut[256];
    __shared__ alignas(16) uint64_t smem_B[2][MAX_B_STEP][128];
    __shared__ float2 smem_x2[2][8][64];
    __shared__ int32_t smem_ma[8];

    smem_glut[tid] = g_lut_f32[tid];
    smem_glut[tid + 128] = g_lut_f32[tid + 128];
    if (tid < mlen) smem_ma[tid] = GATHER_A ? sorted_tok[m0 + tid] : (m0 + tid);
    __syncthreads();

    const int K128  = K >> 7;
    const int k_per = K128 / SPLIT_K;
    const int k_beg = pid_k * k_per;
    const int k_end = (pid_k + 1 == SPLIT_K) ? K128 : (k_beg + k_per);
    const uint64_t* p0_base = sel_p0_7(tp, tier) + (int64_t)loc * K128 * (4 + tier) * N;
    const __half*   wsc_row = sel_sc_7(tp, tier) + (int64_t)loc * N;

    auto epilogue = [&]<int M_BLK>(const float (&acc)[M_BLK]) {
        if (gn < N) {
            float wsc = __half2float(wsc_row[gn]);
            #pragma unroll
            for (int m = 0; m < M_BLK; ++m) {
                if (m < mlen) {
                    float val = acc[m] * wsc;
                    if constexpr (SCALE_OUT) val *= sorted_w[m0 + m];
                    if constexpr (REDUCE_TOK) {
                        int tok = sorted_tok[m0 + m];
                        float* dst_f32 = reinterpret_cast<float*>(out_ptr) + (int64_t)tok * N + gn;
#if __CUDA_ARCH__ >= 900
                        asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(dst_f32), "f"(val));
#else
                        atomicAdd(dst_f32, val);
#endif
                    } else if constexpr (SPLIT_K > 1) {
                        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out_ptr) + (int64_t)pid_k * M_tot_stride * N;
                        dst[(int64_t)(m0 + m) * N + gn] = __float2bfloat16(val);
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(out_ptr)[(int64_t)(m0 + m) * N + gn] = __float2bfloat16(val);
                    }
                }
            }
        }
    };

    auto run_m = [&]<int M_BLK>() {
        float acc[M_BLK];
        #pragma unroll
        for (int m = 0; m < M_BLK; ++m) acc[m] = 0.0f;
        if (tier == 0)      loop_zspill_tier_v3_v44<4, M_BLK, MAX_B_STEP>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        else if (tier == 1) loop_zspill_tier_v3_v44<5, M_BLK, MAX_B_STEP>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        else if (tier == 2) loop_zspill_tier_v3_v44<6, M_BLK, MAX_B_STEP>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        else if constexpr (MAX_B_STEP == 7) {
            loop_zspill_tier_v3_v44<7, M_BLK, MAX_B_STEP>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        } else if constexpr (MAX_B_STEP >= 10) {
            if (tier == 3)      loop_zspill_tier_v3_v44<7,  M_BLK, MAX_B_STEP>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
            else if (tier == 4) loop_zspill_tier_v3_v44<8,  M_BLK, MAX_B_STEP>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
            else if (tier == 5) loop_zspill_tier_v3_v44<9,  M_BLK, MAX_B_STEP>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
            else                loop_zspill_tier_v3_v44<10, M_BLK, MAX_B_STEP>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        }
        epilogue.template operator()<M_BLK>(acc);
    };

    if (mlen == 1)      run_m.template operator()<1>();
    else if (mlen == 2) run_m.template operator()<2>();
    else if (mlen <= 4) run_m.template operator()<4>();
    else                run_m.template operator()<8>();
}

template <int TIER, int BM, int BN, int WARPS_M, int WARPS_N, bool GATHER_A, bool SCALE_OUT, bool IS_MOE>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, (BM >= 128) ? 1 : 2)
v44_trellis_v3_bf16_mma_kernel(
    const uint16_t* __restrict__ a_ptr,        // [M_src, K] bf16 (raw uint16)
    const uint64_t* __restrict__ p0_ptr,       // [E_t, K//128, 4+TIER, N] uint64 SOA
    const __half*   __restrict__ w_scale_ptr,  // [E_t, N] fp16
    const uint16_t* __restrict__ g_lut_bf16,   // [256] bf16 LUT (raw uint16)
    const int32_t*  __restrict__ task_e_ptr,
    const int32_t*  __restrict__ task_m0_ptr,
    const int32_t*  __restrict__ task_mlen_ptr,
    const int32_t*  __restrict__ num_tasks_ptr,
    const int32_t*  __restrict__ gather_idx_ptr,
    const float*    __restrict__ out_w_ptr,
    __nv_bfloat16*  __restrict__ out_ptr,      // [M_tot, N] bf16
    int M_total, int N, int K)
{
    if constexpr (IS_MOE) {
        if (num_tasks_ptr != nullptr && static_cast<int>(blockIdx.x) >= num_tasks_ptr[0]) {
            return;
        }
    }
    constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = (BM / WARPS_M) / 16;
    constexpr int WN = (BN / WARPS_N) / 8;
    constexpr int A_STRIDE = 72;   // 64 bf16 (128B) + 8 bf16 pad (16B) = 144B -> 16B aligned & 0 bank conflicts!
    constexpr int B_STEP = 4 + TIER;
    constexpr int W64 = B_STEP;
    constexpr int W32 = 2 * W64;
    constexpr uint32_t MULT = 0xD1342543u;
    constexpr uint32_t ADD  = 0x9E3779B1u;

    const int tid_all = threadIdx.x;
    const int warp_id = tid_all >> 5;
    const int lane    = tid_all & 31;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const int warp_m  = warp_id / WARPS_N;
    const int warp_n  = warp_id % WARPS_N;

    int e_id = 0, m0 = 0, mlen = 0;
    if constexpr (IS_MOE) {
        int pid_t = blockIdx.x;
        e_id = task_e_ptr[pid_t];
        m0   = task_m0_ptr[pid_t];
        mlen = task_mlen_ptr[pid_t];
    } else {
        m0   = blockIdx.x * BM;
        mlen = min(BM, M_total - m0);
    }
    const int n0   = blockIdx.y * BN;
    const int K128 = K >> 7;

    __shared__ uint16_t smem_glut_bf16[256];
    __shared__ int32_t  smem_tok[BM];
    __shared__ alignas(16) uint16_t smem_A[2][BM][A_STRIDE];
    __shared__ alignas(16) uint64_t smem_B[2][W64][BN];

    for (int i = tid_all; i < 256; i += NUM_THREADS) {
        smem_glut_bf16[i] = g_lut_bf16[i];
    }
    for (int r = tid_all; r < BM; r += NUM_THREADS) {
        if (r < mlen) {
            smem_tok[r] = GATHER_A ? gather_idx_ptr[m0 + r] : (m0 + r);
        } else {
            smem_tok[r] = -1;
        }
    }
    __syncthreads();

    const uint64_t* p0_base = p0_ptr + (int64_t)e_id * K128 * W64 * N;

    auto load_A = [&](int k64, int buf_a) {
        const int k_off = k64 << 6;
        constexpr int A_CHUNKS = BM * 8;  // 64 bf16 = 128B = 8 x 16B chunks per row
        for (int idx = tid_all; idx < A_CHUNKS; idx += NUM_THREADS) {
            int r = idx >> 3;
            int c8 = idx & 7;
            int tok = smem_tok[r];
            uint16_t* dst = &smem_A[buf_a][r][c8 << 3];
            if (tok >= 0) {
                cp_async_16b(dst, a_ptr + (int64_t)tok * K + k_off + (c8 << 3));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    auto load_B = [&](int k128, int buf_b) {
        constexpr int BN_16 = BN >> 1;
        constexpr int B_CHUNKS = W64 * BN_16;
        const uint64_t* pk = p0_base + (int64_t)k128 * W64 * N;
        for (int idx = tid_all; idx < B_CHUNKS; idx += NUM_THREADS) {
            int j = idx / BN_16;
            int rn2 = (idx % BN_16) << 1;
            int gn = n0 + rn2;
            uint64_t* dst = &smem_B[buf_b][j][rn2];
            if (gn + 1 < N) {
                cp_async_16b(dst, pk + (int64_t)j * N + gn);
            } else {
                dst[0] = (gn < N) ? pk[(int64_t)j * N + gn] : 0ull;
                dst[1] = 0ull;
            }
        }
    };

    auto decode_pair_bf16x2 = [&](int bb, int rn, int t) -> uint32_t {
        int bit_off = (63 - t) * B_STEP;
        int wi = bit_off >> 5;
        int sh = bit_off & 31;
        uint64_t q0 = smem_B[bb][wi >> 1][rn];
        uint32_t w_lo = (wi & 1) ? static_cast<uint32_t>(q0 >> 32) : static_cast<uint32_t>(q0);
        uint32_t w_hi = 0u;
        if (wi + 1 < W32) {
            int wi1 = wi + 1;
            uint64_t q1 = smem_B[bb][wi1 >> 1][rn];
            w_hi = (wi1 & 1) ? static_cast<uint32_t>(q1 >> 32) : static_cast<uint32_t>(q1);
        }
        uint32_t s = __funnelshift_r(w_lo, w_hi, sh) & 0x3FFFu;
        uint32_t u = s * MULT + ADD;
        return static_cast<uint32_t>(smem_glut_bf16[u >> 24])
             | (static_cast<uint32_t>(smem_glut_bf16[(u >> 16) & 0xFFu]) << 16);
    };

    float acc[WM][WN][4];
    #pragma unroll
    for (int wm = 0; wm < WM; ++wm)
        #pragma unroll
        for (int wn = 0; wn < WN; ++wn)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[wm][wn][j] = 0.0f;

    load_B(0, 0);
    load_A(0, 0);
    cp_async_commit();

    for (int k128 = 0; k128 < K128; ++k128) {
        const int bb = k128 & 1;

        // Half 0 (k64 = 2*k128): prefetch A[2*k128 + 1] into smem_A[1]
        load_A((k128 << 1) + 1, 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 4; ++k_step) {
            const int k_off = k_step << 4;
            uint32_t a_reg[WM][4];
            #pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                int r0 = warp_m * (BM / WARPS_M) + wm * 16 + group;
                int r1 = r0 + 8;
                int c0 = k_off + (tid4 << 1);
                int c1 = c0 + 8;
                a_reg[wm][0] = *reinterpret_cast<const uint32_t*>(&smem_A[0][r0][c0]);
                a_reg[wm][1] = *reinterpret_cast<const uint32_t*>(&smem_A[0][r1][c0]);
                a_reg[wm][2] = *reinterpret_cast<const uint32_t*>(&smem_A[0][r0][c1]);
                a_reg[wm][3] = *reinterpret_cast<const uint32_t*>(&smem_A[0][r1][c1]);
            }
            const int t0 = (k_step << 3) + tid4;
            #pragma unroll
            for (int wn = 0; wn < WN; ++wn) {
                int rn = warp_n * (BN / WARPS_N) + wn * 8 + group;
                uint32_t b0 = decode_pair_bf16x2(bb, rn, t0);
                uint32_t b1 = decode_pair_bf16x2(bb, rn, t0 + 4);
                #pragma unroll
                for (int wm = 0; wm < WM; ++wm) {
                    mma_m16n8k16_bf16(
                        acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                        a_reg[wm][0], a_reg[wm][1], a_reg[wm][2], a_reg[wm][3],
                        b0, b1);
                }
            }
        }
        __syncthreads();

        // Half 1 (k64 = 2*k128 + 1): prefetch B[k128+1] + A[2*(k128+1)] into smem_B[bb^1] & smem_A[0]
        if (k128 + 1 < K128) {
            load_B(k128 + 1, bb ^ 1);
            load_A((k128 + 1) << 1, 0);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 4; ++k_step) {
            const int k_off = k_step << 4;
            uint32_t a_reg[WM][4];
            #pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                int r0 = warp_m * (BM / WARPS_M) + wm * 16 + group;
                int r1 = r0 + 8;
                int c0 = k_off + (tid4 << 1);
                int c1 = c0 + 8;
                a_reg[wm][0] = *reinterpret_cast<const uint32_t*>(&smem_A[1][r0][c0]);
                a_reg[wm][1] = *reinterpret_cast<const uint32_t*>(&smem_A[1][r1][c0]);
                a_reg[wm][2] = *reinterpret_cast<const uint32_t*>(&smem_A[1][r0][c1]);
                a_reg[wm][3] = *reinterpret_cast<const uint32_t*>(&smem_A[1][r1][c1]);
            }
            const int t0 = 32 + (k_step << 3) + tid4;
            #pragma unroll
            for (int wn = 0; wn < WN; ++wn) {
                int rn = warp_n * (BN / WARPS_N) + wn * 8 + group;
                uint32_t b0 = decode_pair_bf16x2(bb, rn, t0);
                uint32_t b1 = decode_pair_bf16x2(bb, rn, t0 + 4);
                #pragma unroll
                for (int wm = 0; wm < WM; ++wm) {
                    mma_m16n8k16_bf16(
                        acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                        a_reg[wm][0], a_reg[wm][1], a_reg[wm][2], a_reg[wm][3],
                        b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: single-shot per-row FP16 weight scale + optional router weight + BF16 store
    const __half* wh = w_scale_ptr + (int64_t)e_id * N;
    float ws0_ep[WN], ws1_ep[WN];
    #pragma unroll
    for (int wn = 0; wn < WN; ++wn) {
        int gc0 = n0 + warp_n * (BN / WARPS_N) + wn * 8 + (tid4 << 1);
        if (gc0 + 1 < N) {
            ws0_ep[wn] = load_wscale_fp16(wh + gc0);
            ws1_ep[wn] = load_wscale_fp16(wh + gc0 + 1);
        } else {
            ws0_ep[wn] = 0.0f;
            ws1_ep[wn] = 0.0f;
        }
    }
    #pragma unroll
    for (int wm = 0; wm < WM; ++wm) {
        int r0 = warp_m * (BM / WARPS_M) + wm * 16 + group;
        int r1 = r0 + 8;
        float ow0 = (SCALE_OUT && r0 < mlen) ? out_w_ptr[m0 + r0] : 1.0f;
        float ow1 = (SCALE_OUT && r1 < mlen) ? out_w_ptr[m0 + r1] : 1.0f;
        #pragma unroll
        for (int wn = 0; wn < WN; ++wn) {
            int c0 = n0 + warp_n * (BN / WARPS_N) + wn * 8 + (tid4 << 1);
            if (c0 + 1 < N) {
                if (r0 < mlen) {
                    __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[wm][wn][0] * ow0 * ws0_ep[wn], acc[wm][wn][1] * ow0 * ws1_ep[wn]);
                    *reinterpret_cast<__nv_bfloat162*>(&out_ptr[(int64_t)(m0 + r0) * N + c0]) = v0;
                }
                if (r1 < mlen) {
                    __nv_bfloat162 v1 = __floats2bfloat162_rn(acc[wm][wn][2] * ow1 * ws0_ep[wn], acc[wm][wn][3] * ow1 * ws1_ep[wn]);
                    *reinterpret_cast<__nv_bfloat162*>(&out_ptr[(int64_t)(m0 + r1) * N + c0]) = v1;
                }
            }
        }
    }
}

template <int TIER, bool GATHER_A, bool SCALE_OUT, bool IS_MOE>
void launch_trellis_v3_bf16_mma(
    const torch::Tensor& a_bf16,
    const torch::Tensor& p0, const torch::Tensor& w_sc, const torch::Tensor& g_lut_bf16,
    const torch::Tensor& te, const torch::Tensor& tm0, const torch::Tensor& tml,
    const torch::Tensor& ntasks, const torch::Tensor& gidx, const torch::Tensor& ow,
    torch::Tensor& out, int N, int K, int bm, int max_grid_x)
{
    int grid_x = IS_MOE ? (max_grid_x > 0 ? max_grid_x : (int)te.size(0)) : ((int)a_bf16.size(0) + bm - 1) / bm;
    if (grid_x <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    const uint16_t* a_p   = reinterpret_cast<const uint16_t*>(a_bf16.data_ptr());
    const uint64_t* p0_p  = reinterpret_cast<const uint64_t*>(p0.data_ptr());
    const __half*   wsc_p = reinterpret_cast<const __half*>(w_sc.data_ptr());
    const uint16_t* gl_p  = reinterpret_cast<const uint16_t*>(g_lut_bf16.data_ptr());
    const int32_t*  te_p  = IS_MOE ? te.data_ptr<int32_t>() : nullptr;
    const int32_t*  tm0_p = IS_MOE ? tm0.data_ptr<int32_t>() : nullptr;
    const int32_t*  tml_p = IS_MOE ? tml.data_ptr<int32_t>() : nullptr;
    const int32_t*  nt_p  = (IS_MOE && ntasks.numel() > 0) ? ntasks.data_ptr<int32_t>() : nullptr;
    const int32_t*  gi_p  = GATHER_A ? gidx.data_ptr<int32_t>() : nullptr;
    const float*    ow_p  = SCALE_OUT ? ow.data_ptr<float>() : nullptr;
    __nv_bfloat16*  o_p   = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    int M_tot = (int)out.size(0);

    if (bm == 128) {
        dim3 grid128(grid_x, (N + 63) / 64);
        v44_trellis_v3_bf16_mma_kernel<TIER, 128, 64, 4, 2, GATHER_A, SCALE_OUT, IS_MOE><<<grid128, 256, 0, stream>>>(
            a_p, p0_p, wsc_p, gl_p, te_p, tm0_p, tml_p, nt_p, gi_p, ow_p, o_p, M_tot, N, K);
    } else if (bm == 64) {
        dim3 grid64(grid_x, (N + 127) / 128);
        v44_trellis_v3_bf16_mma_kernel<TIER, 64, 128, 2, 4, GATHER_A, SCALE_OUT, IS_MOE><<<grid64, 256, 0, stream>>>(
            a_p, p0_p, wsc_p, gl_p, te_p, tm0_p, tml_p, nt_p, gi_p, ow_p, o_p, M_tot, N, K);
    } else if (bm == 32) {
        dim3 grid32(grid_x, (N + 63) / 64);
        v44_trellis_v3_bf16_mma_kernel<TIER, 32, 64, 1, 4, GATHER_A, SCALE_OUT, IS_MOE><<<grid32, 128, 0, stream>>>(
            a_p, p0_p, wsc_p, gl_p, te_p, tm0_p, tml_p, nt_p, gi_p, ow_p, o_p, M_tot, N, K);
    } else {
        dim3 grid16(grid_x, (N + 63) / 64);
        v44_trellis_v3_bf16_mma_kernel<TIER, 16, 64, 1, 4, GATHER_A, SCALE_OUT, IS_MOE><<<grid16, 128, 0, stream>>>(
            a_p, p0_p, wsc_p, gl_p, te_p, tm0_p, tml_p, nt_p, gi_p, ow_p, o_p, M_tot, N, K);
    }
}

template <int TIER>
void dispatch_trellis_v3_bf16_mma(
    const torch::Tensor& a_bf16,
    const torch::Tensor& p0, const torch::Tensor& w_sc, const torch::Tensor& g_lut_bf16,
    const torch::Tensor& te, const torch::Tensor& tm0, const torch::Tensor& tml,
    const torch::Tensor& ntasks, const torch::Tensor& gidx, const torch::Tensor& ow,
    torch::Tensor& out, int N, int K, int bm, int max_grid_x,
    bool gather_a, bool scale_out, bool is_moe)
{
    int mask = (gather_a ? 4 : 0) | (scale_out ? 2 : 0) | (is_moe ? 1 : 0);
    switch (mask) {
        case 0: launch_trellis_v3_bf16_mma<TIER, false, false, false>(a_bf16,p0,w_sc,g_lut_bf16,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x); break;
        case 1: launch_trellis_v3_bf16_mma<TIER, false, false, true >(a_bf16,p0,w_sc,g_lut_bf16,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x); break;
        case 3: launch_trellis_v3_bf16_mma<TIER, false, true,  true >(a_bf16,p0,w_sc,g_lut_bf16,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x); break;
        case 5: launch_trellis_v3_bf16_mma<TIER, true,  false, true >(a_bf16,p0,w_sc,g_lut_bf16,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x); break;
        default: TORCH_CHECK(false, "Unsupported trellis v3 bf16 mma mask=", mask);
    }
}

} // namespace

void v44_trellis_v3_unique_decode_gemm(
    torch::Tensor a_bf16,
    std::vector<torch::Tensor> p0_list,
    std::vector<torch::Tensor> wsc_list,
    torch::Tensor g_lut_f32,
    torch::Tensor u_tier, torch::Tensor u_loc, torch::Tensor u_m0, torch::Tensor u_mlen,
    torch::Tensor n_tasks, torch::Tensor sorted_tok, torch::Tensor sorted_w,
    torch::Tensor out,
    int u_max, int m_tot_stride, int N, int K, int split_k,
    bool gather_a, bool scale_out, bool reduce_tok)
{
    if (u_max <= 0) return;
    TrellisPtrs7 tp = make_tp7_v44(p0_list, wsc_list);
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 g((N + 127) / 128, split_k, u_max);
    const __nv_bfloat16* ap = reinterpret_cast<const __nv_bfloat16*>(a_bf16.data_ptr());
    const float* gp = g_lut_f32.data_ptr<float>();
    const int32_t *utp=u_tier.data_ptr<int32_t>(), *ulp=u_loc.data_ptr<int32_t>(), *m0p=u_m0.data_ptr<int32_t>();
    const int32_t *mlp=u_mlen.data_ptr<int32_t>(), *ntp=n_tasks.data_ptr<int32_t>(), *stp=sorted_tok.data_ptr<int32_t>();
    const float* swp = scale_out ? sorted_w.data_ptr<float>() : nullptr;
    void* op = out.data_ptr();
    int mask = (gather_a ? 4 : 0) | (scale_out ? 2 : 0) | (reduce_tok ? 1 : 0);
    int max_active_tier = 2;
    for (int t = 3; t < 7; ++t) {
        if (t < static_cast<int>(p0_list.size()) && p0_list[t].numel() > 0) {
            max_active_tier = t;
        }
    }
    if (max_active_tier <= 2) {
        if (split_k == 1) {
            switch (mask) {
                case 4: v44_trellis_v3_unique_decode_gemm_kernel<true,  false, false, 1, 6><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
                case 3: v44_trellis_v3_unique_decode_gemm_kernel<false, true,  true,  1, 6><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
                default: TORCH_CHECK(false, "Unsupported v44 unique decode mask=", mask);
            }
        } else {
            TORCH_CHECK(split_k == 2, "split_k must be 1 or 2");
            switch (mask) {
                case 4: v44_trellis_v3_unique_decode_gemm_kernel<true,  false, false, 2, 6><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
                case 3: v44_trellis_v3_unique_decode_gemm_kernel<false, true,  true,  2, 6><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
                default: TORCH_CHECK(false, "Unsupported v44 unique decode mask=", mask);
            }
        }
    } else if (max_active_tier == 3) {
        // MAX_B_STEP=7 fits 4 CTAs/SM on SM121a (23.5 KiB/CTA x 4 = 94 KiB <= 99 KiB)!
        if (split_k == 1) {
            switch (mask) {
                case 4: v44_trellis_v3_unique_decode_gemm_kernel<true,  false, false, 1, 7><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
                case 3: v44_trellis_v3_unique_decode_gemm_kernel<false, true,  true,  1, 7><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
                default: TORCH_CHECK(false, "Unsupported v44 unique decode mask=", mask);
            }
        } else {
            TORCH_CHECK(split_k == 2, "split_k must be 1 or 2");
            switch (mask) {
                case 4: v44_trellis_v3_unique_decode_gemm_kernel<true,  false, false, 2, 7><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
                case 3: v44_trellis_v3_unique_decode_gemm_kernel<false, true,  true,  2, 7><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
                default: TORCH_CHECK(false, "Unsupported v44 unique decode mask=", mask);
            }
        }
    } else if (split_k == 1) {
        switch (mask) {
            case 4: v44_trellis_v3_unique_decode_gemm_kernel<true,  false, false, 1, 10><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
            case 3: v44_trellis_v3_unique_decode_gemm_kernel<false, true,  true,  1, 10><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
            default: TORCH_CHECK(false, "Unsupported v44 unique decode mask=", mask);
        }
    } else {
        TORCH_CHECK(split_k == 2, "split_k must be 1 or 2");
        switch (mask) {
            case 4: v44_trellis_v3_unique_decode_gemm_kernel<true,  false, false, 2, 10><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
            case 3: v44_trellis_v3_unique_decode_gemm_kernel<false, true,  true,  2, 10><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
            default: TORCH_CHECK(false, "Unsupported v44 unique decode mask=", mask);
        }
    }
}

void v44_trellis_v3_bf16_mma_forward(
    torch::Tensor a_bf16,
    torch::Tensor p0, torch::Tensor w_sc, torch::Tensor g_lut_bf16,
    torch::Tensor te, torch::Tensor tm0, torch::Tensor tml,
    torch::Tensor ntasks, torch::Tensor gidx, torch::Tensor ow,
    torch::Tensor out, int tier, int N, int K, int bm, int max_grid_x,
    bool gather_a, bool scale_out, bool is_moe)
{
    if (tier == 0)      dispatch_trellis_v3_bf16_mma<0>(a_bf16,p0,w_sc,g_lut_bf16,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gather_a,scale_out,is_moe);
    else if (tier == 1) dispatch_trellis_v3_bf16_mma<1>(a_bf16,p0,w_sc,g_lut_bf16,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gather_a,scale_out,is_moe);
    else if (tier == 2) dispatch_trellis_v3_bf16_mma<2>(a_bf16,p0,w_sc,g_lut_bf16,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gather_a,scale_out,is_moe);
    else if (tier == 3) dispatch_trellis_v3_bf16_mma<3>(a_bf16,p0,w_sc,g_lut_bf16,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gather_a,scale_out,is_moe);
    else if (tier == 4) dispatch_trellis_v3_bf16_mma<4>(a_bf16,p0,w_sc,g_lut_bf16,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gather_a,scale_out,is_moe);
    else if (tier == 5) dispatch_trellis_v3_bf16_mma<5>(a_bf16,p0,w_sc,g_lut_bf16,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gather_a,scale_out,is_moe);
    else if (tier == 6) dispatch_trellis_v3_bf16_mma<6>(a_bf16,p0,w_sc,g_lut_bf16,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gather_a,scale_out,is_moe);
    else TORCH_CHECK(false, "Invalid trellis v3 tier=", tier);
}

void v44_trellis_v3_fp8_mma_forward(
    torch::Tensor a_fp8, torch::Tensor a_sc,
    torch::Tensor p0, torch::Tensor w_sc, torch::Tensor g_lut_u8,
    torch::Tensor te, torch::Tensor tm0, torch::Tensor tml,
    torch::Tensor ntasks, torch::Tensor gidx, torch::Tensor ow,
    torch::Tensor out, int tier, int N, int K, int bm, int max_grid_x, double g_scale,
    bool gather_a, bool scale_out, bool is_moe)
{
    float gs = static_cast<float>(g_scale);
    if (tier == 0)      dispatch_trellis_mma<0, true>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gs,gather_a,scale_out,is_moe);
    else if (tier == 1) dispatch_trellis_mma<1, true>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gs,gather_a,scale_out,is_moe);
    else if (tier == 2) dispatch_trellis_mma<2, true>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gs,gather_a,scale_out,is_moe);
    else if (tier == 3) dispatch_trellis_mma<3, true>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gs,gather_a,scale_out,is_moe);
    else if (tier == 4) dispatch_trellis_mma<4, true>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gs,gather_a,scale_out,is_moe);
    else if (tier == 5) dispatch_trellis_mma<5, true>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gs,gather_a,scale_out,is_moe);
    else if (tier == 6) dispatch_trellis_mma<6, true>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gs,gather_a,scale_out,is_moe);
    else TORCH_CHECK(false, "Invalid trellis v3 fp8 tier=", tier);
}

namespace {

__device__ __forceinline__ void v45_red_add_bf16x2(__nv_bfloat162* addr, __nv_bfloat162 val) {
#if __CUDA_ARCH__ >= 900
    uint32_t v = *reinterpret_cast<const uint32_t*>(&val);
    asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(addr), "r"(v));
#else
    atomicAdd(addr, val);
#endif
}

template <int TIER, bool GATHER_A, bool SCALE_OUT, bool RED_BF16>
__global__ void __launch_bounds__(256, LEX4_V45_MIN_BLOCKS)
v45_trellis_v3_fp8_mma_128_kernel(
    const uint8_t*  __restrict__ a_ptr,
    const float*    __restrict__ a_scale_ptr,
    const uint64_t* __restrict__ p0_ptr,
    const __half*   __restrict__ w_scale_ptr,
    const uint8_t*  __restrict__ g_lut_u8,
    const int32_t*  __restrict__ task_e_ptr,
    const int32_t*  __restrict__ task_m0_ptr,
    const int32_t*  __restrict__ task_mlen_ptr,
    const int32_t*  __restrict__ num_tasks_ptr,
    const int32_t*  __restrict__ gather_idx_ptr,
    const float*    __restrict__ out_w_ptr,
    __nv_bfloat16*  __restrict__ out_ptr,
    int N, int K, float g_scale)
{
    const int pid_t = static_cast<int>(blockIdx.y);
    if (num_tasks_ptr != nullptr && pid_t >= num_tasks_ptr[0]) return;
    constexpr int BM = 128, BN = 128, WARPS_M = 2, WARPS_N = 4;
    constexpr int WM = 4, WN = 4;
    constexpr int A_STRIDE = 80;
    constexpr int B_STRIDE = 36;
    constexpr int B_STEP = 4 + TIER;
    constexpr int W64 = B_STEP;
    constexpr int W32 = 2 * W64;
    constexpr int J0_HALF0 = B_STEP >> 1;
    constexpr int NJ_HALF0 = W64 - J0_HALF0;
    constexpr int NJ_HALF1 = (B_STEP >> 1) + 1;
    constexpr uint32_t MULT = 0xD1342543u;

    const int tid_all = threadIdx.x;
    const int warp_id = tid_all >> 5;
    const int lane    = tid_all & 31;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const int warp_m  = warp_id / WARPS_N;
    const int warp_n  = warp_id % WARPS_N;

    const int e_id = task_e_ptr[pid_t];
    const int m0   = task_m0_ptr[pid_t];
    const int mlen = task_mlen_ptr[pid_t];
    const int n0   = static_cast<int>(blockIdx.x) * BN;
    const int K128 = K >> 7;

    __shared__ uint8_t  smem_glut[256];
    __shared__ int32_t  smem_tok[BM];
    __shared__ alignas(16) uint8_t  smem_A[2][BM][A_STRIDE];
    __shared__ alignas(16) uint32_t smem_B_fp8[BN][B_STRIDE];

    smem_glut[tid_all] = g_lut_u8[tid_all];
    if (tid_all < BM) {
        smem_tok[tid_all] = (tid_all < mlen)
            ? ((GATHER_A || RED_BF16) ? gather_idx_ptr[m0 + tid_all] : (m0 + tid_all))
            : -1;
    }
    __syncthreads();

    const uint64_t* p0_base = p0_ptr + (int64_t)e_id * K128 * W64 * N;
    const int b_col = tid_all & 127;
    const int b_half = tid_all >> 7;
    const int b_gn = n0 + b_col;

    auto load_A = [&](int k64, int buf_a) {
        const int k_byte_off = k64 << 6;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int idx = tid_all + step * 256;
            int r = idx >> 2;
            int c16 = idx & 3;
            int tok = smem_tok[r];
            uint8_t* dst = &smem_A[buf_a][r][c16 << 4];
            if (tok >= 0) {
                int src_row = GATHER_A ? tok : (m0 + r);
                cp_async_16b(dst, a_ptr + (int64_t)src_row * K + k_byte_off + (c16 << 4));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    auto prefetch_B_regs = [&](int k128, uint64_t rq[6]) {
        const uint64_t* pk = p0_base + (int64_t)k128 * W64 * N + b_gn;
        if (b_gn < N) {
            if (b_half == 0) {
                #pragma unroll
                for (int i = 0; i < NJ_HALF0; ++i) rq[i] = __ldg(pk + (int64_t)(J0_HALF0 + i) * N);
            } else {
                #pragma unroll
                for (int i = 0; i < NJ_HALF1; ++i) rq[i] = __ldg(pk + (int64_t)i * N);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 6; ++i) rq[i] = 0ull;
        }
    };

    auto decode_B_to_smem = [&](const uint64_t rq[6]) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(rq);
        if (b_half == 0) {
            constexpr int BASE_WI = J0_HALF0 * 2;
            #pragma unroll
            for (int q = 0; q < 16; ++q) {
                int t0 = q * 2;
                int bo0 = (63 - t0) * B_STEP;
                int wi0 = bo0 >> 5;
                int sh0 = bo0 & 31;
                uint32_t wl0 = w32[wi0 - BASE_WI];
                uint32_t wh0 = (wi0 + 1 < W32) ? w32[wi0 + 1 - BASE_WI] : 0u;
                uint32_t u0 = (__funnelshift_r(wl0, wh0, sh0) & 0x3FFFu) * MULT + 0x9E3779B1u;
                uint32_t p0_v = static_cast<uint32_t>(smem_glut[u0 >> 24]) | (static_cast<uint32_t>(smem_glut[(u0 >> 16) & 0xFFu]) << 8);

                int bo1 = (62 - t0) * B_STEP;
                int wi1 = bo1 >> 5;
                int sh1 = bo1 & 31;
                uint32_t wl1 = w32[wi1 - BASE_WI];
                uint32_t wh1 = (wi1 + 1 < W32) ? w32[wi1 + 1 - BASE_WI] : 0u;
                uint32_t u1 = (__funnelshift_r(wl1, wh1, sh1) & 0x3FFFu) * MULT + 0x9E3779B1u;
                uint32_t p1_v = static_cast<uint32_t>(smem_glut[u1 >> 24]) | (static_cast<uint32_t>(smem_glut[(u1 >> 16) & 0xFFu]) << 8);

                smem_B_fp8[b_col][q] = p0_v | (p1_v << 16);
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 16; ++q) {
                int t0 = 32 + q * 2;
                int bo0 = (63 - t0) * B_STEP;
                int wi0 = bo0 >> 5;
                int sh0 = bo0 & 31;
                uint32_t wl0 = w32[wi0];
                uint32_t wh0 = (wi0 + 1 < W32) ? w32[wi0 + 1] : 0u;
                uint32_t u0 = (__funnelshift_r(wl0, wh0, sh0) & 0x3FFFu) * MULT + 0x9E3779B1u;
                uint32_t p0_v = static_cast<uint32_t>(smem_glut[u0 >> 24]) | (static_cast<uint32_t>(smem_glut[(u0 >> 16) & 0xFFu]) << 8);

                int bo1 = (62 - t0) * B_STEP;
                int wi1 = bo1 >> 5;
                int sh1 = bo1 & 31;
                uint32_t wl1 = w32[wi1];
                uint32_t wh1 = (wi1 + 1 < W32) ? w32[wi1 + 1] : 0u;
                uint32_t u1 = (__funnelshift_r(wl1, wh1, sh1) & 0x3FFFu) * MULT + 0x9E3779B1u;
                uint32_t p1_v = static_cast<uint32_t>(smem_glut[u1 >> 24]) | (static_cast<uint32_t>(smem_glut[(u1 >> 16) & 0xFFu]) << 8);

                smem_B_fp8[b_col][16 + q] = p0_v | (p1_v << 16);
            }
        }
    };

    float acc[WM][WN][4];
    #pragma unroll
    for (int wm = 0; wm < WM; ++wm)
        #pragma unroll
        for (int wn = 0; wn < WN; ++wn)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[wm][wn][j] = 0.0f;

    uint64_t rq_cur[6], rq_nxt[6];
    load_A(0, 0);
    cp_async_commit();
    prefetch_B_regs(0, rq_cur);

    for (int k128 = 0; k128 < K128; ++k128) {
        decode_B_to_smem(rq_cur);
        load_A((k128 << 1) + 1, 1);
        cp_async_commit();
        if (k128 + 1 < K128) prefetch_B_regs(k128 + 1, rq_nxt);
        cp_async_wait<1>();
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            const int k_off_b = k_step << 5;
            const int q_base = k_step << 3;
            uint32_t b_reg[WN][2];
            #pragma unroll
            for (int wn = 0; wn < WN; ++wn) {
                int rn = warp_n * 32 + wn * 8 + group;
                b_reg[wn][0] = smem_B_fp8[rn][q_base + tid4];
                b_reg[wn][1] = smem_B_fp8[rn][q_base + 4 + tid4];
            }
            #pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                const int r_base = warp_m * 64 + wm * 16;
                if (r_base < mlen) {
                    int r0 = r_base + group;
                    int c0 = k_off_b + (tid4 << 2);
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_A[0][r0][c0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_A[0][r0 + 8][c0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_A[0][r0][c0 + 16]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_A[0][r0 + 8][c0 + 16]);
                    #pragma unroll
                    for (int wn = 0; wn < WN; ++wn) {
                        mma_m16n8k32_fp8(
                            acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                            a0, a1, a2, a3,
                            b_reg[wn][0], b_reg[wn][1]);
                    }
                }
            }
        }
        cp_async_wait<0>();
        __syncthreads();
        if (k128 + 1 < K128) {
            load_A((k128 + 1) << 1, 0);
            cp_async_commit();
        }

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            const int k_off_b = k_step << 5;
            const int q_base = 16 + (k_step << 3);
            uint32_t b_reg[WN][2];
            #pragma unroll
            for (int wn = 0; wn < WN; ++wn) {
                int rn = warp_n * 32 + wn * 8 + group;
                b_reg[wn][0] = smem_B_fp8[rn][q_base + tid4];
                b_reg[wn][1] = smem_B_fp8[rn][q_base + 4 + tid4];
            }
            #pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                const int r_base = warp_m * 64 + wm * 16;
                if (r_base < mlen) {
                    int r0 = r_base + group;
                    int c0 = k_off_b + (tid4 << 2);
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_A[1][r0][c0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_A[1][r0 + 8][c0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_A[1][r0][c0 + 16]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_A[1][r0 + 8][c0 + 16]);
                    #pragma unroll
                    for (int wn = 0; wn < WN; ++wn) {
                        mma_m16n8k32_fp8(
                            acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                            a0, a1, a2, a3,
                            b_reg[wn][0], b_reg[wn][1]);
                    }
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 6; ++i) rq_cur[i] = rq_nxt[i];
    }

    float (*smem_ep)[16][128] = reinterpret_cast<float (*)[16][128]>(smem_A);
    const __half* wh = w_scale_ptr + (int64_t)e_id * N;
    float ws0_ep[WN], ws1_ep[WN];
    #pragma unroll
    for (int wn = 0; wn < WN; ++wn) {
        int gc0 = n0 + warp_n * 32 + wn * 8 + (tid4 << 1);
        ws0_ep[wn] = (gc0 + 1 < N) ? __half2float(wh[gc0]) : 0.0f;
        ws1_ep[wn] = (gc0 + 1 < N) ? __half2float(wh[gc0 + 1]) : 0.0f;
    }

    #pragma unroll
    for (int wm = 0; wm < WM; ++wm) {
        int r_base = warp_m * 64 + wm * 16;
        int r0 = r_base + group;
        int r1 = r0 + 8;
        float ow0 = ((SCALE_OUT && r0 < mlen) ? out_w_ptr[m0 + r0] : 1.0f) * g_scale;
        float ow1 = ((SCALE_OUT && r1 < mlen) ? out_w_ptr[m0 + r1] : 1.0f) * g_scale;
        if (r0 < mlen) {
            int srow = GATHER_A ? smem_tok[r0] : (m0 + r0);
            if (srow >= 0) ow0 *= a_scale_ptr[srow];
        }
        if (r1 < mlen) {
            int srow = GATHER_A ? smem_tok[r1] : (m0 + r1);
            if (srow >= 0) ow1 *= a_scale_ptr[srow];
        }
        #pragma unroll
        for (int wn = 0; wn < WN; ++wn) {
            int lc = warp_n * 32 + wn * 8 + (tid4 << 1);
            smem_ep[warp_m][group][lc]         = acc[wm][wn][0] * ow0 * ws0_ep[wn];
            smem_ep[warp_m][group][lc + 1]     = acc[wm][wn][1] * ow0 * ws1_ep[wn];
            smem_ep[warp_m][group + 8][lc]     = acc[wm][wn][2] * ow1 * ws0_ep[wn];
            smem_ep[warp_m][group + 8][lc + 1] = acc[wm][wn][3] * ow1 * ws1_ep[wn];
        }
        __syncthreads();
        if constexpr (!RED_BF16) {
            int c4 = lane << 2;
            if (n0 + c4 + 3 < N) {
                #pragma unroll
                for (int lr = 0; lr < 4; ++lr) {
                    int row_l = warp_n * 4 + lr;
                    int gr = r_base + row_l;
                    if (gr < mlen) {
                        __nv_bfloat162 p0 = __floats2bfloat162_rn(smem_ep[warp_m][row_l][c4],     smem_ep[warp_m][row_l][c4 + 1]);
                        __nv_bfloat162 p1 = __floats2bfloat162_rn(smem_ep[warp_m][row_l][c4 + 2], smem_ep[warp_m][row_l][c4 + 3]);
                        uint2 pack;
                        pack.x = *reinterpret_cast<const uint32_t*>(&p0);
                        pack.y = *reinterpret_cast<const uint32_t*>(&p1);
                        *reinterpret_cast<uint2*>(&out_ptr[(int64_t)(m0 + gr) * N + n0 + c4]) = pack;
                    }
                }
            }
        } else {
            int half_w = warp_n >> 1;
            int col2 = ((warp_n & 1) * 32 + lane) << 1;
            int gcol = n0 + col2;
            if (gcol + 1 < N) {
                #pragma unroll
                for (int lr = 0; lr < 8; ++lr) {
                    int row_l = half_w * 8 + lr;
                    int gr = r_base + row_l;
                    if (gr < mlen) {
                        int tok = smem_tok[gr];
                        if (tok >= 0) {
                            __nv_bfloat162 v = __floats2bfloat162_rn(smem_ep[warp_m][row_l][col2], smem_ep[warp_m][row_l][col2 + 1]);
                            v45_red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(out_ptr + (int64_t)tok * N + gcol), v);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int TIER>
void dispatch_v45_trellis_v3_fp8_mma(
    const torch::Tensor& a_fp8, const torch::Tensor& a_sc,
    const torch::Tensor& p0, const torch::Tensor& w_sc, const torch::Tensor& g_lut_u8,
    const torch::Tensor& te, const torch::Tensor& tm0, const torch::Tensor& tml,
    const torch::Tensor& ntasks, const torch::Tensor& gidx, const torch::Tensor& ow,
    torch::Tensor& out, int N, int K, int max_grid_x, float gs,
    bool gather_a, bool scale_out, bool red_bf16)
{
    int gx = (max_grid_x > 0) ? max_grid_x : static_cast<int>(te.size(0));
    if (gx <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((N + 127) / 128, gx);
    const uint8_t*  ap  = reinterpret_cast<const uint8_t*>(a_fp8.data_ptr());
    const float*    asp = a_sc.data_ptr<float>();
    const uint64_t* p0p = reinterpret_cast<const uint64_t*>(p0.data_ptr());
    const __half*   wsp = reinterpret_cast<const __half*>(w_sc.data_ptr());
    const uint8_t*  glp = reinterpret_cast<const uint8_t*>(g_lut_u8.data_ptr());
    const int32_t*  tep = te.data_ptr<int32_t>();
    const int32_t*  m0p = tm0.data_ptr<int32_t>();
    const int32_t*  mlp = tml.data_ptr<int32_t>();
    const int32_t*  ntp = (ntasks.numel() > 0) ? ntasks.data_ptr<int32_t>() : nullptr;
    const int32_t*  gip = (gather_a || red_bf16) ? gidx.data_ptr<int32_t>() : nullptr;
    const float*    owp = scale_out ? ow.data_ptr<float>() : nullptr;
    __nv_bfloat16*  op  = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    if (gather_a && !scale_out && !red_bf16) {
        v45_trellis_v3_fp8_mma_128_kernel<TIER, true, false, false><<<grid, 256, 0, stream>>>(
            ap, asp, p0p, wsp, glp, tep, m0p, mlp, ntp, gip, owp, op, N, K, gs);
    } else if (!gather_a && scale_out && !red_bf16) {
        v45_trellis_v3_fp8_mma_128_kernel<TIER, false, true, false><<<grid, 256, 0, stream>>>(
            ap, asp, p0p, wsp, glp, tep, m0p, mlp, ntp, gip, owp, op, N, K, gs);
    } else if (!gather_a && scale_out && red_bf16) {
        v45_trellis_v3_fp8_mma_128_kernel<TIER, false, true, true><<<grid, 256, 0, stream>>>(
            ap, asp, p0p, wsp, glp, tep, m0p, mlp, ntp, gip, owp, op, N, K, gs);
    } else {
        TORCH_CHECK(false, "Unsupported v45 trellis v3 fp8 mma flags");
    }
}

} // namespace

void v45_trellis_v3_fp8_mma_forward(
    torch::Tensor a_fp8, torch::Tensor a_sc,
    torch::Tensor p0, torch::Tensor w_sc, torch::Tensor g_lut_u8,
    torch::Tensor te, torch::Tensor tm0, torch::Tensor tml,
    torch::Tensor ntasks, torch::Tensor gidx, torch::Tensor ow,
    torch::Tensor out, int tier, int N, int K, int max_grid_x, double g_scale,
    bool gather_a, bool scale_out, bool red_bf16)
{
    float gs = static_cast<float>(g_scale);
    if (tier == 0)      dispatch_v45_trellis_v3_fp8_mma<0>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,max_grid_x,gs,gather_a,scale_out,red_bf16);
    else if (tier == 1) dispatch_v45_trellis_v3_fp8_mma<1>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,max_grid_x,gs,gather_a,scale_out,red_bf16);
    else if (tier == 2) dispatch_v45_trellis_v3_fp8_mma<2>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,max_grid_x,gs,gather_a,scale_out,red_bf16);
    else if (tier == 3) dispatch_v45_trellis_v3_fp8_mma<3>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,max_grid_x,gs,gather_a,scale_out,red_bf16);
    else if (tier == 4) dispatch_v45_trellis_v3_fp8_mma<4>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,max_grid_x,gs,gather_a,scale_out,red_bf16);
    else if (tier == 5) dispatch_v45_trellis_v3_fp8_mma<5>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,max_grid_x,gs,gather_a,scale_out,red_bf16);
    else if (tier == 6) dispatch_v45_trellis_v3_fp8_mma<6>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,max_grid_x,gs,gather_a,scale_out,red_bf16);
    else TORCH_CHECK(false, "Invalid v45 trellis v3 fp8 tier=", tier);
}

namespace {

template <int B_STEP>
__global__ void __launch_bounds__(128, 2)
v46_trellis_v3_dequant_bf16_kernel(
    const uint64_t* __restrict__ p0_ptr,   // [E_t, K128, B_STEP, N]
    const __half*   __restrict__ wsc_ptr,  // [E_t, N]
    const float*    __restrict__ glut_ptr, // [256]
    __nv_bfloat16*  __restrict__ out_ptr,  // [E_t, N, K]
    int N, int K)
{
    constexpr int W32 = 2 * B_STEP;
    constexpr uint32_t MULT = 0xD1342543u;
    constexpr uint32_t ADD  = 0x9E3779B1u;

    const int n0   = blockIdx.x * 128;
    const int k128 = blockIdx.y;
    const int e    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int gn   = n0 + tid;
    const int K128 = K >> 7;

    __shared__ float smem_glut[256];
    __shared__ alignas(16) __nv_bfloat16 smem_tile[128][136];
    smem_glut[tid]       = glut_ptr[tid];
    smem_glut[tid + 128] = glut_ptr[tid + 128];
    __syncthreads();

    if (gn < N) {
        const float wsc = __half2float(wsc_ptr[(int64_t)e * N + gn]);
        const uint64_t* p0_k = p0_ptr + ((int64_t)e * K128 + k128) * B_STEP * N;
        uint64_t q[B_STEP];
        #pragma unroll
        for (int j = 0; j < B_STEP; ++j) {
            q[j] = p0_k[(int64_t)j * N + gn];
        }
        uint32_t w_lo = static_cast<uint32_t>(q[0]);
        uint32_t w_hi = static_cast<uint32_t>(q[0] >> 32);
        int cur_wi = 0;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            const int t = 63 - i;
            const int bit_off = i * B_STEP;
            const int wi = bit_off >> 5;
            const int sh = bit_off & 31;
            if (wi != cur_wi) {
                w_lo = w_hi;
                if ((wi + 1) < W32) {
                    int j = (wi + 1) >> 1;
                    w_hi = (((wi + 1) & 1) == 0)
                        ? static_cast<uint32_t>(q[j])
                        : static_cast<uint32_t>(q[j] >> 32);
                } else {
                    w_hi = 0u;
                }
                cur_wi = wi;
            }
            uint32_t s = __funnelshift_r(w_lo, w_hi, sh) & 0x3FFFu;
            uint32_t u = s * MULT + ADD;
            float w0 = smem_glut[u >> 24] * wsc;
            float w1 = smem_glut[(u >> 16) & 0xFFu] * wsc;
            smem_tile[tid][t * 2 + 0] = __float2bfloat16(w0);
            smem_tile[tid][t * 2 + 1] = __float2bfloat16(w1);
        }
    }
    __syncthreads();

    // 128 rows x 16 uint4s (128 bf16) = 2048 coalesced 16-byte stores
    const int k_off = k128 << 7;
    const int64_t out_e_base = (int64_t)e * N * K;
    #pragma unroll
    for (int c = tid; c < 2048; c += 128) {
        int r = c >> 4;
        int col8 = (c & 15) << 3;
        int row_g = n0 + r;
        if (row_g < N) {
            uint4 v = *reinterpret_cast<const uint4*>(&smem_tile[r][col8]);
            *reinterpret_cast<uint4*>(out_ptr + out_e_base + (int64_t)row_g * K + k_off + col8) = v;
        }
    }
}

} // namespace

void v46_trellis_v3_dequant_bf16(
    torch::Tensor p0, torch::Tensor w_sc, torch::Tensor g_lut_f32,
    torch::Tensor out_bf16, int tier, int N, int K)
{
    int E_t = static_cast<int>(out_bf16.size(0));
    if (E_t <= 0 || N <= 0 || K <= 0) return;
    TORCH_CHECK(K % 128 == 0, "v46_trellis_v3_dequant_bf16 requires K % 128 == 0");
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((N + 127) / 128, K >> 7, E_t);
    const uint64_t* p0p = reinterpret_cast<const uint64_t*>(p0.data_ptr());
    const __half*   wsp = reinterpret_cast<const __half*>(w_sc.data_ptr());
    const float*    glp = g_lut_f32.data_ptr<float>();
    __nv_bfloat16*  op  = reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr());
    if (tier == 0)      v46_trellis_v3_dequant_bf16_kernel<4><<<grid, 128, 0, stream>>>(p0p, wsp, glp, op, N, K);
    else if (tier == 1) v46_trellis_v3_dequant_bf16_kernel<5><<<grid, 128, 0, stream>>>(p0p, wsp, glp, op, N, K);
    else if (tier == 2) v46_trellis_v3_dequant_bf16_kernel<6><<<grid, 128, 0, stream>>>(p0p, wsp, glp, op, N, K);
    else if (tier == 3) v46_trellis_v3_dequant_bf16_kernel<7><<<grid, 128, 0, stream>>>(p0p, wsp, glp, op, N, K);
    else if (tier == 4) v46_trellis_v3_dequant_bf16_kernel<8><<<grid, 128, 0, stream>>>(p0p, wsp, glp, op, N, K);
    else if (tier == 5) v46_trellis_v3_dequant_bf16_kernel<9><<<grid, 128, 0, stream>>>(p0p, wsp, glp, op, N, K);
    else if (tier == 6) v46_trellis_v3_dequant_bf16_kernel<10><<<grid, 128, 0, stream>>>(p0p, wsp, glp, op, N, K);
    else TORCH_CHECK(false, "Invalid v46_trellis_v3_dequant_bf16 tier=", tier);
}

"""
