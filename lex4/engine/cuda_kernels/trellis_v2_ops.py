"""Trellis-L14 v2 (v42/v43) MoE kernels + shared RHT-128, SwiGLU, routing, SM-copy, and BF16 GEMV."""
from __future__ import annotations

TRELLIS_V2_OPS_SRC = r"""
// ---------------------------------------------------------------------------
// 3. Lexicon v4.2 Hardware-Native Trellis-L14 Kernels (1-Mul Weyl + 256B LUT)
//    - Single SOA uint64 plane `[E_t, K//128, 4+tier, N]` (100% coalesced across N!)
//    - Zero popc, zero sign masks, O(1) random access via hardware `shf.r`!
// ---------------------------------------------------------------------------
namespace {

struct TrellisTierPtrPack {
    const uint64_t* p0[5];
    const __half*   w_sc[5];
};

template <int B_STEP>
__device__ __forceinline__ float trellis_gemv_dot128(
    const uint64_t* p0_k128, int N, int gn,
    const float* __restrict__ smem_x,
    const float* __restrict__ smem_glut)
{
    constexpr int W64 = B_STEP;
    constexpr int W32 = 2 * B_STEP;
    uint64_t r64[W64];
    #pragma unroll
    for (int j = 0; j < W64; ++j) {
        r64[j] = p0_k128[(int64_t)j * N + gn];
    }
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(r64);
    float acc = 0.0f;
    #pragma unroll
    for (int t = 0; t < 64; ++t) {
        const int bit_off = (63 - t) * B_STEP;
        const int wi = bit_off >> 5;
        const int sh = bit_off & 31;
        uint32_t w_lo = w32[wi];
        uint32_t w_hi = (wi + 1 < W32) ? w32[wi + 1] : 0u;
        uint32_t s = __funnelshift_r(w_lo, w_hi, sh) & 0x3FFFu;
        uint32_t u = s * 0xCBAC1FEDu + 0x9E3779B1u;
        acc = fmaf(smem_glut[u >> 24], smem_x[t * 2], acc);
        acc = fmaf(smem_glut[(u >> 16) & 0xFFu], smem_x[t * 2 + 1], acc);
    }
    return acc;
}

template <bool GATHER_A, bool SCALE_OUT, bool REDUCE_TOK, int SPLIT_K>
__global__ void __launch_bounds__(128, 4)
v42_trellis_unified_decode_gemv_kernel(
    const __nv_bfloat16* __restrict__ a_ptr,
    TrellisTierPtrPack tp,
    const float*   __restrict__ g_lut_f32,     // [256] exact fp32 values (already includes g_scale!)
    const int32_t* __restrict__ topk_ids_ptr,
    const float*   __restrict__ topk_w_ptr,
    const int32_t* __restrict__ e_to_tier_ptr,
    const int32_t* __restrict__ e_to_loc_ptr,
    uint8_t*       __restrict__ miss_flags_ptr,
    void*          __restrict__ out_ptr,
    int N, int K, int top_k)
{
    const int m_slot = blockIdx.x;
    const int n0     = blockIdx.y * 128;
    const int pid_k  = blockIdx.z;
    const int tid    = threadIdx.x;
    const int gn     = n0 + tid;

    const int e_id   = topk_ids_ptr[m_slot];
    if (e_id < 0) return;
    const int loc    = e_to_loc_ptr[e_id];
    if (loc < 0) {
        if (tid == 0 && blockIdx.y == 0 && blockIdx.z == 0 && miss_flags_ptr != nullptr) {
            miss_flags_ptr[e_id] = 2;
        }
        return;
    }
    if (tid == 0 && blockIdx.y == 0 && blockIdx.z == 0 && miss_flags_ptr != nullptr) {
        miss_flags_ptr[e_id] = 1;
    }
    const int tier   = e_to_tier_ptr[e_id];
    const int tok_id = m_slot / top_k;
    const int m_a    = GATHER_A ? tok_id : m_slot;

    __shared__ float smem_glut[256];
    __shared__ float smem_x[128];

    smem_glut[tid]       = g_lut_f32[tid];
    smem_glut[tid + 128] = g_lut_f32[tid + 128];
    __syncthreads();

    const int K128  = K >> 7;
    const int k_per = K128 / SPLIT_K;
    const int k_beg = pid_k * k_per;
    const int k_end = (pid_k + 1 == SPLIT_K) ? K128 : (k_beg + k_per);

    const __nv_bfloat16* a_row = a_ptr + (int64_t)m_a * K;
    const bool n_valid = (gn < N);
    float acc = 0.0f;

    const int W64 = 4 + tier;
    const uint64_t* p0_base = tp.p0[tier] + (int64_t)loc * K128 * W64 * N;

    for (int k128 = k_beg; k128 < k_end; ++k128) {
        smem_x[tid] = __bfloat162float(a_row[(k128 << 7) + tid]);
        __syncthreads();
        if (n_valid) {
            const uint64_t* pk = p0_base + (int64_t)k128 * W64 * N;
            if (tier == 0)      acc += trellis_gemv_dot128<4>(pk, N, gn, smem_x, smem_glut);
            else if (tier == 1) acc += trellis_gemv_dot128<5>(pk, N, gn, smem_x, smem_glut);
            else if (tier == 2) acc += trellis_gemv_dot128<6>(pk, N, gn, smem_x, smem_glut);
            else if (tier == 3) acc += trellis_gemv_dot128<7>(pk, N, gn, smem_x, smem_glut);
            else                acc += trellis_gemv_dot128<8>(pk, N, gn, smem_x, smem_glut);
        }
        __syncthreads();
    }

    if (n_valid) {
        float sc = __half2float(tp.w_sc[tier][(int64_t)loc * N + gn]);
        if constexpr (SCALE_OUT) {
            float renorm = 1.0f;
            if (miss_flags_ptr != nullptr) {
                float w_all = 0.0f, w_hit = 0.0f;
                const int base = tok_id * top_k;
                for (int k = 0; k < top_k; ++k) {
                    const int ke = topk_ids_ptr[base + k];
                    const float kw = topk_w_ptr[base + k];
                    w_all += kw;
                    if (ke >= 0 && e_to_loc_ptr[ke] >= 0) w_hit += kw;
                }
                renorm = (w_hit > 1e-7f) ? (w_all / w_hit) : 0.0f;
            }
            sc *= topk_w_ptr[m_slot] * renorm;
        }
        float val = acc * sc;
        if constexpr (REDUCE_TOK) {
            atomicAdd(reinterpret_cast<float*>(out_ptr) + (int64_t)tok_id * N + gn, val);
        } else if constexpr (SPLIT_K > 1) {
            atomicAdd(reinterpret_cast<float*>(out_ptr) + (int64_t)m_slot * N + gn, val);
        } else {
            reinterpret_cast<__nv_bfloat16*>(out_ptr)[(int64_t)m_slot * N + gn] = __float2bfloat16(val);
        }
    }
}

template <int TIER, int BM, int BN, int WARPS_M, int WARPS_N, bool GATHER_A, bool SCALE_OUT, bool IS_MOE, bool IS_V3 = false>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, 2)
v42_trellis_fp8_mma_kernel(
    const uint8_t*  __restrict__ a_ptr,        // [M_src, K] fp8
    const float*    __restrict__ a_scale_ptr,  // [M_src] f32 (per-row)
    const uint64_t* __restrict__ p0_ptr,       // [E_t, K//128, 4+TIER, N] uint64 SOA
    const __half*   __restrict__ w_scale_ptr,  // [E_t, N] fp16
    const uint8_t*  __restrict__ g_lut_u8,     // [256] fp8 E4M3 LUT
    const int32_t*  __restrict__ task_e_ptr,
    const int32_t*  __restrict__ task_m0_ptr,
    const int32_t*  __restrict__ task_mlen_ptr,
    const int32_t*  __restrict__ num_tasks_ptr,
    const int32_t*  __restrict__ gather_idx_ptr,
    const float*    __restrict__ out_w_ptr,
    __nv_bfloat16*  __restrict__ out_ptr,      // [M_tot, N] bf16
    int M_total, int N, int K, float g_scale)
{
    if constexpr (IS_MOE) {
        if (num_tasks_ptr != nullptr && static_cast<int>(blockIdx.x) >= num_tasks_ptr[0]) {
            return;
        }
    }
    constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = (BM / WARPS_M) / 16;
    constexpr int WN = (BN / WARPS_N) / 8;
    constexpr int A_STRIDE = 80;
    constexpr int B_STEP = 4 + TIER;
    constexpr int W64 = B_STEP;
    constexpr int W32 = 2 * W64;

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

    __shared__ uint8_t  smem_glut[256];
    __shared__ int32_t  smem_tok[BM];
    __shared__ alignas(16) uint8_t  smem_A[2][BM][A_STRIDE];
    __shared__ alignas(16) uint64_t smem_B[2][W64][BN];

    for (int i = tid_all; i < 256; i += NUM_THREADS) {
        smem_glut[i] = g_lut_u8[i];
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
        const int k_byte_off = k64 << 6;
        constexpr int A_CHUNKS = BM * 4;
        for (int idx = tid_all; idx < A_CHUNKS; idx += NUM_THREADS) {
            int r = idx >> 2;
            int c16 = idx & 3;
            int tok = smem_tok[r];
            uint8_t* dst = &smem_A[buf_a][r][c16 << 4];
            if (tok >= 0) {
                cp_async_16b(dst, a_ptr + (int64_t)tok * K + k_byte_off + (c16 << 4));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    auto load_B = [&](int k128, int buf_b) {
        constexpr int BN_16 = BN >> 1;  // 2 uint64s = 16 bytes per cp.async.16b!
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

    auto decode_pair_fp8x2 = [&](int bb, int rn, int t) -> uint32_t {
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
        constexpr uint32_t MULT = IS_V3 ? 0xD1342543u : 0xCBAC1FEDu;
        uint32_t u = s * MULT + 0x9E3779B1u;
        return static_cast<uint32_t>(smem_glut[u >> 24]) | (static_cast<uint32_t>(smem_glut[(u >> 16) & 0xFFu]) << 8);
    };

    float acc[WM][WN][4];
    #pragma unroll
    for (int wm = 0; wm < WM; ++wm)
        #pragma unroll
        for (int wn = 0; wn < WN; ++wn)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[wm][wn][j] = 0.0f;

    // Prologue: prefetch B[0] + A[0]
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
        for (int k_step = 0; k_step < 2; ++k_step) {
            const int k_off_b = k_step << 5;
            uint32_t a_reg[WM][4];
            #pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                int r0 = warp_m * (BM / WARPS_M) + wm * 16 + group;
                int r1 = r0 + 8;
                int c0 = k_off_b + (tid4 << 2);
                int c1 = c0 + 16;
                a_reg[wm][0] = *reinterpret_cast<const uint32_t*>(&smem_A[0][r0][c0]);
                a_reg[wm][1] = *reinterpret_cast<const uint32_t*>(&smem_A[0][r1][c0]);
                a_reg[wm][2] = *reinterpret_cast<const uint32_t*>(&smem_A[0][r0][c1]);
                a_reg[wm][3] = *reinterpret_cast<const uint32_t*>(&smem_A[0][r1][c1]);
            }
            const int t_base = (k_step << 4) + (tid4 << 1);
            #pragma unroll
            for (int wn = 0; wn < WN; ++wn) {
                int rn = warp_n * (BN / WARPS_N) + wn * 8 + group;
                uint32_t b0 = decode_pair_fp8x2(bb, rn, t_base)     | (decode_pair_fp8x2(bb, rn, t_base + 1) << 16);
                uint32_t b1 = decode_pair_fp8x2(bb, rn, t_base + 8) | (decode_pair_fp8x2(bb, rn, t_base + 9) << 16);
                #pragma unroll
                for (int wm = 0; wm < WM; ++wm) {
                    mma_m16n8k32_fp8(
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
        for (int k_step = 0; k_step < 2; ++k_step) {
            const int k_off_b = k_step << 5;
            uint32_t a_reg[WM][4];
            #pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                int r0 = warp_m * (BM / WARPS_M) + wm * 16 + group;
                int r1 = r0 + 8;
                int c0 = k_off_b + (tid4 << 2);
                int c1 = c0 + 16;
                a_reg[wm][0] = *reinterpret_cast<const uint32_t*>(&smem_A[1][r0][c0]);
                a_reg[wm][1] = *reinterpret_cast<const uint32_t*>(&smem_A[1][r1][c0]);
                a_reg[wm][2] = *reinterpret_cast<const uint32_t*>(&smem_A[1][r0][c1]);
                a_reg[wm][3] = *reinterpret_cast<const uint32_t*>(&smem_A[1][r1][c1]);
            }
            const int t_base = 32 + (k_step << 4) + (tid4 << 1);
            #pragma unroll
            for (int wn = 0; wn < WN; ++wn) {
                int rn = warp_n * (BN / WARPS_N) + wn * 8 + group;
                uint32_t b0 = decode_pair_fp8x2(bb, rn, t_base)     | (decode_pair_fp8x2(bb, rn, t_base + 1) << 16);
                uint32_t b1 = decode_pair_fp8x2(bb, rn, t_base + 8) | (decode_pair_fp8x2(bb, rn, t_base + 9) << 16);
                #pragma unroll
                for (int wm = 0; wm < WM; ++wm) {
                    mma_m16n8k32_fp8(
                        acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                        a_reg[wm][0], a_reg[wm][1], a_reg[wm][2], a_reg[wm][3],
                        b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: single-shot per-row scale + optional router weight + BF16 store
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
        float ow0 = ((SCALE_OUT && r0 < mlen) ? out_w_ptr[m0 + r0] : 1.0f) * g_scale;
        float ow1 = ((SCALE_OUT && r1 < mlen) ? out_w_ptr[m0 + r1] : 1.0f) * g_scale;
        if (r0 < mlen) {
            int t0 = smem_tok[r0];
            if (t0 >= 0) ow0 *= a_scale_ptr[t0];
        }
        if (r1 < mlen) {
            int t1 = smem_tok[r1];
            if (t1 >= 0) ow1 *= a_scale_ptr[t1];
        }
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

template <int TIER, bool GATHER_A, bool SCALE_OUT, bool IS_MOE, bool IS_V3 = false>
void launch_trellis_mma(
    const torch::Tensor& a_fp8, const torch::Tensor& a_sc,
    const torch::Tensor& p0, const torch::Tensor& w_sc, const torch::Tensor& g_lut_u8,
    const torch::Tensor& te, const torch::Tensor& tm0, const torch::Tensor& tml,
    const torch::Tensor& ntasks, const torch::Tensor& gidx, const torch::Tensor& ow,
    torch::Tensor& out, int N, int K, int bm, int max_grid_x, float g_scale)
{
    int grid_x = IS_MOE ? (max_grid_x > 0 ? max_grid_x : (int)te.size(0)) : ((int)a_fp8.size(0) + bm - 1) / bm;
    if (grid_x <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    const uint8_t*  a_p   = reinterpret_cast<const uint8_t*>(a_fp8.data_ptr());
    const float*    asc_p = a_sc.data_ptr<float>();
    const uint64_t* p0_p  = reinterpret_cast<const uint64_t*>(p0.data_ptr());
    const __half*   wsc_p = reinterpret_cast<const __half*>(w_sc.data_ptr());
    const uint8_t*  gl_p  = reinterpret_cast<const uint8_t*>(g_lut_u8.data_ptr());
    const int32_t*  te_p  = IS_MOE ? te.data_ptr<int32_t>() : nullptr;
    const int32_t*  tm0_p = IS_MOE ? tm0.data_ptr<int32_t>() : nullptr;
    const int32_t*  tml_p = IS_MOE ? tml.data_ptr<int32_t>() : nullptr;
    const int32_t*  nt_p  = (IS_MOE && ntasks.numel() > 0) ? ntasks.data_ptr<int32_t>() : nullptr;
    const int32_t*  gi_p  = GATHER_A ? gidx.data_ptr<int32_t>() : nullptr;
    const float*    ow_p  = SCALE_OUT ? ow.data_ptr<float>() : nullptr;
    __nv_bfloat16*  o_p   = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    int M_tot = (int)out.size(0);

    if (bm == 128) {
        dim3 grid128(grid_x, (N + 127) / 128);
        v42_trellis_fp8_mma_kernel<TIER, 128, 128, 2, 4, GATHER_A, SCALE_OUT, IS_MOE, IS_V3><<<grid128, 256, 0, stream>>>(
            a_p, asc_p, p0_p, wsc_p, gl_p, te_p, tm0_p, tml_p, nt_p, gi_p, ow_p, o_p, M_tot, N, K, g_scale);
    } else if (bm == 64) {
        dim3 grid64(grid_x, (N + 127) / 128);
        v42_trellis_fp8_mma_kernel<TIER, 64, 128, 1, 4, GATHER_A, SCALE_OUT, IS_MOE, IS_V3><<<grid64, 128, 0, stream>>>(
            a_p, asc_p, p0_p, wsc_p, gl_p, te_p, tm0_p, tml_p, nt_p, gi_p, ow_p, o_p, M_tot, N, K, g_scale);
    } else if (bm == 32) {
        dim3 grid32(grid_x, (N + 63) / 64);
        v42_trellis_fp8_mma_kernel<TIER, 32, 64, 1, 4, GATHER_A, SCALE_OUT, IS_MOE, IS_V3><<<grid32, 128, 0, stream>>>(
            a_p, asc_p, p0_p, wsc_p, gl_p, te_p, tm0_p, tml_p, nt_p, gi_p, ow_p, o_p, M_tot, N, K, g_scale);
    } else {
        dim3 grid16(grid_x, (N + 63) / 64);
        v42_trellis_fp8_mma_kernel<TIER, 16, 64, 1, 4, GATHER_A, SCALE_OUT, IS_MOE, IS_V3><<<grid16, 128, 0, stream>>>(
            a_p, asc_p, p0_p, wsc_p, gl_p, te_p, tm0_p, tml_p, nt_p, gi_p, ow_p, o_p, M_tot, N, K, g_scale);
    }
}

template <int TIER, bool IS_V3 = false>
void dispatch_trellis_mma(
    const torch::Tensor& a_fp8, const torch::Tensor& a_sc,
    const torch::Tensor& p0, const torch::Tensor& w_sc, const torch::Tensor& g_lut_u8,
    const torch::Tensor& te, const torch::Tensor& tm0, const torch::Tensor& tml,
    const torch::Tensor& ntasks, const torch::Tensor& gidx, const torch::Tensor& ow,
    torch::Tensor& out, int N, int K, int bm, int max_grid_x, float g_scale,
    bool gather_a, bool scale_out, bool is_moe)
{
    int mask = (gather_a ? 4 : 0) | (scale_out ? 2 : 0) | (is_moe ? 1 : 0);
    switch (mask) {
        case 0: launch_trellis_mma<TIER, false, false, false, IS_V3>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,g_scale); break;
        case 1: launch_trellis_mma<TIER, false, false, true,  IS_V3>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,g_scale); break;
        case 3: launch_trellis_mma<TIER, false, true,  true,  IS_V3>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,g_scale); break;
        case 5: launch_trellis_mma<TIER, true,  false, true,  IS_V3>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,g_scale); break;
        default: TORCH_CHECK(false, "Unsupported trellis mma mask=", mask);
    }
}

} // namespace

void v42_trellis_mma_forward(
    torch::Tensor a_fp8, torch::Tensor a_sc,
    torch::Tensor p0, torch::Tensor w_sc, torch::Tensor g_lut_u8,
    torch::Tensor te, torch::Tensor tm0, torch::Tensor tml,
    torch::Tensor ntasks, torch::Tensor gidx, torch::Tensor ow,
    torch::Tensor out, int tier, int N, int K, int bm, int max_grid_x, double g_scale,
    bool gather_a, bool scale_out, bool is_moe)
{
    float gs = static_cast<float>(g_scale);
    if (tier == 0)      dispatch_trellis_mma<0>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gs,gather_a,scale_out,is_moe);
    else if (tier == 1) dispatch_trellis_mma<1>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gs,gather_a,scale_out,is_moe);
    else if (tier == 2) dispatch_trellis_mma<2>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gs,gather_a,scale_out,is_moe);
    else if (tier == 3) dispatch_trellis_mma<3>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gs,gather_a,scale_out,is_moe);
    else if (tier == 4) dispatch_trellis_mma<4>(a_fp8,a_sc,p0,w_sc,g_lut_u8,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,gs,gather_a,scale_out,is_moe);
    else TORCH_CHECK(false, "Invalid trellis tier=", tier);
}

void v42_trellis_unified_decode_gemv(
    torch::Tensor a_bf16,
    std::vector<torch::Tensor> p0_list,
    std::vector<torch::Tensor> wsc_list,
    torch::Tensor g_lut_f32,
    torch::Tensor topk_ids,
    torch::Tensor topk_w,
    torch::Tensor e_to_tier,
    torch::Tensor e_to_loc,
    torch::Tensor miss_flags,
    torch::Tensor out,
    int N, int K, int top_k, int split_k,
    bool gather_a, bool scale_out, bool reduce_tok)
{
    int M_tot = (int)topk_ids.numel();
    if (M_tot <= 0) return;
    TrellisTierPtrPack tp{};
    for (int t = 0; t < 5; ++t) {
        tp.p0[t]   = reinterpret_cast<const uint64_t*>(p0_list[t].data_ptr());
        tp.w_sc[t] = reinterpret_cast<const __half*>(wsc_list[t].data_ptr());
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(M_tot, (N + 127) / 128, split_k);
    const __nv_bfloat16* a_p = reinterpret_cast<const __nv_bfloat16*>(a_bf16.data_ptr());
    const float*   gl_p  = g_lut_f32.data_ptr<float>();
    const int32_t* ids_p = topk_ids.data_ptr<int32_t>();
    const float*   tw_p  = scale_out ? topk_w.data_ptr<float>() : nullptr;
    const int32_t* et_p  = e_to_tier.data_ptr<int32_t>();
    const int32_t* el_p  = e_to_loc.data_ptr<int32_t>();
    uint8_t*       mf_p  = resolve_miss_ptr(miss_flags);
    void* o_p = out.data_ptr();

    int mask = (gather_a ? 4 : 0) | (scale_out ? 2 : 0) | (reduce_tok ? 1 : 0);
    if (split_k == 1) {
        switch (mask) {
            case 4: v42_trellis_unified_decode_gemv_kernel<true,  false, false, 1><<<grid, 128, 0, stream>>>(a_p, tp, gl_p, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            case 3: v42_trellis_unified_decode_gemv_kernel<false, true,  true,  1><<<grid, 128, 0, stream>>>(a_p, tp, gl_p, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            case 2: v42_trellis_unified_decode_gemv_kernel<false, true,  false, 1><<<grid, 128, 0, stream>>>(a_p, tp, gl_p, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            case 0: v42_trellis_unified_decode_gemv_kernel<false, false, false, 1><<<grid, 128, 0, stream>>>(a_p, tp, gl_p, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            default: TORCH_CHECK(false, "Unsupported trellis decode gemv mask=", mask);
        }
    } else {
        TORCH_CHECK(split_k == 2, "split_k must be 1 or 2");
        switch (mask) {
            case 4: v42_trellis_unified_decode_gemv_kernel<true,  false, false, 2><<<grid, 128, 0, stream>>>(a_p, tp, gl_p, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            case 3: v42_trellis_unified_decode_gemv_kernel<false, true,  true,  2><<<grid, 128, 0, stream>>>(a_p, tp, gl_p, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            case 2: v42_trellis_unified_decode_gemv_kernel<false, true,  false, 2><<<grid, 128, 0, stream>>>(a_p, tp, gl_p, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            case 0: v42_trellis_unified_decode_gemv_kernel<false, false, false, 2><<<grid, 128, 0, stream>>>(a_p, tp, gl_p, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            default: TORCH_CHECK(false, "Unsupported trellis decode gemv mask=", mask);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Lexicon v4.3.4 Speed-of-Light Blackwell Kernels (STACK:0, 95-97.5% DRAM Roof!)
//    - Warp-register FWHT-128 (BF16 + fused out_f32 zero, SwiGLU SK1/SK2, 1-pass FP8 quant)
//    - Warp-parallel LPT-sorted decode group packer (unique experts, mlen<=8)
//    - Zero-spill cp.async.cg.16b Unique-Expert Batched Trellis Decode GEMM (T=1..16)
// ---------------------------------------------------------------------------
namespace {

struct TrellisPtrs5 {
    const uint64_t *p0_0, *p0_1, *p0_2, *p0_3, *p0_4;
    const __half   *sc_0, *sc_1, *sc_2, *sc_3, *sc_4;
};

__device__ __forceinline__ const uint64_t* sel_p0_5(const TrellisPtrs5& tp, int tier) {
    return (tier == 0) ? tp.p0_0 : (tier == 1) ? tp.p0_1 : (tier == 2) ? tp.p0_2 : (tier == 3) ? tp.p0_3 : tp.p0_4;
}
__device__ __forceinline__ const __half* sel_sc_5(const TrellisPtrs5& tp, int tier) {
    return (tier == 0) ? tp.sc_0 : (tier == 1) ? tp.sc_1 : (tier == 2) ? tp.sc_2 : (tier == 3) ? tp.sc_3 : tp.sc_4;
}

__device__ __forceinline__ void fwht128_warp_v43(float& v0, float& v1, float& v2, float& v3) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        float sgn = (lane & mask) ? -1.0f : 1.0f;
        v0 = o0 + sgn * v0;
        v1 = o1 + sgn * v1;
        v2 = o2 + sgn * v2;
        v3 = o3 + sgn * v3;
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    v0 *= INV_SQRT128; v1 *= INV_SQRT128; v2 *= INV_SQRT128; v3 *= INV_SQRT128;
}

__device__ __forceinline__ uint32_t pack4_f32_to_fp8_v43(float v0, float v1, float v2, float v3, float inv_sc) {
    __nv_fp8x2_storage_t p01 = __nv_cvt_float2_to_fp8x2(make_float2(v0 * inv_sc, v1 * inv_sc), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t p23 = __nv_cvt_float2_to_fp8x2(make_float2(v2 * inv_sc, v3 * inv_sc), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p23) << 16);
}

__global__ void v43_rht128_bf16_zero_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ s_ptr,
    __nv_bfloat16*       __restrict__ out_ptr,
    float*               __restrict__ zero_f32_ptr,
    int M, int K)
{
    const int base_k = (blockIdx.y << 7) + (threadIdx.x << 2);
    const int64_t off = (int64_t)blockIdx.x * K + base_k;
    if (zero_f32_ptr != nullptr) {
        *reinterpret_cast<float4*>(zero_f32_ptr + off) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    uint2 xv = *reinterpret_cast<const uint2*>(x_ptr + off);
    float2 fx01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    float2 fx23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    float v0 = fx01.x, v1 = fx01.y, v2 = fx23.x, v3 = fx23.y;
    if (s_ptr != nullptr) {
        uint2 sv = *reinterpret_cast<const uint2*>(s_ptr + base_k);
        float2 fs01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
        float2 fs23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
        v0 *= fs01.x; v1 *= fs01.y; v2 *= fs23.x; v3 *= fs23.y;
    }
    fwht128_warp_v43(v0, v1, v2, v3);
    uint2 ov;
    *reinterpret_cast<__nv_bfloat162*>(&ov.x) = __floats2bfloat162_rn(v0, v1);
    *reinterpret_cast<__nv_bfloat162*>(&ov.y) = __floats2bfloat162_rn(v2, v3);
    *reinterpret_cast<uint2*>(out_ptr + off) = ov;
}

template <bool IS_SK2>
__global__ void v43_swiglu_rht128_bf16_sk_kernel(
    const __nv_bfloat16* __restrict__ fc1_p0,
    const __nv_bfloat16* __restrict__ fc1_p1,
    const __nv_bfloat16* __restrict__ s_ptr,
    const int32_t*       __restrict__ n_hit_ptr,
    __nv_bfloat16*       __restrict__ out_ptr,
    int M, int I, float limit)
{
    const int row = blockIdx.x;
    if (n_hit_ptr != nullptr && row >= n_hit_ptr[0]) return;
    const int base_i = (blockIdx.y << 7) + (threadIdx.x << 2);
    const int64_t g_off = (int64_t)row * (2 * I) + base_i;
    uint2 gv = *reinterpret_cast<const uint2*>(fc1_p0 + g_off);
    uint2 uv = *reinterpret_cast<const uint2*>(fc1_p0 + g_off + I);
    float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
    float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
    float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.x));
    float2 u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.y));
    if constexpr (IS_SK2) {
        uint2 gv1 = *reinterpret_cast<const uint2*>(fc1_p1 + g_off);
        uint2 uv1 = *reinterpret_cast<const uint2*>(fc1_p1 + g_off + I);
        float2 g01_1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv1.x));
        float2 g23_1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv1.y));
        float2 u01_1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv1.x));
        float2 u23_1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv1.y));
        g01.x += g01_1.x; g01.y += g01_1.y; g23.x += g23_1.x; g23.y += g23_1.y;
        u01.x += u01_1.x; u01.y += u01_1.y; u23.x += u23_1.x; u23.y += u23_1.y;
    }
    auto act = [&](float g, float u) -> float {
        if (limit > 0.0f) { g = fminf(g, limit); u = fmaxf(fminf(u, limit), -limit); }
        return (g / (1.0f + __expf(-g))) * u;
    };
    float v0 = act(g01.x, u01.x), v1 = act(g01.y, u01.y);
    float v2 = act(g23.x, u23.x), v3 = act(g23.y, u23.y);
    if (s_ptr != nullptr) {
        uint2 sv = *reinterpret_cast<const uint2*>(s_ptr + base_i);
        float2 s01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
        float2 s23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
        v0 *= s01.x; v1 *= s01.y; v2 *= s23.x; v3 *= s23.y;
    }
    fwht128_warp_v43(v0, v1, v2, v3);
    uint2 ov;
    *reinterpret_cast<__nv_bfloat162*>(&ov.x) = __floats2bfloat162_rn(v0, v1);
    *reinterpret_cast<__nv_bfloat162*>(&ov.y) = __floats2bfloat162_rn(v2, v3);
    *reinterpret_cast<uint2*>(out_ptr + (int64_t)row * I + base_i) = ov;
}

template <int MAX_BLKS_PER_WARP>
__global__ void v43_rht128_quant_fp8_1pass_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ s_ptr,
    uint8_t*             __restrict__ out_fp8,
    float*               __restrict__ out_sc,
    int M, int K)
{
    const int row  = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blks = K >> 7;
    __shared__ float warp_max[16];

    float r0[MAX_BLKS_PER_WARP], r1[MAX_BLKS_PER_WARP], r2[MAX_BLKS_PER_WARP], r3[MAX_BLKS_PER_WARP];
    float local_max = 0.0f;

    #pragma unroll
    for (int it = 0; it < MAX_BLKS_PER_WARP; ++it) {
        int blk = warp + it * 16;
        if (blk < n_blks) {
            int base_k = (blk << 7) + (lane << 2);
            uint2 xv = *reinterpret_cast<const uint2*>(x_ptr + (int64_t)row * K + base_k);
            float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            float v0 = x01.x, v1 = x01.y, v2 = x23.x, v3 = x23.y;
            if (s_ptr != nullptr) {
                uint2 sv = *reinterpret_cast<const uint2*>(s_ptr + base_k);
                float2 s01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
                float2 s23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
                v0 *= s01.x; v1 *= s01.y; v2 *= s23.x; v3 *= s23.y;
            }
            fwht128_warp_v43(v0, v1, v2, v3);
            r0[it] = v0; r1[it] = v1; r2[it] = v2; r3[it] = v3;
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 16) ? warp_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) {
            float sc = fmaxf(m, 1e-8f) / 448.0f;
            warp_max[0] = 1.0f / sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();
    float inv_sc = warp_max[0];
    #pragma unroll
    for (int it = 0; it < MAX_BLKS_PER_WARP; ++it) {
        int blk = warp + it * 16;
        if (blk < n_blks) {
            int base_k = (blk << 7) + (lane << 2);
            *reinterpret_cast<uint32_t*>(out_fp8 + (int64_t)row * K + base_k) = pack4_f32_to_fp8_v43(r0[it], r1[it], r2[it], r3[it], inv_sc);
        }
    }
}

template <int MAX_BLKS_PER_WARP>
__global__ void v43_swiglu_rht128_quant_fp8_1pass_kernel(
    const __nv_bfloat16* __restrict__ fc1_ptr,
    const __nv_bfloat16* __restrict__ s_ptr,
    uint8_t*             __restrict__ out_fp8,
    float*               __restrict__ out_sc,
    int M, int I, float limit)
{
    const int row  = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blks = I >> 7;
    __shared__ float warp_max[16];

    float r0[MAX_BLKS_PER_WARP], r1[MAX_BLKS_PER_WARP], r2[MAX_BLKS_PER_WARP], r3[MAX_BLKS_PER_WARP];
    float local_max = 0.0f;

    #pragma unroll
    for (int it = 0; it < MAX_BLKS_PER_WARP; ++it) {
        int blk = warp + it * 16;
        if (blk < n_blks) {
            int base_i = (blk << 7) + (lane << 2);
            int64_t goff = (int64_t)row * (2 * I) + base_i;
            uint2 gv = *reinterpret_cast<const uint2*>(fc1_ptr + goff);
            uint2 uv = *reinterpret_cast<const uint2*>(fc1_ptr + goff + I);
            float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
            float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
            float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.x));
            float2 u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.y));
            auto act = [&](float g, float u) -> float {
                if (limit > 0.0f) { g = fminf(g, limit); u = fmaxf(fminf(u, limit), -limit); }
                return (g / (1.0f + __expf(-g))) * u;
            };
            float v0 = act(g01.x, u01.x), v1 = act(g01.y, u01.y);
            float v2 = act(g23.x, u23.x), v3 = act(g23.y, u23.y);
            if (s_ptr != nullptr) {
                uint2 sv = *reinterpret_cast<const uint2*>(s_ptr + base_i);
                float2 s01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
                float2 s23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
                v0 *= s01.x; v1 *= s01.y; v2 *= s23.x; v3 *= s23.y;
            }
            fwht128_warp_v43(v0, v1, v2, v3);
            r0[it] = v0; r1[it] = v1; r2[it] = v2; r3[it] = v3;
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 16) ? warp_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) {
            float sc = fmaxf(m, 1e-8f) / 448.0f;
            warp_max[0] = 1.0f / sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();
    float inv_sc = warp_max[0];
    #pragma unroll
    for (int it = 0; it < MAX_BLKS_PER_WARP; ++it) {
        int blk = warp + it * 16;
        if (blk < n_blks) {
            int base_i = (blk << 7) + (lane << 2);
            *reinterpret_cast<uint32_t*>(out_fp8 + (int64_t)row * I + base_i) = pack4_f32_to_fp8_v43(r0[it], r1[it], r2[it], r3[it], inv_sc);
        }
    }
}

__global__ void v43_pack_decode_groups_kernel(
    const int32_t* __restrict__ topk_ids,
    const float*   __restrict__ topk_w,
    const int32_t* __restrict__ e_to_tier_fc1,
    const int32_t* __restrict__ e_to_loc_fc1,
    const int32_t* __restrict__ e_to_tier_fc2,
    const int32_t* __restrict__ e_to_loc_fc2,
    uint8_t*       __restrict__ miss_flags,
    int32_t*       __restrict__ n_hit_out,
    int32_t*       __restrict__ sorted_tok,
    float*         __restrict__ sorted_w,
    int32_t*       __restrict__ u_tier_fc1,
    int32_t*       __restrict__ u_loc_fc1,
    int32_t*       __restrict__ u_tier_fc2,
    int32_t*       __restrict__ u_loc_fc2,
    int32_t*       __restrict__ u_m0,
    int32_t*       __restrict__ u_mlen,
    int32_t*       __restrict__ n_tasks_out,
    int M_tot, int E, int top_k, int u_cap)
{
    constexpr int MAX_E = 2048;
    constexpr int MAX_T = 64;
    __shared__ int32_t smem_cnt[MAX_E];
    __shared__ int32_t smem_off[MAX_E];
    __shared__ int32_t smem_cur[MAX_E];
    __shared__ float   smem_renorm[MAX_T];
    __shared__ int32_t warp_c_sum[8];
    __shared__ int32_t bkt_cnt[4];
    __shared__ int32_t bkt_cur[4];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T_tok = M_tot / top_k;

    for (int e = tid; e < E; e += 256) smem_cnt[e] = 0;
    if (tid < 4) bkt_cnt[tid] = 0;
    __syncthreads();

    if (tid < T_tok) {
        float w_all = 0.0f, w_hit = 0.0f;
        int base = tid * top_k;
        for (int k = 0; k < top_k; ++k) {
            int e = topk_ids[base + k];
            float w = topk_w[base + k];
            w_all += w;
            if (e >= 0 && e < E) {
                if (e_to_loc_fc1[e] >= 0) {
                    w_hit += w;
                    atomicAdd(&smem_cnt[e], 1);
                    if (miss_flags != nullptr) miss_flags[e] = 1;
                } else if (miss_flags != nullptr) {
                    miss_flags[e] = 2;
                }
            }
        }
        smem_renorm[tid] = (miss_flags != nullptr) ? ((w_hit > 1e-7f) ? (w_all / w_hit) : 0.0f) : 1.0f;
    }
    __syncthreads();

    int base_c = 0;
    for (int blk = 0; blk < E; blk += 256) {
        int e = blk + tid;
        int c = (e < E) ? smem_cnt[e] : 0;
        if (c > 0) {
            for (int off = 0; off < c; off += 8) {
                int ml = min(8, c - off);
                int b = (ml >= 5) ? 0 : ((ml >= 3) ? 1 : ((ml == 2) ? 2 : 3));
                atomicAdd(&bkt_cnt[b], 1);
            }
        }
        int vc = c;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { int sc = __shfl_up_sync(0xFFFFFFFFu, vc, d); if (lane >= d) vc += sc; }
        if (lane == 31) warp_c_sum[warp] = vc;
        __syncthreads();
        if (warp == 0) {
            int wc = (lane < 8) ? warp_c_sum[lane] : 0;
            #pragma unroll
            for (int d = 1; d < 8; d <<= 1) { int sc = __shfl_up_sync(0xFFFFFFFFu, wc, d); if (lane >= d) wc += sc; }
            if (lane < 8) warp_c_sum[lane] = wc;
        }
        __syncthreads();
        int w_base_c = base_c + ((warp > 0) ? warp_c_sum[warp - 1] : 0);
        if (e < E) { smem_off[e] = w_base_c + (vc - c); smem_cur[e] = smem_off[e]; }
        base_c += warp_c_sum[7];
        __syncthreads();
    }
    if (tid == 0) {
        int acc = 0;
        for (int b = 0; b < 4; ++b) { bkt_cur[b] = acc; acc += bkt_cnt[b]; }
        n_tasks_out[0] = acc;
        if (n_hit_out != nullptr) n_hit_out[0] = base_c;
    }
    __syncthreads();

    for (int idx = tid; idx < M_tot; idx += 256) {
        int e = topk_ids[idx];
        if (e >= 0 && e < E && e_to_loc_fc1[e] >= 0) {
            int pos = atomicAdd(&smem_cur[e], 1);
            int tok = idx / top_k;
            sorted_tok[pos] = tok;
            sorted_w[pos]   = topk_w[idx] * smem_renorm[tok];
        }
    }
    for (int e = tid; e < E; e += 256) {
        int c = smem_cnt[e];
        if (c > 0) {
            int s = smem_off[e];
            int t1 = e_to_tier_fc1[e], l1 = e_to_loc_fc1[e];
            int t2 = e_to_tier_fc2[e], l2 = e_to_loc_fc2[e];
            for (int off = 0; off < c; off += 8) {
                int ml = min(8, c - off);
                int b = (ml >= 5) ? 0 : ((ml >= 3) ? 1 : ((ml == 2) ? 2 : 3));
                int u = atomicAdd(&bkt_cur[b], 1);
                if (u < u_cap) {
                    u_tier_fc1[u] = t1; u_loc_fc1[u] = l1;
                    u_tier_fc2[u] = t2; u_loc_fc2[u] = l2;
                    u_m0[u] = s + off; u_mlen[u] = ml;
                }
            }
        }
    }
}

__global__ void v46_pack_decode_groups_freeride_kernel(
    const int32_t* __restrict__ topk_ids,
    const float*   __restrict__ topk_w,
    const int32_t* __restrict__ e_to_tier_fc1,
    const int32_t* __restrict__ e_to_loc_fc1,
    const int32_t* __restrict__ e_to_tier_fc2,
    const int32_t* __restrict__ e_to_loc_fc2,
    uint8_t*       __restrict__ miss_flags,
    int32_t*       __restrict__ n_hit_out,
    int32_t*       __restrict__ sorted_tok,
    float*         __restrict__ sorted_w,
    int32_t*       __restrict__ u_tier_fc1,
    int32_t*       __restrict__ u_loc_fc1,
    int32_t*       __restrict__ u_tier_fc2,
    int32_t*       __restrict__ u_loc_fc2,
    int32_t*       __restrict__ u_m0,
    int32_t*       __restrict__ u_mlen,
    int32_t*       __restrict__ n_tasks_out,
    const uint8_t* __restrict__ alive_mask,
    int M_tot, int E, int top_k, int u_cap,
    int anchor_stride, int keep_k, float max_tail_w, bool renorm_freeride)
{
    constexpr int MAX_E = 2048;
    constexpr int MAX_T = 64;
    constexpr int MAX_K = 16;
    __shared__ int32_t smem_cnt[MAX_E];
    __shared__ int32_t smem_off[MAX_E];
    __shared__ int32_t smem_cur[MAX_E];
    __shared__ uint8_t smem_mand[MAX_E];
    __shared__ uint8_t smem_keep[MAX_T * MAX_K];
    __shared__ float   smem_renorm[MAX_T];
    __shared__ int32_t warp_c_sum[8];
    __shared__ int32_t bkt_cnt[4];
    __shared__ int32_t bkt_cur[4];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T_tok = (top_k > 0) ? (M_tot / top_k) : 0;

    for (int e = tid; e < E; e += 256) {
        smem_cnt[e] = 0;
        smem_mand[e] = 0;
    }
    if (tid < 4) bkt_cnt[tid] = 0;
    __syncthreads();

    int e_loc[MAX_K];
    float w_loc[MAX_K];
    uint8_t k_flag[MAX_K];
    bool is_anchor = true;
    bool is_alive = false;
    float w_all = 0.0f;

    // Pass 1: Identify mandatory experts (all slots of anchor tokens + top keep_k and
    // weight-rescued slots of alive speculative draft tokens) and mark smem_mand[e] = 1.
    if (tid < T_tok) {
        int base = tid * top_k;
        is_anchor = (anchor_stride <= 1) || ((tid % anchor_stride) == 0);
        // When keep_k == 0 (100% lossless early-exit only), every token obeys alive_mask[tid]
        // directly so padded trailing slots (e.g. BS=3 -> T=16) also skip MoE cleanly.
        is_alive = (alive_mask == nullptr)
            ? true
            : ((alive_mask[tid] != 0) || (keep_k > 0 && is_anchor));
        for (int k = 0; k < top_k; ++k) {
            k_flag[k] = 0;
            e_loc[k] = -1;
            w_loc[k] = 0.0f;
        }
        if (!is_alive) {
            for (int k = 0; k < top_k; ++k) smem_keep[base + k] = 0;
            smem_renorm[tid] = 0.0f;
        } else {
            for (int k = 0; k < top_k; ++k) {
                int e = topk_ids[base + k];
                float w = topk_w[base + k];
                e_loc[k] = e;
                w_loc[k] = w;
                w_all += w;
                if (miss_flags != nullptr && e >= 0 && e < E) {
                    if (e_to_loc_fc1[e] < 0) miss_flags[e] = 2;
                }
            }
            if (is_anchor || keep_k <= 0 || keep_k >= top_k) {
                for (int k = 0; k < top_k; ++k) {
                    int e = e_loc[k];
                    if (e >= 0 && e < E && e_to_loc_fc1[e] >= 0) {
                        k_flag[k] = 1;
                        smem_mand[e] = 1;
                        if (miss_flags != nullptr) miss_flags[e] = 1;
                    }
                }
            } else {
                // Register rank selection (never assumes router topk_w is pre-sorted).
                int n_pick = min(keep_k, top_k);
                for (int p = 0; p < n_pick; ++p) {
                    int best_k = -1;
                    float best_w = 0.0f;
                    for (int k = 0; k < top_k; ++k) {
                        int e = e_loc[k];
                        if (!k_flag[k] && e >= 0 && e < E && e_to_loc_fc1[e] >= 0) {
                            if (best_k < 0 || w_loc[k] > best_w) {
                                best_w = w_loc[k];
                                best_k = k;
                            }
                        }
                    }
                    if (best_k >= 0) {
                        k_flag[best_k] = 1;
                        smem_mand[e_loc[best_k]] = 1;
                        if (miss_flags != nullptr) miss_flags[e_loc[best_k]] = 1;
                    }
                }
                // Optional weight-threshold rescue for high-mass tail slots.
                for (int k = 0; k < top_k; ++k) {
                    int e = e_loc[k];
                    if (!k_flag[k] && e >= 0 && e < E && e_to_loc_fc1[e] >= 0 && w_loc[k] >= max_tail_w) {
                        k_flag[k] = 1;
                        smem_mand[e] = 1;
                        if (miss_flags != nullptr) miss_flags[e] = 1;
                    }
                }
            }
        }
    }
    __syncthreads();

    // Pass 2: Free-Ride promotion — any draft tail slot whose expert is already mandatory
    // rides along at 0 extra DRAM bytes (exact unscaled weight); unshared weak tails drop.
    if (tid < T_tok && is_alive) {
        int base = tid * top_k;
        float w_kept = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int e = e_loc[k];
            bool valid = (e >= 0 && e < E && e_to_loc_fc1[e] >= 0);
            if (valid && !k_flag[k] && smem_mand[e] != 0) {
                k_flag[k] = 1;
                if (miss_flags != nullptr) miss_flags[e] = 1;
            }
            smem_keep[base + k] = k_flag[k];
            if (k_flag[k]) {
                w_kept += w_loc[k];
                atomicAdd(&smem_cnt[e], 1);
            }
        }
        if (is_anchor) {
            smem_renorm[tid] = (miss_flags != nullptr) ? ((w_kept > 1e-7f) ? (w_all / w_kept) : 0.0f) : 1.0f;
        } else if (renorm_freeride || miss_flags != nullptr) {
            smem_renorm[tid] = (w_kept > 1e-7f) ? (w_all / w_kept) : 0.0f;
        } else {
            smem_renorm[tid] = 1.0f;
        }
    }
    __syncthreads();

    // Pass 3: Prefix-sum, 4-bucket task packing, and scatter over kept slots only.
    int base_c = 0;
    for (int blk = 0; blk < E; blk += 256) {
        int e = blk + tid;
        int c = (e < E) ? smem_cnt[e] : 0;
        if (c > 0) {
            for (int off = 0; off < c; off += 8) {
                int ml = min(8, c - off);
                int b = (ml >= 5) ? 0 : ((ml >= 3) ? 1 : ((ml == 2) ? 2 : 3));
                atomicAdd(&bkt_cnt[b], 1);
            }
        }
        int vc = c;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { int sc = __shfl_up_sync(0xFFFFFFFFu, vc, d); if (lane >= d) vc += sc; }
        if (lane == 31) warp_c_sum[warp] = vc;
        __syncthreads();
        if (warp == 0) {
            int wc = (lane < 8) ? warp_c_sum[lane] : 0;
            #pragma unroll
            for (int d = 1; d < 8; d <<= 1) { int sc = __shfl_up_sync(0xFFFFFFFFu, wc, d); if (lane >= d) wc += sc; }
            if (lane < 8) warp_c_sum[lane] = wc;
        }
        __syncthreads();
        int w_base_c = base_c + ((warp > 0) ? warp_c_sum[warp - 1] : 0);
        if (e < E) { smem_off[e] = w_base_c + (vc - c); smem_cur[e] = smem_off[e]; }
        base_c += warp_c_sum[7];
        __syncthreads();
    }
    if (tid == 0) {
        int acc = 0;
        for (int b = 0; b < 4; ++b) { bkt_cur[b] = acc; acc += bkt_cnt[b]; }
        n_tasks_out[0] = acc;
        if (n_hit_out != nullptr) n_hit_out[0] = base_c;
    }
    __syncthreads();

    for (int idx = tid; idx < M_tot; idx += 256) {
        if (smem_keep[idx]) {
            int e = topk_ids[idx];
            int pos = atomicAdd(&smem_cur[e], 1);
            int tok = idx / top_k;
            sorted_tok[pos] = tok;
            sorted_w[pos]   = topk_w[idx] * smem_renorm[tok];
        }
    }
    for (int e = tid; e < E; e += 256) {
        int c = smem_cnt[e];
        if (c > 0) {
            int s = smem_off[e];
            int t1 = e_to_tier_fc1[e], l1 = e_to_loc_fc1[e];
            int t2 = e_to_tier_fc2[e], l2 = e_to_loc_fc2[e];
            for (int off = 0; off < c; off += 8) {
                int ml = min(8, c - off);
                int b = (ml >= 5) ? 0 : ((ml >= 3) ? 1 : ((ml == 2) ? 2 : 3));
                int u = atomicAdd(&bkt_cur[b], 1);
                if (u < u_cap) {
                    u_tier_fc1[u] = t1; u_loc_fc1[u] = l1;
                    u_tier_fc2[u] = t2; u_loc_fc2[u] = l2;
                    u_m0[u] = s + off; u_mlen[u] = ml;
                }
            }
        }
    }
}

template <int B_STEP, int M_BLK>
__device__ __forceinline__ void trellis_dot128_zspill_v43(
    const uint64_t (*smem_B_buf)[128], int rn,
    const float2 (*smem_x2)[64],
    const float* __restrict__ smem_glut,
    float (&acc)[M_BLK], int mlen_active)
{
    constexpr int W32 = 2 * B_STEP;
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
        uint32_t u = s * 0xCBAC1FEDu + 0x9E3779B1u;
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

__device__ __forceinline__ uint64_t make_evict_first_policy_v43() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t desc;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(desc));
    return desc;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void cp_async_cg_16b_evict_v43(void* dst, const void* src, uint64_t cache_policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(src), "l"(cache_policy) : "memory");
#else
    cp_async_16b(dst, src);
#endif
}

template <int B_STEP, int M_BLK>
__device__ __forceinline__ void loop_zspill_tier_v43(
    const __nv_bfloat16* __restrict__ a_ptr,
    const uint64_t* __restrict__ p0_base,
    uint64_t (*smem_B)[8][128],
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
            trellis_dot128_zspill_v43<B_STEP, M_BLK>(smem_B[buf], tid, smem_x2[buf], smem_glut, acc, mlen);
        }
        __syncthreads();
        buf ^= 1;
    }
}

template <bool GATHER_A, bool SCALE_OUT, bool REDUCE_TOK, int SPLIT_K>
__global__ void __launch_bounds__(128, 3)
v43_trellis_unique_decode_gemm_kernel(
    const __nv_bfloat16* __restrict__ a_ptr,
    TrellisPtrs5 tp,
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
    // N-first grid ordering: (n_blk, pid_k, u) streams contiguous LPDDR5X pages within each expert,
    // maximizes L2 reuse of xr[tok], eliminates FC2 L2 atomic contention, and pushes empty u to the tail!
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
    __shared__ alignas(16) uint64_t smem_B[2][8][128];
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
    const uint64_t* p0_base = sel_p0_5(tp, tier) + (int64_t)loc * K128 * (4 + tier) * N;
    const __half*   wsc_row = sel_sc_5(tp, tier) + (int64_t)loc * N;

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
        if (tier == 0)      loop_zspill_tier_v43<4, M_BLK>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        else if (tier == 1) loop_zspill_tier_v43<5, M_BLK>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        else if (tier == 2) loop_zspill_tier_v43<6, M_BLK>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        else if (tier == 3) loop_zspill_tier_v43<7, M_BLK>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        else                loop_zspill_tier_v43<8, M_BLK>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        epilogue.template operator()<M_BLK>(acc);
    };

    if (mlen == 1)      run_m.template operator()<1>();
    else if (mlen == 2) run_m.template operator()<2>();
    else if (mlen <= 4) run_m.template operator()<4>();
    else                run_m.template operator()<8>();
}

TrellisPtrs5 make_tp5_v43(const std::vector<torch::Tensor>& p0s, const std::vector<torch::Tensor>& wscs) {
    TrellisPtrs5 tp{};
    tp.p0_0 = reinterpret_cast<const uint64_t*>(p0s[0].data_ptr());
    tp.p0_1 = reinterpret_cast<const uint64_t*>(p0s[1].data_ptr());
    tp.p0_2 = reinterpret_cast<const uint64_t*>(p0s[2].data_ptr());
    tp.p0_3 = reinterpret_cast<const uint64_t*>(p0s[3].data_ptr());
    tp.p0_4 = reinterpret_cast<const uint64_t*>(p0s[4].data_ptr());
    tp.sc_0 = reinterpret_cast<const __half*>(wscs[0].data_ptr());
    tp.sc_1 = reinterpret_cast<const __half*>(wscs[1].data_ptr());
    tp.sc_2 = reinterpret_cast<const __half*>(wscs[2].data_ptr());
    tp.sc_3 = reinterpret_cast<const __half*>(wscs[3].data_ptr());
    tp.sc_4 = reinterpret_cast<const __half*>(wscs[4].data_ptr());
    return tp;
}

// ---------------------------------------------------------------------------
// 5. Lexicon v4.3.5 Speed-of-Light Runtime Kernels:
//    - Incremental 1-pass warp-shuffle fused router + resident reroute (replaces Triton 69us!)
//    - Batched unified-memory SM uint4 streaming copy (2.2-2.9x faster than cudaMemcpyAsync H2D!)
//    - Cold-DRAM cooperative SM121a BF16 GEMV (replaces slow cutlass_80_wmma on small-N/large-K!)
// ---------------------------------------------------------------------------
template <typename LOGIT_T, int SCORE_MODE, int MAX_PER_LANE>
__global__ void v43_fused_route_resident_kernel(
    const LOGIT_T* __restrict__ logits_ptr,
    const void*    __restrict__ bias_ptr,
    bool                        bias_bf16,
    const void*    __restrict__ bias_vl_ptr,
    bool                        bias_vl_bf16,
    const void*    __restrict__ input_ids_ptr,
    bool                        ids_i32,
    int                         ids_len,
    int                         image_sentinel_lo,
    const int32_t* __restrict__ e_to_loc_ptr,
    int32_t*       __restrict__ out_ids_ptr,
    float*         __restrict__ out_w_ptr,
    int32_t*       __restrict__ flags_ptr,
    int32_t*       __restrict__ mass_ptr,
    const uint8_t* __restrict__ alive_mask_ptr,
    int T, int E, int top_k, bool renormalize, float scale, float miss_thr,
    bool zero_drop, float rank1_miss_thr)
{
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int lane = threadIdx.x;

    // Zero-sync lossless early-exit: skip routing & pager miss recording for dead/padded rows!
    if (alive_mask_ptr != nullptr && tok < 64 && alive_mask_ptr[tok] == 0) {
        if (lane < top_k) {
            out_ids_ptr[(int64_t)tok * top_k + lane] = -1;
            out_w_ptr[(int64_t)tok * top_k + lane] = 0.0f;
        }
        return;
    }

    float scores[MAX_PER_LANE];
    float sel[MAX_PER_LANE];
    uint32_t res_mask = 0u;

    const LOGIT_T* lrow = logits_ptr + (int64_t)tok * E;
    float max_l = -1e38f;
    #pragma unroll
    for (int i = 0; i < MAX_PER_LANE; ++i) {
        int e = lane + (i << 5);
        float v = -1e38f;
        if (e < E) {
            if constexpr (std::is_same<LOGIT_T, float>::value) v = lrow[e];
            else v = __bfloat162float(lrow[e]);
        }
        scores[i] = v;
        if constexpr (SCORE_MODE == 0) {
            if (e < E) max_l = fmaxf(max_l, v);
        }
    }
    if constexpr (SCORE_MODE == 0) {
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) max_l = fmaxf(max_l, __shfl_xor_sync(0xFFFFFFFFu, max_l, off));
        float sum_e = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) {
            int e = lane + (i << 5);
            if (e < E) { scores[i] = __expf(scores[i] - max_l); sum_e += scores[i]; }
            else scores[i] = 0.0f;
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
        float inv = 1.0f / fmaxf(sum_e, 1e-7f);
        #pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) scores[i] *= inv;
    } else if constexpr (SCORE_MODE == 1) {
        #pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) {
            int e = lane + (i << 5);
            scores[i] = (e < E) ? (1.0f / (1.0f + __expf(-scores[i]))) : 0.0f;
        }
    } else {
        // SCORE_MODE == 2: sqrtsoftplus (DeepSeek-V4 / V4.1: sqrt(log(1 + exp(x))))
        #pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) {
            int e = lane + (i << 5);
            if (e < E) {
                float x = scores[i];
                float sp = (x > 20.0f) ? x : log1pf(expf(x));
                scores[i] = sqrtf(fmaxf(sp, 0.0f));
            } else {
                scores[i] = 0.0f;
            }
        }
    }

    // Warp-uniform multimodal bias_vl selection (DeepSeek-V4.1 image sentinel tokens [lo, lo + 5))
    bool is_img = false;
    if (bias_vl_ptr != nullptr && input_ids_ptr != nullptr && image_sentinel_lo > 0 && tok < ids_len) {
        int64_t tid_v = ids_i32
            ? static_cast<int64_t>(reinterpret_cast<const int32_t*>(input_ids_ptr)[tok])
            : reinterpret_cast<const int64_t*>(input_ids_ptr)[tok];
        is_img = (tid_v >= image_sentinel_lo && tid_v < image_sentinel_lo + 5);
    }
    const void* act_bias_ptr  = is_img ? bias_vl_ptr  : bias_ptr;
    const bool  act_bias_bf16 = is_img ? bias_vl_bf16 : bias_bf16;

    #pragma unroll
    for (int i = 0; i < MAX_PER_LANE; ++i) {
        int e = lane + (i << 5);
        if (e < E) {
            float b = 0.0f;
            if (act_bias_ptr != nullptr) {
                b = act_bias_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(act_bias_ptr)[e])
                                  : reinterpret_cast<const float*>(act_bias_ptr)[e];
            }
            sel[i] = scores[i] + b;
            if (e_to_loc_ptr[e] >= 0) res_mask |= (1u << i);
        } else {
            sel[i] = -1e38f;
        }
    }

    int raw_id_k = 0, raw_res_k = 1;
    float raw_sc_k = 0.0f;
    int out_id_k = -1;
    float out_sc_k = 0.0f;
    int n_res_kept = 0;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e38f;
        int best_e = -1;
        #pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) {
            int e = lane + (i << 5);
            if (e < E && (sel[i] > best_v || (sel[i] == best_v && e > best_e))) {
                best_v = sel[i]; best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            int   oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe > best_e)) { best_v = ov; best_e = oe; }
        }
        float b_sc = 0.0f; int b_res = 0;
        #pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) {
            int e = lane + (i << 5);
            if (e == best_e) { b_sc = scores[i]; b_res = (res_mask >> i) & 1u; sel[i] = -1e38f; }
        }
        b_sc  = __shfl_sync(0xFFFFFFFFu, b_sc,  best_e & 31);
        b_res = __shfl_sync(0xFFFFFFFFu, b_res, best_e & 31);
        if (lane == k) { raw_id_k = best_e; raw_sc_k = b_sc; raw_res_k = b_res; }
        if (b_res) {
            if (lane == n_res_kept) { out_id_k = best_e; out_sc_k = b_sc; }
            n_res_kept++;
        }
    }

    float raw_w_sum = (lane < top_k) ? raw_sc_k : 0.0f;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) raw_w_sum += __shfl_xor_sync(0xFFFFFFFFu, raw_w_sum, off);
    raw_w_sum = fmaxf(raw_w_sum, 1e-7f);

    if ((flags_ptr != nullptr || mass_ptr != nullptr) && lane < top_k && raw_id_k >= 0) {
        float sh = raw_sc_k / raw_w_sum;
        if (flags_ptr != nullptr) {
            bool admit = (sh >= miss_thr) || (lane == 0 && rank1_miss_thr > 0.0f && sh >= rank1_miss_thr);
            int fv = raw_res_k ? 1 : (admit ? 2 : 0);
            if (fv > 0) atomicMax(flags_ptr + raw_id_k, fv);
        }
        if (mass_ptr != nullptr) {
            int mv = max(1, static_cast<int>(sh * 1024.0f + 0.5f));
            atomicAdd(mass_ptr + raw_id_k, mv);
        }
    }

    float out_w_sum = raw_w_sum;
    if (n_res_kept < top_k && (!zero_drop || n_res_kept == 0)) {
        #pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) {
            if (!((res_mask >> i) & 1u)) sel[i] = -1e38f;
        }
        const int slot_end = zero_drop ? 1 : top_k;
        for (int slot = n_res_kept; slot < slot_end; ++slot) {
            float best_v = -1e38f;
            int best_e = -1;
            #pragma unroll
            for (int i = 0; i < MAX_PER_LANE; ++i) {
                int e = lane + (i << 5);
                if (e < E && (sel[i] > best_v || (sel[i] == best_v && e > best_e))) {
                    best_v = sel[i]; best_e = e;
                }
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                int   oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                if (ov > best_v || (ov == best_v && oe > best_e)) { best_v = ov; best_e = oe; }
            }
            float b_sc = 0.0f;
            #pragma unroll
            for (int i = 0; i < MAX_PER_LANE; ++i) {
                int e = lane + (i << 5);
                if (e == best_e) { b_sc = scores[i]; sel[i] = -1e38f; }
            }
            b_sc = __shfl_sync(0xFFFFFFFFu, b_sc, (best_e >= 0 ? (best_e & 31) : 0));
            if (lane == slot) {
                if (best_e >= 0) { out_id_k = best_e; out_sc_k = b_sc; }
                else             { out_id_k = -1;     out_sc_k = 0.0f; }
            }
        }
        float res_sum = (lane < top_k && out_id_k >= 0) ? out_sc_k : 0.0f;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) res_sum += __shfl_xor_sync(0xFFFFFFFFu, res_sum, off);
        out_w_sum = zero_drop ? fmaxf(res_sum, raw_w_sum) : fmaxf(res_sum, 1e-7f);
    }

    if (lane < top_k) {
        float w = (out_id_k >= 0) ? ((renormalize ? (out_sc_k / out_w_sum) : out_sc_k) * scale) : 0.0f;
        out_ids_ptr[(int64_t)tok * top_k + lane] = out_id_k;
        out_w_ptr[(int64_t)tok * top_k + lane]   = w;
    }
}

__global__ void v43_sm_copy_batch_u4_kernel(
    const uint64_t* __restrict__ src_ptrs,
    const uint64_t* __restrict__ dst_ptrs,
    const int64_t*  __restrict__ n_u4s,
    int n_items)
{
    const int item = blockIdx.y;
    if (item >= n_items) return;
    const uint4* src = reinterpret_cast<const uint4*>(src_ptrs[item]);
    uint4*       dst = reinterpret_cast<uint4*>(dst_ptrs[item]);
    const int64_t n  = n_u4s[item];
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        dst[i] = __ldcs(src + i);
    }
}

template <int M_MAX, int WARPS_PER_ROW, int ROWS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_ROW * ROWS_PER_CTA * 32, 4)
v43_bf16_gemv_coop_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16*       __restrict__ y_ptr,
    int M, int N, int K)
{
    const int tid = threadIdx.x;
    const int r_local = tid / (WARPS_PER_ROW * 32);
    const int k_tid   = tid % (WARPS_PER_ROW * 32);
    const int k_warp  = k_tid >> 5;
    const int lane    = k_tid & 31;
    const int n = blockIdx.x * ROWS_PER_CTA + r_local;

    const int K8 = K >> 3;
    const int stride = WARPS_PER_ROW * 32;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_ptr);

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    if (n < N) {
        const uint4* w_row = reinterpret_cast<const uint4*>(w_ptr + (int64_t)n * K);
        for (int k8 = k_tid; k8 < K8; k8 += stride) {
            uint4 wv = __ldcs(w_row + k8);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 fw0 = __bfloat1622float2(wb[0]);
            float2 fw1 = __bfloat1622float2(wb[1]);
            float2 fw2 = __bfloat1622float2(wb[2]);
            float2 fw3 = __bfloat1622float2(wb[3]);
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < M) {
                    uint4 xv = __ldg(x_u4 + (int64_t)m * K8 + k8);
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 fx0 = __bfloat1622float2(xb[0]);
                    float2 fx1 = __bfloat1622float2(xb[1]);
                    float2 fx2 = __bfloat1622float2(xb[2]);
                    float2 fx3 = __bfloat1622float2(xb[3]);
                    acc[m] = fmaf(fw0.x, fx0.x, acc[m]);
                    acc[m] = fmaf(fw0.y, fx0.y, acc[m]);
                    acc[m] = fmaf(fw1.x, fx1.x, acc[m]);
                    acc[m] = fmaf(fw1.y, fx1.y, acc[m]);
                    acc[m] = fmaf(fw2.x, fx2.x, acc[m]);
                    acc[m] = fmaf(fw2.y, fx2.y, acc[m]);
                    acc[m] = fmaf(fw3.x, fx3.x, acc[m]);
                    acc[m] = fmaf(fw3.y, fx3.y, acc[m]);
                }
            }
        }
    }

    __shared__ float smem_red[ROWS_PER_CTA][WARPS_PER_ROW][M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) smem_red[r_local][k_warp][m] = v;
    }
    if constexpr (WARPS_PER_ROW > 1) __syncthreads();
    if (n < N && k_warp == 0 && lane < M) {
        float tot = smem_red[r_local][0][lane];
        #pragma unroll
        for (int w = 1; w < WARPS_PER_ROW; ++w) tot += smem_red[r_local][w][lane];
        y_ptr[(int64_t)lane * N + n] = __float2bfloat16(tot);
    }
}

} // namespace

void v43_pack_decode_groups(
    torch::Tensor topk_ids, torch::Tensor topk_w,
    torch::Tensor e_to_tier_fc1, torch::Tensor e_to_loc_fc1,
    torch::Tensor e_to_tier_fc2, torch::Tensor e_to_loc_fc2,
    torch::Tensor miss_flags, torch::Tensor n_hit_out,
    torch::Tensor sorted_tok, torch::Tensor sorted_w,
    torch::Tensor u_tier_fc1, torch::Tensor u_loc_fc1,
    torch::Tensor u_tier_fc2, torch::Tensor u_loc_fc2,
    torch::Tensor u_m0, torch::Tensor u_mlen, torch::Tensor n_tasks_out,
    int E, int top_k)
{
    auto stream = at::cuda::getCurrentCUDAStream();
    uint8_t* mf_p = resolve_miss_ptr(miss_flags);
    int32_t* nh_p = (n_hit_out.numel() > 0) ? n_hit_out.data_ptr<int32_t>() : nullptr;
    v43_pack_decode_groups_kernel<<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        e_to_tier_fc1.data_ptr<int32_t>(), e_to_loc_fc1.data_ptr<int32_t>(),
        e_to_tier_fc2.data_ptr<int32_t>(), e_to_loc_fc2.data_ptr<int32_t>(),
        mf_p, nh_p,
        sorted_tok.data_ptr<int32_t>(), sorted_w.data_ptr<float>(),
        u_tier_fc1.data_ptr<int32_t>(), u_loc_fc1.data_ptr<int32_t>(),
        u_tier_fc2.data_ptr<int32_t>(), u_loc_fc2.data_ptr<int32_t>(),
        u_m0.data_ptr<int32_t>(), u_mlen.data_ptr<int32_t>(),
        n_tasks_out.data_ptr<int32_t>(),
        (int)topk_ids.numel(), E, top_k, (int)u_tier_fc1.size(0));
}

void v46_pack_decode_groups_freeride(
    torch::Tensor topk_ids, torch::Tensor topk_w,
    torch::Tensor e_to_tier_fc1, torch::Tensor e_to_loc_fc1,
    torch::Tensor e_to_tier_fc2, torch::Tensor e_to_loc_fc2,
    torch::Tensor miss_flags, torch::Tensor n_hit_out,
    torch::Tensor sorted_tok, torch::Tensor sorted_w,
    torch::Tensor u_tier_fc1, torch::Tensor u_loc_fc1,
    torch::Tensor u_tier_fc2, torch::Tensor u_loc_fc2,
    torch::Tensor u_m0, torch::Tensor u_mlen, torch::Tensor n_tasks_out,
    torch::Tensor alive_mask,
    int E, int top_k, int anchor_stride, int keep_k, double max_tail_w, bool renorm_freeride)
{
    int M_tot = (int)topk_ids.numel();
    int T_tok = (top_k > 0) ? (M_tot / top_k) : 0;
    TORCH_CHECK(T_tok <= 64 && top_k <= 16 && E <= 2048,
                "v46_pack_decode_groups_freeride requires T<=64, top_k<=16, E<=2048");
    auto stream = at::cuda::getCurrentCUDAStream();
    uint8_t* mf_p = resolve_miss_ptr(miss_flags);
    int32_t* nh_p = (n_hit_out.numel() > 0) ? n_hit_out.data_ptr<int32_t>() : nullptr;
    const uint8_t* am_p = (alive_mask.numel() > 0) ? alive_mask.data_ptr<uint8_t>() : nullptr;
    v46_pack_decode_groups_freeride_kernel<<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        e_to_tier_fc1.data_ptr<int32_t>(), e_to_loc_fc1.data_ptr<int32_t>(),
        e_to_tier_fc2.data_ptr<int32_t>(), e_to_loc_fc2.data_ptr<int32_t>(),
        mf_p, nh_p,
        sorted_tok.data_ptr<int32_t>(), sorted_w.data_ptr<float>(),
        u_tier_fc1.data_ptr<int32_t>(), u_loc_fc1.data_ptr<int32_t>(),
        u_tier_fc2.data_ptr<int32_t>(), u_loc_fc2.data_ptr<int32_t>(),
        u_m0.data_ptr<int32_t>(), u_mlen.data_ptr<int32_t>(),
        n_tasks_out.data_ptr<int32_t>(),
        am_p,
        M_tot, E, top_k, (int)u_tier_fc1.size(0),
        anchor_stride, keep_k, (float)max_tail_w, renorm_freeride);
}

void v43_rht128_bf16_zero(
    torch::Tensor x, torch::Tensor s_in, torch::Tensor out, torch::Tensor zero_f32)
{
    int M = (int)x.size(0), K = (int)x.size(1);
    if (M <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* sp = (s_in.numel() > 0) ? reinterpret_cast<const __nv_bfloat16*>(s_in.data_ptr()) : nullptr;
    float* zp = (zero_f32.numel() > 0) ? zero_f32.data_ptr<float>() : nullptr;
    v43_rht128_bf16_zero_kernel<<<dim3(M, K / 128), 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), sp,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), zp, M, K);
}

void v43_swiglu_rht128_bf16_sk(
    torch::Tensor p0, torch::Tensor p1, torch::Tensor s_mid, torch::Tensor n_hit,
    torch::Tensor out, double limit, bool is_sk2)
{
    int M = (int)p0.size(0), I = (int)out.size(1);
    if (M <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* sp = (s_mid.numel() > 0) ? reinterpret_cast<const __nv_bfloat16*>(s_mid.data_ptr()) : nullptr;
    const int32_t* nh_p = (n_hit.numel() > 0) ? n_hit.data_ptr<int32_t>() : nullptr;
    dim3 g(M, I / 128);
    if (is_sk2) {
        v43_swiglu_rht128_bf16_sk_kernel<true><<<g, 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(p0.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(p1.data_ptr()),
            sp, nh_p, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, I, (float)limit);
    } else {
        v43_swiglu_rht128_bf16_sk_kernel<false><<<g, 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(p0.data_ptr()), nullptr,
            sp, nh_p, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, I, (float)limit);
    }
}

void v43_rht128_quant_fp8_1pass(
    torch::Tensor x, torch::Tensor s_in, torch::Tensor out_fp8, torch::Tensor out_sc)
{
    int M = (int)x.size(0), K = (int)x.size(1);
    if (M <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const __nv_bfloat16* sp = (s_in.numel() > 0) ? reinterpret_cast<const __nv_bfloat16*>(s_in.data_ptr()) : nullptr;
    uint8_t* op = reinterpret_cast<uint8_t*>(out_fp8.data_ptr());
    float* scp = out_sc.data_ptr<float>();
    int nb = K >> 7;
    if (nb <= 16)      v43_rht128_quant_fp8_1pass_kernel<1><<<M, 512, 0, stream>>>(xp, sp, op, scp, M, K);
    else if (nb <= 32) v43_rht128_quant_fp8_1pass_kernel<2><<<M, 512, 0, stream>>>(xp, sp, op, scp, M, K);
    else               v43_rht128_quant_fp8_1pass_kernel<4><<<M, 512, 0, stream>>>(xp, sp, op, scp, M, K);
}

void v43_swiglu_rht128_quant_fp8_1pass(
    torch::Tensor fc1, torch::Tensor s_mid, torch::Tensor out_fp8, torch::Tensor out_sc, double limit)
{
    int M = (int)fc1.size(0), I = (int)out_fp8.size(1);
    if (M <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* fp = reinterpret_cast<const __nv_bfloat16*>(fc1.data_ptr());
    const __nv_bfloat16* sp = (s_mid.numel() > 0) ? reinterpret_cast<const __nv_bfloat16*>(s_mid.data_ptr()) : nullptr;
    uint8_t* op = reinterpret_cast<uint8_t*>(out_fp8.data_ptr());
    float* scp = out_sc.data_ptr<float>();
    int nb = I >> 7;
    if (nb <= 16)      v43_swiglu_rht128_quant_fp8_1pass_kernel<1><<<M, 512, 0, stream>>>(fp, sp, op, scp, M, I, (float)limit);
    else if (nb <= 32) v43_swiglu_rht128_quant_fp8_1pass_kernel<2><<<M, 512, 0, stream>>>(fp, sp, op, scp, M, I, (float)limit);
    else               v43_swiglu_rht128_quant_fp8_1pass_kernel<4><<<M, 512, 0, stream>>>(fp, sp, op, scp, M, I, (float)limit);
}

void v43_trellis_unique_decode_gemm(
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
    TrellisPtrs5 tp = make_tp5_v43(p0_list, wsc_list);
    auto stream = at::cuda::getCurrentCUDAStream();
    // N-first grid order: (n_blk, pid_k, u) -> contiguous DRAM bursts + zero FC2 L2 atomic clash!
    dim3 g((N + 127) / 128, split_k, u_max);
    const __nv_bfloat16* ap = reinterpret_cast<const __nv_bfloat16*>(a_bf16.data_ptr());
    const float* gp = g_lut_f32.data_ptr<float>();
    const int32_t *utp=u_tier.data_ptr<int32_t>(), *ulp=u_loc.data_ptr<int32_t>(), *m0p=u_m0.data_ptr<int32_t>();
    const int32_t *mlp=u_mlen.data_ptr<int32_t>(), *ntp=n_tasks.data_ptr<int32_t>(), *stp=sorted_tok.data_ptr<int32_t>();
    const float* swp = scale_out ? sorted_w.data_ptr<float>() : nullptr;
    void* op = out.data_ptr();
    int mask = (gather_a ? 4 : 0) | (scale_out ? 2 : 0) | (reduce_tok ? 1 : 0);
    if (split_k == 1) {
        switch (mask) {
            case 4: v43_trellis_unique_decode_gemm_kernel<true,  false, false, 1><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
            case 3: v43_trellis_unique_decode_gemm_kernel<false, true,  true,  1><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
            default: TORCH_CHECK(false, "Unsupported v43 unique decode mask=", mask);
        }
    } else {
        TORCH_CHECK(split_k == 2, "split_k must be 1 or 2");
        switch (mask) {
            case 4: v43_trellis_unique_decode_gemm_kernel<true,  false, false, 2><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
            case 3: v43_trellis_unique_decode_gemm_kernel<false, true,  true,  2><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
            default: TORCH_CHECK(false, "Unsupported v43 unique decode mask=", mask);
        }
    }
}

void v52_fused_route_resident(
    torch::Tensor logits, torch::Tensor bias, torch::Tensor e_to_loc,
    torch::Tensor out_ids, torch::Tensor out_w,
    torch::Tensor flags, torch::Tensor mass,
    torch::Tensor alive_mask,
    torch::Tensor bias_vl, torch::Tensor input_ids, int image_sentinel_lo,
    int top_k, int score_mode, bool renormalize, double scale, double miss_thr,
    bool zero_drop, double rank1_miss_thr)
{
    int T = (int)logits.size(0), E = (int)logits.size(1);
    if (T <= 0) return;
    TORCH_CHECK(E <= 1024 && top_k <= 32, "v52_fused_route_resident requires E<=1024, top_k<=32");
    TORCH_CHECK(score_mode >= 0 && score_mode <= 2, "v52_fused_route_resident score_mode must be 0(softmax), 1(sigmoid), or 2(sqrtsoftplus)");
    auto stream = at::cuda::getCurrentCUDAStream();
    const void* bp   = (bias.numel() > 0) ? bias.data_ptr() : nullptr;
    bool bias_bf16   = (bp != nullptr) && (bias.scalar_type() == torch::kBFloat16);
    const void* bvlp = (bias_vl.numel() >= E) ? bias_vl.data_ptr() : nullptr;
    bool bvl_bf16    = (bvlp != nullptr) && (bias_vl.scalar_type() == torch::kBFloat16);
    const void* idsp = (input_ids.numel() > 0) ? input_ids.data_ptr() : nullptr;
    bool ids_i32     = (idsp != nullptr) && (input_ids.scalar_type() == torch::kInt32);
    int ids_len      = (idsp != nullptr) ? (int)input_ids.numel() : 0;
    const int32_t* elp = e_to_loc.data_ptr<int32_t>();
    int32_t* oip = out_ids.data_ptr<int32_t>();
    float*   owp = out_w.data_ptr<float>();
    int32_t* fp  = (flags.numel() > 0) ? flags.data_ptr<int32_t>() : nullptr;
    int32_t* mp  = (mass.numel() > 0)  ? mass.data_ptr<int32_t>()  : nullptr;
    const uint8_t* amp = (alive_mask.numel() >= 64) ? alive_mask.data_ptr<uint8_t>() : nullptr;
    float sc = (float)scale, mt = (float)miss_thr, r1t = (float)rank1_miss_thr;
    bool l_bf16 = (logits.scalar_type() == torch::kBFloat16);

    auto dispatch_e = [&]<typename LT, int SM>() {
        const LT* lp = reinterpret_cast<const LT*>(logits.data_ptr());
        if (E <= 320)      v43_fused_route_resident_kernel<LT, SM, 10><<<T, 32, 0, stream>>>(lp, bp, bias_bf16, bvlp, bvl_bf16, idsp, ids_i32, ids_len, image_sentinel_lo, elp, oip, owp, fp, mp, amp, T, E, top_k, renormalize, sc, mt, zero_drop, r1t);
        else if (E <= 512) v43_fused_route_resident_kernel<LT, SM, 16><<<T, 32, 0, stream>>>(lp, bp, bias_bf16, bvlp, bvl_bf16, idsp, ids_i32, ids_len, image_sentinel_lo, elp, oip, owp, fp, mp, amp, T, E, top_k, renormalize, sc, mt, zero_drop, r1t);
        else               v43_fused_route_resident_kernel<LT, SM, 32><<<T, 32, 0, stream>>>(lp, bp, bias_bf16, bvlp, bvl_bf16, idsp, ids_i32, ids_len, image_sentinel_lo, elp, oip, owp, fp, mp, amp, T, E, top_k, renormalize, sc, mt, zero_drop, r1t);
    };
    if (!l_bf16) {
        if (score_mode == 0)      dispatch_e.template operator()<float, 0>();
        else if (score_mode == 1) dispatch_e.template operator()<float, 1>();
        else                      dispatch_e.template operator()<float, 2>();
    } else {
        if (score_mode == 0)      dispatch_e.template operator()<__nv_bfloat16, 0>();
        else if (score_mode == 1) dispatch_e.template operator()<__nv_bfloat16, 1>();
        else                      dispatch_e.template operator()<__nv_bfloat16, 2>();
    }
}

void v43_fused_route_resident(
    torch::Tensor logits, torch::Tensor bias, torch::Tensor e_to_loc,
    torch::Tensor out_ids, torch::Tensor out_w,
    torch::Tensor flags, torch::Tensor mass,
    torch::Tensor alive_mask,
    int top_k, int score_mode, bool renormalize, double scale, double miss_thr)
{
    auto empty_f32 = torch::empty({0}, logits.options().dtype(torch::kFloat32));
    auto empty_i32 = torch::empty({0}, logits.options().dtype(torch::kInt32));
    v52_fused_route_resident(
        logits, bias, e_to_loc, out_ids, out_w, flags, mass, alive_mask,
        empty_f32, empty_i32, 0, top_k, score_mode, renormalize, scale, miss_thr,
        false, 0.0);
}

void v43_sm_copy_batch_u4(
    torch::Tensor src_ptrs, torch::Tensor dst_ptrs, torch::Tensor n_u4s, int n_items)
{
    if (n_items <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    int bx = std::min(192, std::max(4, 256 / n_items));
    dim3 g(bx, n_items);
    v43_sm_copy_batch_u4_kernel<<<g, 256, 0, stream>>>(
        reinterpret_cast<const uint64_t*>(src_ptrs.data_ptr()),
        reinterpret_cast<const uint64_t*>(dst_ptrs.data_ptr()),
        n_u4s.data_ptr<int64_t>(), n_items);
}

void v43_bf16_gemv_coop(torch::Tensor x, torch::Tensor w, torch::Tensor y) {
    int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
    if (M <= 0 || N <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    if (N <= 192 && K >= 1024) {
        if (M <= 4) v43_bf16_gemv_coop_kernel<4, 8, 1><<<N, 256, 0, stream>>>(xp, wp, yp, M, N, K);
        else        v43_bf16_gemv_coop_kernel<8, 8, 1><<<N, 256, 0, stream>>>(xp, wp, yp, M, N, K);
    } else if (N <= 512 && K >= 1024) {
        if (M <= 4) v43_bf16_gemv_coop_kernel<4, 4, 2><<<(N + 1) / 2, 256, 0, stream>>>(xp, wp, yp, M, N, K);
        else        v43_bf16_gemv_coop_kernel<8, 4, 2><<<(N + 1) / 2, 256, 0, stream>>>(xp, wp, yp, M, N, K);
    } else {
        if (M <= 4) v43_bf16_gemv_coop_kernel<4, 1, 8><<<(N + 7) / 8, 256, 0, stream>>>(xp, wp, yp, M, N, K);
        else        v43_bf16_gemv_coop_kernel<8, 1, 8><<<(N + 7) / 8, 256, 0, stream>>>(xp, wp, yp, M, N, K);
    }
}

"""
