"""Legacy v1 SymVQ CUDA kernels + shared tier task builder and masked scatter-add."""
from __future__ import annotations

SYMVQ_LEGACY_SRC = r"""
namespace {

struct TierPtrPack {
    const uint8_t*  p0[5];
    const uint8_t*  p1[5];
    const uint8_t*  p2[5];
    const __half*   w_sc[5];
    const uint32_t* cb[5];
    float           cb_sc[5];
};

// ---------------------------------------------------------------------------
// 1. Unified 1-Launch ALL-5-Tiers Zero-Sync Decode GEMV (100% CUDA-Graph Safe!)
//    Handles T=1..4 (M_tot = T * top_k) across all 5 tiers in ONE launch:
//      - 128 threads = 4 warps = 1 thread per output row n -> 100% coalesced LDG.128!
//      - Zero warp divergence (entire CTA handles 1 (slot, expert, tier))!
//      - Optional REDUCE_TOK=true directly atomicAdds FC2 into [T, N] FP32 output!
// ---------------------------------------------------------------------------
template <bool GATHER_A, bool SCALE_OUT, bool REDUCE_TOK, int SPLIT_K>
__global__ void __launch_bounds__(128, 4)
v4_unified_decode_gemv_kernel(
    const __nv_bfloat16* __restrict__ a_ptr,      // [T, K] if GATHER_A else [M_tot, K]
    TierPtrPack tp,
    const int32_t* __restrict__ topk_ids_ptr,     // [M_tot]
    const float*   __restrict__ topk_w_ptr,       // [M_tot] (used if SCALE_OUT)
    const int32_t* __restrict__ e_to_tier_ptr,    // [E]
    const int32_t* __restrict__ e_to_loc_ptr,     // [E]
    uint8_t*       __restrict__ miss_flags_ptr,   // [E] nullable (zero-copy mapped host/device byte flags)
    void*          __restrict__ out_ptr,          // [T, N] f32 if REDUCE_TOK; else [M_tot, N] f32 (SPLIT_K>1) or bf16 (SPLIT_K==1)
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

    __shared__ uint32_t smem_cb[1024];  // 4 KiB max (fits all 5 tiers!)
    __shared__ float    smem_x[64];

    const int cb_n = (tier == 0 || tier == 3) ? 1024 : (tier == 2 ? 256 : (tier == 1 ? 64 : 32));
    const uint32_t* cb_g = tp.cb[tier];
    for (int i = tid; i < cb_n; i += 128) {
        smem_cb[i] = cb_g[i];
    }
    __syncthreads();

    const int K64 = K >> 6;
    const int k_per = K64 / SPLIT_K;
    const int k_beg = pid_k * k_per;
    const int k_end = (pid_k + 1 == SPLIT_K) ? K64 : (k_beg + k_per);

    const __nv_bfloat16* a_row = a_ptr + (int64_t)m_a * K;
    const bool n_valid = (gn < N);
    float acc = 0.0f;

    if (tier == 0) {
        // Sym8D-16 (2.00 bpw): [E_t, K/64, N, 8] uint16 = 16B/row (1x LDG.128!)
        const uint4* p0_base = reinterpret_cast<const uint4*>(tp.p0[0]) + (int64_t)loc * K64 * N;
        for (int k64 = k_beg; k64 < k_end; ++k64) {
            if (tid < 64) smem_x[tid] = __bfloat162float(a_row[(k64 << 6) + tid]);
            __syncthreads();
            if (n_valid) {
                uint4 raw = p0_base[(int64_t)k64 * N + gn];
                const uint16_t* c16 = reinterpret_cast<const uint16_t*>(&raw);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    uint32_t c = c16[v];
                    uint32_t idx2 = (c & 0x1FFu) << 1;
                    uint32_t s7 = (c >> 9) & 0x7Fu;
                    uint32_t b7 = __popc(s7) & 1u;
                    uint32_t s_lo = s7 & 0xFu;
                    uint32_t s_hi = (s7 >> 4) | (b7 << 3);
                    uint32_t sg_lo = ((s_lo & 1u) << 7) | ((s_lo & 2u) << 14) | ((s_lo & 4u) << 21) | ((s_lo & 8u) << 28);
                    uint32_t sg_hi = ((s_hi & 1u) << 7) | ((s_hi & 2u) << 14) | ((s_hi & 4u) << 21) | ((s_hi & 8u) << 28);
                    int xoff = v << 3;
                    acc += dot4_fp8_f32(smem_cb[idx2]     ^ sg_lo, smem_x[xoff+0], smem_x[xoff+1], smem_x[xoff+2], smem_x[xoff+3]);
                    acc += dot4_fp8_f32(smem_cb[idx2 | 1] ^ sg_hi, smem_x[xoff+4], smem_x[xoff+5], smem_x[xoff+6], smem_x[xoff+7]);
                }
            }
            __syncthreads();
        }
    } else if (tier == 1) {
        // Sym4D-10 (2.50 bpw): p0=16B/row + p1=uint32/row
        const uint4* p0_base    = reinterpret_cast<const uint4*>(tp.p0[1])    + (int64_t)loc * K64 * N;
        const uint32_t* p1_base = reinterpret_cast<const uint32_t*>(tp.p1[1]) + (int64_t)loc * K64 * N;
        for (int k64 = k_beg; k64 < k_end; ++k64) {
            if (tid < 64) smem_x[tid] = __bfloat162float(a_row[(k64 << 6) + tid]);
            __syncthreads();
            if (n_valid) {
                uint4 raw = p0_base[(int64_t)k64 * N + gn];
                uint32_t p1 = p1_base[(int64_t)k64 * N + gn];
                const uint8_t* p0b = reinterpret_cast<const uint8_t*>(&raw);
                #pragma unroll
                for (int v = 0; v < 16; ++v) {
                    uint32_t b = p0b[v];
                    uint32_t s23 = (p1 >> (v << 1)) & 3u;
                    uint32_t sgn = ((b & 0x40u) << 1) | ((b & 0x80u) << 8) | ((s23 & 1u) << 23) | ((s23 & 2u) << 30);
                    int xoff = v << 2;
                    acc += dot4_fp8_f32(smem_cb[b & 0x3Fu] ^ sgn, smem_x[xoff+0], smem_x[xoff+1], smem_x[xoff+2], smem_x[xoff+3]);
                }
            }
            __syncthreads();
        }
    } else if (tier == 2) {
        // Sym4D-12 (3.00 bpw): p0=16B/row + p1=uint64/row
        const uint4* p0_base    = reinterpret_cast<const uint4*>(tp.p0[2])    + (int64_t)loc * K64 * N;
        const uint64_t* p1_base = reinterpret_cast<const uint64_t*>(tp.p1[2]) + (int64_t)loc * K64 * N;
        for (int k64 = k_beg; k64 < k_end; ++k64) {
            if (tid < 64) smem_x[tid] = __bfloat162float(a_row[(k64 << 6) + tid]);
            __syncthreads();
            if (n_valid) {
                uint4 raw = p0_base[(int64_t)k64 * N + gn];
                uint64_t p1 = p1_base[(int64_t)k64 * N + gn];
                const uint8_t* p0b = reinterpret_cast<const uint8_t*>(&raw);
                #pragma unroll
                for (int v = 0; v < 16; ++v) {
                    uint32_t idx = p0b[v];
                    uint32_t nib = static_cast<uint32_t>((p1 >> (v << 2)) & 0xFull);
                    uint32_t sgn = ((nib & 1u) << 7) | ((nib & 2u) << 14) | ((nib & 4u) << 21) | ((nib & 8u) << 28);
                    int xoff = v << 2;
                    acc += dot4_fp8_f32(smem_cb[idx] ^ sgn, smem_x[xoff+0], smem_x[xoff+1], smem_x[xoff+2], smem_x[xoff+3]);
                }
            }
            __syncthreads();
        }
    } else if (tier == 3) {
        // Sym4D-14 (3.50 bpw): p0=16B/row + p1=uint64/row + p2=uint32/row
        const uint4* p0_base    = reinterpret_cast<const uint4*>(tp.p0[3])    + (int64_t)loc * K64 * N;
        const uint64_t* p1_base = reinterpret_cast<const uint64_t*>(tp.p1[3]) + (int64_t)loc * K64 * N;
        const uint32_t* p2_base = reinterpret_cast<const uint32_t*>(tp.p2[3]) + (int64_t)loc * K64 * N;
        for (int k64 = k_beg; k64 < k_end; ++k64) {
            if (tid < 64) smem_x[tid] = __bfloat162float(a_row[(k64 << 6) + tid]);
            __syncthreads();
            if (n_valid) {
                uint4 raw = p0_base[(int64_t)k64 * N + gn];
                uint64_t p1 = p1_base[(int64_t)k64 * N + gn];
                uint32_t p2 = p2_base[(int64_t)k64 * N + gn];
                const uint8_t* p0b = reinterpret_cast<const uint8_t*>(&raw);
                #pragma unroll
                for (int v = 0; v < 16; ++v) {
                    uint32_t idx = p0b[v] | (((p2 >> (v << 1)) & 3u) << 8);
                    uint32_t nib = static_cast<uint32_t>((p1 >> (v << 2)) & 0xFull);
                    uint32_t sgn = ((nib & 1u) << 7) | ((nib & 2u) << 14) | ((nib & 4u) << 21) | ((nib & 8u) << 28);
                    int xoff = v << 2;
                    acc += dot4_fp8_f32(smem_cb[idx] ^ sgn, smem_x[xoff+0], smem_x[xoff+1], smem_x[xoff+2], smem_x[xoff+3]);
                }
            }
            __syncthreads();
        }
    } else {
        // Sym2D-8 (4.00 bpw): p0=32B/row (2x LDG.128!), 128 B SMEM LUT!
        const uint4* p0_base = reinterpret_cast<const uint4*>(tp.p0[4]) + (int64_t)loc * K64 * N * 2;
        const uint16_t* cb16 = reinterpret_cast<const uint16_t*>(smem_cb);
        for (int k64 = k_beg; k64 < k_end; ++k64) {
            if (tid < 64) smem_x[tid] = __bfloat162float(a_row[(k64 << 6) + tid]);
            __syncthreads();
            if (n_valid) {
                int64_t base2 = ((int64_t)k64 * N + gn) * 2;
                uint4 raw[2] = {p0_base[base2], p0_base[base2 + 1]};
                const uint8_t* p0b = reinterpret_cast<const uint8_t*>(raw);
                #pragma unroll
                for (int v = 0; v < 16; ++v) {
                    uint32_t c0 = p0b[v * 2];
                    uint32_t c1 = p0b[v * 2 + 1];
                    uint32_t w0 = cb16[c0 & 0x3Fu] ^ (((c0 & 0x40u) << 1) | ((c0 & 0x80u) << 8));
                    uint32_t w1 = cb16[c1 & 0x3Fu] ^ (((c1 & 0x40u) << 1) | ((c1 & 0x80u) << 8));
                    int xoff = v << 2;
                    acc += dot4_fp8_f32(w0 | (w1 << 16), smem_x[xoff+0], smem_x[xoff+1], smem_x[xoff+2], smem_x[xoff+3]);
                }
            }
            __syncthreads();
        }
    }

    if (n_valid) {
        float sc = __half2float(tp.w_sc[tier][(int64_t)loc * N + gn]) * tp.cb_sc[tier];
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

// ---------------------------------------------------------------------------
// 2. Zero-Sync GPU Counting-Sort & 5-Tier Dual (FC1 + FC2) Task Builder (~6 us)
//    Completely eliminates torch.argsort / .cpu().tolist() -> 100% CUDA-Graph Safe!
// ---------------------------------------------------------------------------
__global__ void v4_build_tier_tasks_kernel(
    const int32_t* __restrict__ topk_ids,        // [M_tot]
    const float*   __restrict__ topk_w,          // [M_tot]
    const int32_t* __restrict__ e_to_tier_fc1,   // [E]
    const int32_t* __restrict__ e_to_loc_fc1,    // [E]
    const int32_t* __restrict__ e_to_tier_fc2,   // [E]
    const int32_t* __restrict__ e_to_loc_fc2,    // [E]
    uint8_t*       __restrict__ miss_flags,      // [E] nullable (paged mode)
    int32_t*       __restrict__ n_hit_out,       // [1] nullable (exact resident count <= M_tot)
    int32_t*       __restrict__ sorted_tok_i32,  // [M_tot]
    int64_t*       __restrict__ sorted_tok_i64,  // [M_tot]
    float*         __restrict__ sorted_w_out,    // [M_tot]
    int32_t*       __restrict__ fc1_te,          // [10, cap]
    int32_t*       __restrict__ fc1_tm0,         // [10, cap]
    int32_t*       __restrict__ fc1_tml,         // [10, cap]
    int32_t*       __restrict__ fc1_ntasks,      // [10]
    int32_t*       __restrict__ fc2_te,          // [10, cap]
    int32_t*       __restrict__ fc2_tm0,         // [10, cap]
    int32_t*       __restrict__ fc2_tml,         // [n_buckets, cap]
    int32_t*       __restrict__ fc2_ntasks,      // [n_buckets]
    int32_t*       __restrict__ inv_pos_out,     // [M_tot] nullable (maps flat i -> sorted pos, -1 if miss)
    int M_tot, int E, int top_k, int bm_s, int bm_l, int thr, int cap, int n_buckets)
{
    constexpr int MAX_E = 2048;
    constexpr int MAX_T = 2048;
    __shared__ int32_t smem_cnt[MAX_E];
    __shared__ int32_t smem_off[MAX_E];
    __shared__ int32_t smem_cur[MAX_E];
    __shared__ float   smem_renorm[MAX_T];

    const int tid  = threadIdx.x;
    const int nt   = blockDim.x;  // 256 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ int32_t warp_sum[8];
    for (int e = tid; e < E; e += nt) smem_cnt[e] = 0;
    if (tid < n_buckets) {
        fc1_ntasks[tid] = 0;
        fc2_ntasks[tid] = 0;
    }
    __syncthreads();

    const int T_tok = M_tot / top_k;
    for (int tok = tid; tok < T_tok; tok += nt) {
        float w_all = 0.0f;
        float w_hit = 0.0f;
        const int base = tok * top_k;
        for (int k = 0; k < top_k; ++k) {
            const int idx = base + k;
            const int e = topk_ids[idx];
            const float w = topk_w[idx];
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
        if (tok < MAX_T) {
            if (miss_flags != nullptr) {
                smem_renorm[tok] = (w_hit > 1e-7f) ? (w_all / w_hit) : 0.0f;
            } else {
                smem_renorm[tok] = 1.0f;
            }
        }
    }
    __syncthreads();

    // Parallel block-wide exclusive scan over E (chunks of 256, ~0.4 us vs 35+ us serial!)
    int base_c = 0;
    for (int blk = 0; blk < E; blk += 256) {
        int e = blk + tid;
        int c = (e < E) ? smem_cnt[e] : 0;
        int vc = c;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            int sc = __shfl_up_sync(0xFFFFFFFFu, vc, d);
            if (lane >= d) vc += sc;
        }
        if (lane == 31) warp_sum[warp] = vc;
        __syncthreads();
        if (warp == 0) {
            int wc = (lane < 8) ? warp_sum[lane] : 0;
            #pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                int sc = __shfl_up_sync(0xFFFFFFFFu, wc, d);
                if (lane >= d) wc += sc;
            }
            if (lane < 8) warp_sum[lane] = wc;
        }
        __syncthreads();
        int w_base = base_c + ((warp > 0) ? warp_sum[warp - 1] : 0);
        if (e < E) {
            int off_c = w_base + (vc - c);
            smem_off[e] = off_c;
            smem_cur[e] = off_c;
        }
        base_c += warp_sum[7];
        __syncthreads();
    }
    if (tid == 0 && n_hit_out != nullptr) n_hit_out[0] = base_c;

    for (int i = tid; i < M_tot; i += nt) {
        int e = topk_ids[i];
        if (e >= 0 && e < E && e_to_loc_fc1[e] >= 0) {
            int pos = atomicAdd(&smem_cur[e], 1);
            int tok = i / top_k;
            float rn = (tok < MAX_T) ? smem_renorm[tok] : 1.0f;
            sorted_tok_i32[pos] = tok;
            sorted_tok_i64[pos] = static_cast<int64_t>(tok);
            sorted_w_out[pos]   = topk_w[i] * rn;
            if (inv_pos_out != nullptr) inv_pos_out[i] = pos;
        } else if (inv_pos_out != nullptr) {
            inv_pos_out[i] = -1;
        }
    }
    __syncthreads();

    // Parallel emission of FC1 & FC2 5-tier x {small, large} task ranges across all 256 threads!
    for (int e = tid; e < E; e += nt) {
        int c = smem_cnt[e];
        if (c <= 0) continue;
        int s = smem_off[e];
        bool is_large = (bm_l != bm_s) && (c > thr);
        int bm = is_large ? bm_l : bm_s;

        int t1 = e_to_tier_fc1[e];
        int l1 = e_to_loc_fc1[e];
        int b1 = t1 * 2 + (is_large ? 1 : 0);
        int base1 = b1 * cap;

        int t2 = e_to_tier_fc2[e];
        int l2 = e_to_loc_fc2[e];
        int b2 = t2 * 2 + (is_large ? 1 : 0);
        int base2 = b2 * cap;

        int n_ch = (c + bm - 1) / bm;
        int idx1_base = atomicAdd(&fc1_ntasks[b1], n_ch);
        int idx2_base = atomicAdd(&fc2_ntasks[b2], n_ch);
        int k = 0;
        for (int off = 0; off < c; off += bm, ++k) {
            int chunk = min(bm, c - off);
            int idx1 = idx1_base + k;
            if (idx1 < cap) {
                fc1_te[base1 + idx1]  = l1;
                fc1_tm0[base1 + idx1] = s + off;
                fc1_tml[base1 + idx1] = chunk;
            }
            int idx2 = idx2_base + k;
            if (idx2 < cap) {
                fc2_te[base2 + idx2]  = l2;
                fc2_tm0[base2 + idx2] = s + off;
                fc2_tml[base2 + idx2] = chunk;
            }
        }
    }
}

__global__ void v4_scatter_add_masked_f32_kernel(
    const __nv_bfloat16* __restrict__ fc2_out,
    const int32_t*       __restrict__ sorted_tok_i32,
    const int32_t*       __restrict__ n_hit_ptr,
    float*               __restrict__ out_f32,
    int H)
{
    const int pos = blockIdx.x;
    if (pos >= n_hit_ptr[0]) return;
    const int tok = sorted_tok_i32[pos];
    const __nv_bfloat16* src = fc2_out + (int64_t)pos * H;
    float* dst = out_f32 + (int64_t)tok * H;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        atomicAdd(dst + h, __bfloat162float(src[h]));
    }
}

// ---------------------------------------------------------------------------
// Direct Zero-Unpack MMA Grouped MoE / Single-Matrix Kernel
//
// TIER:
//   0 = Sym8D-16 (2.00 bpw): p0 = uint16[E, K/64, N, 8]  (16B/row), cb = uint32[1024] (4 KiB)
//   1 = Sym4D-10 (2.50 bpw): p0 = uint8 [E, K/64, N, 16] (16B/row), p1 = uint32[E, K/64, N], cb = uint32[64]   (256 B)
//   2 = Sym4D-12 (3.00 bpw): p0 = uint8 [E, K/64, N, 16] (16B/row), p1 = uint64[E, K/64, N], cb = uint32[256]  (1 KiB)
//   3 = Sym4D-14 (3.50 bpw): p0 = uint8 [E, K/64, N, 16] (16B/row), p1 = uint64[E, K/64, N], p2 = uint32[E, K/64, N], cb = uint32[1024] (4 KiB)
//   4 = Sym2D-8  (4.00 bpw): p0 = uint8 [E, K/64, N, 32] (32B/row), cb = uint16[64] (128 B)
//
// Warp topology:
//   BM=128, BN=64: WARPS_M=4, WARPS_N=2 (256 threads) -> WM=2 (32M/warp), WN=4 (32N/warp)
//   BM=64,  BN=64: WARPS_M=2, WARPS_N=2 (128 threads) -> WM=2 (32M/warp), WN=4 (32N/warp)
//   BM=32,  BN=64: WARPS_M=2, WARPS_N=2 (128 threads) -> WM=1 (16M/warp), WN=4 (32N/warp)
//   BM=16,  BN=64: WARPS_M=1, WARPS_N=4 (128 threads) -> WM=1 (16M/warp), WN=2 (16N/warp)
// ---------------------------------------------------------------------------
template <int TIER, int BM, int BN, int WARPS_M, int WARPS_N, bool PER_ROW_SCALE, bool WSC_FP8, bool GATHER_A, bool SCALE_OUT, bool IS_MOE>
__global__ void __launch_bounds__(
    WARPS_M * WARPS_N * 32,
    (!PER_ROW_SCALE && (BM / WARPS_M) >= 64 && (WARPS_M * WARPS_N) >= 8) ? 1 : 2)
v4_fp8_mma_kernel(
    const uint8_t* __restrict__ a_ptr,        // [M_src, K] fp8
    const float*   __restrict__ a_scale_ptr,  // [M_src] f32 (PER_ROW) or [M_src, K/128] f32
    const uint8_t* __restrict__ p0_ptr,       // raw byte ptr to tiled [E, K/64, N, P0_ROW_BYTES]
    const uint8_t* __restrict__ p1_ptr,       // optional p1 (i32 or i64)
    const uint8_t* __restrict__ p2_ptr,       // optional p2 (i32 for TIER=3)
    const uint8_t* __restrict__ w_scale_ptr,  // [E, N] fp16 (PER_ROW) or [E, K/128, N] fp8/fp16
    const uint32_t* __restrict__ cb_ptr,      // codebook LUT
    const int32_t* __restrict__ task_e_ptr,
    const int32_t* __restrict__ task_m0_ptr,
    const int32_t* __restrict__ task_mlen_ptr,
    const int32_t* __restrict__ num_tasks_ptr,
    const int32_t* __restrict__ gather_idx_ptr,
    const float*   __restrict__ out_w_ptr,
    __nv_bfloat16* __restrict__ out_ptr,      // [M_tot, N] bf16
    int M_total, int N, int K, float cb_scale)
{
    if constexpr (IS_MOE) {
        if (num_tasks_ptr != nullptr && static_cast<int>(blockIdx.x) >= num_tasks_ptr[0]) {
            return;
        }
    }
    constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = (BM / WARPS_M) / 16;   // m16 tiles per warp
    constexpr int WN = (BN / WARPS_N) / 8;    // n8 tiles per warp
    constexpr int A_STRIDE = 80;              // 64B data + 16B pad -> 100% zero bank conflicts & 16B aligned!
    constexpr int P0_ROW_B = (TIER == 4) ? 32 : 16;
    constexpr int CB_U32_N = (TIER == 0) ? 1024 : (TIER == 1) ? 64 : (TIER == 2) ? 256 : (TIER == 3) ? 1024 : 32;

    const int tid_all = threadIdx.x;
    const int warp_id = tid_all >> 5;
    const int lane    = tid_all & 31;
    const int group   = lane >> 2;  // 0..7
    const int tid4    = lane & 3;   // 0..3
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
    const int n0 = blockIdx.y * BN;
    const int K64 = K >> 6;
    const int K128 = K >> 7;

    // Shared memory layout (<= 34 KiB total -> 2-4 CTAs/SM fit easily!)
    __shared__ uint32_t smem_cb[CB_U32_N];
    __shared__ int32_t  smem_tok[BM];
    __shared__ alignas(16) uint8_t  smem_A[2][BM][A_STRIDE];
    __shared__ alignas(16) uint8_t  smem_p0[2][BN][P0_ROW_B];
    __shared__ uint64_t smem_p1[2][BN];
    __shared__ uint32_t smem_p2[2][BN];

    // 1. Load FP8 codebook ONCE into SMEM (<= 4 KiB)
    for (int i = tid_all; i < CB_U32_N; i += NUM_THREADS) {
        smem_cb[i] = cb_ptr[i];
    }
    // Cache token indices for A rows
    for (int r = tid_all; r < BM; r += NUM_THREADS) {
        if (r < mlen) {
            smem_tok[r] = GATHER_A ? gather_idx_ptr[m0 + r] : (m0 + r);
        } else {
            smem_tok[r] = -1;
        }
    }
    __syncthreads();

    // Only keep per-row token IDs in registers during K-loop for g=128 mode (PER_ROW reads smem_tok once in epilogue -> -8 regs!)
    int tok_r0[PER_ROW_SCALE ? 1 : WM], tok_r1[PER_ROW_SCALE ? 1 : WM];
    if constexpr (!PER_ROW_SCALE) {
        #pragma unroll
        for (int wm = 0; wm < WM; ++wm) {
            int r0 = warp_m * (BM / WARPS_M) + wm * 16 + group;
            tok_r0[wm] = smem_tok[r0];
            tok_r1[wm] = smem_tok[r0 + 8];
        }
    }

    // Expert base pointers
    const int64_t p0_k64_stride = (int64_t)N * P0_ROW_B;
    const int64_t p0_e_off      = (int64_t)e_id * K64 * p0_k64_stride;
    const uint8_t* p0_base      = p0_ptr + p0_e_off;

    const int64_t p1_elem_b     = (TIER == 1) ? 4 : ((TIER == 2 || TIER == 3) ? 8 : 0);
    const uint8_t* p1_base      = p1_ptr + (int64_t)e_id * K64 * N * p1_elem_b;
    const uint32_t* p2_base     = reinterpret_cast<const uint32_t*>(p2_ptr) + (int64_t)e_id * K64 * N;

    const int64_t wsc_elem_b    = WSC_FP8 ? 1 : 2;
    const uint8_t* wsc_base     = PER_ROW_SCALE ? nullptr : (w_scale_ptr + (int64_t)e_id * K128 * N * wsc_elem_b);

    // Helper lambda: issue async GMEM -> SMEM load of K_SUB=64 tile `k64` into stage `buf`
    auto load_stage = [&](int k64, int buf) {
        const int k_byte_off = k64 << 6;
        // Load A: [BM, 64] = BM * 4 chunks of 16 bytes
        constexpr int A_CHUNKS = BM * 4;
        for (int idx = tid_all; idx < A_CHUNKS; idx += NUM_THREADS) {
            int r = idx >> 2;
            int c16 = idx & 3;
            int tok = smem_tok[r];
            uint8_t* dst = &smem_A[buf][r][c16 << 4];
            if (tok >= 0) {
                cp_async_16b(dst, a_ptr + (int64_t)tok * K + k_byte_off + (c16 << 4));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        // Load p0: [BN, P0_ROW_B]
        constexpr int P0_CHUNKS = BN * (P0_ROW_B / 16);
        const uint8_t* p0_k = p0_base + (int64_t)k64 * p0_k64_stride;
        for (int idx = tid_all; idx < P0_CHUNKS; idx += NUM_THREADS) {
            int rn = (P0_ROW_B == 16) ? idx : (idx >> 1);
            int c16 = (P0_ROW_B == 16) ? 0 : (idx & 1);
            int gn = n0 + rn;
            uint8_t* dst = &smem_p0[buf][rn][c16 << 4];
            if (gn < N) {
                cp_async_16b(dst, p0_k + (int64_t)gn * P0_ROW_B + (c16 << 4));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        // Load p1 / p2 synchronously (tiny: <= 512 bytes total!)
        if constexpr (TIER == 1) {
            const uint32_t* p1_k = reinterpret_cast<const uint32_t*>(p1_base) + (int64_t)k64 * N;
            for (int rn = tid_all; rn < BN; rn += NUM_THREADS) {
                int gn = n0 + rn;
                smem_p1[buf][rn] = (gn < N) ? static_cast<uint64_t>(p1_k[gn]) : 0ull;
            }
        } else if constexpr (TIER == 2 || TIER == 3) {
            const uint64_t* p1_k = reinterpret_cast<const uint64_t*>(p1_base) + (int64_t)k64 * N;
            for (int rn = tid_all; rn < BN; rn += NUM_THREADS) {
                int gn = n0 + rn;
                smem_p1[buf][rn] = (gn < N) ? p1_k[gn] : 0ull;
            }
            if constexpr (TIER == 3) {
                const uint32_t* p2_k = p2_base + (int64_t)k64 * N;
                for (int rn = tid_all; rn < BN; rn += NUM_THREADS) {
                    int gn = n0 + rn;
                    smem_p2[buf][rn] = (gn < N) ? p2_k[gn] : 0u;
                }
            }
        }
        cp_async_commit();
    };

    float acc[WM][WN][4];
    float dot[PER_ROW_SCALE ? 1 : WM][PER_ROW_SCALE ? 1 : WN][4];
    #pragma unroll
    for (int wm = 0; wm < WM; ++wm)
        #pragma unroll
        for (int wn = 0; wn < WN; ++wn)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[wm][wn][j] = 0.0f;
                if constexpr (!PER_ROW_SCALE) {
                    dot[wm][wn][j] = 0.0f;
                }
            }

    // Prologue: prefetch k64 = 0 into buf = 0
    load_stage(0, 0);
    int buf = 0;

    for (int k64 = 0; k64 < K64; ++k64) {
        if (k64 + 1 < K64) {
            load_stage(k64 + 1, buf ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // Execute 2 K=32 MMA waves over current K_SUB=64 stage!
        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            const int k_off_b = k_step << 5;  // 0 or 32 bytes

            // Load A fragments for all WM tiles of this warp from bank-conflict-free smem_A
            uint32_t a_reg[WM][4];
            #pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                int r0 = warp_m * (BM / WARPS_M) + wm * 16 + group;
                int r1 = r0 + 8;
                int c0 = k_off_b + (tid4 << 2);
                int c1 = c0 + 16;
                a_reg[wm][0] = *reinterpret_cast<const uint32_t*>(&smem_A[buf][r0][c0]);
                a_reg[wm][1] = *reinterpret_cast<const uint32_t*>(&smem_A[buf][r1][c0]);
                a_reg[wm][2] = *reinterpret_cast<const uint32_t*>(&smem_A[buf][r0][c1]);
                a_reg[wm][3] = *reinterpret_cast<const uint32_t*>(&smem_A[buf][r1][c1]);
            }

            // Decode B directly into mma.m16n8k32 uint32 registers & immediately fire WM MMAs!
            #pragma unroll
            for (int wn = 0; wn < WN; ++wn) {
                int rn = warp_n * (BN / WARPS_N) + wn * 8 + group;
                uint32_t b0, b1;

                if constexpr (TIER == 0) {
                    // Sym8D-16 (2.00 bpw, 4 KiB SMEM LUT): 1x LDS.32 + __popc per 4 weights!
                    const uint16_t* row16 = reinterpret_cast<const uint16_t*>(smem_p0[buf][rn]);
                    int half = tid4 & 1;
                    int v0 = (k_step << 2) + (tid4 >> 1);
                    int v1 = v0 + 2;

                    uint32_t c0 = row16[v0];
                    uint32_t s7_0 = (c0 >> 9) & 0x7Fu;
                    uint32_t b7_0 = __popc(s7_0) & 1u;
                    uint32_t s4_0 = half ? ((s7_0 >> 4) | (b7_0 << 3)) : (s7_0 & 0xFu);
                    uint32_t sgn0 = ((s4_0 & 1u) << 7) | ((s4_0 & 2u) << 14) | ((s4_0 & 4u) << 21) | ((s4_0 & 8u) << 28);
                    b0 = smem_cb[((c0 & 0x1FFu) << 1) | half] ^ sgn0;

                    uint32_t c1 = row16[v1];
                    uint32_t s7_1 = (c1 >> 9) & 0x7Fu;
                    uint32_t b7_1 = __popc(s7_1) & 1u;
                    uint32_t s4_1 = half ? ((s7_1 >> 4) | (b7_1 << 3)) : (s7_1 & 0xFu);
                    uint32_t sgn1 = ((s4_1 & 1u) << 7) | ((s4_1 & 2u) << 14) | ((s4_1 & 4u) << 21) | ((s4_1 & 8u) << 28);
                    b1 = smem_cb[((c1 & 0x1FFu) << 1) | half] ^ sgn1;
                } else if constexpr (TIER == 1) {
                    // Sym4D-10 (2.50 bpw, 256 B SMEM LUT): 1x LDS.32 + branchless XOR!
                    int v0 = (k_step << 3) + tid4;
                    int v1 = v0 + 4;
                    uint32_t p1 = static_cast<uint32_t>(smem_p1[buf][rn]);

                    uint32_t p0_a = smem_p0[buf][rn][v0];
                    uint32_t s23_a = (p1 >> (v0 << 1)) & 3u;
                    uint32_t sgn_a = ((p0_a & 0x40u) << 1) | ((p0_a & 0x80u) << 8) | ((s23_a & 1u) << 23) | ((s23_a & 2u) << 30);
                    b0 = smem_cb[p0_a & 0x3Fu] ^ sgn_a;

                    uint32_t p0_b = smem_p0[buf][rn][v1];
                    uint32_t s23_b = (p1 >> (v1 << 1)) & 3u;
                    uint32_t sgn_b = ((p0_b & 0x40u) << 1) | ((p0_b & 0x80u) << 8) | ((s23_b & 1u) << 23) | ((s23_b & 2u) << 30);
                    b1 = smem_cb[p0_b & 0x3Fu] ^ sgn_b;
                } else if constexpr (TIER == 2) {
                    // Sym4D-12 (3.00 bpw, 1 KiB SMEM LUT): 1x LDS.32 + branchless XOR!
                    int v0 = (k_step << 3) + tid4;
                    int v1 = v0 + 4;
                    uint64_t p1 = smem_p1[buf][rn];

                    uint32_t idx_a = smem_p0[buf][rn][v0];
                    uint32_t nib_a = static_cast<uint32_t>((p1 >> (v0 << 2)) & 0xFull);
                    uint32_t sgn_a = ((nib_a & 1u) << 7) | ((nib_a & 2u) << 14) | ((nib_a & 4u) << 21) | ((nib_a & 8u) << 28);
                    b0 = smem_cb[idx_a] ^ sgn_a;

                    uint32_t idx_b = smem_p0[buf][rn][v1];
                    uint32_t nib_b = static_cast<uint32_t>((p1 >> (v1 << 2)) & 0xFull);
                    uint32_t sgn_b = ((nib_b & 1u) << 7) | ((nib_b & 2u) << 14) | ((nib_b & 4u) << 21) | ((nib_b & 8u) << 28);
                    b1 = smem_cb[idx_b] ^ sgn_b;
                } else if constexpr (TIER == 3) {
                    // Sym4D-14 (3.50 bpw, 4 KiB SMEM LUT): 1x LDS.32 + branchless XOR!
                    int v0 = (k_step << 3) + tid4;
                    int v1 = v0 + 4;
                    uint64_t p1 = smem_p1[buf][rn];
                    uint32_t p2 = smem_p2[buf][rn];

                    uint32_t idx_a = smem_p0[buf][rn][v0] | (((p2 >> (v0 << 1)) & 3u) << 8);
                    uint32_t nib_a = static_cast<uint32_t>((p1 >> (v0 << 2)) & 0xFull);
                    uint32_t sgn_a = ((nib_a & 1u) << 7) | ((nib_a & 2u) << 14) | ((nib_a & 4u) << 21) | ((nib_a & 8u) << 28);
                    b0 = smem_cb[idx_a] ^ sgn_a;

                    uint32_t idx_b = smem_p0[buf][rn][v1] | (((p2 >> (v1 << 1)) & 3u) << 8);
                    uint32_t nib_b = static_cast<uint32_t>((p1 >> (v1 << 2)) & 0xFull);
                    uint32_t sgn_b = ((nib_b & 1u) << 7) | ((nib_b & 2u) << 14) | ((nib_b & 4u) << 21) | ((nib_b & 8u) << 28);
                    b1 = smem_cb[idx_b] ^ sgn_b;
                } else {
                    // Sym2D-8 (4.00 bpw, 128 B SMEM LUT): 2x LDS.16 packed into uint32!
                    const uint16_t* cb16 = reinterpret_cast<const uint16_t*>(smem_cb);
                    int v0 = ((k_step << 3) + tid4) << 1;
                    int v1 = v0 + 8;
                    uint32_t c0a = smem_p0[buf][rn][v0];
                    uint32_t c0b = smem_p0[buf][rn][v0 + 1];
                    uint32_t w0a = cb16[c0a & 0x3Fu] ^ (((c0a & 0x40u) << 1) | ((c0a & 0x80u) << 8));
                    uint32_t w0b = cb16[c0b & 0x3Fu] ^ (((c0b & 0x40u) << 1) | ((c0b & 0x80u) << 8));
                    b0 = w0a | (w0b << 16);

                    uint32_t c1a = smem_p0[buf][rn][v1];
                    uint32_t c1b = smem_p0[buf][rn][v1 + 1];
                    uint32_t w1a = cb16[c1a & 0x3Fu] ^ (((c1a & 0x40u) << 1) | ((c1a & 0x80u) << 8));
                    uint32_t w1b = cb16[c1b & 0x3Fu] ^ (((c1b & 0x40u) << 1) | ((c1b & 0x80u) << 8));
                    b1 = w1a | (w1b << 16);
                }

                #pragma unroll
                for (int wm = 0; wm < WM; ++wm) {
                    if constexpr (PER_ROW_SCALE) {
                        mma_m16n8k32_fp8(
                            acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                            a_reg[wm][0], a_reg[wm][1], a_reg[wm][2], a_reg[wm][3],
                            b0, b1);
                    } else {
                        mma_m16n8k32_fp8(
                            dot[wm][wn][0], dot[wm][wn][1], dot[wm][wn][2], dot[wm][wn][3],
                            a_reg[wm][0], a_reg[wm][1], a_reg[wm][2], a_reg[wm][3],
                            b0, b1);
                    }
                }
            }
        }

        // Group-128 mode only: fold per-128-block scales every odd k64 (PER_ROW mode skips completely -> ZERO in-loop scale overhead!)
        if constexpr (!PER_ROW_SCALE) {
            if (k64 & 1) {
                int kg = k64 >> 1;
                const uint8_t* wsc_k = wsc_base + (int64_t)kg * N * wsc_elem_b;
                float ws0_v[WN], ws1_v[WN];
                #pragma unroll
                for (int wn = 0; wn < WN; ++wn) {
                    int gc0 = n0 + warp_n * (BN / WARPS_N) + wn * 8 + (tid4 << 1);
                    if (gc0 + 1 < N) {
                        if constexpr (WSC_FP8) {
                            ws0_v[wn] = load_wscale_fp8(wsc_k + gc0);
                            ws1_v[wn] = load_wscale_fp8(wsc_k + gc0 + 1);
                        } else {
                            const __half* wh = reinterpret_cast<const __half*>(wsc_k);
                            ws0_v[wn] = load_wscale_fp16(wh + gc0);
                            ws1_v[wn] = load_wscale_fp16(wh + gc0 + 1);
                        }
                    } else {
                        ws0_v[wn] = 0.0f;
                        ws1_v[wn] = 0.0f;
                    }
                }
                #pragma unroll
                for (int wm = 0; wm < WM; ++wm) {
                    float as0 = (tok_r0[wm] >= 0) ? a_scale_ptr[(int64_t)tok_r0[wm] * K128 + kg] : 0.0f;
                    float as1 = (tok_r1[wm] >= 0) ? a_scale_ptr[(int64_t)tok_r1[wm] * K128 + kg] : 0.0f;
                    #pragma unroll
                    for (int wn = 0; wn < WN; ++wn) {
                        acc[wm][wn][0] += dot[wm][wn][0] * (as0 * ws0_v[wn]);
                        acc[wm][wn][1] += dot[wm][wn][1] * (as0 * ws1_v[wn]);
                        acc[wm][wn][2] += dot[wm][wn][2] * (as1 * ws0_v[wn]);
                        acc[wm][wn][3] += dot[wm][wn][3] * (as1 * ws1_v[wn]);
                        dot[wm][wn][0] = 0.0f;
                        dot[wm][wn][1] = 0.0f;
                        dot[wm][wn][2] = 0.0f;
                        dot[wm][wn][3] = 0.0f;
                    }
                }
            }
        }
        __syncthreads();
        buf ^= 1;
    }

    // Epilogue: single-shot per-row scale (if PER_ROW_SCALE) + optional router weight + BF16 store!
    float ws0_ep[PER_ROW_SCALE ? WN : 1], ws1_ep[PER_ROW_SCALE ? WN : 1];
    if constexpr (PER_ROW_SCALE) {
        const __half* wh = reinterpret_cast<const __half*>(w_scale_ptr) + (int64_t)e_id * N;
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
    }
    #pragma unroll
    for (int wm = 0; wm < WM; ++wm) {
        int r0 = warp_m * (BM / WARPS_M) + wm * 16 + group;
        int r1 = r0 + 8;
        float ow0 = (SCALE_OUT && r0 < mlen) ? out_w_ptr[m0 + r0] : 1.0f;
        float ow1 = (SCALE_OUT && r1 < mlen) ? out_w_ptr[m0 + r1] : 1.0f;
        if constexpr (PER_ROW_SCALE) {
            ow0 *= cb_scale;
            ow1 *= cb_scale;
            if (r0 < mlen) {
                int t0 = smem_tok[r0];
                if (t0 >= 0) ow0 *= a_scale_ptr[t0];
            }
            if (r1 < mlen) {
                int t1 = smem_tok[r1];
                if (t1 >= 0) ow1 *= a_scale_ptr[t1];
            }
        }
        #pragma unroll
        for (int wn = 0; wn < WN; ++wn) {
            int c0 = n0 + warp_n * (BN / WARPS_N) + wn * 8 + (tid4 << 1);
            if (c0 + 1 < N) {
                float m00 = ow0, m01 = ow0, m10 = ow1, m11 = ow1;
                if constexpr (PER_ROW_SCALE) {
                    m00 *= ws0_ep[wn];
                    m01 *= ws1_ep[wn];
                    m10 *= ws0_ep[wn];
                    m11 *= ws1_ep[wn];
                }
                if (r0 < mlen) {
                    __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[wm][wn][0] * m00, acc[wm][wn][1] * m01);
                    *reinterpret_cast<__nv_bfloat162*>(&out_ptr[(int64_t)(m0 + r0) * N + c0]) = v0;
                }
                if (r1 < mlen) {
                    __nv_bfloat162 v1 = __floats2bfloat162_rn(acc[wm][wn][2] * m10, acc[wm][wn][3] * m11);
                    *reinterpret_cast<__nv_bfloat162*>(&out_ptr[(int64_t)(m0 + r1) * N + c0]) = v1;
                }
            }
        }
    }
}

template <int TIER, bool PER_ROW_SCALE, bool WSC_FP8, bool GATHER_A, bool SCALE_OUT, bool IS_MOE>
void launch_dispatch(
    const torch::Tensor& a_fp8, const torch::Tensor& a_sc,
    const torch::Tensor& p0, const torch::Tensor& p1, const torch::Tensor& p2,
    const torch::Tensor& w_sc, const torch::Tensor& cb,
    const torch::Tensor& te, const torch::Tensor& tm0, const torch::Tensor& tml,
    const torch::Tensor& ntasks,
    const torch::Tensor& gidx, const torch::Tensor& ow,
    torch::Tensor& out, int N, int K, int bm, int max_grid_x, float cb_scale)
{
    int grid_x = IS_MOE ? (max_grid_x > 0 ? max_grid_x : (int)te.size(0)) : ((int)a_fp8.size(0) + bm - 1) / bm;
    if (grid_x <= 0) return;
    dim3 grid(grid_x, (N + 63) / 64);
    auto stream = at::cuda::getCurrentCUDAStream();
    const uint8_t* a_p   = reinterpret_cast<const uint8_t*>(a_fp8.data_ptr());
    const float*   asc_p = a_sc.data_ptr<float>();
    const uint8_t* p0_p  = reinterpret_cast<const uint8_t*>(p0.data_ptr());
    const uint8_t* p1_p  = reinterpret_cast<const uint8_t*>(p1.data_ptr());
    const uint8_t* p2_p  = reinterpret_cast<const uint8_t*>(p2.data_ptr());
    const uint8_t* wsc_p = reinterpret_cast<const uint8_t*>(w_sc.data_ptr());
    const uint32_t* cb_p = reinterpret_cast<const uint32_t*>(cb.data_ptr());
    const int32_t* te_p  = IS_MOE ? te.data_ptr<int32_t>() : nullptr;
    const int32_t* tm0_p = IS_MOE ? tm0.data_ptr<int32_t>() : nullptr;
    const int32_t* tml_p = IS_MOE ? tml.data_ptr<int32_t>() : nullptr;
    const int32_t* nt_p  = (IS_MOE && ntasks.numel() > 0) ? ntasks.data_ptr<int32_t>() : nullptr;
    const int32_t* gi_p  = GATHER_A ? gidx.data_ptr<int32_t>() : nullptr;
    const float*   ow_p  = SCALE_OUT ? ow.data_ptr<float>() : nullptr;
    __nv_bfloat16* o_p   = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    int M_tot = (int)out.size(0);

    if (bm == 128) {
        dim3 grid128(grid_x, (N + 127) / 128);
        v4_fp8_mma_kernel<TIER, 128, 128, 2, 4, PER_ROW_SCALE, WSC_FP8, GATHER_A, SCALE_OUT, IS_MOE><<<grid128, 256, 0, stream>>>(
            a_p, asc_p, p0_p, p1_p, p2_p, wsc_p, cb_p, te_p, tm0_p, tml_p, nt_p, gi_p, ow_p, o_p, M_tot, N, K, cb_scale);
    } else if (bm == 64) {
        dim3 grid64(grid_x, (N + 127) / 128);
        v4_fp8_mma_kernel<TIER, 64, 128, 1, 4, PER_ROW_SCALE, WSC_FP8, GATHER_A, SCALE_OUT, IS_MOE><<<grid64, 128, 0, stream>>>(
            a_p, asc_p, p0_p, p1_p, p2_p, wsc_p, cb_p, te_p, tm0_p, tml_p, nt_p, gi_p, ow_p, o_p, M_tot, N, K, cb_scale);
    } else if (bm == 32) {
        v4_fp8_mma_kernel<TIER, 32, 64, 1, 4, PER_ROW_SCALE, WSC_FP8, GATHER_A, SCALE_OUT, IS_MOE><<<grid, 128, 0, stream>>>(
            a_p, asc_p, p0_p, p1_p, p2_p, wsc_p, cb_p, te_p, tm0_p, tml_p, nt_p, gi_p, ow_p, o_p, M_tot, N, K, cb_scale);
    } else {
        v4_fp8_mma_kernel<TIER, 16, 64, 1, 4, PER_ROW_SCALE, WSC_FP8, GATHER_A, SCALE_OUT, IS_MOE><<<grid, 128, 0, stream>>>(
            a_p, asc_p, p0_p, p1_p, p2_p, wsc_p, cb_p, te_p, tm0_p, tml_p, nt_p, gi_p, ow_p, o_p, M_tot, N, K, cb_scale);
    }
}

template <int TIER>
void dispatch_flags(
    const torch::Tensor& a_fp8, const torch::Tensor& a_sc,
    const torch::Tensor& p0, const torch::Tensor& p1, const torch::Tensor& p2,
    const torch::Tensor& w_sc, const torch::Tensor& cb,
    const torch::Tensor& te, const torch::Tensor& tm0, const torch::Tensor& tml,
    const torch::Tensor& ntasks,
    const torch::Tensor& gidx, const torch::Tensor& ow,
    torch::Tensor& out, int N, int K, int bm, int max_grid_x, float cb_scale,
    bool per_row, bool wsc_fp8, bool gather_a, bool scale_out, bool is_moe)
{
    int smode = per_row ? 2 : (wsc_fp8 ? 1 : 0);
    int mask = (smode << 3) | (gather_a ? 4 : 0) | (scale_out ? 2 : 0) | (is_moe ? 1 : 0);
    switch (mask) {
        case 0:  launch_dispatch<TIER, false, false, false, false, false>(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cb_scale); break;
        case 1:  launch_dispatch<TIER, false, false, false, false, true >(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cb_scale); break;
        case 3:  launch_dispatch<TIER, false, false, false, true,  true >(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cb_scale); break;
        case 5:  launch_dispatch<TIER, false, false, true,  false, true >(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cb_scale); break;
        case 8:  launch_dispatch<TIER, false, true,  false, false, false>(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cb_scale); break;
        case 9:  launch_dispatch<TIER, false, true,  false, false, true >(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cb_scale); break;
        case 11: launch_dispatch<TIER, false, true,  false, true,  true >(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cb_scale); break;
        case 13: launch_dispatch<TIER, false, true,  true,  false, true >(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cb_scale); break;
        case 16: launch_dispatch<TIER, true,  false, false, false, false>(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cb_scale); break;
        case 17: launch_dispatch<TIER, true,  false, false, false, true >(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cb_scale); break;
        case 19: launch_dispatch<TIER, true,  false, false, true,  true >(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cb_scale); break;
        case 21: launch_dispatch<TIER, true,  false, true,  false, true >(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cb_scale); break;
        default: TORCH_CHECK(false, "Unsupported flag combination mask=", mask);
    }
}

} // namespace

void v4_mma_forward(
    torch::Tensor a_fp8, torch::Tensor a_sc,
    torch::Tensor p0, torch::Tensor p1, torch::Tensor p2,
    torch::Tensor w_sc, torch::Tensor cb,
    torch::Tensor te, torch::Tensor tm0, torch::Tensor tml,
    torch::Tensor ntasks,
    torch::Tensor gidx, torch::Tensor ow,
    torch::Tensor out, int tier, int N, int K, int bm, int max_grid_x, double cb_scale,
    bool gather_a, bool scale_out, bool is_moe)
{
    bool per_row = (a_sc.dim() == 1);
    bool wsc_fp8 = (w_sc.scalar_type() == torch::kFloat8_e4m3fn);
    if (per_row) {
        TORCH_CHECK(w_sc.scalar_type() == torch::kFloat16, "PER_ROW_SCALE mode requires float16 w_sc");
    } else {
        TORCH_CHECK(wsc_fp8 || w_sc.scalar_type() == torch::kFloat16, "w_sc must be float8_e4m3fn or float16");
    }
    float cbs = static_cast<float>(cb_scale);
    if (tier == 0)      dispatch_flags<0>(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cbs,per_row,wsc_fp8,gather_a,scale_out,is_moe);
    else if (tier == 1) dispatch_flags<1>(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cbs,per_row,wsc_fp8,gather_a,scale_out,is_moe);
    else if (tier == 2) dispatch_flags<2>(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cbs,per_row,wsc_fp8,gather_a,scale_out,is_moe);
    else if (tier == 3) dispatch_flags<3>(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cbs,per_row,wsc_fp8,gather_a,scale_out,is_moe);
    else if (tier == 4) dispatch_flags<4>(a_fp8,a_sc,p0,p1,p2,w_sc,cb,te,tm0,tml,ntasks,gidx,ow,out,N,K,bm,max_grid_x,cbs,per_row,wsc_fp8,gather_a,scale_out,is_moe);
    else TORCH_CHECK(false, "Invalid tier=", tier);
}

static inline uint8_t* resolve_miss_ptr(const torch::Tensor& t) {
    if (t.numel() <= 0) return nullptr;
    if (t.is_cuda()) return t.data_ptr<uint8_t>();
    void* dptr = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dptr, t.data_ptr(), 0);
    TORCH_CHECK(err == cudaSuccess, "miss_flags CPU tensor must be pinned (mapped): ", cudaGetErrorString(err));
    return reinterpret_cast<uint8_t*>(dptr);
}

void v4_unified_decode_gemv(
    torch::Tensor a_bf16,
    std::vector<torch::Tensor> p0_list,
    std::vector<torch::Tensor> p1_list,
    std::vector<torch::Tensor> p2_list,
    std::vector<torch::Tensor> wsc_list,
    std::vector<torch::Tensor> cb_list,
    std::vector<double> cb_scales,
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
    TierPtrPack tp{};
    for (int t = 0; t < 5; ++t) {
        tp.p0[t]    = reinterpret_cast<const uint8_t*>(p0_list[t].data_ptr());
        tp.p1[t]    = reinterpret_cast<const uint8_t*>(p1_list[t].data_ptr());
        tp.p2[t]    = reinterpret_cast<const uint8_t*>(p2_list[t].data_ptr());
        tp.w_sc[t]  = reinterpret_cast<const __half*>(wsc_list[t].data_ptr());
        tp.cb[t]    = reinterpret_cast<const uint32_t*>(cb_list[t].data_ptr());
        tp.cb_sc[t] = static_cast<float>(cb_scales[t]);
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(M_tot, (N + 127) / 128, split_k);
    const __nv_bfloat16* a_p = reinterpret_cast<const __nv_bfloat16*>(a_bf16.data_ptr());
    const int32_t* ids_p = topk_ids.data_ptr<int32_t>();
    const float*   tw_p  = scale_out ? topk_w.data_ptr<float>() : nullptr;
    const int32_t* et_p  = e_to_tier.data_ptr<int32_t>();
    const int32_t* el_p  = e_to_loc.data_ptr<int32_t>();
    uint8_t*       mf_p  = resolve_miss_ptr(miss_flags);
    void* o_p = out.data_ptr();

    int mask = (gather_a ? 4 : 0) | (scale_out ? 2 : 0) | (reduce_tok ? 1 : 0);
    if (split_k == 1) {
        switch (mask) {
            case 4: v4_unified_decode_gemv_kernel<true,  false, false, 1><<<grid, 128, 0, stream>>>(a_p, tp, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            case 3: v4_unified_decode_gemv_kernel<false, true,  true,  1><<<grid, 128, 0, stream>>>(a_p, tp, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            case 2: v4_unified_decode_gemv_kernel<false, true,  false, 1><<<grid, 128, 0, stream>>>(a_p, tp, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            case 0: v4_unified_decode_gemv_kernel<false, false, false, 1><<<grid, 128, 0, stream>>>(a_p, tp, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            default: TORCH_CHECK(false, "Unsupported decode gemv mask=", mask);
        }
    } else {
        TORCH_CHECK(split_k == 2, "split_k must be 1 or 2");
        switch (mask) {
            case 4: v4_unified_decode_gemv_kernel<true,  false, false, 2><<<grid, 128, 0, stream>>>(a_p, tp, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            case 3: v4_unified_decode_gemv_kernel<false, true,  true,  2><<<grid, 128, 0, stream>>>(a_p, tp, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            case 2: v4_unified_decode_gemv_kernel<false, true,  false, 2><<<grid, 128, 0, stream>>>(a_p, tp, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            case 0: v4_unified_decode_gemv_kernel<false, false, false, 2><<<grid, 128, 0, stream>>>(a_p, tp, ids_p, tw_p, et_p, el_p, mf_p, o_p, N, K, top_k); break;
            default: TORCH_CHECK(false, "Unsupported decode gemv mask=", mask);
        }
    }
}

void v4_build_tier_tasks(
    torch::Tensor topk_ids, torch::Tensor topk_w,
    torch::Tensor e_to_tier_fc1, torch::Tensor e_to_loc_fc1,
    torch::Tensor e_to_tier_fc2, torch::Tensor e_to_loc_fc2,
    torch::Tensor miss_flags, torch::Tensor n_hit_out,
    torch::Tensor sorted_tok_i32, torch::Tensor sorted_tok_i64, torch::Tensor sorted_w_out,
    torch::Tensor fc1_te, torch::Tensor fc1_tm0, torch::Tensor fc1_tml, torch::Tensor fc1_ntasks,
    torch::Tensor fc2_te, torch::Tensor fc2_tm0, torch::Tensor fc2_tml, torch::Tensor fc2_ntasks,
    int E, int top_k, int bm_s, int bm_l, int thr)
{
    int M_tot = (int)topk_ids.numel();
    int cap   = (int)fc1_te.size(1);
    int n_buckets = (int)fc1_ntasks.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    uint8_t* mf_p = resolve_miss_ptr(miss_flags);
    int32_t* nh_p = (n_hit_out.numel() > 0) ? n_hit_out.data_ptr<int32_t>() : nullptr;
    v4_build_tier_tasks_kernel<<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        e_to_tier_fc1.data_ptr<int32_t>(), e_to_loc_fc1.data_ptr<int32_t>(),
        e_to_tier_fc2.data_ptr<int32_t>(), e_to_loc_fc2.data_ptr<int32_t>(),
        mf_p, nh_p,
        sorted_tok_i32.data_ptr<int32_t>(), sorted_tok_i64.data_ptr<int64_t>(), sorted_w_out.data_ptr<float>(),
        fc1_te.data_ptr<int32_t>(), fc1_tm0.data_ptr<int32_t>(), fc1_tml.data_ptr<int32_t>(), fc1_ntasks.data_ptr<int32_t>(),
        fc2_te.data_ptr<int32_t>(), fc2_tm0.data_ptr<int32_t>(), fc2_tml.data_ptr<int32_t>(), fc2_ntasks.data_ptr<int32_t>(),
        nullptr,
        M_tot, E, top_k, bm_s, bm_l, thr, cap, n_buckets);
}

void v44_build_tier_tasks_inv(
    torch::Tensor topk_ids, torch::Tensor topk_w,
    torch::Tensor e_to_tier_fc1, torch::Tensor e_to_loc_fc1,
    torch::Tensor e_to_tier_fc2, torch::Tensor e_to_loc_fc2,
    torch::Tensor miss_flags, torch::Tensor n_hit_out,
    torch::Tensor sorted_tok_i32, torch::Tensor sorted_tok_i64, torch::Tensor sorted_w_out,
    torch::Tensor fc1_te, torch::Tensor fc1_tm0, torch::Tensor fc1_tml, torch::Tensor fc1_ntasks,
    torch::Tensor fc2_te, torch::Tensor fc2_tm0, torch::Tensor fc2_tml, torch::Tensor fc2_ntasks,
    torch::Tensor inv_pos_out,
    int E, int top_k, int bm_s, int bm_l, int thr)
{
    int M_tot = (int)topk_ids.numel();
    int cap   = (int)fc1_te.size(1);
    int n_buckets = (int)fc1_ntasks.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    uint8_t* mf_p = resolve_miss_ptr(miss_flags);
    int32_t* nh_p = (n_hit_out.numel() > 0) ? n_hit_out.data_ptr<int32_t>() : nullptr;
    int32_t* ip_p = (inv_pos_out.numel() > 0) ? inv_pos_out.data_ptr<int32_t>() : nullptr;
    v4_build_tier_tasks_kernel<<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        e_to_tier_fc1.data_ptr<int32_t>(), e_to_loc_fc1.data_ptr<int32_t>(),
        e_to_tier_fc2.data_ptr<int32_t>(), e_to_loc_fc2.data_ptr<int32_t>(),
        mf_p, nh_p,
        sorted_tok_i32.data_ptr<int32_t>(), sorted_tok_i64.data_ptr<int64_t>(), sorted_w_out.data_ptr<float>(),
        fc1_te.data_ptr<int32_t>(), fc1_tm0.data_ptr<int32_t>(), fc1_tml.data_ptr<int32_t>(), fc1_ntasks.data_ptr<int32_t>(),
        fc2_te.data_ptr<int32_t>(), fc2_tm0.data_ptr<int32_t>(), fc2_tml.data_ptr<int32_t>(), fc2_ntasks.data_ptr<int32_t>(),
        ip_p,
        M_tot, E, top_k, bm_s, bm_l, thr, cap, n_buckets);
}

void v4_scatter_add_masked_f32(
    torch::Tensor fc2_out, torch::Tensor sorted_tok_i32,
    torch::Tensor n_hit_out, torch::Tensor out_f32)
{
    int M_tot = (int)fc2_out.size(0);
    int H     = (int)fc2_out.size(1);
    if (M_tot <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    v4_scatter_add_masked_f32_kernel<<<M_tot, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(fc2_out.data_ptr()),
        sorted_tok_i32.data_ptr<int32_t>(),
        n_hit_out.data_ptr<int32_t>(),
        out_f32.data_ptr<float>(),
        H);
}

"""
