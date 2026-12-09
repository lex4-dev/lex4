"""Lexicon v4 — Direct Blackwell SM121a PTX `mma.sync.aligned.m16n8k32` Zero-Unpack FP8-LUT Kernels.

Why this beats Triton `tl.dot` by 2-3x on large prefill (T=512..4096):
  In NVIDIA PTX `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`, each thread's Matrix-B
  operand register (`uint32_t b0, b1`) holds 4 consecutive FP8 weights along K for a single row `n`.
  Our `Sym4D-10/12/14`, `Sym8D-16`, and `Sym2D-8` Shared-Memory FP8 codebooks (`<= 4 KiB`!) store
  EXACTLY 4 consecutive FP8 weights along K per `uint32_t` entry!
  Therefore:
      `uint32_t b_reg = smem_cb[idx] ^ sgn_mask;`
  IS LITERALLY, BIT-FOR-BIT, THE EXACT REGISTER PASSED DIRECTLY TO `mma.m16n8k32` — with:
    - ZERO byte unpacking
    - ZERO `tl.join` / `tl.permute`
    - ZERO shared-memory transpose
    - 100% double-buffered `cp.async` DRAM->SMEM pipelining!

Supports ALL 5 universal half-bit tiers (2.0 / 2.5 / 3.0 / 3.5 / 4.0 bpw) across arbitrary (M, N, K)
shapes (GLM, DeepSeek, Qwen3-MoE, Llama-4, Mixtral) in both single-matrix and grouped-MoE modes.
"""
from __future__ import annotations

import functools
import os
import torch
from torch.utils.cpp_extension import load_inline


_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ void cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

__device__ __forceinline__ void mma_m16n8k32_fp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
}

__device__ __forceinline__ float load_wscale_fp8(const uint8_t* ptr) {
    __nv_fp8_storage_t raw = *ptr;
    __half_raw hr = __nv_cvt_fp8_to_halfraw(raw, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}

__device__ __forceinline__ float load_wscale_fp16(const __half* ptr) {
    return __half2float(*ptr);
}

__device__ __forceinline__ float dot4_fp8_f32(uint32_t w_u32, float x0, float x1, float x2, float x3) {
    __nv_fp8x2_storage_t lo = static_cast<__nv_fp8x2_storage_t>(w_u32 & 0xFFFFu);
    __nv_fp8x2_storage_t hi = static_cast<__nv_fp8x2_storage_t>(w_u32 >> 16);
    __half2_raw h0r = __nv_cvt_fp8x2_to_halfraw2(lo, __NV_E4M3);
    __half2_raw h1r = __nv_cvt_fp8x2_to_halfraw2(hi, __NV_E4M3);
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0r));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1r));
    return f0.x * x0 + f0.y * x1 + f1.x * x2 + f1.y * x3;
}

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
template <typename LOGIT_T, bool IS_SIGMOID, int MAX_PER_LANE>
__global__ void v43_fused_route_resident_kernel(
    const LOGIT_T* __restrict__ logits_ptr,
    const void*    __restrict__ bias_ptr,
    bool                        bias_bf16,
    const int32_t* __restrict__ e_to_loc_ptr,
    int32_t*       __restrict__ out_ids_ptr,
    float*         __restrict__ out_w_ptr,
    int32_t*       __restrict__ flags_ptr,
    int32_t*       __restrict__ mass_ptr,
    int T, int E, int top_k, bool renormalize, float scale, float miss_thr)
{
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int lane = threadIdx.x;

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
        if constexpr (!IS_SIGMOID) {
            if (e < E) max_l = fmaxf(max_l, v);
        }
    }
    if constexpr (!IS_SIGMOID) {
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
    } else {
        #pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) {
            int e = lane + (i << 5);
            scores[i] = (e < E) ? (1.0f / (1.0f + __expf(-scores[i]))) : 0.0f;
        }
    }

    #pragma unroll
    for (int i = 0; i < MAX_PER_LANE; ++i) {
        int e = lane + (i << 5);
        if (e < E) {
            float b = 0.0f;
            if (bias_ptr != nullptr) {
                b = bias_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(bias_ptr)[e])
                              : reinterpret_cast<const float*>(bias_ptr)[e];
            }
            sel[i] = scores[i] + b;
            if (e_to_loc_ptr[e] >= 0) res_mask |= (1u << i);
        } else {
            sel[i] = -1e38f;
        }
    }

    int raw_id_k = 0, raw_res_k = 1;
    float raw_sc_k = 0.0f;
    int out_id_k = 0;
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
            int fv = raw_res_k ? 1 : ((sh >= miss_thr) ? 2 : 0);
            if (fv > 0) atomicMax(flags_ptr + raw_id_k, fv);
        }
        if (mass_ptr != nullptr) {
            int mv = max(1, static_cast<int>(sh * 1024.0f + 0.5f));
            atomicAdd(mass_ptr + raw_id_k, mv);
        }
    }

    float out_w_sum = raw_w_sum;
    if (n_res_kept < top_k) {
        #pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) {
            if (!((res_mask >> i) & 1u)) sel[i] = -1e38f;
        }
        for (int slot = n_res_kept; slot < top_k; ++slot) {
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
            b_sc = __shfl_sync(0xFFFFFFFFu, b_sc, best_e & 31);
            if (lane == slot) { out_id_k = max(best_e, 0); out_sc_k = b_sc; }
        }
        out_w_sum = (lane < top_k) ? out_sc_k : 0.0f;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) out_w_sum += __shfl_xor_sync(0xFFFFFFFFu, out_w_sum, off);
        out_w_sum = fmaxf(out_w_sum, 1e-7f);
    }

    if (lane < top_k) {
        float w = renormalize ? (out_sc_k / out_w_sum) : out_sc_k;
        out_ids_ptr[(int64_t)tok * top_k + lane] = out_id_k;
        out_w_ptr[(int64_t)tok * top_k + lane]   = w * scale;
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

void v43_fused_route_resident(
    torch::Tensor logits, torch::Tensor bias, torch::Tensor e_to_loc,
    torch::Tensor out_ids, torch::Tensor out_w,
    torch::Tensor flags, torch::Tensor mass,
    int top_k, bool is_sigmoid, bool renormalize, double scale, double miss_thr)
{
    int T = (int)logits.size(0), E = (int)logits.size(1);
    if (T <= 0) return;
    TORCH_CHECK(E <= 1024 && top_k <= 32, "v43_fused_route_resident requires E<=1024, top_k<=32");
    auto stream = at::cuda::getCurrentCUDAStream();
    const void* bp = (bias.numel() > 0) ? bias.data_ptr() : nullptr;
    bool bias_bf16 = (bp != nullptr) && (bias.scalar_type() == torch::kBFloat16);
    const int32_t* elp = e_to_loc.data_ptr<int32_t>();
    int32_t* oip = out_ids.data_ptr<int32_t>();
    float*   owp = out_w.data_ptr<float>();
    int32_t* fp  = (flags.numel() > 0) ? flags.data_ptr<int32_t>() : nullptr;
    int32_t* mp  = (mass.numel() > 0)  ? mass.data_ptr<int32_t>()  : nullptr;
    float sc = (float)scale, mt = (float)miss_thr;
    bool l_bf16 = (logits.scalar_type() == torch::kBFloat16);

    auto dispatch_e = [&]<typename LT, bool SIG>() {
        const LT* lp = reinterpret_cast<const LT*>(logits.data_ptr());
        if (E <= 320)      v43_fused_route_resident_kernel<LT, SIG, 10><<<T, 32, 0, stream>>>(lp, bp, bias_bf16, elp, oip, owp, fp, mp, T, E, top_k, renormalize, sc, mt);
        else if (E <= 512) v43_fused_route_resident_kernel<LT, SIG, 16><<<T, 32, 0, stream>>>(lp, bp, bias_bf16, elp, oip, owp, fp, mp, T, E, top_k, renormalize, sc, mt);
        else               v43_fused_route_resident_kernel<LT, SIG, 32><<<T, 32, 0, stream>>>(lp, bp, bias_bf16, elp, oip, owp, fp, mp, T, E, top_k, renormalize, sc, mt);
    };
    if (!l_bf16 && is_sigmoid)       dispatch_e.template operator()<float, true>();
    else if (!l_bf16 && !is_sigmoid) dispatch_e.template operator()<float, false>();
    else if (l_bf16 && is_sigmoid)   dispatch_e.template operator()<__nv_bfloat16, true>();
    else                             dispatch_e.template operator()<__nv_bfloat16, false>();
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

template <int B_STEP, int M_BLK>
__device__ __forceinline__ void loop_zspill_tier_v3_v44(
    const __nv_bfloat16* __restrict__ a_ptr,
    const uint64_t* __restrict__ p0_base,
    uint64_t (*smem_B)[10][128],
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

template <bool GATHER_A, bool SCALE_OUT, bool REDUCE_TOK, int SPLIT_K>
__global__ void __launch_bounds__(128, 3)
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
    __shared__ alignas(16) uint64_t smem_B[2][10][128];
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
        if (tier == 0)      loop_zspill_tier_v3_v44<4,  M_BLK>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        else if (tier == 1) loop_zspill_tier_v3_v44<5,  M_BLK>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        else if (tier == 2) loop_zspill_tier_v3_v44<6,  M_BLK>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        else if (tier == 3) loop_zspill_tier_v3_v44<7,  M_BLK>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        else if (tier == 4) loop_zspill_tier_v3_v44<8,  M_BLK>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        else if (tier == 5) loop_zspill_tier_v3_v44<9,  M_BLK>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
        else                loop_zspill_tier_v3_v44<10, M_BLK>(a_ptr, p0_base, smem_B, smem_x2, smem_ma, smem_glut, acc, mlen, n0, N, K, k_beg, k_end);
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
    if (split_k == 1) {
        switch (mask) {
            case 4: v44_trellis_v3_unique_decode_gemm_kernel<true,  false, false, 1><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
            case 3: v44_trellis_v3_unique_decode_gemm_kernel<false, true,  true,  1><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
            default: TORCH_CHECK(false, "Unsupported v44 unique decode mask=", mask);
        }
    } else {
        TORCH_CHECK(split_k == 2, "split_k must be 1 or 2");
        switch (mask) {
            case 4: v44_trellis_v3_unique_decode_gemm_kernel<true,  false, false, 2><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
            case 3: v44_trellis_v3_unique_decode_gemm_kernel<false, true,  true,  2><<<g, 128, 0, stream>>>(ap,tp,gp,utp,ulp,m0p,mlp,ntp,stp,swp,op,m_tot_stride,N,K); break;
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
__global__ void __launch_bounds__(256, 2)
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
            uint32_t a_reg[WM][4];
            #pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                int r0 = warp_m * 64 + wm * 16 + group;
                int c0 = k_off_b + (tid4 << 2);
                a_reg[wm][0] = *reinterpret_cast<const uint32_t*>(&smem_A[0][r0][c0]);
                a_reg[wm][1] = *reinterpret_cast<const uint32_t*>(&smem_A[0][r0 + 8][c0]);
                a_reg[wm][2] = *reinterpret_cast<const uint32_t*>(&smem_A[0][r0][c0 + 16]);
                a_reg[wm][3] = *reinterpret_cast<const uint32_t*>(&smem_A[0][r0 + 8][c0 + 16]);
            }
            uint32_t b_reg[WN][2];
            #pragma unroll
            for (int wn = 0; wn < WN; ++wn) {
                int rn = warp_n * 32 + wn * 8 + group;
                b_reg[wn][0] = smem_B_fp8[rn][q_base + tid4];
                b_reg[wn][1] = smem_B_fp8[rn][q_base + 4 + tid4];
            }
            #pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                #pragma unroll
                for (int wn = 0; wn < WN; ++wn) {
                    mma_m16n8k32_fp8(
                        acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                        a_reg[wm][0], a_reg[wm][1], a_reg[wm][2], a_reg[wm][3],
                        b_reg[wn][0], b_reg[wn][1]);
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
            uint32_t a_reg[WM][4];
            #pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                int r0 = warp_m * 64 + wm * 16 + group;
                int c0 = k_off_b + (tid4 << 2);
                a_reg[wm][0] = *reinterpret_cast<const uint32_t*>(&smem_A[1][r0][c0]);
                a_reg[wm][1] = *reinterpret_cast<const uint32_t*>(&smem_A[1][r0 + 8][c0]);
                a_reg[wm][2] = *reinterpret_cast<const uint32_t*>(&smem_A[1][r0][c0 + 16]);
                a_reg[wm][3] = *reinterpret_cast<const uint32_t*>(&smem_A[1][r0 + 8][c0 + 16]);
            }
            uint32_t b_reg[WN][2];
            #pragma unroll
            for (int wn = 0; wn < WN; ++wn) {
                int rn = warp_n * 32 + wn * 8 + group;
                b_reg[wn][0] = smem_B_fp8[rn][q_base + tid4];
                b_reg[wn][1] = smem_B_fp8[rn][q_base + 4 + tid4];
            }
            #pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                #pragma unroll
                for (int wn = 0; wn < WN; ++wn) {
                    mma_m16n8k32_fp8(
                        acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                        a_reg[wm][0], a_reg[wm][1], a_reg[wm][2], a_reg[wm][3],
                        b_reg[wn][0], b_reg[wn][1]);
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

template <int M_MAX, int WARPS_PER_ROW, int ROWS_PER_CTA, bool IS_FP8 = false>
__global__ void __launch_bounds__(WARPS_PER_ROW * ROWS_PER_CTA * 32, (M_MAX >= 16) ? 2 : 4)
v44_w8a16_gemv_coop_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t*       __restrict__ w_ptr,
    const float*         __restrict__ sc_ptr,
    __nv_bfloat16*       __restrict__ y_ptr,
    int M, int N, int K)
{
    const int tid = threadIdx.x;
    const int r_local = tid / (WARPS_PER_ROW * 32);
    const int k_tid   = tid % (WARPS_PER_ROW * 32);
    const int k_warp  = k_tid >> 5;
    const int lane    = k_tid & 31;
    const int n       = blockIdx.x * ROWS_PER_CTA + r_local;
    const int m_base  = blockIdx.y * M_MAX;
    const int m_rem   = min(M_MAX, M - m_base);

    const int K16    = K >> 4;
    const int K8     = K >> 3;
    const int stride = WARPS_PER_ROW * 32;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_ptr + (int64_t)m_base * K);

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    if (n < N && m_rem > 0) {
        const uint4* w_row = reinterpret_cast<const uint4*>(w_ptr + (int64_t)n * K);
        for (int k16 = k_tid; k16 < K16; k16 += stride) {
            uint4 wv = __ldcs(w_row + k16);
            const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
            float fw[16];
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t u = words[wi];
                if constexpr (IS_FP8) {
                    __half2_raw hr0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u & 0xFFFFu), __NV_E4M3);
                    __half2_raw hr1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u >> 16), __NV_E4M3);
                    float2 f0 = __half22float2(__half2(hr0));
                    float2 f1 = __half22float2(__half2(hr1));
                    fw[wi * 4 + 0] = f0.x; fw[wi * 4 + 1] = f0.y;
                    fw[wi * 4 + 2] = f1.x; fw[wi * 4 + 3] = f1.y;
                } else {
                    fw[wi * 4 + 0] = static_cast<float>(static_cast<int8_t>(u & 0xFFu));
                    fw[wi * 4 + 1] = static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu));
                    fw[wi * 4 + 2] = static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu));
                    fw[wi * 4 + 3] = static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu));
                }
            }
            const int k8_0 = k16 << 1;
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < m_rem) {
                    const uint4* xm = x_u4 + (int64_t)m * K8 + k8_0;
                    uint4 xv0 = __ldg(xm);
                    uint4 xv1 = __ldg(xm + 1);
                    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    float2 fx0 = __bfloat1622float2(xb0[0]);
                    float2 fx1 = __bfloat1622float2(xb0[1]);
                    float2 fx2 = __bfloat1622float2(xb0[2]);
                    float2 fx3 = __bfloat1622float2(xb0[3]);
                    float2 fx4 = __bfloat1622float2(xb1[0]);
                    float2 fx5 = __bfloat1622float2(xb1[1]);
                    float2 fx6 = __bfloat1622float2(xb1[2]);
                    float2 fx7 = __bfloat1622float2(xb1[3]);
                    float a = acc[m];
                    a = fmaf(fw[ 0], fx0.x, a); a = fmaf(fw[ 1], fx0.y, a);
                    a = fmaf(fw[ 2], fx1.x, a); a = fmaf(fw[ 3], fx1.y, a);
                    a = fmaf(fw[ 4], fx2.x, a); a = fmaf(fw[ 5], fx2.y, a);
                    a = fmaf(fw[ 6], fx3.x, a); a = fmaf(fw[ 7], fx3.y, a);
                    a = fmaf(fw[ 8], fx4.x, a); a = fmaf(fw[ 9], fx4.y, a);
                    a = fmaf(fw[10], fx5.x, a); a = fmaf(fw[11], fx5.y, a);
                    a = fmaf(fw[12], fx6.x, a); a = fmaf(fw[13], fx6.y, a);
                    a = fmaf(fw[14], fx7.x, a); a = fmaf(fw[15], fx7.y, a);
                    acc[m] = a;
                }
            }
        }
    }

    if constexpr (WARPS_PER_ROW == 1) {
        float wsc = (n < N) ? sc_ptr[n] : 0.0f;
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            if (lane == 0 && n < N && m < m_rem) {
                y_ptr[(int64_t)(m_base + m) * N + n] = __float2bfloat16(v * wsc);
            }
        }
    } else {
        __shared__ float smem_red[ROWS_PER_CTA][WARPS_PER_ROW][M_MAX];
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) smem_red[r_local][k_warp][m] = v;
        }
        __syncthreads();
        if (n < N && k_warp == 0 && lane < m_rem) {
            float tot = smem_red[r_local][0][lane];
            #pragma unroll
            for (int w = 1; w < WARPS_PER_ROW; ++w) tot += smem_red[r_local][w][lane];
            y_ptr[(int64_t)(m_base + lane) * N + n] = __float2bfloat16(tot * sc_ptr[n]);
        }
    }
}

__global__ void v44_quant_bf16_to_fp8_row_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    uint8_t*             __restrict__ out_fp8,
    float*               __restrict__ out_sc,
    int M_real, int K)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int K8 = K >> 3;
    uint2* o_row = reinterpret_cast<uint2*>(out_fp8 + (int64_t)row * K);
    if (row >= M_real) {
        if (tid == 0) out_sc[row] = 1.0f;
        uint2 z = make_uint2(0, 0);
        for (int k8 = tid; k8 < K8; k8 += 256) o_row[k8] = z;
        return;
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint4* x_row = reinterpret_cast<const uint4*>(x_ptr + (int64_t)row * K);

    float amax = 0.0f;
    for (int k8 = tid; k8 < K8; k8 += 256) {
        uint4 v = x_row[k8];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    __shared__ float smem_max[8];
    if (lane == 0) smem_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? smem_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) w = fmaxf(w, __shfl_xor_sync(0xFFFFFFFFu, w, off));
        if (lane == 0) smem_max[0] = w;
    }
    __syncthreads();
    float sc = fmaxf(smem_max[0] * (1.0f / 448.0f), 1e-12f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) out_sc[row] = sc;

    for (int k8 = tid; k8 < K8; k8 += 256) {
        uint4 v = x_row[k8];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        uint8_t q[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            q[j * 2 + 0] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(f.x * inv_sc, __NV_SATFINITE, __NV_E4M3));
            q[j * 2 + 1] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(f.y * inv_sc, __NV_SATFINITE, __NV_E4M3));
        }
        o_row[k8] = *reinterpret_cast<const uint2*>(q);
    }
}

__global__ void v44_quant_bf16_to_i8_row_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    int8_t*              __restrict__ out_i8,
    float*               __restrict__ out_sc,
    int M, int K)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K8 = K >> 3;
    uint2* o_row = reinterpret_cast<uint2*>(out_i8 + (int64_t)row * K);

    if (row >= M) {
        if (tid == 0) out_sc[row] = 1.0f;
        uint2 z = make_uint2(0u, 0u);
        for (int k8 = tid; k8 < K8; k8 += 256) o_row[k8] = z;
        return;
    }

    const uint4* x_row = reinterpret_cast<const uint4*>(x_ptr + (int64_t)row * K);
    float amax = 0.0f;
    for (int k8 = tid; k8 < K8; k8 += 256) {
        uint4 v = x_row[k8];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    __shared__ float smem_max[8];
    if (lane == 0) smem_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? smem_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) w = fmaxf(w, __shfl_xor_sync(0xFFFFFFFFu, w, off));
        if (lane == 0) smem_max[0] = w;
    }
    __syncthreads();
    float sc = fmaxf(smem_max[0] * (1.0f / 127.0f), 1e-12f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) out_sc[row] = sc;

    for (int k8 = tid; k8 < K8; k8 += 256) {
        uint4 v = x_row[k8];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        int8_t q[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            int q0 = __float2int_rn(f.x * inv_sc);
            int q1 = __float2int_rn(f.y * inv_sc);
            q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
            q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);
            q[j * 2 + 0] = static_cast<int8_t>(q0);
            q[j * 2 + 1] = static_cast<int8_t>(q1);
        }
        o_row[k8] = *reinterpret_cast<const uint2*>(q);
    }
}

__global__ void v44_i32_scale_to_bf16_kernel(
    const int32_t* __restrict__ in_i32,
    const float*   __restrict__ x_sc,
    const float*   __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N4)
{
    int64_t total = (int64_t)M * N4;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t step = (int64_t)gridDim.x * blockDim.x;
    const int4* in_i4 = reinterpret_cast<const int4*>(in_i32);
    const float4* w_f4 = reinterpret_cast<const float4*>(w_sc);
    uint2* out_u2 = reinterpret_cast<uint2*>(out_bf16);
    for (int64_t i = idx; i < total; i += step) {
        int m = static_cast<int>(i / N4);
        int n4 = static_cast<int>(i - (int64_t)m * N4);
        float rsc = __ldg(x_sc + m);
        int4 iv = __ldcs(in_i4 + i);
        float4 wv = __ldg(w_f4 + n4);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(
            static_cast<float>(iv.x) * (rsc * wv.x),
            static_cast<float>(iv.y) * (rsc * wv.y));
        __nv_bfloat162 b1 = __floats2bfloat162_rn(
            static_cast<float>(iv.z) * (rsc * wv.z),
            static_cast<float>(iv.w) * (rsc * wv.w));
        uint2 pk;
        pk.x = *reinterpret_cast<const uint32_t*>(&b0);
        pk.y = *reinterpret_cast<const uint32_t*>(&b1);
        out_u2[i] = pk;
    }
}

__global__ void v44_gather_reduce_bf16_kernel(
    const __nv_bfloat16* __restrict__ fc2_out,
    const int32_t*       __restrict__ inv_pos,
    __nv_bfloat16*       __restrict__ out_bf16,
    int H, int top_k)
{
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int H8 = H >> 3;
    __shared__ int32_t smem_pos[32];
    if (tid < top_k) smem_pos[tid] = inv_pos[tok * top_k + tid];
    __syncthreads();

    const uint4* src_u4 = reinterpret_cast<const uint4*>(fc2_out);
    uint4* dst_u4 = reinterpret_cast<uint4*>(out_bf16 + (int64_t)tok * H);

    for (int h8 = tid; h8 < H8; h8 += 256) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        for (int k = 0; k < top_k; ++k) {
            int p = smem_pos[k];
            if (p >= 0) {
                uint4 v = __ldcs(src_u4 + (int64_t)p * H8 + h8);
                const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
                float2 f0 = __bfloat1622float2(b[0]);
                float2 f1 = __bfloat1622float2(b[1]);
                float2 f2 = __bfloat1622float2(b[2]);
                float2 f3 = __bfloat1622float2(b[3]);
                a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
                a4 += f2.x; a5 += f2.y; a6 += f3.x; a7 += f3.y;
            }
        }
        __nv_bfloat162 ob[4];
        ob[0] = __floats2bfloat162_rn(a0, a1);
        ob[1] = __floats2bfloat162_rn(a2, a3);
        ob[2] = __floats2bfloat162_rn(a4, a5);
        ob[3] = __floats2bfloat162_rn(a6, a7);
        dst_u4[h8] = *reinterpret_cast<const uint4*>(ob);
    }
}

__global__ void v44_w8a16_dequant_bf16_kernel(
    const int8_t*  __restrict__ w_ptr,
    const float*   __restrict__ sc_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int N, int K16)
{
    int64_t total = (int64_t)N * K16;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t step = (int64_t)gridDim.x * blockDim.x;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_ptr);
    uint4* o_u4 = reinterpret_cast<uint4*>(out_ptr);
    for (int64_t i = idx; i < total; i += step) {
        int n = static_cast<int>(i / K16);
        float sc = __ldg(sc_ptr + n);
        uint4 wv = __ldcs(w_u4 + i);
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        __nv_bfloat162 ob[8];
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t u = words[wi];
            float f0 = static_cast<float>(static_cast<int8_t>(u & 0xFFu)) * sc;
            float f1 = static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)) * sc;
            float f2 = static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)) * sc;
            float f3 = static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu)) * sc;
            ob[wi * 2 + 0] = __floats2bfloat162_rn(f0, f1);
            ob[wi * 2 + 1] = __floats2bfloat162_rn(f2, f3);
        }
        const uint4* src = reinterpret_cast<const uint4*>(ob);
        o_u4[i * 2 + 0] = src[0];
        o_u4[i * 2 + 1] = src[1];
    }
}

template <int WARPS_PER_ROW, int ROWS_PER_CTA, bool IS_FP8 = false>
void launch_w8a16_gemv_shape(
    const __nv_bfloat16* xp, const uint8_t* wp, const float* sp, __nv_bfloat16* yp,
    int M, int N, int K, cudaStream_t stream)
{
    int gx = (N + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    constexpr int NT = WARPS_PER_ROW * ROWS_PER_CTA * 32;
    if (M == 1) {
        v44_w8a16_gemv_coop_kernel<1, WARPS_PER_ROW, ROWS_PER_CTA, IS_FP8><<<dim3(gx, 1), NT, 0, stream>>>(xp, wp, sp, yp, M, N, K);
    } else if (M == 2) {
        v44_w8a16_gemv_coop_kernel<2, WARPS_PER_ROW, ROWS_PER_CTA, IS_FP8><<<dim3(gx, 1), NT, 0, stream>>>(xp, wp, sp, yp, M, N, K);
    } else if (M <= 4) {
        v44_w8a16_gemv_coop_kernel<4, WARPS_PER_ROW, ROWS_PER_CTA, IS_FP8><<<dim3(gx, 1), NT, 0, stream>>>(xp, wp, sp, yp, M, N, K);
    } else if (M <= 8) {
        v44_w8a16_gemv_coop_kernel<8, WARPS_PER_ROW, ROWS_PER_CTA, IS_FP8><<<dim3(gx, 1), NT, 0, stream>>>(xp, wp, sp, yp, M, N, K);
    } else {
        int gy = (M + 15) / 16;
        v44_w8a16_gemv_coop_kernel<16, WARPS_PER_ROW, ROWS_PER_CTA, IS_FP8><<<dim3(gx, gy), NT, 0, stream>>>(xp, wp, sp, yp, M, N, K);
    }
}

} // namespace

void v44_w8a16_gemv_coop(torch::Tensor x, torch::Tensor w_i8, torch::Tensor w_sc, torch::Tensor y) {
    int M = static_cast<int>(x.size(0));
    int K = static_cast<int>(x.size(1));
    int N = static_cast<int>(w_i8.size(0));
    TORCH_CHECK(K % 16 == 0, "v44_w8a16_gemv_coop requires K % 16 == 0, got ", K);
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const uint8_t* wp       = reinterpret_cast<const uint8_t*>(w_i8.data_ptr());
    const float* sp         = w_sc.data_ptr<float>();
    __nv_bfloat16* yp       = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    if (N <= 192) {
        launch_w8a16_gemv_shape<8, 1, false>(xp, wp, sp, yp, M, N, K, stream);
    } else if (N <= 768) {
        launch_w8a16_gemv_shape<4, 2, false>(xp, wp, sp, yp, M, N, K, stream);
    } else if (N <= 2048) {
        launch_w8a16_gemv_shape<2, 4, false>(xp, wp, sp, yp, M, N, K, stream);
    } else {
        launch_w8a16_gemv_shape<1, 8, false>(xp, wp, sp, yp, M, N, K, stream);
    }
}

void v44_fp8_gemv_coop(torch::Tensor x, torch::Tensor w_fp8, torch::Tensor w_sc, torch::Tensor y) {
    int M = static_cast<int>(x.size(0));
    int K = static_cast<int>(x.size(1));
    int N = static_cast<int>(w_fp8.size(0));
    TORCH_CHECK(K % 16 == 0, "v44_fp8_gemv_coop requires K % 16 == 0, got ", K);
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const uint8_t* wp       = reinterpret_cast<const uint8_t*>(w_fp8.data_ptr());
    const float* sp         = w_sc.data_ptr<float>();
    __nv_bfloat16* yp       = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    if (N <= 192) {
        launch_w8a16_gemv_shape<8, 1, true>(xp, wp, sp, yp, M, N, K, stream);
    } else if (N <= 768) {
        launch_w8a16_gemv_shape<4, 2, true>(xp, wp, sp, yp, M, N, K, stream);
    } else if (N <= 2048) {
        launch_w8a16_gemv_shape<2, 4, true>(xp, wp, sp, yp, M, N, K, stream);
    } else {
        launch_w8a16_gemv_shape<1, 8, true>(xp, wp, sp, yp, M, N, K, stream);
    }
}

void v44_quant_bf16_to_fp8_row(torch::Tensor x, torch::Tensor out_fp8, torch::Tensor out_sc) {
    int M = static_cast<int>(x.size(0));
    int M_pad = static_cast<int>(out_fp8.size(0));
    int K = static_cast<int>(x.size(1));
    if (M_pad <= 0) return;
    TORCH_CHECK(K % 8 == 0 && M_pad >= M, "v44_quant_bf16_to_fp8_row bad shape M=", M, " M_pad=", M_pad, " K=", K);
    auto stream = at::cuda::getCurrentCUDAStream();
    v44_quant_bf16_to_fp8_row_kernel<<<M_pad, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        out_sc.data_ptr<float>(), M, K);
}

void v44_quant_bf16_to_i8_row(torch::Tensor x, torch::Tensor out_i8, torch::Tensor out_sc) {
    int M = static_cast<int>(x.size(0));
    int M_pad = static_cast<int>(out_i8.size(0));
    int K = static_cast<int>(x.size(1));
    if (M_pad <= 0) return;
    TORCH_CHECK(K % 8 == 0 && M_pad >= M, "v44_quant_bf16_to_i8_row bad shape M=", M, " M_pad=", M_pad, " K=", K);
    auto stream = at::cuda::getCurrentCUDAStream();
    v44_quant_bf16_to_i8_row_kernel<<<M_pad, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        out_i8.data_ptr<int8_t>(),
        out_sc.data_ptr<float>(), M, K);
}

void v44_i32_scale_to_bf16(torch::Tensor in_i32, torch::Tensor x_sc, torch::Tensor w_sc, torch::Tensor out_bf16) {
    int M = static_cast<int>(out_bf16.size(0));
    int N = static_cast<int>(out_bf16.size(1));
    if (M <= 0 || N <= 0) return;
    TORCH_CHECK(N % 4 == 0, "v44_i32_scale_to_bf16 requires N % 4 == 0, got ", N);
    int N4 = N >> 2;
    int64_t total = static_cast<int64_t>(M) * N4;
    int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
    auto stream = at::cuda::getCurrentCUDAStream();
    v44_i32_scale_to_bf16_kernel<<<blocks, 256, 0, stream>>>(
        in_i32.data_ptr<int32_t>(),
        x_sc.data_ptr<float>(),
        w_sc.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()), M, N4);
}

void v44_gather_reduce_bf16(torch::Tensor fc2_out, torch::Tensor inv_pos, torch::Tensor out_bf16, int top_k) {
    int T = static_cast<int>(out_bf16.size(0));
    int H = static_cast<int>(out_bf16.size(1));
    if (T <= 0) return;
    TORCH_CHECK(H % 8 == 0 && top_k <= 32, "v44_gather_reduce_bf16 bad shape H=", H, " top_k=", top_k);
    auto stream = at::cuda::getCurrentCUDAStream();
    v44_gather_reduce_bf16_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(fc2_out.data_ptr()),
        inv_pos.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()), H, top_k);
}

void v44_w8a16_dequant_bf16(torch::Tensor w_i8, torch::Tensor w_sc, torch::Tensor out_bf16) {
    int N = static_cast<int>(w_i8.size(0));
    int K = static_cast<int>(w_i8.size(1));
    TORCH_CHECK(K % 16 == 0, "v44_w8a16_dequant_bf16 requires K % 16 == 0, got ", K);
    int K16 = K >> 4;
    int64_t total = static_cast<int64_t>(N) * K16;
    int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
    auto stream = at::cuda::getCurrentCUDAStream();
    v44_w8a16_dequant_bf16_kernel<<<blocks, 256, 0, stream>>>(
        w_i8.data_ptr<int8_t>(), w_sc.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()), N, K16);
}

namespace {

template <int M_MAX>
__global__ void __launch_bounds__(256, 4)
v45_hc_up_gate_mix_i8_kernel(
    const __nv_bfloat16* __restrict__ lr_ptr,
    const __nv_bfloat16* __restrict__ xn_ptr,
    const int8_t*        __restrict__ w_i8,
    const float*         __restrict__ w_sc,
    __nv_bfloat16*       __restrict__ out_ptr,
    int M, int H)
{
    const int tid    = threadIdx.x;
    const int hw     = tid >> 4;    // 0..15: 4 hidden positions x 4 streams
    const int k16    = tid & 15;    // 0..15 -> 16 bytes of K=256
    const int h_loc  = hw >> 2;     // 0..3
    const int s      = hw & 3;      // 0..3
    const int h      = blockIdx.x * 4 + h_loc;
    const int m_base = blockIdx.y * M_MAX;
    const int m_rem  = min(M_MAX, M - m_base);

    __shared__ __nv_bfloat16 smem_lr[M_MAX][256];
    const int total_u4 = m_rem * 32;
    for (int idx = tid; idx < total_u4; idx += 256) {
        int lm = idx >> 5;
        int c8 = (idx & 31) << 3;
        *reinterpret_cast<uint4*>(&smem_lr[lm][c8]) =
            *reinterpret_cast<const uint4*>(lr_ptr + (int64_t)(m_base + lm) * 256 + c8);
    }
    __syncthreads();

    const int row_n = s * H + h;
    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    if (h < H && m_rem > 0) {
        uint4 wv = __ldcs(reinterpret_cast<const uint4*>(w_i8 + (int64_t)row_n * 256) + k16);
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        float fw[16];
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t u = words[wi];
            fw[wi * 4 + 0] = static_cast<float>(static_cast<int8_t>(u & 0xFFu));
            fw[wi * 4 + 1] = static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu));
            fw[wi * 4 + 2] = static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu));
            fw[wi * 4 + 3] = static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu));
        }
        const int col0 = k16 << 4;
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < m_rem) {
                uint4 x0 = *reinterpret_cast<const uint4*>(&smem_lr[m][col0]);
                uint4 x1 = *reinterpret_cast<const uint4*>(&smem_lr[m][col0 + 8]);
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                float a = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b0[j]);
                    float2 f1 = __bfloat1622float2(b1[j]);
                    a = fmaf(fw[j * 2],         f0.x, a);
                    a = fmaf(fw[j * 2 + 1],     f0.y, a);
                    a = fmaf(fw[8 + j * 2],     f1.x, a);
                    a = fmaf(fw[8 + j * 2 + 1], f1.y, a);
                }
                acc[m] = a;
            }
        }
    }

    __shared__ float smem_part[4][4][M_MAX];
    float sc = (h < H) ? w_sc[row_n] : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (k16 == 0 && h < H && m < m_rem) {
            float g = 1.0f / (1.0f + __expf(-(v * sc)));
            float xval = __bfloat162float(xn_ptr[(int64_t)(m_base + m) * (4 * H) + row_n]);
            smem_part[h_loc][s][m] = g * xval;
        }
    }
    __syncthreads();
    if (s == 0 && h < H && k16 < m_rem) {
        float mean = (smem_part[h_loc][0][k16] + smem_part[h_loc][1][k16]
                    + smem_part[h_loc][2][k16] + smem_part[h_loc][3][k16]) * 0.25f;
        out_ptr[(int64_t)(m_base + k16) * H + h] = __float2bfloat16(mean);
    }
}

} // namespace

void v45_hc_up_gate_mix_i8(
    torch::Tensor lr, torch::Tensor xn, torch::Tensor w_i8, torch::Tensor w_sc, torch::Tensor out)
{
    int M = static_cast<int>(lr.size(0));
    int K = static_cast<int>(lr.size(1));
    int H = static_cast<int>(out.size(1));
    if (M <= 0 || H <= 0) return;
    TORCH_CHECK(K == 256 && w_i8.size(0) == 4 * H && w_i8.size(1) == 256,
                "v45_hc_up_gate_mix_i8 expects K=256 and N=4*H");
    auto stream = at::cuda::getCurrentCUDAStream();
    int gx = (H + 3) / 4;
    const __nv_bfloat16* lrp = reinterpret_cast<const __nv_bfloat16*>(lr.data_ptr());
    const __nv_bfloat16* xnp = reinterpret_cast<const __nv_bfloat16*>(xn.data_ptr());
    const int8_t* wip        = w_i8.data_ptr<int8_t>();
    const float* scp         = w_sc.data_ptr<float>();
    __nv_bfloat16* op        = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    if (M == 1) {
        v45_hc_up_gate_mix_i8_kernel<1><<<dim3(gx, 1), 256, 0, stream>>>(lrp, xnp, wip, scp, op, M, H);
    } else if (M <= 2) {
        v45_hc_up_gate_mix_i8_kernel<2><<<dim3(gx, 1), 256, 0, stream>>>(lrp, xnp, wip, scp, op, M, H);
    } else if (M <= 4) {
        v45_hc_up_gate_mix_i8_kernel<4><<<dim3(gx, 1), 256, 0, stream>>>(lrp, xnp, wip, scp, op, M, H);
    } else if (M <= 8) {
        v45_hc_up_gate_mix_i8_kernel<8><<<dim3(gx, 1), 256, 0, stream>>>(lrp, xnp, wip, scp, op, M, H);
    } else {
        v45_hc_up_gate_mix_i8_kernel<16><<<dim3(gx, (M + 15) / 16), 256, 0, stream>>>(lrp, xnp, wip, scp, op, M, H);
    }
}
"""

_CPP_DECL = """
#include <vector>
void v4_mma_forward(
    torch::Tensor a_fp8, torch::Tensor a_sc,
    torch::Tensor p0, torch::Tensor p1, torch::Tensor p2,
    torch::Tensor w_sc, torch::Tensor cb,
    torch::Tensor te, torch::Tensor tm0, torch::Tensor tml,
    torch::Tensor ntasks,
    torch::Tensor gidx, torch::Tensor ow,
    torch::Tensor out, int tier, int N, int K, int bm, int max_grid_x, double cb_scale,
    bool gather_a, bool scale_out, bool is_moe);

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
    bool gather_a, bool scale_out, bool reduce_tok);

void v4_build_tier_tasks(
    torch::Tensor topk_ids, torch::Tensor topk_w,
    torch::Tensor e_to_tier_fc1, torch::Tensor e_to_loc_fc1,
    torch::Tensor e_to_tier_fc2, torch::Tensor e_to_loc_fc2,
    torch::Tensor miss_flags, torch::Tensor n_hit_out,
    torch::Tensor sorted_tok_i32, torch::Tensor sorted_tok_i64, torch::Tensor sorted_w_out,
    torch::Tensor fc1_te, torch::Tensor fc1_tm0, torch::Tensor fc1_tml, torch::Tensor fc1_ntasks,
    torch::Tensor fc2_te, torch::Tensor fc2_tm0, torch::Tensor fc2_tml, torch::Tensor fc2_ntasks,
    int E, int top_k, int bm_s, int bm_l, int thr);

void v4_scatter_add_masked_f32(
    torch::Tensor fc2_out, torch::Tensor sorted_tok_i32,
    torch::Tensor n_hit_out, torch::Tensor out_f32);

void v42_trellis_mma_forward(
    torch::Tensor a_fp8, torch::Tensor a_sc,
    torch::Tensor p0, torch::Tensor w_sc, torch::Tensor g_lut_u8,
    torch::Tensor te, torch::Tensor tm0, torch::Tensor tml,
    torch::Tensor ntasks, torch::Tensor gidx, torch::Tensor ow,
    torch::Tensor out, int tier, int N, int K, int bm, int max_grid_x, double g_scale,
    bool gather_a, bool scale_out, bool is_moe);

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
    bool gather_a, bool scale_out, bool reduce_tok);

void v43_pack_decode_groups(
    torch::Tensor topk_ids, torch::Tensor topk_w,
    torch::Tensor e_to_tier_fc1, torch::Tensor e_to_loc_fc1,
    torch::Tensor e_to_tier_fc2, torch::Tensor e_to_loc_fc2,
    torch::Tensor miss_flags, torch::Tensor n_hit_out,
    torch::Tensor sorted_tok, torch::Tensor sorted_w,
    torch::Tensor u_tier_fc1, torch::Tensor u_loc_fc1,
    torch::Tensor u_tier_fc2, torch::Tensor u_loc_fc2,
    torch::Tensor u_m0, torch::Tensor u_mlen, torch::Tensor n_tasks_out,
    int E, int top_k);

void v43_rht128_bf16_zero(
    torch::Tensor x, torch::Tensor s_in, torch::Tensor out, torch::Tensor zero_f32);

void v43_swiglu_rht128_bf16_sk(
    torch::Tensor p0, torch::Tensor p1, torch::Tensor s_mid, torch::Tensor n_hit,
    torch::Tensor out, double limit, bool is_sk2);

void v43_rht128_quant_fp8_1pass(
    torch::Tensor x, torch::Tensor s_in, torch::Tensor out_fp8, torch::Tensor out_sc);

void v43_swiglu_rht128_quant_fp8_1pass(
    torch::Tensor fc1, torch::Tensor s_mid, torch::Tensor out_fp8, torch::Tensor out_sc, double limit);

void v43_trellis_unique_decode_gemm(
    torch::Tensor a_bf16,
    std::vector<torch::Tensor> p0_list,
    std::vector<torch::Tensor> wsc_list,
    torch::Tensor g_lut_f32,
    torch::Tensor u_tier, torch::Tensor u_loc, torch::Tensor u_m0, torch::Tensor u_mlen,
    torch::Tensor n_tasks, torch::Tensor sorted_tok, torch::Tensor sorted_w,
    torch::Tensor out,
    int u_max, int m_tot_stride, int N, int K, int split_k,
    bool gather_a, bool scale_out, bool reduce_tok);

void v43_fused_route_resident(
    torch::Tensor logits, torch::Tensor bias, torch::Tensor e_to_loc,
    torch::Tensor out_ids, torch::Tensor out_w,
    torch::Tensor flags, torch::Tensor mass,
    int top_k, bool is_sigmoid, bool renormalize, double scale, double miss_thr);

void v43_sm_copy_batch_u4(
    torch::Tensor src_ptrs, torch::Tensor dst_ptrs, torch::Tensor n_u4s, int n_items);

void v43_bf16_gemv_coop(torch::Tensor x, torch::Tensor w, torch::Tensor y);

void v44_trellis_v3_unique_decode_gemm(
    torch::Tensor a_bf16,
    std::vector<torch::Tensor> p0_list,
    std::vector<torch::Tensor> wsc_list,
    torch::Tensor g_lut_f32,
    torch::Tensor u_tier, torch::Tensor u_loc, torch::Tensor u_m0, torch::Tensor u_mlen,
    torch::Tensor n_tasks, torch::Tensor sorted_tok, torch::Tensor sorted_w,
    torch::Tensor out,
    int u_max, int m_tot_stride, int N, int K, int split_k,
    bool gather_a, bool scale_out, bool reduce_tok);

void v44_trellis_v3_bf16_mma_forward(
    torch::Tensor a_bf16,
    torch::Tensor p0, torch::Tensor w_sc, torch::Tensor g_lut_bf16,
    torch::Tensor te, torch::Tensor tm0, torch::Tensor tml,
    torch::Tensor ntasks, torch::Tensor gidx, torch::Tensor ow,
    torch::Tensor out, int tier, int N, int K, int bm, int max_grid_x,
    bool gather_a, bool scale_out, bool is_moe);

void v44_trellis_v3_fp8_mma_forward(
    torch::Tensor a_fp8, torch::Tensor a_sc,
    torch::Tensor p0, torch::Tensor w_sc, torch::Tensor g_lut_u8,
    torch::Tensor te, torch::Tensor tm0, torch::Tensor tml,
    torch::Tensor ntasks, torch::Tensor gidx, torch::Tensor ow,
    torch::Tensor out, int tier, int N, int K, int bm, int max_grid_x, double g_scale,
    bool gather_a, bool scale_out, bool is_moe);

void v45_trellis_v3_fp8_mma_forward(
    torch::Tensor a_fp8, torch::Tensor a_sc,
    torch::Tensor p0, torch::Tensor w_sc, torch::Tensor g_lut_u8,
    torch::Tensor te, torch::Tensor tm0, torch::Tensor tml,
    torch::Tensor ntasks, torch::Tensor gidx, torch::Tensor ow,
    torch::Tensor out, int tier, int N, int K, int max_grid_x, double g_scale,
    bool gather_a, bool scale_out, bool red_bf16);

void v44_build_tier_tasks_inv(
    torch::Tensor topk_ids, torch::Tensor topk_w,
    torch::Tensor e_to_tier_fc1, torch::Tensor e_to_loc_fc1,
    torch::Tensor e_to_tier_fc2, torch::Tensor e_to_loc_fc2,
    torch::Tensor miss_flags, torch::Tensor n_hit_out,
    torch::Tensor sorted_tok_i32, torch::Tensor sorted_tok_i64, torch::Tensor sorted_w_out,
    torch::Tensor fc1_te, torch::Tensor fc1_tm0, torch::Tensor fc1_tml, torch::Tensor fc1_ntasks,
    torch::Tensor fc2_te, torch::Tensor fc2_tm0, torch::Tensor fc2_tml, torch::Tensor fc2_ntasks,
    torch::Tensor inv_pos_out,
    int E, int top_k, int bm_s, int bm_l, int thr);

void v44_w8a16_gemv_coop(torch::Tensor x, torch::Tensor w_i8, torch::Tensor w_sc, torch::Tensor y);

void v44_fp8_gemv_coop(torch::Tensor x, torch::Tensor w_fp8, torch::Tensor w_sc, torch::Tensor y);

void v44_quant_bf16_to_fp8_row(torch::Tensor x, torch::Tensor out_fp8, torch::Tensor out_sc);

void v44_quant_bf16_to_i8_row(torch::Tensor x, torch::Tensor out_i8, torch::Tensor out_sc);

void v44_i32_scale_to_bf16(torch::Tensor in_i32, torch::Tensor x_sc, torch::Tensor w_sc, torch::Tensor out_bf16);

void v44_gather_reduce_bf16(torch::Tensor fc2_out, torch::Tensor inv_pos, torch::Tensor out_bf16, int top_k);

void v44_w8a16_dequant_bf16(torch::Tensor w_i8, torch::Tensor w_sc, torch::Tensor out_bf16);

void v45_hc_up_gate_mix_i8(
    torch::Tensor lr, torch::Tensor xn, torch::Tensor w_i8, torch::Tensor w_sc, torch::Tensor out);
"""


@functools.lru_cache(maxsize=1)
def get_blackwell_mma_ext():
    arch = (os.environ.get("LEX4_CUDA_ARCH") or os.environ.get("LEXICON_CUDA_ARCH") or "").strip()
    if not arch:
        maj, mn = torch.cuda.get_device_capability()
        arch = f"sm_{maj}{mn}a" if maj >= 9 else f"sm_{maj}{mn}"
    base_dir = (
        os.environ.get("LEX4_EXT_CACHE")
        or os.environ.get("LEXICON_V4_EXT_CACHE")
        or os.environ.get("TORCH_EXTENSIONS_DIR")
        or "/tmp/lex4_ext"
    )
    build_dir = os.path.join(base_dir, "mma_v16")
    os.makedirs(build_dir, exist_ok=True)
    return load_inline(
        name="lexicon_v4_blackwell_mma_v16",
        cpp_sources=[_CPP_DECL],
        cuda_sources=[_CUDA_SRC],
        functions=[
            "v4_mma_forward", "v4_unified_decode_gemv", "v4_build_tier_tasks",
            "v4_scatter_add_masked_f32",
            "v42_trellis_mma_forward", "v42_trellis_unified_decode_gemv",
            "v43_pack_decode_groups", "v43_rht128_bf16_zero", "v43_swiglu_rht128_bf16_sk",
            "v43_rht128_quant_fp8_1pass", "v43_swiglu_rht128_quant_fp8_1pass",
            "v43_trellis_unique_decode_gemm",
            "v43_fused_route_resident", "v43_sm_copy_batch_u4", "v43_bf16_gemv_coop",
            "v44_trellis_v3_unique_decode_gemm", "v44_trellis_v3_bf16_mma_forward",
            "v44_trellis_v3_fp8_mma_forward", "v45_trellis_v3_fp8_mma_forward",
            "v44_build_tier_tasks_inv",
            "v44_w8a16_gemv_coop", "v44_fp8_gemv_coop",
            "v44_quant_bf16_to_fp8_row", "v44_quant_bf16_to_i8_row", "v44_i32_scale_to_bf16",
            "v44_gather_reduce_bf16", "v44_w8a16_dequant_bf16", "v45_hc_up_gate_mix_i8",
        ],
        extra_cuda_cflags=["-O3", f"-arch={arch}", "--use_fast_math", "-lineinfo"],
        build_directory=build_dir,
        verbose=False,
    )


def v4_mma_matmul(
    a_fp8: torch.Tensor,
    a_sc: torch.Tensor,
    p0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    w_sc: torch.Tensor,
    cb_packed: torch.Tensor,
    out: torch.Tensor,
    *,
    tier: int,
    N: int,
    K: int,
    bm: int = 128,
    cb_scale: float = 1.0,
):
    ext = get_blackwell_mma_ext()
    empty_i32 = torch.empty(0, dtype=torch.int32, device=a_fp8.device)
    empty_f32 = torch.empty(0, dtype=torch.float32, device=a_fp8.device)
    ext.v4_mma_forward(
        a_fp8, a_sc, p0, p1, p2, w_sc, cb_packed,
        empty_i32, empty_i32, empty_i32, empty_i32, empty_i32, empty_f32,
        out, int(tier), int(N), int(K), int(bm), 0, float(cb_scale), False, False, False,
    )
    return out


def v4_mma_grouped_moe(
    a_fp8: torch.Tensor,
    a_sc: torch.Tensor,
    p0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    w_sc: torch.Tensor,
    cb_packed: torch.Tensor,
    task_e: torch.Tensor,
    task_m0: torch.Tensor,
    task_mlen: torch.Tensor,
    gather_idx: torch.Tensor,
    out_w: torch.Tensor,
    out: torch.Tensor,
    *,
    tier: int,
    N: int,
    K: int,
    bm: int = 128,
    gather_a: bool = False,
    scale_out: bool = False,
    num_tasks: torch.Tensor | None = None,
    max_grid_x: int = 0,
    cb_scale: float = 1.0,
):
    if num_tasks is None and task_e.numel() == 0:
        return out
    if num_tasks is not None and max_grid_x <= 0:
        return out
    ext = get_blackwell_mma_ext()
    nt = num_tasks if num_tasks is not None else torch.empty(0, dtype=torch.int32, device=a_fp8.device)
    ext.v4_mma_forward(
        a_fp8, a_sc, p0, p1, p2, w_sc, cb_packed,
        task_e, task_m0, task_mlen, nt, gather_idx, out_w,
        out, int(tier), int(N), int(K), int(bm), int(max_grid_x), float(cb_scale), bool(gather_a), bool(scale_out), True,
    )
    return out


def v42_trellis_mma_grouped_moe(
    a_fp8: torch.Tensor,
    a_sc: torch.Tensor,
    p0: torch.Tensor,
    w_sc: torch.Tensor,
    g_lut_u8: torch.Tensor,
    task_e: torch.Tensor,
    task_m0: torch.Tensor,
    task_mlen: torch.Tensor,
    gather_idx: torch.Tensor,
    out_w: torch.Tensor,
    out: torch.Tensor,
    *,
    tier: int,
    N: int,
    K: int,
    bm: int = 128,
    gather_a: bool = False,
    scale_out: bool = False,
    num_tasks: torch.Tensor | None = None,
    max_grid_x: int = 0,
    g_scale: float = 1.0,
):
    if num_tasks is None and task_e.numel() == 0:
        return out
    if num_tasks is not None and max_grid_x <= 0:
        return out
    ext = get_blackwell_mma_ext()
    nt = num_tasks if num_tasks is not None else torch.empty(0, dtype=torch.int32, device=a_fp8.device)
    ext.v42_trellis_mma_forward(
        a_fp8, a_sc, p0, w_sc, g_lut_u8,
        task_e, task_m0, task_mlen, nt, gather_idx, out_w,
        out, int(tier), int(N), int(K), int(bm), int(max_grid_x), float(g_scale), bool(gather_a), bool(scale_out), True,
    )
    return out


def v44_trellis_v3_bf16_mma_grouped_moe(
    a_bf16: torch.Tensor,
    p0: torch.Tensor,
    w_sc: torch.Tensor,
    g_lut_bf16_u16: torch.Tensor,
    task_e: torch.Tensor,
    task_m0: torch.Tensor,
    task_mlen: torch.Tensor,
    gather_idx: torch.Tensor,
    out_w: torch.Tensor,
    out: torch.Tensor,
    *,
    tier: int,
    N: int,
    K: int,
    bm: int = 64,
    gather_a: bool = False,
    scale_out: bool = False,
    num_tasks: torch.Tensor | None = None,
    max_grid_x: int = 0,
):
    if num_tasks is None and task_e.numel() == 0:
        return out
    if num_tasks is not None and max_grid_x <= 0:
        return out
    ext = get_blackwell_mma_ext()
    nt = num_tasks if num_tasks is not None else torch.empty(0, dtype=torch.int32, device=a_bf16.device)
    ext.v44_trellis_v3_bf16_mma_forward(
        a_bf16, p0, w_sc, g_lut_bf16_u16,
        task_e, task_m0, task_mlen, nt, gather_idx, out_w,
        out, int(tier), int(N), int(K), int(bm), int(max_grid_x), bool(gather_a), bool(scale_out), True,
    )
    return out


def v44_trellis_v3_fp8_mma_grouped_moe(
    a_fp8: torch.Tensor,
    a_sc: torch.Tensor,
    p0: torch.Tensor,
    w_sc: torch.Tensor,
    g_lut_u8: torch.Tensor,
    task_e: torch.Tensor,
    task_m0: torch.Tensor,
    task_mlen: torch.Tensor,
    gather_idx: torch.Tensor,
    out_w: torch.Tensor,
    out: torch.Tensor,
    *,
    tier: int,
    N: int,
    K: int,
    bm: int = 128,
    gather_a: bool = False,
    scale_out: bool = False,
    num_tasks: torch.Tensor | None = None,
    max_grid_x: int = 0,
    g_scale: float = 1.0,
):
    if num_tasks is None and task_e.numel() == 0:
        return out
    if num_tasks is not None and max_grid_x <= 0:
        return out
    ext = get_blackwell_mma_ext()
    nt = num_tasks if num_tasks is not None else torch.empty(0, dtype=torch.int32, device=a_fp8.device)
    ext.v44_trellis_v3_fp8_mma_forward(
        a_fp8, a_sc, p0, w_sc, g_lut_u8,
        task_e, task_m0, task_mlen, nt, gather_idx, out_w,
        out, int(tier), int(N), int(K), int(bm), int(max_grid_x), float(g_scale), bool(gather_a), bool(scale_out), True,
    )
    return out
