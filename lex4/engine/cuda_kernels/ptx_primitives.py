"""Portable SM80..SM121a CUDA PTX MMA, cp.async, and FP8/BF16 primitives."""
from __future__ import annotations

PTX_PRIMITIVES_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#ifndef LEX4_V45_MIN_BLOCKS
#define LEX4_V45_MIN_BLOCKS 2
#endif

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

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890)
// Software FP8-E4M3 -> BF16 Tensor Core fallback for SM80 (A100) / SM86 (RTX 3090).
// Marked __noinline__ so cicc does not explode IR inside unrolled FP8 MMA templates on SM80/86
// (where Lex4's physics planner natively routes prefill to exact BF16 MMA instead).
__device__ __noinline__ void lex4_mma_m16n8k32_fp8_emul(
    float* d0, float* d1, float* d2, float* d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    auto fp8x4_to_bf16x2_pair = [](uint32_t w_u32, uint32_t& lo_bf16x2, uint32_t& hi_bf16x2) {
        __nv_fp8x2_storage_t lo = static_cast<__nv_fp8x2_storage_t>(w_u32 & 0xFFFFu);
        __nv_fp8x2_storage_t hi = static_cast<__nv_fp8x2_storage_t>(w_u32 >> 16);
        __half2_raw h0r = __nv_cvt_fp8x2_to_halfraw2(lo, __NV_E4M3);
        __half2_raw h1r = __nv_cvt_fp8x2_to_halfraw2(hi, __NV_E4M3);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0r));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1r));
        __nv_bfloat162 b0p = __floats2bfloat162_rn(f0.x, f0.y);
        __nv_bfloat162 b1p = __floats2bfloat162_rn(f1.x, f1.y);
        lo_bf16x2 = *reinterpret_cast<const uint32_t*>(&b0p);
        hi_bf16x2 = *reinterpret_cast<const uint32_t*>(&b1p);
    };
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int base = lane & ~3;
    const int t = lane & 3;
    const int src_lo = base + (t >> 1);
    const int src_hi = base + 2 + (t >> 1);
    auto repack = [&](uint32_t raw_fp8x4, uint32_t& out_k0, uint32_t& out_k8) {
        uint32_t lo, hi;
        fp8x4_to_bf16x2_pair(raw_fp8x4, lo, hi);
        uint32_t p0_lo = __shfl_sync(0xFFFFFFFFu, lo, src_lo);
        uint32_t p0_hi = __shfl_sync(0xFFFFFFFFu, hi, src_lo);
        uint32_t p1_lo = __shfl_sync(0xFFFFFFFFu, lo, src_hi);
        uint32_t p1_hi = __shfl_sync(0xFFFFFFFFu, hi, src_hi);
        out_k0 = (t & 1) ? p0_hi : p0_lo;
        out_k8 = (t & 1) ? p1_hi : p1_lo;
    };
    float c0 = *d0, c1 = *d1, c2 = *d2, c3 = *d3;
    uint32_t A0, A1, A2, A3, B0, B1;
    repack(a0, A0, A2);
    repack(a1, A1, A3);
    repack(b0, B0, B1);
    mma_m16n8k16_bf16(c0, c1, c2, c3, A0, A1, A2, A3, B0, B1);
    repack(a2, A0, A2);
    repack(a3, A1, A3);
    repack(b1, B0, B1);
    mma_m16n8k16_bf16(c0, c1, c2, c3, A0, A1, A2, A3, B0, B1);
    *d0 = c0; *d1 = c1; *d2 = c2; *d3 = c3;
}
#endif

__device__ __forceinline__ void mma_m16n8k32_fp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#else
    lex4_mma_m16n8k32_fp8_emul(&d0, &d1, &d2, &d3, a0, a1, a2, a3, b0, b1);
#endif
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

} // namespace

"""
