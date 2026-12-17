"""W8A16/FP8 dense decode GEMV, zero-pad row quant, INT8 epilogue, gather-reduce, and v45 INT8 HC."""
from __future__ import annotations

DENSE_W8A16_SRC = r"""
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
    __shared__ float smem_max[8];

    // Fast 1-pass register-cached path for K <= 6144 (covers Qwen4 K<=4096 and DeepSeek-V4.1 K=5120!)
    if (K8 <= 768) {
        float v0[8];
        float v1[8];
        float v2[8];
        float amax = 0.0f;
        if (tid < K8) {
            uint4 u = __ldcs(x_row + tid);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b[j]);
                v0[j * 2 + 0] = f.x; v0[j * 2 + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        if (tid + 256 < K8) {
            uint4 u = __ldcs(x_row + tid + 256);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b[j]);
                v1[j * 2 + 0] = f.x; v1[j * 2 + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        if (tid + 512 < K8) {
            uint4 u = __ldcs(x_row + tid + 512);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b[j]);
                v2[j * 2 + 0] = f.x; v2[j * 2 + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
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
        if (tid < K8) {
            uint8_t q[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) q[j] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v0[j] * inv_sc, __NV_SATFINITE, __NV_E4M3));
            o_row[tid] = *reinterpret_cast<const uint2*>(q);
        }
        if (tid + 256 < K8) {
            uint8_t q[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) q[j] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v1[j] * inv_sc, __NV_SATFINITE, __NV_E4M3));
            o_row[tid + 256] = *reinterpret_cast<const uint2*>(q);
        }
        if (tid + 512 < K8) {
            uint8_t q[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) q[j] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v2[j] * inv_sc, __NV_SATFINITE, __NV_E4M3));
            o_row[tid + 512] = *reinterpret_cast<const uint2*>(q);
        }
        return;
    }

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

// ---------------------------------------------------------------------------
// v46 Kernels:
//  1) v46_hc_combine_norm_fp8   : 1-CTA/row zero-spill streaming combine + Gemma RMSNorm + FP8 quant
//  2) v46_hc_silu_quant_fp8     : Fused split inj + silu(x/HC) + per-row FP8 quant
//  3) v46_w8a8_gemv_dp4a        : Full wire-speed __dp4a INT8xINT8 cooperative decode GEMV (M=1..16)
//  4) v46_quant_bf16_to_i8_sum32: 1-pass BF16 -> INT8 row + scale + per-32 sum for W4A8
//  5) v46_w4a8_gemv_dp4a        : Full wire-speed __dp4a INT4-g32 x INT8 cooperative decode GEMV
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ void stcs_u4(uint4* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

template <bool HAS_BLOCK, bool HAS_SHARED, bool HAS_INJ, bool W_SHARED>
__global__ void __launch_bounds__(256, 4)
v46_hc_combine_norm_fp8_h2048_kernel(
    const __nv_bfloat16* __restrict__ res_in,    // [M, 4*2048]
    __nv_bfloat16*       __restrict__ res_out,   // [M, 4*2048] (may alias res_in!)
    const __nv_bfloat16* __restrict__ blk_ptr,   // [M, 2048] or nullptr
    const __nv_bfloat16* __restrict__ sh_ptr,    // [M, 2048] or nullptr
    const __nv_bfloat16* __restrict__ gate_ptr,  // [M, 1]    or nullptr
    const __nv_bfloat16* __restrict__ inj_ptr,   // [M, 4]    or nullptr
    const __nv_bfloat16* __restrict__ w_ptr,     // [2048] or [4*2048]
    uint8_t*             __restrict__ y_fp8,     // [M, 4*2048] E4M3
    float*               __restrict__ y_sc,      // [M]
    int stride_res_in, int stride_res_out, int stride_blk, int stride_sh, int stride_inj, int stride_y,
    float eps)
{
    constexpr int H = 2048;
    constexpr int H8 = 256; // 2048 / 8 -> 1 uint4 per thread!
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem_red[4][8];
    __shared__ float smem_rrms[4];
    __shared__ float smem_scalar;

    float blk_f[8];
    float inj_s[4] = {1.0f, 1.0f, 1.0f, 1.0f};

    if constexpr (HAS_BLOCK) {
        uint4 bu4 = __ldcs(reinterpret_cast<const uint4*>(blk_ptr + (int64_t)row * stride_blk) + tid);
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bu4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(bb[j]);
            blk_f[j * 2 + 0] = f.x;
            blk_f[j * 2 + 1] = f.y;
        }
        if constexpr (HAS_SHARED) {
            float g = 1.0f / (1.0f + __expf(-__bfloat162float(__ldg(gate_ptr + row))));
            uint4 su4 = __ldcs(reinterpret_cast<const uint4*>(sh_ptr + (int64_t)row * stride_sh) + tid);
            const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(sb[j]);
                blk_f[j * 2 + 0] = fmaf(g, f.x, blk_f[j * 2 + 0]);
                blk_f[j * 2 + 1] = fmaf(g, f.y, blk_f[j * 2 + 1]);
            }
        }
        if constexpr (HAS_INJ) {
            const __nv_bfloat16* ir = inj_ptr + (int64_t)row * stride_inj;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float iv = __bfloat162float(__ldg(ir + s)) * 0.25f;
                inj_s[s] = 2.0f / (1.0f + __expf(-iv));
            }
        }
    }

    const uint4* rin_row  = reinterpret_cast<const uint4*>(res_in  + (int64_t)row * stride_res_in);
    uint4*       rout_row = reinterpret_cast<uint4*>(res_out + (int64_t)row * stride_res_out);
    const uint4* w_u4     = reinterpret_cast<const uint4*>(w_ptr);

    // Pack combined residual stream in 16 BF16x2 regs (halves register pressure vs float[4][8]!)
    // and batch all 4 stream RMS reductions into one single CTA barrier!
    __nv_bfloat162 r_bf[4][4];
    float ssq[4];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int off8 = s * H8 + tid;
        uint4 ru4 = __ldcs(rin_row + off8);
        const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&ru4);
        float s_acc = 0.0f;
        if constexpr (HAS_BLOCK) {
            __nv_bfloat162 ob[4];
            float sc_i = inj_s[s];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 rf = __bfloat1622float2(rb[j]);
                float v0 = fmaf(sc_i, blk_f[j * 2 + 0], rf.x);
                float v1 = fmaf(sc_i, blk_f[j * 2 + 1], rf.y);
                ob[j] = __floats2bfloat162_rn(v0, v1);
                r_bf[s][j] = ob[j];
                // Match exact BF16 combine->norm boundary!
                float2 rd = __bfloat1622float2(ob[j]);
                s_acc = fmaf(rd.x, rd.x, fmaf(rd.y, rd.y, s_acc));
            }
            stcs_u4(rout_row + off8, *reinterpret_cast<const uint4*>(ob));
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                r_bf[s][j] = rb[j];
                float2 rf = __bfloat1622float2(rb[j]);
                s_acc = fmaf(rf.x, rf.x, fmaf(rf.y, rf.y, s_acc));
            }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) s_acc += __shfl_xor_sync(0xFFFFFFFFu, s_acc, off);
        ssq[s] = s_acc;
    }

    if (lane == 0) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) smem_red[s][warp] = ssq[s];
    }
    __syncthreads();
    if (warp < 4) {
        float v = (lane < 8) ? smem_red[warp][lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) smem_rrms[warp] = rsqrtf(v * (1.0f / static_cast<float>(H)) + eps);
    }
    __syncthreads();

    float amax = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float rrms = smem_rrms[s];
        const int off8 = s * H8 + tid;
        uint4 wu4 = __ldg(w_u4 + (W_SHARED ? tid : off8));
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 of = __bfloat1622float2(r_bf[s][j]);
            float2 wf = __bfloat1622float2(wb[j]);
            float y0 = of.x * rrms;
            y0 = fmaf(y0, wf.x, y0);
            float y1 = of.y * rrms;
            y1 = fmaf(y1, wf.y, y1);
            r_bf[s][j] = __floats2bfloat162_rn(y0, y1);
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    if (lane == 0) smem_red[0][warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem_red[0][lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0) smem_scalar = fmaxf(v * (1.0f / 448.0f), 1e-12f);
    }
    __syncthreads();
    const float sc = smem_scalar;
    const float inv_sc = 1.0f / sc;
    if (tid == 0) y_sc[row] = sc;

    // Normal L2 write-allocate store so y_fp8 stays HOT in L2 for down_fp8 & up_gate_mix_fp8!
    uint2* y_row = reinterpret_cast<uint2*>(y_fp8 + (int64_t)row * stride_y);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint8_t q[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 yf = __bfloat1622float2(r_bf[s][j]);
            q[j * 2 + 0] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(yf.x * inv_sc, __NV_SATFINITE, __NV_E4M3));
            q[j * 2 + 1] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(yf.y * inv_sc, __NV_SATFINITE, __NV_E4M3));
        }
        y_row[s * H8 + tid] = *reinterpret_cast<const uint2*>(q);
    }
}

__global__ void __launch_bounds__(256, 4)
v46_hc_silu_quant_fp8_kernel(
    const __nv_bfloat16* __restrict__ di_ptr,    // [M, stride_di] (first R cols = lr, next HC cols = inj)
    uint8_t*             __restrict__ lr_fp8,    // [M, R]
    float*               __restrict__ lr_sc,     // [M]
    __nv_bfloat16*       __restrict__ inj_out,   // [M, HC] or nullptr
    int stride_di, int R, int HC)
{
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* drow = di_ptr + (int64_t)row * stride_di;

    if (inj_out != nullptr && tid < HC) {
        inj_out[(int64_t)row * HC + tid] = drow[R + tid];
    }

    float val = 0.0f;
    if (tid < R) {
        float x = __bfloat162float(drow[tid]) * (1.0f / static_cast<float>(HC));
        val = x / (1.0f + __expf(-x));
    }
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    __shared__ float smem_max[8];
    if (lane == 0) smem_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0) smem_max[0] = fmaxf(v * (1.0f / 448.0f), 1e-12f);
    }
    __syncthreads();
    float sc = smem_max[0];
    if (tid == 0) lr_sc[row] = sc;
    if (tid < R) {
        lr_fp8[(int64_t)row * R + tid] = static_cast<uint8_t>(
            __nv_cvt_float_to_fp8(val / sc, __NV_SATFINITE, __NV_E4M3));
    }
}

template <int M_MAX, int WARPS_PER_ROW, int ROWS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_ROW * ROWS_PER_CTA * 32, (M_MAX >= 16) ? 2 : 4)
v46_w8a8_gemv_dp4a_kernel(
    const int8_t*  __restrict__ x_i8,
    const float*   __restrict__ x_sc,
    const int8_t*  __restrict__ w_i8,
    const float*   __restrict__ w_sc,
    __nv_bfloat16* __restrict__ y_ptr,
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
    const int stride = WARPS_PER_ROW * 32;
    const int4* x_i4 = reinterpret_cast<const int4*>(x_i8 + (int64_t)m_base * K);

    int32_t acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0;

    if (n < N && m_rem > 0) {
        const int4* w_row = reinterpret_cast<const int4*>(w_i8 + (int64_t)n * K);
        for (int k16 = k_tid; k16 < K16; k16 += stride) {
            int4 wv = __ldcs(w_row + k16);
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < m_rem) {
                    int4 xv = __ldg(x_i4 + (int64_t)m * K16 + k16);
                    int32_t a = acc[m];
                    a = __dp4a(wv.x, xv.x, a);
                    a = __dp4a(wv.y, xv.y, a);
                    a = __dp4a(wv.z, xv.z, a);
                    a = __dp4a(wv.w, xv.w, a);
                    acc[m] = a;
                }
            }
        }
    }

    if constexpr (WARPS_PER_ROW == 1) {
        float wsc = (n < N) ? w_sc[n] : 0.0f;
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            int32_t v = acc[m];
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            if (lane == 0 && n < N && m < m_rem) {
                float sc = wsc * __ldg(x_sc + m_base + m);
                y_ptr[(int64_t)(m_base + m) * N + n] = __float2bfloat16(static_cast<float>(v) * sc);
            }
        }
    } else {
        __shared__ int32_t smem_red[ROWS_PER_CTA][WARPS_PER_ROW][M_MAX];
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            int32_t v = acc[m];
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) smem_red[r_local][k_warp][m] = v;
        }
        __syncthreads();
        if (n < N && k_warp == 0 && lane < m_rem) {
            int32_t tot = smem_red[r_local][0][lane];
            #pragma unroll
            for (int w = 1; w < WARPS_PER_ROW; ++w) tot += smem_red[r_local][w][lane];
            float sc = w_sc[n] * __ldg(x_sc + m_base + lane);
            y_ptr[(int64_t)(m_base + lane) * N + n] = __float2bfloat16(static_cast<float>(tot) * sc);
        }
    }
}

__global__ void v46_quant_bf16_to_i8_sum32_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    int8_t*              __restrict__ out_i8,
    float*               __restrict__ out_sc,
    int32_t*             __restrict__ out_sum32,  // [M, K//32]
    int M, int K)
{
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K8   = K >> 3;
    const int K32  = K >> 5;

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

    // 4 consecutive threads quantize 32 elements (1 group) and reduce their 4 partial sums!
    // Pad loop bound to a multiple of 256 so every warp stays 100% converged on __shfl_xor_sync.
    uint2* o_row = reinterpret_cast<uint2*>(out_i8 + (int64_t)row * K);
    int32_t* s_row = out_sum32 + (int64_t)row * K32;
    const int K8_pad = (K8 + 255) & ~255;
    for (int k8 = tid; k8 < K8_pad; k8 += 256) {
        int32_t psum = 0;
        if (k8 < K8) {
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
                psum += q0 + q1;
            }
            o_row[k8] = *reinterpret_cast<const uint2*>(q);
        }
        // Reduce across the 4 threads sharing group g = k8 >> 2
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2);
        if (k8 < K8 && (k8 & 3) == 0) {
            s_row[k8 >> 2] = psum;
        }
    }
}

template <int M_MAX, int WARPS_PER_ROW, int ROWS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_ROW * ROWS_PER_CTA * 32, (M_MAX >= 16) ? 2 : 4)
v46_w4a8_gemv_dp4a_kernel(
    const int8_t*  __restrict__ x_i8,     // [M, K]
    const float*   __restrict__ x_sc,     // [M]
    const int32_t* __restrict__ x_sum32,  // [M, K//32]
    const uint8_t* __restrict__ w_q4,     // [N, K//2] packed (c0..c3 low nibbles, c4..c7 high nibbles, +8 offset)
    const __half*  __restrict__ w_sc,     // [N, K//32]
    __nv_bfloat16* __restrict__ y_ptr,    // [M, N]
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

    const int K32    = K >> 5;
    const int K16    = K >> 4;
    const int stride = WARPS_PER_ROW * 32;
    const int4* x_i4 = reinterpret_cast<const int4*>(x_i8 + (int64_t)m_base * K);

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    if (n < N && m_rem > 0) {
        const uint4* w_row   = reinterpret_cast<const uint4*>(w_q4 + (int64_t)n * (K >> 1));
        const __half* wsc_row = w_sc + (int64_t)n * K32;
        for (int g = k_tid; g < K32; g += stride) {
            uint4 wv = __ldcs(w_row + g);
            float gsc = __half2float(__ldcs(wsc_row + g));
            const int32_t qlo0 = static_cast<int32_t>(wv.x & 0x0F0F0F0Fu);
            const int32_t qhi0 = static_cast<int32_t>((wv.x >> 4) & 0x0F0F0F0Fu);
            const int32_t qlo1 = static_cast<int32_t>(wv.y & 0x0F0F0F0Fu);
            const int32_t qhi1 = static_cast<int32_t>((wv.y >> 4) & 0x0F0F0F0Fu);
            const int32_t qlo2 = static_cast<int32_t>(wv.z & 0x0F0F0F0Fu);
            const int32_t qhi2 = static_cast<int32_t>((wv.z >> 4) & 0x0F0F0F0Fu);
            const int32_t qlo3 = static_cast<int32_t>(wv.w & 0x0F0F0F0Fu);
            const int32_t qhi3 = static_cast<int32_t>((wv.w >> 4) & 0x0F0F0F0Fu);

            const int k16_0 = g << 1;
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < m_rem) {
                    const int4* xm = x_i4 + (int64_t)m * K16 + k16_0;
                    int4 xv0 = __ldg(xm);
                    int4 xv1 = __ldg(xm + 1);
                    int32_t dot = 0;
                    dot = __dp4a(qlo0, xv0.x, dot);
                    dot = __dp4a(qhi0, xv0.y, dot);
                    dot = __dp4a(qlo1, xv0.z, dot);
                    dot = __dp4a(qhi1, xv0.w, dot);
                    dot = __dp4a(qlo2, xv1.x, dot);
                    dot = __dp4a(qhi2, xv1.y, dot);
                    dot = __dp4a(qlo3, xv1.z, dot);
                    dot = __dp4a(qhi3, xv1.w, dot);
                    int32_t s32 = __ldg(x_sum32 + (int64_t)(m_base + m) * K32 + g);
                    dot -= (s32 << 3);
                    acc[m] = fmaf(static_cast<float>(dot), gsc, acc[m]);
                }
            }
        }
    }

    if constexpr (WARPS_PER_ROW == 1) {
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            if (lane == 0 && n < N && m < m_rem) {
                y_ptr[(int64_t)(m_base + m) * N + n] = __float2bfloat16(v * __ldg(x_sc + m_base + m));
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
            y_ptr[(int64_t)(m_base + lane) * N + n] = __float2bfloat16(tot * __ldg(x_sc + m_base + lane));
        }
    }
}

template <int WARPS_PER_ROW, int ROWS_PER_CTA>
void launch_w8a8_dp4a_shape(
    const int8_t* xp, const float* xsp, const int8_t* wp, const float* wsp, __nv_bfloat16* yp,
    int M, int N, int K, cudaStream_t stream)
{
    int gx = (N + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    constexpr int NT = WARPS_PER_ROW * ROWS_PER_CTA * 32;
    if (M == 1)      v46_w8a8_gemv_dp4a_kernel<1,  WARPS_PER_ROW, ROWS_PER_CTA><<<dim3(gx, 1), NT, 0, stream>>>(xp, xsp, wp, wsp, yp, M, N, K);
    else if (M == 2) v46_w8a8_gemv_dp4a_kernel<2,  WARPS_PER_ROW, ROWS_PER_CTA><<<dim3(gx, 1), NT, 0, stream>>>(xp, xsp, wp, wsp, yp, M, N, K);
    else if (M <= 4) v46_w8a8_gemv_dp4a_kernel<4,  WARPS_PER_ROW, ROWS_PER_CTA><<<dim3(gx, 1), NT, 0, stream>>>(xp, xsp, wp, wsp, yp, M, N, K);
    else if (M <= 8) v46_w8a8_gemv_dp4a_kernel<8,  WARPS_PER_ROW, ROWS_PER_CTA><<<dim3(gx, 1), NT, 0, stream>>>(xp, xsp, wp, wsp, yp, M, N, K);
    else             v46_w8a8_gemv_dp4a_kernel<16, WARPS_PER_ROW, ROWS_PER_CTA><<<dim3(gx, (M + 15) / 16), NT, 0, stream>>>(xp, xsp, wp, wsp, yp, M, N, K);
}

template <int WARPS_PER_ROW, int ROWS_PER_CTA>
void launch_w4a8_dp4a_shape(
    const int8_t* xp, const float* xsp, const int32_t* xsum, const uint8_t* wp, const __half* wsp, __nv_bfloat16* yp,
    int M, int N, int K, cudaStream_t stream)
{
    int gx = (N + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    constexpr int NT = WARPS_PER_ROW * ROWS_PER_CTA * 32;
    if (M == 1)      v46_w4a8_gemv_dp4a_kernel<1,  WARPS_PER_ROW, ROWS_PER_CTA><<<dim3(gx, 1), NT, 0, stream>>>(xp, xsp, xsum, wp, wsp, yp, M, N, K);
    else if (M == 2) v46_w4a8_gemv_dp4a_kernel<2,  WARPS_PER_ROW, ROWS_PER_CTA><<<dim3(gx, 1), NT, 0, stream>>>(xp, xsp, xsum, wp, wsp, yp, M, N, K);
    else if (M <= 4) v46_w4a8_gemv_dp4a_kernel<4,  WARPS_PER_ROW, ROWS_PER_CTA><<<dim3(gx, 1), NT, 0, stream>>>(xp, xsp, xsum, wp, wsp, yp, M, N, K);
    else if (M <= 8) v46_w4a8_gemv_dp4a_kernel<8,  WARPS_PER_ROW, ROWS_PER_CTA><<<dim3(gx, 1), NT, 0, stream>>>(xp, xsp, xsum, wp, wsp, yp, M, N, K);
    else             v46_w4a8_gemv_dp4a_kernel<16, WARPS_PER_ROW, ROWS_PER_CTA><<<dim3(gx, (M + 15) / 16), NT, 0, stream>>>(xp, xsp, xsum, wp, wsp, yp, M, N, K);
}

__global__ void v47_quant_bf16_to_i8_sum16_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    int8_t*              __restrict__ out_i8,
    float*               __restrict__ out_sc,
    int32_t*             __restrict__ out_sum16,  // [M, K//16]
    int M, int K)
{
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K8   = K >> 3;
    const int K16  = K >> 4;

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

    // 2 consecutive threads quantize 16 elements (1 group) and reduce their 2 partial sums!
    uint2* o_row = reinterpret_cast<uint2*>(out_i8 + (int64_t)row * K);
    int32_t* s_row = out_sum16 + (int64_t)row * K16;
    const int K8_pad = (K8 + 255) & ~255;
    for (int k8 = tid; k8 < K8_pad; k8 += 256) {
        int32_t psum = 0;
        if (k8 < K8) {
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
                psum += q0 + q1;
            }
            o_row[k8] = *reinterpret_cast<const uint2*>(q);
        }
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);
        if (k8 < K8 && (k8 & 1) == 0) {
            s_row[k8 >> 1] = psum;
        }
    }
}

template <int M_MAX, int WARPS_PER_ROW, int ROWS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_ROW * ROWS_PER_CTA * 32, (M_MAX >= 16) ? 2 : 4)
v47_w4a8_asym16_gemv_dp4a_kernel(
    const int8_t*  __restrict__ x_i8,     // [M, K]
    const float*   __restrict__ x_sc,     // [M]
    const int32_t* __restrict__ x_sum16,  // [M, K//16]
    const uint8_t* __restrict__ w_q4,     // [N, K//2] packed u4 (0..15; c0..c3 low, c4..c7 high)
    const __half2* __restrict__ w_sm,     // [N, K//16] half2(scale, min_val)
    __nv_bfloat16* __restrict__ y_ptr,    // [M, N]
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

    const int K32    = K >> 5;
    const int K16    = K >> 4;
    const int stride = WARPS_PER_ROW * 32;
    const int4* x_i4 = reinterpret_cast<const int4*>(x_i8 + (int64_t)m_base * K);

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    if (n < N && m_rem > 0) {
        const uint4* w_row   = reinterpret_cast<const uint4*>(w_q4 + (int64_t)n * (K >> 1));
        const uint2* wsm_u2  = reinterpret_cast<const uint2*>(w_sm + (int64_t)n * K16);
        for (int g = k_tid; g < K32; g += stride) {
            uint4 wv  = __ldcs(w_row + g);
            uint2 sm2 = __ldcs(wsm_u2 + g);
            float2 sm0 = __half22float2(*reinterpret_cast<const __half2*>(&sm2.x));
            float2 sm1 = __half22float2(*reinterpret_cast<const __half2*>(&sm2.y));

            const int32_t qlo0 = static_cast<int32_t>(wv.x & 0x0F0F0F0Fu);
            const int32_t qhi0 = static_cast<int32_t>((wv.x >> 4) & 0x0F0F0F0Fu);
            const int32_t qlo1 = static_cast<int32_t>(wv.y & 0x0F0F0F0Fu);
            const int32_t qhi1 = static_cast<int32_t>((wv.y >> 4) & 0x0F0F0F0Fu);
            const int32_t qlo2 = static_cast<int32_t>(wv.z & 0x0F0F0F0Fu);
            const int32_t qhi2 = static_cast<int32_t>((wv.z >> 4) & 0x0F0F0F0Fu);
            const int32_t qlo3 = static_cast<int32_t>(wv.w & 0x0F0F0F0Fu);
            const int32_t qhi3 = static_cast<int32_t>((wv.w >> 4) & 0x0F0F0F0Fu);

            const int k16_0 = g << 1;
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < m_rem) {
                    const int4* xm = x_i4 + (int64_t)m * K16 + k16_0;
                    int4 xv0 = __ldg(xm);
                    int4 xv1 = __ldg(xm + 1);
                    int32_t dot0 = 0;
                    dot0 = __dp4a(qlo0, xv0.x, dot0);
                    dot0 = __dp4a(qhi0, xv0.y, dot0);
                    dot0 = __dp4a(qlo1, xv0.z, dot0);
                    dot0 = __dp4a(qhi1, xv0.w, dot0);
                    int32_t dot1 = 0;
                    dot1 = __dp4a(qlo2, xv1.x, dot1);
                    dot1 = __dp4a(qhi2, xv1.y, dot1);
                    dot1 = __dp4a(qlo3, xv1.z, dot1);
                    dot1 = __dp4a(qhi3, xv1.w, dot1);
                    int2 s16 = __ldg(reinterpret_cast<const int2*>(x_sum16 + (int64_t)(m_base + m) * K16) + g);
                    float a = acc[m];
                    a = fmaf(static_cast<float>(dot0), sm0.x, fmaf(static_cast<float>(s16.x), sm0.y, a));
                    a = fmaf(static_cast<float>(dot1), sm1.x, fmaf(static_cast<float>(s16.y), sm1.y, a));
                    acc[m] = a;
                }
            }
        }
    }

    if constexpr (WARPS_PER_ROW == 1) {
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            if (lane == 0 && n < N && m < m_rem) {
                y_ptr[(int64_t)(m_base + m) * N + n] = __float2bfloat16(v * __ldg(x_sc + m_base + m));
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
            y_ptr[(int64_t)(m_base + lane) * N + n] = __float2bfloat16(tot * __ldg(x_sc + m_base + lane));
        }
    }
}

template <int WARPS_PER_ROW, int ROWS_PER_CTA>
void launch_w4a8_asym16_dp4a_shape(
    const int8_t* xp, const float* xsp, const int32_t* xsum16, const uint8_t* wp, const __half2* wsmp, __nv_bfloat16* yp,
    int M, int N, int K, cudaStream_t stream)
{
    int gx = (N + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    constexpr int NT = WARPS_PER_ROW * ROWS_PER_CTA * 32;
    if (M == 1)      v47_w4a8_asym16_gemv_dp4a_kernel<1,  WARPS_PER_ROW, ROWS_PER_CTA><<<dim3(gx, 1), NT, 0, stream>>>(xp, xsp, xsum16, wp, wsmp, yp, M, N, K);
    else if (M == 2) v47_w4a8_asym16_gemv_dp4a_kernel<2,  WARPS_PER_ROW, ROWS_PER_CTA><<<dim3(gx, 1), NT, 0, stream>>>(xp, xsp, xsum16, wp, wsmp, yp, M, N, K);
    else if (M <= 4) v47_w4a8_asym16_gemv_dp4a_kernel<4,  WARPS_PER_ROW, ROWS_PER_CTA><<<dim3(gx, 1), NT, 0, stream>>>(xp, xsp, xsum16, wp, wsmp, yp, M, N, K);
    else if (M <= 8) v47_w4a8_asym16_gemv_dp4a_kernel<8,  WARPS_PER_ROW, ROWS_PER_CTA><<<dim3(gx, 1), NT, 0, stream>>>(xp, xsp, xsum16, wp, wsmp, yp, M, N, K);
    else             v47_w4a8_asym16_gemv_dp4a_kernel<16, WARPS_PER_ROW, ROWS_PER_CTA><<<dim3(gx, (M + 15) / 16), NT, 0, stream>>>(xp, xsp, xsum16, wp, wsmp, yp, M, N, K);
}

} // namespace

void v46_hc_combine_norm_fp8(
    torch::Tensor res_in, torch::Tensor res_out,
    torch::Tensor blk, torch::Tensor shared, torch::Tensor gate, torch::Tensor inj,
    torch::Tensor norm_w, torch::Tensor y_fp8, torch::Tensor y_sc, double eps)
{
    int M = static_cast<int>(res_in.size(0));
    int D = static_cast<int>(res_in.size(1));
    if (M <= 0) return;
    TORCH_CHECK(D == 8192, "v46_hc_combine_norm_fp8 currently supports HC=4, H=2048 (D=8192), got ", D);
    const bool has_blk    = blk.numel() > 0;
    const bool has_shared = has_blk && shared.numel() > 0;
    const bool has_inj    = has_blk && inj.numel() > 0;
    const bool w_shared   = (norm_w.numel() == 2048);
    auto stream = at::cuda::getCurrentCUDAStream();

    const __nv_bfloat16* rin  = reinterpret_cast<const __nv_bfloat16*>(res_in.data_ptr());
    __nv_bfloat16*       rout = reinterpret_cast<__nv_bfloat16*>(res_out.data_ptr());
    const __nv_bfloat16* bp   = has_blk    ? reinterpret_cast<const __nv_bfloat16*>(blk.data_ptr())    : nullptr;
    const __nv_bfloat16* sp   = has_shared ? reinterpret_cast<const __nv_bfloat16*>(shared.data_ptr()) : nullptr;
    const __nv_bfloat16* gp   = has_shared ? reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr())   : nullptr;
    const __nv_bfloat16* ip   = has_inj    ? reinterpret_cast<const __nv_bfloat16*>(inj.data_ptr())    : nullptr;
    const __nv_bfloat16* wp   = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
    uint8_t*             yp   = reinterpret_cast<uint8_t*>(y_fp8.data_ptr());
    float*               yscp = y_sc.data_ptr<float>();

    int s_ri = static_cast<int>(res_in.stride(0));
    int s_ro = static_cast<int>(res_out.stride(0));
    int s_b  = has_blk    ? static_cast<int>(blk.stride(0))    : 0;
    int s_s  = has_shared ? static_cast<int>(shared.stride(0)) : 0;
    int s_i  = has_inj    ? static_cast<int>(inj.stride(0))    : 0;
    int s_y  = static_cast<int>(y_fp8.stride(0));
    float eps_f = static_cast<float>(eps);

    #define LAUNCH_HC_CN(HB, HS, HI, WS) \
        v46_hc_combine_norm_fp8_h2048_kernel<HB, HS, HI, WS><<<M, 256, 0, stream>>>( \
            rin, rout, bp, sp, gp, ip, wp, yp, yscp, s_ri, s_ro, s_b, s_s, s_i, s_y, eps_f)

    if (!has_blk) {
        if (w_shared) LAUNCH_HC_CN(false, false, false, true);
        else          LAUNCH_HC_CN(false, false, false, false);
    } else if (!has_shared && has_inj) {
        if (w_shared) LAUNCH_HC_CN(true, false, true, true);
        else          LAUNCH_HC_CN(true, false, true, false);
    } else if (has_shared && has_inj) {
        if (w_shared) LAUNCH_HC_CN(true, true, true, true);
        else          LAUNCH_HC_CN(true, true, true, false);
    } else if (!has_shared && !has_inj) {
        if (w_shared) LAUNCH_HC_CN(true, false, false, true);
        else          LAUNCH_HC_CN(true, false, false, false);
    } else {
        if (w_shared) LAUNCH_HC_CN(true, true, false, true);
        else          LAUNCH_HC_CN(true, true, false, false);
    }
    #undef LAUNCH_HC_CN
}

void v46_hc_silu_quant_fp8(
    torch::Tensor di, torch::Tensor lr_fp8, torch::Tensor lr_sc, torch::Tensor inj_out, int R, int HC)
{
    int M = static_cast<int>(di.size(0));
    if (M <= 0) return;
    TORCH_CHECK(R <= 256, "v46_hc_silu_quant_fp8 requires R <= 256, got ", R);
    auto stream = at::cuda::getCurrentCUDAStream();
    __nv_bfloat16* ip = (inj_out.numel() > 0) ? reinterpret_cast<__nv_bfloat16*>(inj_out.data_ptr()) : nullptr;
    v46_hc_silu_quant_fp8_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(di.data_ptr()),
        reinterpret_cast<uint8_t*>(lr_fp8.data_ptr()),
        lr_sc.data_ptr<float>(),
        ip, static_cast<int>(di.stride(0)), R, HC);
}

void v46_w8a8_gemv_dp4a(
    torch::Tensor x_i8, torch::Tensor x_sc, torch::Tensor w_i8, torch::Tensor w_sc, torch::Tensor y)
{
    int M = static_cast<int>(x_i8.size(0));
    int K = static_cast<int>(x_i8.size(1));
    int N = static_cast<int>(w_i8.size(0));
    if (M <= 0 || N <= 0) return;
    TORCH_CHECK(K % 16 == 0, "v46_w8a8_gemv_dp4a requires K % 16 == 0");
    auto stream = at::cuda::getCurrentCUDAStream();
    const int8_t* xp   = x_i8.data_ptr<int8_t>();
    const float*  xsp  = x_sc.data_ptr<float>();
    const int8_t* wp   = w_i8.data_ptr<int8_t>();
    const float*  wsp  = w_sc.data_ptr<float>();
    __nv_bfloat16* yp  = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    if (N <= 192)       launch_w8a8_dp4a_shape<8, 1>(xp, xsp, wp, wsp, yp, M, N, K, stream);
    else if (N <= 768)  launch_w8a8_dp4a_shape<4, 2>(xp, xsp, wp, wsp, yp, M, N, K, stream);
    else if (N <= 2048) launch_w8a8_dp4a_shape<2, 4>(xp, xsp, wp, wsp, yp, M, N, K, stream);
    else                launch_w8a8_dp4a_shape<1, 8>(xp, xsp, wp, wsp, yp, M, N, K, stream);
}

void v46_quant_bf16_to_i8_sum32(
    torch::Tensor x, torch::Tensor out_i8, torch::Tensor out_sc, torch::Tensor out_sum32)
{
    int M = static_cast<int>(x.size(0));
    int K = static_cast<int>(x.size(1));
    if (M <= 0) return;
    TORCH_CHECK(K % 32 == 0, "v46_quant_bf16_to_i8_sum32 requires K % 32 == 0");
    auto stream = at::cuda::getCurrentCUDAStream();
    v46_quant_bf16_to_i8_sum32_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        out_i8.data_ptr<int8_t>(),
        out_sc.data_ptr<float>(),
        out_sum32.data_ptr<int32_t>(), M, K);
}

void v46_w4a8_gemv_dp4a(
    torch::Tensor x_i8, torch::Tensor x_sc, torch::Tensor x_sum32,
    torch::Tensor w_q4, torch::Tensor w_sc, torch::Tensor y)
{
    int M = static_cast<int>(x_i8.size(0));
    int K = static_cast<int>(x_i8.size(1));
    int N = static_cast<int>(w_q4.size(0));
    if (M <= 0 || N <= 0) return;
    TORCH_CHECK(K % 32 == 0, "v46_w4a8_gemv_dp4a requires K % 32 == 0");
    auto stream = at::cuda::getCurrentCUDAStream();
    const int8_t*  xp   = x_i8.data_ptr<int8_t>();
    const float*   xsp  = x_sc.data_ptr<float>();
    const int32_t* xsm  = x_sum32.data_ptr<int32_t>();
    const uint8_t* wp   = w_q4.data_ptr<uint8_t>();
    const __half*  wsp  = reinterpret_cast<const __half*>(w_sc.data_ptr());
    __nv_bfloat16* yp   = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    if (N <= 192)       launch_w4a8_dp4a_shape<8, 1>(xp, xsp, xsm, wp, wsp, yp, M, N, K, stream);
    else if (N <= 768)  launch_w4a8_dp4a_shape<4, 2>(xp, xsp, xsm, wp, wsp, yp, M, N, K, stream);
    else if (N <= 2048) launch_w4a8_dp4a_shape<2, 4>(xp, xsp, xsm, wp, wsp, yp, M, N, K, stream);
    else                launch_w4a8_dp4a_shape<1, 8>(xp, xsp, xsm, wp, wsp, yp, M, N, K, stream);
}

void v47_quant_bf16_to_i8_sum16(
    torch::Tensor x, torch::Tensor out_i8, torch::Tensor out_sc, torch::Tensor out_sum16)
{
    int M = static_cast<int>(x.size(0));
    int K = static_cast<int>(x.size(1));
    if (M <= 0) return;
    TORCH_CHECK(K % 32 == 0, "v47_quant_bf16_to_i8_sum16 requires K % 32 == 0");
    auto stream = at::cuda::getCurrentCUDAStream();
    v47_quant_bf16_to_i8_sum16_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        out_i8.data_ptr<int8_t>(),
        out_sc.data_ptr<float>(),
        out_sum16.data_ptr<int32_t>(), M, K);
}

void v47_w4a8_asym16_gemv_dp4a(
    torch::Tensor x_i8, torch::Tensor x_sc, torch::Tensor x_sum16,
    torch::Tensor w_q4, torch::Tensor w_sm, torch::Tensor y)
{
    int M = static_cast<int>(x_i8.size(0));
    int K = static_cast<int>(x_i8.size(1));
    int N = static_cast<int>(w_q4.size(0));
    if (M <= 0 || N <= 0) return;
    TORCH_CHECK(K % 32 == 0, "v47_w4a8_asym16_gemv_dp4a requires K % 32 == 0");
    auto stream = at::cuda::getCurrentCUDAStream();
    const int8_t*  xp    = x_i8.data_ptr<int8_t>();
    const float*   xsp   = x_sc.data_ptr<float>();
    const int32_t* xsm16 = x_sum16.data_ptr<int32_t>();
    const uint8_t* wp    = w_q4.data_ptr<uint8_t>();
    const __half2* wsmp  = reinterpret_cast<const __half2*>(w_sm.data_ptr());
    __nv_bfloat16* yp    = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    if (N <= 192)       launch_w4a8_asym16_dp4a_shape<8, 1>(xp, xsp, xsm16, wp, wsmp, yp, M, N, K, stream);
    else if (N <= 768)  launch_w4a8_asym16_dp4a_shape<4, 2>(xp, xsp, xsm16, wp, wsmp, yp, M, N, K, stream);
    else if (N <= 2048) launch_w4a8_asym16_dp4a_shape<2, 4>(xp, xsp, xsm16, wp, wsmp, yp, M, N, K, stream);
    else                launch_w4a8_asym16_dp4a_shape<1, 8>(xp, xsp, xsm16, wp, wsmp, yp, M, N, K, stream);
}

// ---------------------------------------------------------------------------
// 7. v52 Hybrid Hot-BF16 / Cold-Group64-INT8 Embedding Gather (+478 MB LPDDR5X saved!)
//    - 100% CUDA-graph-safe (static GPU pointers, zero CPU sync, 1 CTA per token).
//    - slot = slot_map[tok]: >=0 -> exact BF16 row hot_bf16[slot]; <0 -> cold_i8[~slot] * cold_sc[~slot, k/64].
// ---------------------------------------------------------------------------
__global__ void v52_hybrid_embed_gather_bf16_kernel(
    const void*          __restrict__ ids_ptr,
    bool                              ids_i32,
    const int32_t*       __restrict__ slot_map,     // [V]
    const __nv_bfloat16* __restrict__ hot_bf16,     // [N_hot, H]
    const int8_t*        __restrict__ cold_i8,      // [N_cold, H]
    const __nv_bfloat16* __restrict__ cold_sc_bf16, // [N_cold, H/64]
    __nv_bfloat16*       __restrict__ out_bf16,     // [T, H]
    int T, int V, int H)
{
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid = threadIdx.x;
    const int H8  = H >> 3;
    const int G   = H >> 6;
    uint4* dst_u4 = reinterpret_cast<uint4*>(out_bf16 + (int64_t)tok * H);

    int64_t vid = ids_i32
        ? static_cast<int64_t>(reinterpret_cast<const int32_t*>(ids_ptr)[tok])
        : reinterpret_cast<const int64_t*>(ids_ptr)[tok];
    if (vid < 0 || vid >= V) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < H8; i += blockDim.x) dst_u4[i] = z;
        return;
    }
    const int32_t slot = __ldg(slot_map + vid);
    if (slot >= 0) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(hot_bf16 + (int64_t)slot * H);
        for (int i = tid; i < H8; i += blockDim.x) {
            dst_u4[i] = __ldg(src_u4 + i);
        }
    } else {
        const int64_t ci = static_cast<int64_t>(~slot);
        const uint2* src_u2 = reinterpret_cast<const uint2*>(cold_i8 + ci * H);
        const __nv_bfloat16* sc_row = cold_sc_bf16 + ci * G;
        for (int i = tid; i < H8; i += blockDim.x) {
            const float sc = __bfloat162float(__ldg(sc_row + (i >> 3)));
            const uint2 qv = __ldg(src_u2 + i);
            const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
            __nv_bfloat162 out_p[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                out_p[j] = __floats2bfloat162_rn(
                    static_cast<float>(qb[j * 2 + 0]) * sc,
                    static_cast<float>(qb[j * 2 + 1]) * sc);
            }
            dst_u4[i] = *reinterpret_cast<const uint4*>(out_p);
        }
    }
}

void v52_hybrid_embed_gather_bf16(
    torch::Tensor input_ids,
    torch::Tensor slot_map_i32,
    torch::Tensor hot_bf16,
    torch::Tensor cold_i8,
    torch::Tensor cold_sc_bf16,
    torch::Tensor out_bf16)
{
    int T = static_cast<int>(input_ids.numel());
    int V = static_cast<int>(slot_map_i32.numel());
    int H = static_cast<int>(out_bf16.size(-1));
    if (T <= 0 || H <= 0) return;
    TORCH_CHECK((H & 63) == 0, "v52_hybrid_embed_gather_bf16 requires H % 64 == 0");
    auto stream = at::cuda::getCurrentCUDAStream();
    bool ids_i32 = (input_ids.scalar_type() == torch::kInt32);
    v52_hybrid_embed_gather_bf16_kernel<<<T, 128, 0, stream>>>(
        input_ids.data_ptr(),
        ids_i32,
        slot_map_i32.data_ptr<int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(hot_bf16.data_ptr()),
        cold_i8.data_ptr<int8_t>(),
        reinterpret_cast<const __nv_bfloat16*>(cold_sc_bf16.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
        T, V, H);
}
"""
