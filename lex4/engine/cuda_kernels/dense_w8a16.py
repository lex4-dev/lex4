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
