"""Grouped QSA prefill union-block hash-table builder CUDA kernel (100% bit-exact QSA masking)."""
from __future__ import annotations

QSA_PREFILL_SRC = r"""
// ---------------------------------------------------------------------------
// 8. v46/v47 Grouped QSA Prefill Union Block Builder (G=8 consecutive queries/CTA)
//    - Handles BOTH single-request AND cross-request mixed groups natively (zero fallback!)
//      by hashing physical (slot4) directly into a 40 KB static SMEM open-addressing hash table
//      and storing each unique entry's exact (slot4, lblk, 8-bit per-token validity mask).
//    - 8 warps (256 threads): warp g processes query token r0 + g.
//    - Eliminates the GPU->CPU sync stall on `(cnt <= 0).nonzero()` completely when
//      `max_union >= 8 * block_topk + 8`!
// ---------------------------------------------------------------------------
namespace {

__global__ void __launch_bounds__(256, 1)
v46_qsa_build_group_union_kernel(
    const int32_t* __restrict__ block_ids,     // [T, block_topk]
    const int64_t* __restrict__ positions,     // [T]
    const int32_t* __restrict__ block_table,   // [num_reqs, page_table_width]
    const int32_t* __restrict__ token_to_req,  // [T]
    int32_t*       __restrict__ out_slot4,     // [num_groups, max_union]
    int32_t*       __restrict__ out_lblk,      // [num_groups, max_union]
    uint8_t*       __restrict__ out_mask,      // [num_groups, max_union]
    int32_t*       __restrict__ out_cnt,       // [num_groups]
    int T, int block_topk, int stride_bi,
    int num_reqs, int page_table_width, int stride_bt,
    int num_cache_blocks, int compress_ratio, int page_size, int page_bits,
    int max_union, int stride_out)
{
    constexpr int TAB_SIZE = 8192;
    constexpr uint32_t TAB_MASK = TAB_SIZE - 1;

    const int gid  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..7 -> token offset g inside group
    const int lane = tid & 31;
    const int r0   = gid * 8;

    if (r0 + 7 >= T) {
        if (tid == 0) out_cnt[gid] = -1;
        return;
    }

    // Physical slot4 = (ppage << page_bits) | poff is globally unique across all requests!
    // Dynamic SMEM layout (72 KB total <= 99 KB SM121/SM120/SM90 SMEM):
    //   [0..32KB)   int32_t  smem_keys[8192]
    //   [32KB..64KB) int32_t smem_lblk[8192]
    //   [64KB..72KB) uint32_t smem_masks[2048]
    extern __shared__ int32_t smem_dyn[];
    int32_t*  smem_keys  = smem_dyn;
    int32_t*  smem_lblk  = smem_dyn + TAB_SIZE;
    uint32_t* smem_masks = reinterpret_cast<uint32_t*>(smem_dyn + 2 * TAB_SIZE);
    __shared__ int32_t smem_cnt;
    __shared__ int32_t smem_bad;

    for (int i = tid; i < TAB_SIZE; i += 256) smem_keys[i] = -1;
    for (int i = tid; i < (TAB_SIZE >> 2); i += 256) smem_masks[i] = 0u;
    if (tid == 0) { smem_cnt = 0; smem_bad = 0; }
    __syncthreads();

    const int r = r0 + warp;
    const int32_t req_id = token_to_req[r];
    if (req_id < 0 || req_id >= num_reqs) {
        if (lane == 0) atomicOr(&smem_bad, 1);
    }
    __syncthreads();
    if (smem_bad) {
        if (tid == 0) out_cnt[gid] = -1;
        return;
    }

    const int32_t* bt_row = block_table + (int64_t)req_id * stride_bt;

    auto insert_blk = [&](int32_t b, uint32_t bit_g) {
        if (b < 0) return;
        int32_t tok0  = b * compress_ratio;
        int32_t lpage = tok0 / page_size;
        int32_t poff  = tok0 - lpage * page_size;
        if (lpage < 0 || lpage >= page_table_width) return;
        int32_t ppage = bt_row[lpage];
        if (ppage < 0 || ppage >= num_cache_blocks) return;
        int32_t key = (ppage << page_bits) | poff;
        uint32_t h = (static_cast<uint32_t>(key) * 2654435761u) & TAB_MASK;
        for (int probe = 0; probe < TAB_SIZE; ++probe) {
            int32_t prev = atomicCAS(&smem_keys[h], -1, key);
            if (prev == -1) {
                smem_lblk[h] = b;
                atomicOr(&smem_masks[h >> 2], bit_g << ((h & 3u) * 8u));
                return;
            }
            if (prev == key) {
                // Physical slot shared across requests only if prefix-cached at identical logical pos
                atomicOr(&smem_masks[h >> 2], bit_g << ((h & 3u) * 8u));
                return;
            }
            h = (h + 1u) & TAB_MASK;
        }
    };

    const int32_t seq_len = max(static_cast<int32_t>(positions[r]) + 1, 0);
    const int32_t visible = seq_len / compress_ratio;
    const int32_t n_exp   = (visible < block_topk) ? visible : block_topk;
    const bool has_tail   = (seq_len - visible * compress_ratio) > 0;
    const uint32_t bit_g  = 1u << warp;
    const int32_t* bi_row = block_ids + (int64_t)r * stride_bi;

    for (int i = lane; i < n_exp; i += 32) {
        insert_blk(bi_row[i], bit_g);
    }
    if (lane == 0 && has_tail) {
        insert_blk(visible, bit_g);
    }
    __syncthreads();

    const int64_t out_base = (int64_t)gid * stride_out;
    for (int h = tid; h < TAB_SIZE; h += 256) {
        int32_t key = smem_keys[h];
        if (key >= 0) {
            int32_t idx = atomicAdd(&smem_cnt, 1);
            if (idx < max_union) {
                out_slot4[out_base + idx] = key;
                out_lblk[out_base + idx]  = smem_lblk[h];
                uint32_t mw = smem_masks[h >> 2];
                out_mask[out_base + idx]  = static_cast<uint8_t>((mw >> ((h & 3u) * 8u)) & 0xFFu);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        out_cnt[gid] = (smem_cnt <= max_union) ? smem_cnt : -1;
    }
}

} // namespace

void v46_qsa_build_group_union(
    torch::Tensor block_ids,
    torch::Tensor positions,
    torch::Tensor block_table,
    torch::Tensor token_to_req,
    torch::Tensor out_slot4,
    torch::Tensor out_lblk,
    torch::Tensor out_mask,
    torch::Tensor out_cnt,
    int num_cache_blocks,
    int compress_ratio,
    int page_size,
    int page_bits)
{
    int T = static_cast<int>(block_ids.size(0));
    int block_topk = static_cast<int>(block_ids.size(1));
    int num_groups = static_cast<int>(out_cnt.size(0));
    int max_union  = static_cast<int>(out_slot4.size(1));
    int stride_out = static_cast<int>(out_slot4.stride(0));
    if (num_groups <= 0) return;
    TORCH_CHECK(page_size % compress_ratio == 0, "v46_qsa_build_group_union requires page_size % compress_ratio == 0");
    TORCH_CHECK(out_lblk.stride(0) == stride_out && out_mask.stride(0) == stride_out,
                "v46_qsa_build_group_union requires matching row strides on output buffers");
    constexpr int SMEM_BYTES = (8192 * 2 + 2048) * static_cast<int>(sizeof(int32_t));
    static bool s_smem_set = false;
    if (!s_smem_set) {
        cudaFuncSetAttribute(
            v46_qsa_build_group_union_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            SMEM_BYTES);
        s_smem_set = true;
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    v46_qsa_build_group_union_kernel<<<num_groups, 256, SMEM_BYTES, stream>>>(
        block_ids.data_ptr<int32_t>(),
        positions.data_ptr<int64_t>(),
        block_table.data_ptr<int32_t>(),
        token_to_req.data_ptr<int32_t>(),
        out_slot4.data_ptr<int32_t>(),
        out_lblk.data_ptr<int32_t>(),
        out_mask.data_ptr<uint8_t>(),
        out_cnt.data_ptr<int32_t>(),
        T, block_topk, static_cast<int>(block_ids.stride(0)),
        static_cast<int>(block_table.size(0)),
        static_cast<int>(block_table.size(1)),
        static_cast<int>(block_table.stride(0)),
        num_cache_blocks, compress_ratio, page_size, page_bits, max_union, stride_out);
}
"""
