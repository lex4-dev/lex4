"""Modular, multi-architecture (SM80..SM121a) CUDA kernel assembler and JIT builder for Lex4.

Splits the former 4,810-line monolithic ``blackwell_mma.py`` into clean, self-contained kernel
modules while keeping the GB10 SM121a hot-path inner loops (``v44``/``v45``) bit-identical:
  - ``ptx_primitives.py`` : Portable SM80..SM121a PTX primitives (native FP8 MMA on SM89+,
                            exact BF16 Tensor Core fallback on SM80/SM86, Hopper/Blackwell
                            ``red.relaxed`` PTX with ``atomicAdd`` fallback on SM80/SM86/SM89)
  - ``symvq_legacy.py``   : Legacy v1 SymVQ kernels + shared tier task builder & scatter-add
  - ``trellis_v2_ops.py`` : Trellis v2 (v42/v43) + RHT-128, SwiGLU, routing, SM-copy, BF16 GEMV
  - ``trellis_v3.py``     : Trellis v3 (v44/v45) 7-tier unique-expert decode, BF16 MMA, and
                            cooperative SMEM FP8 MMA (parameterized via ``LEX4_V45_MIN_BLOCKS``)
  - ``dense_w8a16.py``    : W8A16/FP8 dense GEMV, zero-pad row quant, INT8 epilogue, and v45 INT8 HC
"""
from __future__ import annotations

import functools
import os

from .dense_w8a16 import DENSE_W8A16_SRC
from .lmhead_2stage import LMHEAD_2STAGE_SRC
from .mxfp8_gemv import MXFP8_GEMV_SRC
from .ptx_primitives import PTX_PRIMITIVES_SRC
from .qsa_prefill import QSA_PREFILL_SRC
from .symvq_legacy import SYMVQ_LEGACY_SRC
from .trellis_v2_ops import TRELLIS_V2_OPS_SRC
from .trellis_v3 import TRELLIS_V3_SRC

KERNEL_ABI_VERSION = "mma_v28"

EXPORTED_FUNCTIONS: tuple[str, ...] = (
    "v4_mma_forward",
    "v4_unified_decode_gemv",
    "v4_build_tier_tasks",
    "v4_scatter_add_masked_f32",
    "v42_trellis_mma_forward",
    "v42_trellis_unified_decode_gemv",
    "v43_pack_decode_groups",
    "v46_pack_decode_groups_freeride",
    "v43_rht128_bf16_zero",
    "v43_swiglu_rht128_bf16_sk",
    "v43_rht128_quant_fp8_1pass",
    "v43_swiglu_rht128_quant_fp8_1pass",
    "v43_trellis_unique_decode_gemm",
    "v43_fused_route_resident",
    "v43_sm_copy_batch_u4",
    "v43_bf16_gemv_coop",
    "v44_trellis_v3_unique_decode_gemm",
    "v44_trellis_v3_bf16_mma_forward",
    "v44_trellis_v3_fp8_mma_forward",
    "v45_trellis_v3_fp8_mma_forward",
    "v46_trellis_v3_dequant_bf16",
    "v44_build_tier_tasks_inv",
    "v44_w8a16_gemv_coop",
    "v44_fp8_gemv_coop",
    "v44_quant_bf16_to_fp8_row",
    "v44_quant_bf16_to_i8_row",
    "v44_i32_scale_to_bf16",
    "v44_gather_reduce_bf16",
    "v44_w8a16_dequant_bf16",
    "v45_hc_up_gate_mix_i8",
    "v46_hc_combine_norm_fp8",
    "v46_hc_silu_quant_fp8",
    "v46_w8a8_gemv_dp4a",
    "v46_quant_bf16_to_i8_sum32",
    "v46_w4a8_gemv_dp4a",
    "v47_quant_bf16_to_i8_sum16",
    "v47_w4a8_asym16_gemv_dp4a",
    "v46_qsa_build_group_union",
    "v47_lmhead_2stage_exact",
    "v48_mxfp8_w8a16_gemv_coop",
    "v48_mxfp8_w8a8_gemv_coop",
    "v48_mxfp8_bmm_w8a16_gemv_coop",
    "v48_mxfp8_dequant_bf16",
    "v48_w4a8_bmm_gemv_dp4a",
    "v48_w4_g32_dequant_bf16",
    "v48_w4_asym16_dequant_bf16",
    "v49_engram_dequant_bf16",
    "v49_rht32_lut4_w4a16_gemv_coop",
    "v49_rht32_lut4_bmm_w4a16_gemv_coop",
    "v49_rht32_lut4_dequant_bf16",
    "v50_mxfp4_moe_decode_bf16",
    "v50_rht32_bf16",
    "v50_lut4_w4a16_gemv_coop_prerot",
    "v50_lut4_bmm_w4a16_gemv_coop_prerot",
    "v50_wqb_hybrid_gemv_coop",
    "v50_lut4_dequant_bf16_norht",
    "v50_lut4_dequant_fp8_row_norht",
    "v50_lmhead_2stage_lossless",
    "v50_engram_lookup_and_pread",
)

CPP_DECLARATIONS = """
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
    int E, int top_k, int anchor_stride, int keep_k, double max_tail_w, bool renorm_freeride);

void v43_rht128_bf16_zero(
    torch::Tensor x, torch::Tensor s_in, torch::Tensor out, torch::Tensor zero_f32);

void v43_swiglu_rht128_bf16_sk(
    torch::Tensor fc1_0, torch::Tensor fc1_1, torch::Tensor s_mid,
    torch::Tensor n_hit_out, torch::Tensor out, double limit, bool split_k2);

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
    int u_max, int M_tot, int N, int K, int split_k,
    bool gather_a, bool scale_out, bool reduce_tok);

void v43_fused_route_resident(
    torch::Tensor logits, torch::Tensor bias, torch::Tensor resident_mask,
    torch::Tensor topk_ids, torch::Tensor topk_w,
    torch::Tensor flags, torch::Tensor mass,
    torch::Tensor alive_mask,
    int top_k, int score_mode, bool renormalize, double scale, double miss_thr);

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
    int u_max, int M_tot, int N, int K, int split_k,
    bool gather_a, bool scale_out, bool reduce_tok);

void v44_trellis_v3_bf16_mma_forward(
    torch::Tensor a_bf16,
    torch::Tensor p0, torch::Tensor w_sc, torch::Tensor g_lut_bf16_u16,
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

void v46_trellis_v3_dequant_bf16(
    torch::Tensor p0, torch::Tensor w_sc, torch::Tensor g_lut_f32,
    torch::Tensor out_bf16, int tier, int N, int K);

void v46_hc_combine_norm_fp8(
    torch::Tensor res_in, torch::Tensor res_out,
    torch::Tensor blk, torch::Tensor shared, torch::Tensor gate, torch::Tensor inj,
    torch::Tensor norm_w, torch::Tensor y_fp8, torch::Tensor y_sc, double eps);

void v46_hc_silu_quant_fp8(
    torch::Tensor di, torch::Tensor lr_fp8, torch::Tensor lr_sc, torch::Tensor inj_out, int R, int HC);

void v46_w8a8_gemv_dp4a(
    torch::Tensor x_i8, torch::Tensor x_sc, torch::Tensor w_i8, torch::Tensor w_sc, torch::Tensor y);

void v46_quant_bf16_to_i8_sum32(
    torch::Tensor x, torch::Tensor out_i8, torch::Tensor out_sc, torch::Tensor out_sum32);

void v46_w4a8_gemv_dp4a(
    torch::Tensor x_i8, torch::Tensor x_sc, torch::Tensor x_sum32,
    torch::Tensor w_q4, torch::Tensor w_sc, torch::Tensor y);

void v47_quant_bf16_to_i8_sum16(
    torch::Tensor x, torch::Tensor out_i8, torch::Tensor out_sc, torch::Tensor out_sum16);

void v47_w4a8_asym16_gemv_dp4a(
    torch::Tensor x_i8, torch::Tensor x_sc, torch::Tensor x_sum16,
    torch::Tensor w_q4, torch::Tensor w_sm, torch::Tensor y);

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
    int page_bits);

void v47_lmhead_2stage_exact(
    torch::Tensor x_bf16,
    torch::Tensor x_i8,
    torch::Tensor x_sc,
    torch::Tensor x_sum,
    torch::Tensor w_q2,
    torch::Tensor w_q2_sc,
    torch::Tensor w_i8,
    torch::Tensor w_i8_sc,
    torch::Tensor blk_val,
    torch::Tensor blk_idx,
    torch::Tensor top_ids,
    torch::Tensor out_bf16,
    int k_rescore,
    double floor_margin);

void v48_mxfp8_w8a16_gemv_coop(
    torch::Tensor x_bf16, torch::Tensor w_fp8, torch::Tensor w_sc_u8, torch::Tensor y_bf16);

void v48_mxfp8_w8a8_gemv_coop(
    torch::Tensor x_fp8, torch::Tensor x_sc_u8,
    torch::Tensor w_fp8, torch::Tensor w_sc_u8,
    torch::Tensor y_bf16, bool x_sc_swizzled);

void v48_mxfp8_bmm_w8a16_gemv_coop(
    torch::Tensor x_bf16, torch::Tensor w_fp8, torch::Tensor w_sc_u8, torch::Tensor y_bf16);

void v48_mxfp8_dequant_bf16(torch::Tensor w_fp8, torch::Tensor w_sc_u8, torch::Tensor out_bf16);

void v48_w4a8_bmm_gemv_dp4a(
    torch::Tensor x_i8, torch::Tensor x_sc, torch::Tensor x_sum32,
    torch::Tensor w_q4, torch::Tensor w_sc, torch::Tensor y_bf16);

void v48_w4_g32_dequant_bf16(torch::Tensor w_q4, torch::Tensor w_sc, torch::Tensor out_bf16);

void v48_w4_asym16_dequant_bf16(torch::Tensor w_q4, torch::Tensor w_sm, torch::Tensor out_bf16);

void v49_engram_dequant_bf16(torch::Tensor packed_u8, torch::Tensor out_bf16);

void v49_rht32_lut4_w4a16_gemv_coop(
    torch::Tensor x_bf16, torch::Tensor w_q4, torch::Tensor w_sc, torch::Tensor y_bf16);

void v49_rht32_lut4_bmm_w4a16_gemv_coop(
    torch::Tensor x_bf16, torch::Tensor w_q4, torch::Tensor w_sc, torch::Tensor y_bf16);

void v49_rht32_lut4_dequant_bf16(torch::Tensor w_q4, torch::Tensor w_sc, torch::Tensor out_bf16);

void v50_mxfp4_moe_decode_bf16(
    torch::Tensor x_bf16,
    torch::Tensor w1_u8,
    torch::Tensor w1_sc_u8,
    torch::Tensor w2_u8,
    torch::Tensor w2_sc_u8,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor u_exp,
    torch::Tensor u_m0,
    torch::Tensor u_mlen,
    torch::Tensor n_unique,
    torch::Tensor sorted_tok,
    torch::Tensor sorted_w,
    torch::Tensor mid_bf16,
    torch::Tensor out_f32,
    torch::Tensor out_bf16,
    double clamp_limit);

void v50_rht32_bf16(torch::Tensor x_in, torch::Tensor x_out);

void v50_lut4_w4a16_gemv_coop_prerot(
    torch::Tensor x_rot, torch::Tensor w_q4, torch::Tensor w_sc, torch::Tensor y_bf16);

void v50_lut4_bmm_w4a16_gemv_coop_prerot(
    torch::Tensor x_rot, torch::Tensor w_q4, torch::Tensor w_sc, torch::Tensor y_bf16);

void v50_wqb_hybrid_gemv_coop(
    torch::Tensor x_bf16,
    torch::Tensor x_rot_buf,
    torch::Tensor w_nope_q4,
    torch::Tensor w_nope_sc,
    torch::Tensor w_rope_fp8,
    torch::Tensor w_rope_sc,
    torch::Tensor y_bf16,
    int nh, int nope_dim, int rope_dim);

void v50_lut4_dequant_bf16_norht(torch::Tensor w_q4, torch::Tensor w_sc, torch::Tensor out_bf16);

void v50_lut4_dequant_fp8_row_norht(
    torch::Tensor w_q4, torch::Tensor w_sc, torch::Tensor out_fp8, torch::Tensor out_row_sc);

void v50_lmhead_2stage_lossless(
    torch::Tensor x_bf16,
    torch::Tensor x_i8,
    torch::Tensor x_sc,
    torch::Tensor x_sum,
    torch::Tensor w_q2,
    torch::Tensor w_q2_sc,
    torch::Tensor w_i8,
    torch::Tensor w_i8_sc,
    torch::Tensor row_max_ord,
    torch::Tensor band_cnts,
    torch::Tensor band_ids,
    torch::Tensor pin_ids,
    torch::Tensor out_bf16,
    int k_max,
    double d0, double d1, double d2, double d3);

int64_t v50_engram_lookup_and_pread(
    int fd,
    int64_t num_embeddings,
    torch::Tensor row_ids_i64,
    torch::Tensor out_u8,
    torch::Tensor tags_i64,
    torch::Tensor cache_u8,
    torch::Tensor victim_u8,
    int row_bytes,
    int n_threads);
"""

ENGRAM_HOST_CPP_SRC = r"""
#include <torch/extension.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

int64_t v50_engram_lookup_and_pread(
    int fd,
    int64_t num_embeddings,
    torch::Tensor row_ids_i64,
    torch::Tensor out_u8,
    torch::Tensor tags_i64,
    torch::Tensor cache_u8,
    torch::Tensor victim_u8,
    int row_bytes,
    int n_threads)
{
    const int64_t N = row_ids_i64.numel();
    if (N <= 0) return 0;
    const int64_t* rids = row_ids_i64.data_ptr<int64_t>();
    uint8_t* dst = out_u8.data_ptr<uint8_t>();
    const int64_t n_sets = tags_i64.size(0);
    int64_t* tags = (n_sets > 0) ? tags_i64.data_ptr<int64_t>() : nullptr;
    uint8_t* cache = (n_sets > 0) ? cache_u8.data_ptr<uint8_t>() : nullptr;
    uint8_t* victim = (n_sets > 0) ? victim_u8.data_ptr<uint8_t>() : nullptr;
    const size_t rb = static_cast<size_t>(row_bytes);

    int64_t n_uniq = 0;
    {
        py::gil_scoped_release nogil;

        std::vector<std::pair<int64_t, int64_t>> misses;
        misses.reserve(static_cast<size_t>(std::min<int64_t>(N, 16384)));

        for (int64_t i = 0; i < N; ++i) {
            const int64_t rid = rids[i];
            uint8_t* out_row = dst + static_cast<size_t>(i) * rb;
            if (rid < 0 || rid >= num_embeddings) {
                std::memset(out_row, 0, rb);
                continue;
            }
            if (n_sets > 0) {
                const uint64_t h = (static_cast<uint64_t>(rid) * 11400714819323198485ULL) >> 16;
                const int64_t s = static_cast<int64_t>(h % static_cast<uint64_t>(n_sets));
                const int64_t t_off = s * 2;
                if (tags[t_off] == rid) {
                    std::memcpy(out_row, cache + static_cast<size_t>(t_off) * rb, rb);
                    continue;
                }
                if (tags[t_off + 1] == rid) {
                    std::memcpy(out_row, cache + static_cast<size_t>(t_off + 1) * rb, rb);
                    continue;
                }
            }
            misses.emplace_back(rid, i);
        }

        if (misses.empty()) return 0;

        // Sort misses by rid (ascending NVMe offset + instant dedup!)
        std::sort(misses.begin(), misses.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        std::vector<int64_t> uniq_rids;
        std::vector<size_t> uniq_starts;
        uniq_rids.reserve(misses.size());
        uniq_starts.reserve(misses.size() + 1);
        for (size_t k = 0; k < misses.size(); ++k) {
            if (k == 0 || misses[k].first != misses[k - 1].first) {
                uniq_rids.push_back(misses[k].first);
                uniq_starts.push_back(k);
            }
        }
        uniq_starts.push_back(misses.size());
        n_uniq = static_cast<int64_t>(uniq_rids.size());

        std::vector<uint8_t> tmp(static_cast<size_t>(n_uniq) * rb);
        int nw = std::max(1, std::min(n_threads, static_cast<int>((n_uniq + 3) / 4)));
        std::atomic<bool> io_err{false};

        auto worker = [&](int lo, int hi) {
            for (int u = lo; u < hi; ++u) {
                const off_t off = static_cast<off_t>(uniq_rids[u]) * static_cast<off_t>(rb);
                uint8_t* buf = tmp.data() + static_cast<size_t>(u) * rb;
                size_t got = 0;
                while (got < rb) {
                    ssize_t r = ::pread(fd, buf + got, rb - got, off + static_cast<off_t>(got));
                    if (r <= 0) {
                        io_err.store(true, std::memory_order_relaxed);
                        return;
                    }
                    got += static_cast<size_t>(r);
                }
            }
        };

        if (nw == 1) {
            worker(0, static_cast<int>(n_uniq));
        } else {
            std::vector<std::thread> threads;
            threads.reserve(static_cast<size_t>(nw));
            const int chunk = (static_cast<int>(n_uniq) + nw - 1) / nw;
            for (int w = 0; w < nw; ++w) {
                int lo = w * chunk;
                int hi = std::min(static_cast<int>(n_uniq), lo + chunk);
                if (lo < hi) threads.emplace_back(worker, lo, hi);
            }
            for (auto& th : threads) th.join();
        }
        if (io_err.load(std::memory_order_relaxed)) {
            throw std::runtime_error("v50_engram_lookup_and_pread: short or failed pread");
        }

        // Scatter into out_u8 + update 2-way set-associative cache
        for (int64_t u = 0; u < n_uniq; ++u) {
            const uint8_t* src = tmp.data() + static_cast<size_t>(u) * rb;
            const size_t k0 = uniq_starts[static_cast<size_t>(u)];
            const size_t k1 = uniq_starts[static_cast<size_t>(u + 1)];
            for (size_t k = k0; k < k1; ++k) {
                std::memcpy(dst + static_cast<size_t>(misses[k].second) * rb, src, rb);
            }
            if (n_sets > 0) {
                const int64_t rid = uniq_rids[static_cast<size_t>(u)];
                const uint64_t h = (static_cast<uint64_t>(rid) * 11400714819323198485ULL) >> 16;
                const int64_t s = static_cast<int64_t>(h % static_cast<uint64_t>(n_sets));
                const int64_t t_off = s * 2;
                int way;
                if (tags[t_off] == -1) {
                    way = 0;
                    victim[s] = 1;
                } else if (tags[t_off + 1] == -1) {
                    way = 1;
                    victim[s] = 0;
                } else {
                    way = static_cast<int>(victim[s]);
                    victim[s] = static_cast<uint8_t>(way ^ 1);
                }
                tags[t_off + way] = rid;
                std::memcpy(cache + static_cast<size_t>(t_off + way) * rb, src, rb);
            }
        }
    }
    return n_uniq;
}
"""


def assemble_cuda_source() -> str:
    """Assemble the complete CUDA translation unit from modular kernel sources."""
    return "\n".join(
        (
            PTX_PRIMITIVES_SRC,
            SYMVQ_LEGACY_SRC,
            TRELLIS_V2_OPS_SRC,
            TRELLIS_V3_SRC,
            DENSE_W8A16_SRC,
            MXFP8_GEMV_SRC,
            QSA_PREFILL_SRC,
            LMHEAD_2STAGE_SRC,
        )
    )


def resolve_cuda_arch(cc: tuple[int, int] | None = None) -> str:
    """Resolve the NVCC ``-arch=`` target string (SM80..SM121a) from env or CUDA capability."""
    arch = (os.environ.get("LEX4_CUDA_ARCH") or os.environ.get("LEXICON_CUDA_ARCH") or "").strip()
    if arch:
        return arch
    if cc is None:
        import torch

        maj, mn = torch.cuda.get_device_capability()
    else:
        maj, mn = cc
    # Hopper (9.0) and Blackwell (10.0, 12.0, 12.1) enable arch-accelerated instructions via 'a'.
    return f"sm_{maj}{mn}a" if maj >= 9 else f"sm_{maj}{mn}"


def get_cuda_compile_defines(arch: str) -> list[str]:
    """Return physics-derived compile-time ``-D`` flags for the target CUDA architecture."""
    # Keep GB10/SM12x/SM90/SM100/SM89/SM80 at min_blocks=2 (256 threads x 2 = 512 threads/SM,
    # optimal zero-spill occupancy on both 101 KB and 228 KB SMEM GPUs).
    del arch
    v45_min_blocks = int(os.environ.get("LEX4_V45_MIN_BLOCKS", "2"))
    return [f"-DLEX4_V45_MIN_BLOCKS={v45_min_blocks}"]


@functools.lru_cache(maxsize=4)
def build_lex4_cuda_ext(arch_override: str = ""):
    """JIT-compile (or load from per-arch cache) the portable SM80..SM121a Lex4 CUDA extension."""
    from torch.utils.cpp_extension import load_inline

    arch = arch_override.strip() or resolve_cuda_arch()
    base_dir = (
        os.environ.get("LEX4_EXT_CACHE")
        or os.environ.get("LEXICON_V4_EXT_CACHE")
        or os.environ.get("TORCH_EXTENSIONS_DIR")
        or "/tmp/lex4_ext"
    )
    safe_arch = arch.replace("-", "_")
    build_dir = os.path.join(base_dir, f"{KERNEL_ABI_VERSION}_{safe_arch}")
    os.makedirs(build_dir, exist_ok=True)
    defines = get_cuda_compile_defines(arch)
    return load_inline(
        name=f"lexicon_v4_cuda_{KERNEL_ABI_VERSION}_{safe_arch}",
        cpp_sources=[CPP_DECLARATIONS, ENGRAM_HOST_CPP_SRC],
        cuda_sources=[assemble_cuda_source()],
        functions=list(EXPORTED_FUNCTIONS),
        extra_cflags=["-O3", "-pthread"],
        extra_cuda_cflags=["-O3", f"-arch={arch}", "--use_fast_math", "-lineinfo", *defines],
        build_directory=build_dir,
        verbose=False,
    )


__all__ = [
    "CPP_DECLARATIONS",
    "EXPORTED_FUNCTIONS",
    "KERNEL_ABI_VERSION",
    "assemble_cuda_source",
    "build_lex4_cuda_ext",
    "get_cuda_compile_defines",
    "resolve_cuda_arch",
]
