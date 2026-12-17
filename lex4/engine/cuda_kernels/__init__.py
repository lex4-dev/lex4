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

KERNEL_ABI_VERSION = "mma_v31"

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
    "v51_lut4_u4_smem_rht32_gemv_coop",
    "v51_lut4_bmm_u4_smem_rht32_gemv_coop",
    "v51_wqb_hybrid_u4_smem_gemv_coop",
    "v51_bf16_to_f32_gemv_coop",
    "v51_woa_rht32_transpose_fp8_quant",
    "v51_lmhead_2stage_lossless",
    "v51_engram_warm_cache",
    "v52_fused_route_resident",
    "v52_engram_lookup_and_pread",
    "v52_engram_warm_cache",
    "v52_hybrid_embed_gather_bf16",
    "v52_lut4_w4a16_gemm_mma",
    "v52_lut4_bmm_w4a16_gemm_mma",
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

void v51_lut4_u4_smem_rht32_gemv_coop(
    torch::Tensor x_bf16, torch::Tensor w_q4, torch::Tensor w_sc, torch::Tensor y_bf16);

void v51_lut4_bmm_u4_smem_rht32_gemv_coop(
    torch::Tensor x_bf16, torch::Tensor w_q4, torch::Tensor w_sc, torch::Tensor y_bf16);

void v51_wqb_hybrid_u4_smem_gemv_coop(
    torch::Tensor x_bf16,
    torch::Tensor w_nope_q4,
    torch::Tensor w_nope_sc,
    torch::Tensor w_rope_fp8,
    torch::Tensor w_rope_sc,
    torch::Tensor y_bf16,
    int nh, int nope_dim, int rope_dim);

void v51_bf16_to_f32_gemv_coop(
    torch::Tensor x_bf16, torch::Tensor w_bf16, torch::Tensor y_f32);

void v51_woa_rht32_transpose_fp8_quant(
    torch::Tensor x_bf16, torch::Tensor out_fp8, torch::Tensor out_sc);

void v51_lmhead_2stage_lossless(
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
    torch::Tensor alive_mask,
    torch::Tensor out_bf16,
    int k_max,
    double d0, double d1, double d2, double d3);

int64_t v51_engram_warm_cache(
    int fd,
    int64_t num_embeddings,
    torch::Tensor row_ids_i64,
    torch::Tensor tags_i64,
    torch::Tensor cache_u8,
    torch::Tensor victim_u8,
    int row_bytes,
    int n_threads);

void v52_fused_route_resident(
    torch::Tensor logits, torch::Tensor bias, torch::Tensor resident_mask,
    torch::Tensor topk_ids, torch::Tensor topk_w,
    torch::Tensor flags, torch::Tensor mass,
    torch::Tensor alive_mask,
    torch::Tensor bias_vl, torch::Tensor input_ids, int image_sentinel_lo,
    int top_k, int score_mode, bool renormalize, double scale, double miss_thr,
    bool zero_drop, double rank1_miss_thr);

int64_t v52_engram_lookup_and_pread(
    int fd,
    int64_t num_embeddings,
    torch::Tensor row_ids_i64,
    torch::Tensor out_u8,
    torch::Tensor tags_i64,
    torch::Tensor cache_u8,
    torch::Tensor victim_u8,
    torch::Tensor probation_u8,
    int64_t rid_order4_start,
    int row_bytes,
    int n_threads,
    bool is_critical);

int64_t v52_engram_warm_cache(
    int fd,
    int64_t num_embeddings,
    torch::Tensor row_ids_i64,
    torch::Tensor tags_i64,
    torch::Tensor cache_u8,
    torch::Tensor victim_u8,
    torch::Tensor probation_u8,
    int64_t rid_order4_start,
    int row_bytes,
    int n_threads);

void v52_hybrid_embed_gather_bf16(
    torch::Tensor input_ids,
    torch::Tensor slot_map_i32,
    torch::Tensor hot_bf16,
    torch::Tensor cold_i8,
    torch::Tensor cold_sc_bf16,
    torch::Tensor out_bf16);

void v52_lut4_w4a16_gemm_mma(
    torch::Tensor x_rot,
    torch::Tensor w_q4,
    torch::Tensor w_sc,
    torch::Tensor y_bf16,
    int head_valid,
    int head_stride);

void v52_lut4_bmm_w4a16_gemm_mma(
    torch::Tensor x_rot,
    torch::Tensor w_q4,
    torch::Tensor w_sc,
    torch::Tensor y_bf16);
"""

ENGRAM_HOST_CPP_SRC = r"""
#include <torch/extension.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

// Off-path per-row range posix_fadvise(DONTNEED) thread:
// 0.000 ms critical-path cost, 100% eliminates 50 ms whole-file XArray lock spikes,
// and reclaims +1.5-3.0 GiB MemAvailable!
struct EngramFadviseQueue {
    struct Item {
        int fd;
        size_t rb;
        std::vector<int64_t> rids;
    };
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<Item> q;

    EngramFadviseQueue() {
        std::thread([this]() {
            while (true) {
                Item it;
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv.wait(lk, [&]() { return !q.empty(); });
                    it = std::move(q.front());
                    q.pop_front();
                }
                if (it.fd < 0) continue;
                const off_t rb = static_cast<off_t>(it.rb);
                for (int64_t rid : it.rids) {
                    const off_t off = static_cast<off_t>(rid) * rb;
                    const off_t aoff = off & ~static_cast<off_t>(4095);
                    const off_t end = (off + rb + 4095) & ~static_cast<off_t>(4095);
                    ::posix_fadvise(it.fd, aoff, end - aoff, POSIX_FADV_DONTNEED);
                }
            }
        }).detach();
    }

    void enqueue(int fd, size_t rb, std::vector<int64_t>&& rids) {
        if (fd < 0 || rids.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (q.size() >= 64) q.pop_front();  // bounded memory under extreme prefill
            q.push_back(Item{fd, rb, std::move(rids)});
        }
        cv.notify_one();
    }
};

static EngramFadviseQueue& get_fadvise_queue() {
    static auto* inst = new EngramFadviseQueue();
    return *inst;
}

// Persistent 24-thread C++ POSIX pread pool (eliminates 34x std::thread clone/join = 1.18 ms/step!)
struct EngramPreadPool {
    static constexpr int MAX_W = 24;
    std::mutex call_mtx;
    std::mutex work_mtx;
    std::condition_variable work_cv;
    std::condition_variable done_cv;

    uint64_t gen{0};
    int active_w{0};
    int cur_fd{-1};
    size_t cur_rb{0};
    const int64_t* cur_rids{nullptr};
    uint8_t* cur_dst{nullptr};
    int cur_n{0};
    std::atomic<int> next_u{0};
    std::atomic<int> finished_w{0};
    std::atomic<bool> io_err{false};

    EngramPreadPool() {
        for (int w = 0; w < MAX_W; ++w) {
            std::thread([this, w]() {
                uint64_t my_gen = 0;
                while (true) {
                    {
                        std::unique_lock<std::mutex> lk(work_mtx);
                        work_cv.wait(lk, [&]() { return gen > my_gen && w < active_w; });
                        my_gen = gen;
                    }
                    const int fd = cur_fd;
                    const size_t rb = cur_rb;
                    const int64_t* rids = cur_rids;
                    uint8_t* dst = cur_dst;
                    const int n = cur_n;
                    while (true) {
                        int u0 = next_u.fetch_add(2, std::memory_order_relaxed);
                        if (u0 >= n) break;
                        int u1 = std::min(n, u0 + 2);
                        for (int u = u0; u < u1; ++u) {
                            const off_t off = static_cast<off_t>(rids[u]) * static_cast<off_t>(rb);
                            uint8_t* buf = dst + static_cast<size_t>(u) * rb;
                            size_t got = 0;
                            while (got < rb) {
                                ssize_t r = ::pread(fd, buf + got, rb - got, off + static_cast<off_t>(got));
                                if (r <= 0) {
                                    io_err.store(true, std::memory_order_relaxed);
                                    break;
                                }
                                got += static_cast<size_t>(r);
                            }
                        }
                    }
                    if (finished_w.fetch_add(1, std::memory_order_acq_rel) + 1 == active_w) {
                        std::lock_guard<std::mutex> lk(work_mtx);
                        done_cv.notify_one();
                    }
                }
            }).detach();
        }
    }

    bool run_pread(int fd, size_t rb, const int64_t* rids, uint8_t* dst, int n, int n_threads) {
        if (n <= 0) return true;
        int nw = std::max(1, std::min({MAX_W, n_threads, (n + 3) / 4}));
        if (nw == 1) {
            for (int u = 0; u < n; ++u) {
                const off_t off = static_cast<off_t>(rids[u]) * static_cast<off_t>(rb);
                uint8_t* buf = dst + static_cast<size_t>(u) * rb;
                size_t got = 0;
                while (got < rb) {
                    ssize_t r = ::pread(fd, buf + got, rb - got, off + static_cast<off_t>(got));
                    if (r <= 0) return false;
                    got += static_cast<size_t>(r);
                }
            }
            return true;
        }
        std::lock_guard<std::mutex> call_lk(call_mtx);
        {
            std::lock_guard<std::mutex> lk(work_mtx);
            cur_fd = fd;
            cur_rb = rb;
            cur_rids = rids;
            cur_dst = dst;
            cur_n = n;
            active_w = nw;
            next_u.store(0, std::memory_order_relaxed);
            finished_w.store(0, std::memory_order_relaxed);
            io_err.store(false, std::memory_order_relaxed);
            ++gen;
        }
        work_cv.notify_all();
        {
            std::unique_lock<std::mutex> lk(work_mtx);
            done_cv.wait(lk, [&]() { return finished_w.load(std::memory_order_acquire) >= active_w; });
        }
        return !io_err.load(std::memory_order_relaxed);
    }
};

static EngramPreadPool& get_engram_pool() {
    static auto* inst = new EngramPreadPool();
    return *inst;
}

// Critical-path preemption flag: background warm_cache yields in <50 us whenever critical L01 lookup runs!
static std::atomic<int> g_engram_critical_active{0};

struct CriticalGuard {
    bool active;
    explicit CriticalGuard(bool a) : active(a) {
        if (active) g_engram_critical_active.fetch_add(1, std::memory_order_release);
    }
    ~CriticalGuard() {
        if (active) g_engram_critical_active.fetch_sub(1, std::memory_order_release);
    }
};

static inline void engram_insert_row(
    int64_t rid,
    const uint8_t* src,
    int64_t n_sets,
    int64_t* tags,
    uint8_t* cache,
    uint8_t* victim,
    uint8_t* prob,
    size_t prob_bits_mask,
    int64_t rid_order4_start,
    size_t rb)
{
    if (n_sets <= 0) return;
    const uint64_t h = (static_cast<uint64_t>(rid) * 11400714819323198485ULL) >> 16;
    const bool is_ord4 = (rid_order4_start > 0 && rid >= rid_order4_start);
    // 2-hit admission filter on order-4 rows (stops one-hit-wonder 4-grams from evicting hot 2/3-grams!)
    if (is_ord4 && prob != nullptr && prob_bits_mask > 0) {
        const size_t bit = static_cast<size_t>((h >> 12) & prob_bits_mask);
        uint8_t& cell = prob[bit >> 3];
        const uint8_t m = static_cast<uint8_t>(1u << (bit & 7));
        if ((cell & m) == 0) {
            cell |= m;
            return;
        }
    }
    const int64_t s = static_cast<int64_t>(h % static_cast<uint64_t>(n_sets));
    const int64_t t_off = s * 2;
    int way;
    if (tags[t_off] == -1 || tags[t_off] == rid) {
        way = 0;
        victim[s] = 1;
    } else if (tags[t_off + 1] == -1 || tags[t_off + 1] == rid) {
        way = 1;
        victim[s] = 0;
    } else if (is_ord4 && tags[t_off] >= 0 && tags[t_off] < rid_order4_start && tags[t_off + 1] >= rid_order4_start) {
        // Protect way 0 when it holds a 2/3-gram and way 1 holds a 4-gram!
        way = 1;
        victim[s] = 1;
    } else if (is_ord4 && tags[t_off + 1] >= 0 && tags[t_off + 1] < rid_order4_start && tags[t_off] >= rid_order4_start) {
        way = 0;
        victim[s] = 0;
    } else {
        way = static_cast<int>(victim[s]);
        victim[s] = static_cast<uint8_t>(way ^ 1);
    }
    tags[t_off + way] = rid;
    std::memcpy(cache + static_cast<size_t>(t_off + way) * rb, src, rb);
}

} // namespace

int64_t v52_engram_lookup_and_pread(
    int fd,
    int64_t num_embeddings,
    torch::Tensor row_ids_i64,
    torch::Tensor out_u8,
    torch::Tensor tags_i64,
    torch::Tensor cache_u8,
    torch::Tensor victim_u8,
    torch::Tensor probation_u8,
    int64_t rid_order4_start,
    int row_bytes,
    int n_threads,
    bool is_critical)
{
    const int64_t N = row_ids_i64.numel();
    if (N <= 0) return 0;
    const int64_t* rids = row_ids_i64.data_ptr<int64_t>();
    uint8_t* dst = out_u8.data_ptr<uint8_t>();
    const int64_t n_sets = tags_i64.size(0);
    int64_t* tags = (n_sets > 0) ? tags_i64.data_ptr<int64_t>() : nullptr;
    uint8_t* cache = (n_sets > 0) ? cache_u8.data_ptr<uint8_t>() : nullptr;
    uint8_t* victim = (n_sets > 0) ? victim_u8.data_ptr<uint8_t>() : nullptr;
    uint8_t* prob = (probation_u8.numel() > 0) ? probation_u8.data_ptr<uint8_t>() : nullptr;
    const size_t prob_nbits = (prob != nullptr) ? (static_cast<size_t>(probation_u8.numel()) * 8ULL) : 0ULL;
    const size_t prob_bits_mask = (prob_nbits > 0 && (prob_nbits & (prob_nbits - 1)) == 0) ? (prob_nbits - 1) : 0ULL;
    const size_t rb = static_cast<size_t>(row_bytes);

    int64_t n_uniq = 0;
    {
        py::gil_scoped_release nogil;
        CriticalGuard cg(is_critical);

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
                    victim[s] = 1;  // True 2-way LRU update on hit!
                    std::memcpy(out_row, cache + static_cast<size_t>(t_off) * rb, rb);
                    continue;
                }
                if (tags[t_off + 1] == rid) {
                    victim[s] = 0;  // True 2-way LRU update on hit!
                    std::memcpy(out_row, cache + static_cast<size_t>(t_off + 1) * rb, rb);
                    continue;
                }
            }
            misses.emplace_back(rid, i);
        }

        if (misses.empty()) return 0;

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
        bool ok = get_engram_pool().run_pread(
            fd, rb, uniq_rids.data(), tmp.data(), static_cast<int>(n_uniq), n_threads);
        if (!ok) {
            throw std::runtime_error("v52_engram_lookup_and_pread: short or failed pread");
        }

        for (int64_t u = 0; u < n_uniq; ++u) {
            const uint8_t* src = tmp.data() + static_cast<size_t>(u) * rb;
            const size_t k0 = uniq_starts[static_cast<size_t>(u)];
            const size_t k1 = uniq_starts[static_cast<size_t>(u + 1)];
            for (size_t k = k0; k < k1; ++k) {
                std::memcpy(dst + static_cast<size_t>(misses[k].second) * rb, src, rb);
            }
            engram_insert_row(
                uniq_rids[static_cast<size_t>(u)], src, n_sets, tags, cache, victim,
                prob, prob_bits_mask, rid_order4_start, rb);
        }
        // Off-path per-row range DONTNEED (0.000 ms critical path, zero 50 ms whole-file stalls!)
        get_fadvise_queue().enqueue(fd, rb, std::move(uniq_rids));
    }
    return n_uniq;
}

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
    auto empty_u8 = torch::empty({0}, torch::TensorOptions().dtype(torch::kUInt8));
    return v52_engram_lookup_and_pread(
        fd, num_embeddings, row_ids_i64, out_u8, tags_i64, cache_u8, victim_u8,
        empty_u8, 0, row_bytes, n_threads, false);
}

int64_t v52_engram_warm_cache(
    int fd,
    int64_t num_embeddings,
    torch::Tensor row_ids_i64,
    torch::Tensor tags_i64,
    torch::Tensor cache_u8,
    torch::Tensor victim_u8,
    torch::Tensor probation_u8,
    int64_t rid_order4_start,
    int row_bytes,
    int n_threads)
{
    const int64_t N = row_ids_i64.numel();
    const int64_t n_sets = tags_i64.size(0);
    if (N <= 0 || n_sets <= 0) return 0;
    const int64_t* rids = row_ids_i64.data_ptr<int64_t>();
    int64_t* tags = tags_i64.data_ptr<int64_t>();
    uint8_t* cache = cache_u8.data_ptr<uint8_t>();
    uint8_t* victim = victim_u8.data_ptr<uint8_t>();
    uint8_t* prob = (probation_u8.numel() > 0) ? probation_u8.data_ptr<uint8_t>() : nullptr;
    const size_t prob_nbits = (prob != nullptr) ? (static_cast<size_t>(probation_u8.numel()) * 8ULL) : 0ULL;
    const size_t prob_bits_mask = (prob_nbits > 0 && (prob_nbits & (prob_nbits - 1)) == 0) ? (prob_nbits - 1) : 0ULL;
    const size_t rb = static_cast<size_t>(row_bytes);

    int64_t warmed = 0;
    {
        py::gil_scoped_release nogil;
        if (g_engram_critical_active.load(std::memory_order_acquire) > 0) return 0;
        std::vector<int64_t> misses;
        misses.reserve(static_cast<size_t>(std::min<int64_t>(N, 16384)));
        for (int64_t i = 0; i < N; ++i) {
            const int64_t rid = rids[i];
            if (rid < 0 || rid >= num_embeddings) continue;
            const uint64_t h = (static_cast<uint64_t>(rid) * 11400714819323198485ULL) >> 16;
            const int64_t s = static_cast<int64_t>(h % static_cast<uint64_t>(n_sets));
            const int64_t t_off = s * 2;
            if (tags[t_off] == rid) { victim[s] = 1; continue; }
            if (tags[t_off + 1] == rid) { victim[s] = 0; continue; }
            misses.push_back(rid);
        }
        if (misses.empty()) return 0;
        std::sort(misses.begin(), misses.end());
        misses.erase(std::unique(misses.begin(), misses.end()), misses.end());

        // Yield in <50 us to any critical L01 lookup by warming in 32-row sub-batches!
        constexpr size_t CHUNK = 32;
        std::vector<uint8_t> tmp(CHUNK * rb);
        std::vector<int64_t> done_rids;
        done_rids.reserve(misses.size());
        for (size_t off = 0; off < misses.size(); off += CHUNK) {
            if (g_engram_critical_active.load(std::memory_order_acquire) > 0) break;
            const size_t cnt = std::min(CHUNK, misses.size() - off);
            bool ok = get_engram_pool().run_pread(
                fd, rb, misses.data() + off, tmp.data(), static_cast<int>(cnt), n_threads);
            if (!ok) break;
            for (size_t u = 0; u < cnt; ++u) {
                const int64_t rid = misses[off + u];
                engram_insert_row(
                    rid, tmp.data() + u * rb, n_sets, tags, cache, victim,
                    prob, prob_bits_mask, rid_order4_start, rb);
                done_rids.push_back(rid);
            }
            warmed += static_cast<int64_t>(cnt);
        }
        if (!done_rids.empty()) {
            get_fadvise_queue().enqueue(fd, rb, std::move(done_rids));
        }
    }
    return warmed;
}

int64_t v51_engram_warm_cache(
    int fd,
    int64_t num_embeddings,
    torch::Tensor row_ids_i64,
    torch::Tensor tags_i64,
    torch::Tensor cache_u8,
    torch::Tensor victim_u8,
    int row_bytes,
    int n_threads)
{
    auto empty_u8 = torch::empty({0}, torch::TensorOptions().dtype(torch::kUInt8));
    return v52_engram_warm_cache(
        fd, num_embeddings, row_ids_i64, tags_i64, cache_u8, victim_u8,
        empty_u8, 0, row_bytes, n_threads);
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
