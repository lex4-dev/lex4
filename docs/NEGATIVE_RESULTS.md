# Negative Results & Empirically Falsified Optimizations (`Lex4` on GB10 / SM121a)

Every optimization that ships in `Lex4` is tested against **cold-L2 DRAM bandwidth**, **full 248,320-vocab FP64 KL**, and **end-to-end `SparkModelBench`** (`Quality`, `Decode Gates`, `2-Hop Needles`, `Fidelity`, `Staggered C4`, `Cold Prefill`, and `Concurrency`).

Just as importantly, we document the ideas that looked compelling on paper—or won synthetic microbenchmarks—but **failed under real hardware physics or quality gates**, so engineers don't waste weekends rediscovering the same cliffs.

---

## 1. The Warm-L2 Microbenchmark Trap (`I8_GEMV` vs. `INT8_MM` at `M = 8`)

* **Hypothesis:** On NVIDIA GB10 (`265 GB/s` LPDDR5x, `24 MB` L2), switching dense linear projections from cooperative `v44_w8a16_gemv_coop` (`M <= 8`) to Tensor Core `torch._int_mm` (`M >= 9`, or even down to `M = 5..8`) should accelerate `d = 7` speculative verification (`M = 8`).
* **Why microbenchmarks lied:** Looping a single `[8192, 2048]` INT8 weight matrix (`16 MB`) inside a tight CUDA event loop fits completely inside GB10's `24 MB` L2 cache (`~1.2 TB/s`), making Tensor Core `torch._int_mm` look faster than cooperative GEMV at `M = 8`.
* **Cold-DRAM reality (after flushing 48 MB between iterations & live end-to-end runs):** During a 40-layer Qwen4 decode step, dense weights stream cold from LPDDR5x (`265 GB/s`), and `torch._int_mm` pays 3 kernel launches (row-wise INT8 quant + `int_mm` + `i32_scale_to_bf16`) plus `M`-padding overhead from `8 -> 16`.
* **Measured verdict:** Keeping `LEX4_W8A16_GEMV_MAX_M = 8` (1-launch zero-alloc cooperative GEMV for `1 <= M <= 8`, Tensor Core `int_mm` for `9 <= M <= 64`, and FP8 `_scaled_mm` for `M > 64`) is strictly faster end-to-end on GB10.

---

## 2. `NVFP4` KV Cache (`Cake QSA`) vs. SM121a-Tuned `FP8` QSA

* **Hypothesis:** Enabling FlashInfer's experimental `cake_qsa_nvfp4` KV cache on SM121a (via native `sm_121a` JIT patching) doubles KV capacity and halves attention KV-read bandwidth at long context (`128K–262K`).
* **What actually happened:** Native `sm_121a` JIT compilation succeeded and ran cleanly, doubling KV headroom—**but RigMark `Quality` dropped from `10/12` to `9/12`**, while `FP8` KV already gave `36.08 GiB` / `2.07M` tokens (`6.9×` headroom at `300K` context) on `1× DGX Spark` with zero quality loss.
* **Measured verdict:** Keep `FP8` KV cache + SM121a-tuned `qsa_fp8` as the default; keep the `sm_121a` Cake NVFP4 JIT hook available only for explicit opt-in extreme-context scenarios.

---

## 3. The GB10 `101 KB` Shared-Memory Cliff on `qsa_fp8` Prefill

* **Hypothesis:** Datacenter Blackwell (`B200` / `GB300`, `228 KB` SMEM/SM) defaults for `qsa_fp8` (`bn=64, num_warps=4, stages=5, fused=False`) should work across all Blackwell `sm_100+` / `sm_120+` chips.
* **What actually happened:** Consumer/workstation Blackwell (`GB10` `sm_121a`, `RTX 5090` / `RTX PRO 6000` `sm_120a`) has **`101 KB` SMEM per SM**, not `228 KB`. The `bn=64, stages=5` tile exceeds shared memory or collapses occupancy to 1 CTA/SM.
* **Measured verdict:** `lex4/physics.py` derives `qsa_fp8_prefill_tile` directly from the GPU's physical `smem_per_sm_kb` (`<= 128 KB` → `bn=16, nw=2, stages=3, fused=True`; `> 128 KB` → `bn=64, nw=4, stages=5, fused=False`), eliminating hardcoded chip checks and recovering `~7,088 tok/s` cold prefill at 32K.

---

## 4. `d = 4` vs. `d = 3` Speculative Depth at `C4 / C8` Concurrency

* **Hypothesis:** Increasing DFlash2 draft depth from `d = 3` (`qlen = 4`) to `d = 4` (`qlen = 5`) at `B = 4` and `B = 8` concurrency should amortize MoE weight loads over more drafted tokens per step.
* **Why it failed (active-expert fan-out physics):** At `E = 256, top-8`, expected unique experts per layer follows $E_{\text{active}}(T) = E \cdot \bigl(1 - (1 - k/E)^T\bigr)$:
  - At `B = 4`, moving `d = 3 -> 4` grows `T` from `16 -> 20`, expanding `E_active` from `~102 -> 120` (+18% MoE DRAM bytes/step) while marginal acceptance on the 4th draft token under mixed/prose prompts is far below 18%.
  - At `B = 8`, `T` grows from `32 -> 40` (`~163 -> 184` experts/layer), pushing step latency up faster than accepted tokens/step.
* **Measured verdict:** Optimal GB10 DFlash2 schedule is `[[1, 1, 7], [2, 8, 3], [9, 12, 2], [13, 1024, 1]]`—matching the exact analytical roofline optimum in `lex4/physics.py`.

---

## 5. Aggressive `adapt_gear` Downshift (`down_ratio = 0.20`) on Code Comments

* **Hypothesis:** Dynamically shifting single-stream DFlash2 depth from `d = 7` down to `d = 2` whenever short-window acceptance drops below `20%` should speed up hard prose without hurting code generation.
* **What actually happened:** Multi-line docstrings and comments inside Python/Rust coding prompts briefly dip draft acceptance into the `15–20%` range, triggering premature downshifts from `d = 7 -> 2` right before returning to boilerplate code where `d = 7` accepts `5–6` tokens/step.
* **Measured verdict:** Keep `d = 7` steady at `B = 1` by default on Qwen4 (`159.0` code / `277.4` structured / `91.3` prose tok/s), and keep hysteresis-guarded `adapt_gear` opt-in (`LEX4_ADAPT_GEAR=1`) for prose-heavy deployments.

---

## 6. `__forceinline__` FP8→BF16 Fallback Explosion in NVCC `cicc` (`SM80 / SM86`)

* **Hypothesis:** Adding a clean `__device__ __forceinline__` software FP8→BF16 unpacking helper (`lex4_mma_m16n8k32_fp8_emul`) for Ampere (`sm_80` A100, `sm_86` RTX 3090) lets the exact same `v4` / `v42` / `v44` / `v45` FP8 MMA kernels compile across all 7 architectures (`sm_80..sm_121a`).
* **What actually happened:** Because each cooperative MMA kernel unrolls `8–16×` across `k` and `n` tiles, marking the FP8→BF16 bit-unpacking helper `__forceinline__` caused `cicc` IR size to explode to `5.6 GB` RAM and stall for `> 10 min` per architecture on `sm_80` / `sm_86`.
* **Measured verdict:** Changing a single qualifier to `__device__ __noinline__` (`lex4/engine/cuda_kernels/ptx_primitives.py`) kept register pressure bounded and compiled cleanly across all 7 targets (`sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_100a`, `sm_120a`, `sm_121a`) with `0.0e+00` diff on SM121a (where native `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` PTX is still inlined directly).

---

## 7. Free-Ride Coalesced Top-K on `Qwen4-35B-A3B` (`renorm=1` Failure & Prose KL Cliff)

* **Hypothesis:** Adopting Free-Ride Coalesced Top-K (inspired by [`random-llama/spark-1000gbs-moe`](https://github.com/random-llama/spark-1000gbs-moe), Apache-2.0) via `v46_pack_decode_groups_freeride` — keeping `100%` exact `top-8` on anchor rows (`t % qlen == 0`) and early/DFlash2-tap/final layers while dropping unshared weak tail slots on speculative draft rows (`keep_k=4`) — should cut active unique experts per layer from `~47 -> 29` (`-3.8 ms/step` cold-DRAM measured on Layer 10) without hurting quality.
* **What actually happened (live `SparkModelBench` + exact 248,320-vocab FP64 KL on `1× DGX Spark`):**
  * **Speed win was real and across-the-board (`keep_k=4, renorm=0`, `prot8` `[0,1,19,23,27,31,35,39]`):**
    * Decode: **`176.23` code (`+10.9%`, peak `181.0`)**, **`98.80` prose (`+8.2%`, peak `101.1`)**, **`306.50` structured (`+10.5%`, peak `311.7`)** tok/s (`15/15` basic output gates).
    * Staggered C4: **`18.21 s`** (`17.87 s` median / `17.31 s` best with `prot12`, vs. `18.56 s` baseline).
    * Concurrency: **`172.4–185.5` C2 (`+7–15%`)**, **`275.1–287.4` C4 (`+16–21%`)**, **`411.6` C8 (`436.1` peak)** agg tok/s; **`24/24` 2-hop needles** (`122.0 s`), **`0.91867` Fidelity NLL**.
  * **Renormalizing surviving draft weights (`renorm=1`) catastrophically broke multi-turn reasoning — confirming the orthogonal projection (`a = 1.0`) result:**
    * `keep_k=4, renorm=1, prot12` caused two `>300 s` `TimeoutError`s on RigMark `Quality` (`go-transfer-ledger` `315.9 s`, `statement-redact` `304.1 s`) and raised exact 248,320-vocab FP64 draft KL by **`+53%` on code (`16.61 -> 25.35 mnat`)** and **`+19%` on prose (`56.43 -> 67.22 mnat`)** vs. `renorm=0`.
  * **Why Free-Ride stays opt-in (not default) on `Qwen4-35B-A3B`:**
    * Unlike models with a large deterministic shared expert carrying ~1/3 of MLP output, Qwen4's softmax-renormalized `top-8` MoE puts substantial mass in ranks `4..7` on high-entropy prose. Exact 248,320-vocab FP64 KL on draft positions (`16 × 64` held-out tokens, `qlen = 8`, vs. `Exact k=0` repeat floor `4.32 / 9.48 mnat`):

      | Config | Code Draft KL | Code Top-1 | Prose Draft KL | Prose Top-1 |
      |---|---:|---:|---:|---:|
      | `Exact (k=0)` repeat floor | `4.32 mnat` | `97.54%` | `9.48 mnat` | `95.42%` |
      | `k=6, renorm=0, prot8` (32L) | `11.14 mnat` | `96.32%` | `34.17 mnat` | `91.41%` |
      | `k=5, renorm=0, prot12` (28L) | `12.85 mnat` | `95.42%` | `40.68 mnat` | `91.41%` |
      | `k=4, renorm=0, prot12` (28L) | `16.61 mnat` | `95.65%` | `56.43 mnat` | `89.96%` |
      | `k=4, renorm=0, prot8` (32L) | `18.47 mnat` | `94.98%` | `66.96 mnat` | `89.17%` |
      | `k=4, renorm=1, prot12` (28L) | `25.35 mnat` | `94.75%` | `67.22 mnat` | `88.17%` |

    * Because `Lex4 v3 4.25 bpw` quantization itself adds only `23.40 mnat` prose KL vs. BF16 gold, adding `+47–58 mnat` of prose draft KL is too aggressive for a lossless-quality default.
* **Measured verdict:** Keep `LEX4_FREE_RIDE_KEEP_K=0` (100% exact `top-8`) by default; expose `LEX4_FREE_RIDE_KEEP_K=4` (`LEX4_FREE_RIDE_RENORM=0`, auto-protecting early + DFlash2 tap + final layers) as an opt-in turbo mode (`+10.9%` code / `+16–21%` C4 / `+10.5%` structured).

---

## 8. Layer-15 `IG-DREM` Probe vs. Layer-0 DFlash2 Survival Pruning (100% Lossless)

* **Hypothesis:** Training a Layer-15 bilinear + MLP survival probe (`h15 × embed`, skipping MoE in Layers `15..39` for doomed draft suffixes) or enabling vLLM's `enable_adaptive_verification` should speed up speculative decoding with `0.000000` KL divergence.
* **What actually happened (empirically measured on `1,016` live `d=7` Qwen4 + DFlash2 verify steps, strict 80/20 contiguous zero-leak split):**
  1. **vLLM `enable_adaptive_verification=true` is incompatible with Qwen4:** Fails at engine init with `ValueError: PleShortConvAttentionBackend does not support variable-length device trimming`.
  2. **Layer-15 `IG-DREM` probe adds negligible signal over DFlash2's already-computed candidate walk:**
     * **Layer-0 DFlash2 cumulative probability (`cum_p = cumprod(max softmax(scores))`, zero extra weights, prunes ALL `40/40` MoE layers):** **`0.9478` held-out AUROC** (`0.9378` full) — vs. `0.8012` for autoregressive MTP Layer-15 probes.
     * **Adding the Layer-15 bilinear `h15 × embed` probe (`25/40` layers only):** raised held-out AUROC by only **`+0.0017`** (`0.9432 -> 0.9449`) while forfeiting the first 15/40 MoE layers (`37.5%` of MoE DRAM), dropping held-out roofline gain from `+14.0%` (Layer-0) to `+5.9%` (Layer-15).
  3. **Live end-to-end reality of 100%-lossless Layer-0 `alive_mask` pruning (`lex4/engine/early_exit.py`):**
     * Cold-DRAM microbench confirmed `alive_mask` cuts 40-layer MoE time linearly from `16.70 ms` (`8/8` alive) down to `8.88 ms` (`3/8` alive) and `4.82 ms` (`1/8` alive), and live prose step time dropped `-6.2 ms/step` (`29.2 ms -> 23.0 ms`), lifting **100%-lossless `C2` by `+5.3–7.2%` (`161.2 -> 172.8`) and `C4` by `+2.6–9.0%` (`237.0 -> 258.3`)**.
     * **Why it stays opt-in (`LEX4_EARLY_EXIT_TAU=0` default):** On single-stream `prose`, `adapt_gear` shrinks the entire graph from `qlen=8 -> qlen=3` (saving GDN, QSA, HC, shared-expert, and `lm_head` compute that MoE-only `alive_mask` cannot skip: `18.5 ms` vs. `23.0 ms`), while on `structured` (`7.7/8` accepted) and `C8` (`T=32`, `163/256` experts saturated) capping any draft loses `-2.5%` to `-4.5%` acceptance for minimal unique-expert reduction.
* **Measured verdict:** Do **not** ship a trained Layer-15 probe for DFlash2; keep 100%-lossless Layer-0 DFlash2 survival pruning (`LEX4_EARLY_EXIT_TAU=0.12..0.25`, `LEX4_EARLY_EXIT_MAX_T=16`) opt-in for `C2/C4` lossless concurrency workloads or fixed-depth serving without `adapt_gear`.

---

## 9. Test-Time Expert Expansion (`k = 8 -> k = 16`) with Eq. 4 Norm Scaling (`arXiv:2612.13386`)

* **Hypothesis:** Inverting Ebing & Glavaš's Eq. 4 token-$\alpha$ norm correction (*Watch Your Norms*, EMNLP 2026, [`arXiv:2612.13386`](https://arxiv.org/abs/2612.13386)) to expand active experts on `Qwen4-35B-A3B` from stock `k = 8` to `k = 16` across all 40 MoE layers ($\tilde{w}_i = p_i / S_8$ for $i \in \text{top-}16$, keeping `top-8` un-diluted and adding ranks `9..16`) should improve reasoning accuracy while cutting chain-of-thought verbosity enough to reduce wall time.
* **What actually happened (matched A/B on `1× DGX Spark`, `Qwen4-35B-A3B-LEX4-v3` + DFlash2):**

  | Lane / Metric | Stock `k = 8` (`official_v3`) | `k = 16` Eq. 4 (`40/40` layers) | Delta |
  |---|---:|---:|---:|
  | **Fidelity NLL (`55,671` tokens, real text)** | **`0.91888`** (`1.3187` / `0.6113`) | `0.92881` (`1.3340` / `0.6172`) | **`+0.00993` NLL worse** (`+1.0%` PPL) |
  | **Decode Output Gates** | **`15 / 15`** | `14 / 15` *(prose `4/5`)* | Failed prose gate |
  | **Decode (`B=1`, Code / Prose / Struct)** | **`159.0 / 91.3 / 277.4`** tok/s | `116.3 / 70.8 / 209.6` tok/s | **`-26.9% / -22.5% / -24.5%`** |
  | **Staggered C4 Wall Time** | **`18.56 s`** | `23.44 s` | **`+26.3%` slower** |
  | **Concurrency (`C1 / C2 / C4 / C8` agg)** | **`126.9 / 161.2 / 237.0 / 406.1`** | `70.4 / 124.0 / 185.3 / 288.1` | **`-44.5% / -23.1% / -21.8% / -29.1%`** |
  | **RigMark Quality (`--effort low`)** | **`10 / 12`** (`214.4 s`, `13,143` tok) | `9 / 12` (`218.4 s`, `11,969` tok) | `-1` pass, `+1.9%` wall (`-8.9%` tok) |
  | **RigMark Quality (`--effort default`, full thinking)** | `9 / 12` (`293.9 s`, `20,358` tok) | `9 / 12` (`261.6 s`, `15,687` tok) | **`-22.9%` tok, `-11.0%` wall**, worse sub-checks |

* **Why the token reduction happened — and why we did NOT ship it:**
  1. **The CoT shortening at unconstrained thinking is real:** At `--effort default`, `k = 16` Eq. 4 cut output tokens by `-22.9%` (`20,358 -> 15,687`) and end-to-end wall time by `-11.0%` (`293.9 s -> 261.6 s`, e.g., `go-worker-pool` dropped `93.3 s / 4,624 tok -> 62.6 s / 2,631 tok`), explaining why high-effort evals sensitive to CoT timeouts can show apparent gains at `B = 32` on datacenter GPUs.
  2. **It degraded accuracy and raw language modeling:** Held-out text NLL worsened across both short and 32K contexts (`0.91888 -> 0.92881`), prose basic gates dropped `5/5 -> 4/5`, and even at `--effort default` `k = 16` regressed strict sub-checks that stock `k = 8` passed (`go-transfer-ledger`: `acceptance: True -> False`; `security-boundary`: `json_fields: True -> False`).
  3. **Severe GB10 throughput hit:** On a `265 GB/s` single-Spark deployment, `k = 16` compounds wider unique-expert fan-out with lower DFlash2 acceptance (trained on stock `k = 8`), costing `-22%` to `-45%` tok/s. Stock `k = 8` at `--effort low` (`10/12`, `214.4 s`, `13,143` tokens, `0.91888` NLL) strictly dominated `k = 16` at `--effort default` on every axis.
* **Measured verdict:** Do **not** ship `k = 16` expansion in `Lex4`; keep exact stock `k = 8` routing.

---

## 10. DeepSeek-V4.1-Flash-1214 (`763B` on 1× GB10) `v50.2` Kernel & Spec-Decode Dead Ends

During the `v50.2` (`mma_v29`) wall-clock campaign on `DeepSeek-V4.1-Flash-1214` (763B MoE + 202 GB NVMe Engram + DSpark drafter on a single 128 GB DGX Spark), every candidate optimization was gated on real GB10 silicon and strict zero-loss parity (`Pillar 1 NLL <= 1.92`, `Engram 5/5`, `Dual-Needle 2/2`, `Vision OK`, `Tool Calls 2/2`). Seven plausible optimizations were empirically falsified and kept off:

| # | Rejected Idea | Empirical GB10 Measurement | Why It Lost |
|---|---|---|---|
| **10a** | **SMEM `float2 smem_lut2[256]` + per-CTA RHT-32 in LUT4 GEMV** | **`2.6×` slower** (`0.102 -> 0.272 ms` at `M=5`) | Random nibble pairs cause 8-way SMEM bank conflicts and `80×` redundant RHT-32 transforms. Zero-SMEM 1-cycle `__shfl_sync` + standalone 2 µs `v50_rht32_bf16` wins decisively. |
| **10b** | **128-bit `uint4` weight loads with `4×`-strided `x_u4` reads (`M=5..12`)** | **`1.4–1.9×` slower** (`wo_b M=5: 0.104 -> 0.154 ms`, `wo_a M=12: 0.168 -> 0.321 ms`) | Giving each lane 1 full RHT-32 block (`uint4`) forced adjacent lanes to read `x_u4` at 64B stride (`4×` L1 tag/sector replays across `m=0..M-1`). Coalesced stride-1 `uint32` weights + stride-1 `uint4` activations with `<6>/<10>/<12>` templates hit `228–230 GB/s` hot and single-pass DRAM at `BS=2`. |
| **10c** | **`v51_trellis_v3_fp8_mma_256` (`BM=256`, 512 threads) prefill kernel** | **`5%` slower** (`2.07 vs 1.96 ms`) + `3×` nvcc compile time | Halving SM occupancy (`2 -> 1 CTA/SM`) outweighed halving weight reads on `mlen=172` experts. Keeping `v45 BM=128` (`2 CTAs/SM`) with zero-divergence empty-warp skip (`if (r_base < mlen)`) beat it cleanly. |
| **10d** | **Custom `v51_bf16_to_f32_gemv_coop` on `GateLinear` / `Compressor`** | **`1.67×` slower** (`0.025 vs 0.015 ms`) | cuBLASLt BF16 Tensor Cores (`torch.mm(..., out_dtype=torch.float32)`) already sustain `250–330 GB/s` on `[384, 5120]` / `[1024, 5120]` and beat CUDA-core GEMV; kept opt-in (`LEX4_V51_GATE_F32=0`). |
| **10e** | **Lowering `LUT4_FP8_MIN_M` from `128 -> 21` (short prompts)** | **`+0.19` worse Pillar 1 NLL** (`1.904 -> 2.094`) | Per-row FP8 `_scaled_mm` collapses 256 group-32 LUT4 scales into 1 scale per `K=8192` row; short prompts (`M=21..127`) need exact BF16 cuBLAS (`LUT4_FP8_MIN_M=128`), reserving FP8 `_scaled_mm` for long prefills (`M>=128`, `2,291–2,335 tok/s`). |
| **10f** | **`REJECTION_METHOD=block` on one-hot DSpark drafts** | **`+5–7 ms/step` slower** on `T=0.6` prose (`81.3 vs 74.1 ms/step`) | DSpark's `FusedMarkovSampler` produces one-hot drafts (`has_draft_logits=False`), so block verification pays `_compute_cumulative_log_p_kernel` overhead without full draft distributions to raise acceptance. Standard rejection sampling is strictly faster. |
| **10g** | **`EARLY_EXIT_MARGINAL=1` (`c_row=8.7`) at `BS=2` & `SM100` 1D varlen indexer** | **`BS=2` acceptance dropped `2.54 -> 1.83`** (`36.9 -> 30.2 tok/s`); varlen asserts `context_lens.dim()==2` on SM121a | Overestimated per-row cost over-pruned `p1/p2` of concurrent requests (fixed by keeping standard `tau=0.15` early-exit); DeepGEMM varlen indexer uses SM100-only 1D ABI (`LEX4_SM120_VARLEN_INDEXER=0`), while 2D native MQA (`LEX4_SM120_NATIVE_INDEXER=1`) verified `diff=0.000000` on SM121a. |

* **Measured verdict:** Ship only the GB10-proven zero-loss `v50.2` (`mma_v29`) stack: coalesced stride-1 LUT4 `<6>/<10>/<12>`, `markov_w2` LUT4 (`0.037 ms / 504 GB/s`), 15 large DSpark LUT4 sublayers (`+268 MB` RAM), zero-SMEM `v51_lmhead_2stage_lossless` with `alive_mask`, 1-pass `wo_a` RHT-32+transpose+FP8 quant (`3.3×` faster), persistent 24T C++ Engram pool + range `fadvise`, `SM121CoopMHC(M<=48)`, generation-keyed `38->8TopKCache`, `MLAAliveSkip`, `SM120NativeMQA`, `IndexerDynWidth`, and text-only `ReplayTextSkipTail`.

---

## 11. DeepSeek-V4.1-Flash-1214 (`763B` on 1× GB10) `v51` Max-Squeeze Dead Ends (Waves 0–3)

During the `v51` (`mma_v31`) Max-Squeeze campaign on `DeepSeek-V4.1-Flash-1214` (pushing `W4A16-MMA` Tensor Cores, `3.00 bpw` Trellis-v3 DSpark, `HybridEmbed32K`, `LazyVision`, `128 KiB` Engram-yielding `O_DIRECT` paging, `L39` structural water-filling, `SM121CompactCandMQA`, and native `528B` inline MXFP8 SWA + `288B` QAT `nvfp4_ds_mla` compressed KV), every hypothesis was A/B-gated on GB10 silicon. Nine ideas were falsified, caught, or retired:

| # | Rejected / Caught Idea | Empirical GB10 Measurement | Why It Failed / Was Retired |
|---|---|---|---|
| **11a** | **`MISS_ZERO_DROP=1` (`C2` zero-drop without residual compensation) & `DECODE_RANK1_MISS_THR=0.20`** | **Pillar 1 NLL degraded** on cold/warm balanced prompts vs. resident rerouting; high-mass rank-1 misses caused visible factual slips | Dropping missing experts to zero without magnitude-preserving substitution collapses residual energy on cold bursts, while `rank1_thr=0.20` triggered excessive background NVMe thrash. Reverted defaults to `MISS_ZERO_DROP=0` and `DECODE_RANK1_MISS_THR=0.0`. |
| **11b** | **Uniform `w_L = 0.85` on final layer `L39`** | **`L39` pinned at `0.35` residency (`85.34%` hit rate)** -> `+0.04` worse Pillar 1 NLL (`1.858` vs. `1.815`) | Routing-entropy analysis of `expert_priority.json` showed `L39` has the single flattest top-1 distribution in the entire 40-layer network (`top1 = 1.89%`) with zero downstream damping before `lm_head` and DSpark's `final_aux`. Promoting `L39` to Tier-1 (`w_l = 1.60`) lifted hit rate to `~94.3%` and recovered NLL below baseline (`1.7857`). |
| **11c** | **Oversized `L01` Engram RAM cache (`2,800 MB` vs. `640 MB`)** | **`110.51` vs. `110.50` misses/step** (`< 1.5%` delta across 7,000+ steps) while burning **`2.16 GiB` RAM** | 4-gram tails follow an extremely flat Zipf tail beyond ~500 MB (already protected from 2/3-gram eviction by the 4 MiB 2-hit `ord4` probation filter). Trimming `L01/L14` from `2800/400 MB -> 640/256 MB` freed `+2.3 GiB` physical RAM for `+1.0 GiB` more trunk MoE experts (`BUDGET_GB=81.5`) plus `+1.3 GiB` extra OS headroom (`0` swap). |
| **11d** | **Post-DSpark 1-step `L01` Engram Lookahead (`LEX4_ENGRAM_LOOKAHEAD=1`) under `--async-scheduling`** | **`L01 avg_miss` fell `110.5 -> 64.0`, yet `L01 avg_wait` was unchanged/slower (`3.62 -> 3.67 ms`; BS=2 `4.21 -> 4.40 ms`)** | Under `--async-scheduling`, CPU launches step `t+1` behind GPU step `t`, leaving only `~0.3 ms` between DSpark `propose(t)` and target `engram_hash(t+1)`. The warm thread acquired `store._lock` right as critical `L01` arrived, serializing two half-batches instead of one parallel `QD=24` burst. Chunking background `V4AsyncPager` `O_DIRECT` reads to `128 KiB` with `ENGRAM_L01_ACTIVE` yield instead cut `L01` wait by `>2×` (`7.8–10.6 -> 2.8–3.8 ms`, `max_wait 55.2 -> 18.8 ms`) with zero lock convoy. Kept `LEX4_ENGRAM_LOOKAHEAD=0` by default. |
| **11e** | **`INDEXER_ALIVE_SKIP=1`, `ReplayCGMax=512`, and `CUDAGRAPH_MODE=FULL_AND_PIECEWISE`** | **Slower step latency / broken graph assumptions** on PIECEWISE DeepSeek-V4.1 | Rebuilding `get_paged_mqa_logits_metadata` per step on GPU added overhead exceeding the tiny indexer savings; `FULL_AND_PIECEWISE` is incompatible with `@eager_break_during_capture` DiskEngram hooks. Kept `INDEXER_ALIVE_SKIP=0`, `REPLAY_CAPTURE_SIZES=0`, `CUDAGRAPH_MODE=PIECEWISE`. |
| **11f** | **Un-gated `SWA_ALIVE_SKIP=1` on shared `DeepseekV4FlashInferSM120Attention`** | **BS=2 crashed `32.38 -> 21.84 tok/s` (`-32.6%`)**, acceptance dropped `2.39 -> 1.57 tok/step` | DSpark shares `DeepseekV4FlashInferSM120Attention` (`swa_only=True`) with the target model, so leaving target's `alive_mask_buf` active zeroed DSpark's own SWA attention on draft positions `2..5`. Gating `SWA_ALIVE_SKIP` strictly on `_EE_STATE["in_target_graph"]` + resetting `alive_mask_buf[:64].fill_(1)` at DSpark `propose` entry immediately recovered BS=2 (`33.16 tok/s`, `2.37 tok/step`). |
| **11g** | **`EARLY_EXIT_TAU=0.15` under `REJECTION_METHOD=block` (and `TAU=0.05` vs `0.08`)** | **`TAU=0.15` clipped valid block-verified drafts**; `TAU=0.05` added `+3.4–4.8 ms/step` on prose (`23.74` vs `25.81 tok/s`) | Under `block` verification, early-exit `TAU=0.08` sits at the exact Pareto knee (`25.81 tok/s` prose, `33.16 tok/s` BS=2, `45.23 tok/s` code, `128.8 ms/step` at BS=2). |
| **11h** | **FlashInfer `backend="cake"` on vLLM's inline V4.1 KV cache** | **ABI mismatch (decode-only footer-scale pages)** | FlashInfer's SM120 `cake` backend expects segregated page-footer scales and does not serve prefill, whereas `SparseMLASm120Wrapper(..., kv_scale_format="ue8m0_g32_inline", extra_kv_fp4=True, backend="sparse")` serves both decode and prefill natively on vLLM's `528B` MXFP8 SWA + `288B` V41_FP4 compressed records. |
| **11i** | **Un-remapped logical indices on `BLHNC` inline `528B/288B` KV caches** | **Silent `cos = 0.0` on block `>= 1` (`Cold NLL = 14.35`, gibberish)** | `DeepseekV4IndexerBackend` forces `BLHNC` (`[B, L, H, N, C]`), where each layer's `stride(0) = num_layers * page_size * record_bytes`, while FlashInfer's `ue8m0_g32_inline` addresses records as flat `row * pitch` (`row = page * (stride0 // stride1) + slot`). Remapping logical `page * ps + slot` -> physical `row` (with per-step `swa_metadata` prefill caching) restored `cos = 0.9998` (`528B`) / `cos = 0.9967` (`288B`), unlocked **`820,684` KV tokens (`6.26×` 131K concurrency in `2.0 GiB`)**, and achieved our lowest-ever Pillar 1 NLL (**`1.7857`**). |

* **Measured `v51` verdict:** Ship the unified GB10-verified `v51` (`mma_v31`) stack: `v52_lut4_w4a16_gemm_mma` + grouped BMM (`M=9..192`, `1.49×–5.78×` over GEMV/BF16), `3.00 bpw` Trellis-v3 DSpark (`+2.55 GB` RAM), `HybridEmbed32K` (`+478 MB` RAM), `LazyVisionNVMe` (`+970.5 MB` idle RAM, `~0.6s` NVMe reload), `640/256 MB` DiskEngram (`+2.3 GiB` RAM) + `128 KiB` `O_DIRECT` `ENGRAM_L01_ACTIVE` yield, `L39` Tier-1 (`w_l=1.60`) water-filling (`BUDGET_GB=81.5`), target-gated `SWA_ALIVE_SKIP=1` + `TAU=0.08`, `SM121CompactCandMQA`, prefix-locked (`75`) soft-`\n` thinking budgets, and `SM121V41InlineKV(528B+288B)` QAT `nvfp4_ds_mla` KV (`820,684` tokens = `6.26×` 131K concurrency, `0` swap).

---

## 12. DeepSeek-V4.1-Flash Post-`v51` Breakthrough Campaign (`v52–v54`) — Falsifications vs. Shipped Wins

Every post-`v51` proposal was audited against real DeepSeek-V4.1 weights and A/B-gated live on 1× DGX Spark (`SM121a`, `BUDGET_GB=81.5`).

* **`NR-12a` — Shared-Basis + Delta-Trellis Cross-Expert Compression:**
  * *Hypothesis:* Routed experts in the same layer share a low-rank mean/PCA subspace so storing `W_e = B + ΔW_e` compresses `.lex4` below `2.5 bpw`.
  * *Empirical Falsification:* Probing 60 real DeepSeek-V4.1 experts across early/mid/late layers showed pairwise inter-expert cosine similarity **`cos = +0.0001`** (virtually orthogonal!). Subtracting a shared basis added `+0.28..+0.68 bpw` net overhead with zero SNR gain. **Killed before coding.**
* **`NR-12b` — Progressive Bit-Plane `.lex4` Packing:**
  * *Hypothesis:* Split each `.lex4` expert into a `2.0 bpw` resident base plane + `1.0 bpw` NVMe refinement plane.
  * *Empirical Falsification:* `trellis_l14_v3` uses an LCG hash state machine whose bit-stream is non-nested across tiers; naively truncating or layering bit-planes caused **`3.65×` MSE blowup** on `L21–L35`. **Killed before coding.**
* **`NR-12c` — 2-Branch `T=12` Speculative Tree Verification:**
  * *Hypothesis:* Verify a 2-branch draft tree (`T=12` tokens) to raise accepted tokens/step on `T=1.0` thinking.
  * *Empirical Falsification:* On a 384-expert MoE (`top_k=6`), doubling decode rows from `T=6 -> T=12` increases unique active experts/layer by **`+67%`**, making GB10 DRAM-bound MoE time **`-24.7%` slower** net of extra accepted tokens. **Killed before coding.**
* **`NR-12d` — `F1` Elastic `PIECEWISE` Width: `stale` (1-Step-Delayed Ring) vs. `fresh` Sync:**
  * *Hypothesis:* Avoiding any CPU↔GPU wait on `DSpark`'s `confidence_head` via a 2-slot 1-step-stale ring (`LEX4_F1_SYNC_MODE=stale`, `0.000 ms` sync) would beat `fresh` (`ev.synchronize()` on a 128 B pinned copy).
  * *Empirical Falsification:* On GB10's unified LPDDR5X, `fresh` sync took only **`0.027–0.032 ms` (30 µs!)** and beat `stale` on every single benchmark (`30.77` vs `27.77 tok/s` BS=1 Think, `47.18` vs `44.13` Code, `59.7` vs `55.2` 25K needle) because `stale` mis-sized every boilerplate↔pivot entropy flip. **Shipped `fresh` as default** (`+7.5%` BS=1 Think, `+21.5%` BS=2 Think `40.1 tok/s`, `+14.9%` Prose, `+7.5%` Code, `0.0000` KL).
* **`NR-12e` — Small-Corpus (`63`-Doc / `98K`-Token) `3L` DSpark `d_max=9` Self-Distillation (`F2`):**
  * *Hypothesis:* Fine-tuning `102.8M` non-expert `mtp.{0,1,2}` weights (rank-64 LoRA + full `wkv/gate/mHC/markov_w1/w2/confidence_head`, frozen `5.10 GB` `dspark-layer-{0,1,2}.lex4`) on `98K` real `v52` rollout tokens (`63` docs) would lift general `d=7..8` throughput when paired with `F1`.
  * *Empirical Falsification:* Training ran cleanly in `19.5 min` (`17.77 GB` peak VRAM, bit-exact forward verified, `94/94` overlay tensors loaded) and lifted strictly held-out in-corpus validation expected length **`4.092 -> 4.385`** (`slot 0 top1: 0.859 -> 0.918`, `slot 8 top1: 0.441 -> 0.520`, `conf_bce: 0.504 -> 0.469`) AND lifted OOD `T=0.0` Code acceptance length (`4.36 -> 4.64 tok/step`). **However**, on unseen general prompts (`bench_v51_gate.py`), fine-tuning the `66.2M`-param Markov head on only 63 docs overfit slightly away from DeepSeek's multi-billion-token `DSpark` (`BS=1` Think `35.5 -> 34.1`, `BS=2` `40.1 -> 36.3`, `Prose` `29.6 -> 25.9`), and `d=7/8` added `~1.5–2.5 ms/step` draft tax on the 85% of steps where `F1` shrinks to `k=1..3`. **Kept opt-in** (`LEX4_DSPARK_OVERLAY_PATH` + `scripts/train_dspark_v53.py`) for domain/monorepo specialization; **OFF by default**.
* **`NR-12f` — Step-B `shared_experts` Glue Distillation After Step-A Nonlinear `fc2` Refit (`F3`):**
  * *Hypothesis:* Optimizing `layers.{L}.ffn.shared_experts.{w1,w2,w3}` (`35.4M` FP8 params) after `2.55 bpw` Trellis encoding would absorb routed quantization error.
  * *Empirical Falsification:* At `lr=3e-4`, `shared_experts` overfit held-out tokens (`L21: 13.98 -> 13.76 dB`). At `lr=3e-5` with L2 anchor `1e-3`, our strict held-out SNR gate (`>= +0.02 dB`) skipped **`26/27` layers** (`ΔSNR ∈ [-0.01, +0.01] dB`; only `L39` gained `+0.03 dB` on `28.40 dB`), proving that **40K-token multi-domain Hessian-LDLQ + down-shift + Step-A closed-form per-expert `fc2` row-scale refit** already removes systematic linear bias, leaving orthogonal sparse-expert noise unpredictable by a token-agnostic shared expert.
* **Measured `v54` Shipped Verdict:** Combining **`F1` Pre-Target Elastic `PIECEWISE` Width (`d=5`, Bellman `fresh`, `tbase=30.0, crow=5.5`, `0.030 ms` sync)** with **`F3` Raw-HF Fisher-Optimal `2.5544 bpw` Hessian-LDLQ + Step-A Refit** (guided by an unbiased 40-layer SQNR-relative Hutchinson Fisher probe revealing a `31×` sensitivity ratio `L00–L12: 1.90×–4.03×` vs `L30–L39: 0.13×–0.35×` — protecting Top-12 Fisher layers at `3.0044 bpw`, 16 mid layers at `2.5044 bpw`, and 12 Reuse layers at `128 hot@2.50 + 256 cold@2.00 = 2.1711 bpw`, shrinking MoE **`204.16 -> 173.58 GB` (`-30.6 GB`, `47.0%` resident = `+1,086` experts)**) passed every gate: **`37.68 tok/s` (`40.0` peak)** solo `T=1.0` thinking (`+13.1%`), **`39.60 tok/s` (`21.40/req`)** BS=2 thinking (`+20.5%`), **`51.27 tok/s`** Code (`331 ms` TTFT, `+11.8%`), **`62.9 tok/s`** 32K dual-needle (`2/2`, `2,192 tok/s` prefill), **`53.4 tok/s`** 57K long-context (`OK`, `2,188 tok/s`), **`1.7889`** warm Pillar 1 NLL (`+0.0032` nat vs `3.00 bpw`), **`5/5`** `EXACT` Engram, **`0.52–0.60 s`** Vision (`Red`/`Blue`), **`2/2`** tools, **`3/3`** loop-break.
