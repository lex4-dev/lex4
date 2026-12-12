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
