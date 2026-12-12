---
license: apache-2.0
pipeline_tag: image-text-to-text
base_model:
  - Qwen/Qwen4-35B-A3B
tags:
  - lex4
  - trellis
  - moe
  - blackwell
  - dgx-spark
  - vllm
  - qwen4
---

# Qwen4-35B-A3B-LEX4-v3-4.25bpw

**4.25 bpw convex rate-distortion Trellis-L14 `.lex4` v3 quantization of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)** — **100% RAM-resident** on a single 128 GB NVIDIA DGX Spark (Blackwell GB10 / SM121a), achieving **`26.93 mnat` multi-domain KL vs. BF16 gold** across all 248,320 vocabulary logits and **`93.5 / 100.0` (`#1 / 32 on 1× DGX Spark · #1 overall · #1 Staggered C4 · #1 vLLM`)** on the official 7-lane [SparkModelBench](https://enntity.github.io/sparkmodelbench/?model=Qwen4-35B-A3B) suite, powered by [**Lex4**](https://github.com/lex4-dev/lex4) ([lex4.dev](https://lex4.dev)).

| Spec | Value |
|---|---|
| **Base Model** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) *(Apache-2.0)* |
| **MoE Codec** | `.lex4` v3 (`trellis_l14_v3`) `4.25 bpw` convex rate-distortion Trellis-L14 across all 40 trunk MoE layers (`E=256, H=2048, I=512, top-8`, tiers `3.0–5.0 bpw`) |
| **Disk Footprint** | **`66.36 GB`** standalone (`17.14 GB` `.lex4` MoE layers + `40.96 GB` untouched BF16 PLE N-gram table + `8.26 GB` untouched BF16 dense/attention/HC/vision/vocab/MTP; strips `64.42 GB` of BF16 trunk experts) |
| **KV Cache Headroom (1× Spark)** | **`2.17M` FP8 KV tokens (`7.22×` @ 300K context)** or **`3.38M` native SM121a NVFP4 KV tokens (`11.28×` @ 300K)** |
| **Serving Engine** | Official vLLM (`vllm/vllm-openai:qwen4-arm64-cu132`) + Apache-2.0 [Lex4 v3 SM121a plugin](https://github.com/lex4-dev/lex4) (`mma_v16`) |

---

## Exact Full-Vocab FP64 KL Divergence vs. BF16 Gold

Measured over all **248,320 vocabulary logits** (`98,256` tokens across 5 strictly held-out evaluation splits) against full BF16 `Qwen/Qwen4-35B-A3B` using `benchmarks/eval_kl_bf16.py`:

| Dataset | Tokens | Forward KL (mnat) | Reverse KL (mnat) | Top-1 Agreement | Top-5 Agreement | ΔPPL vs. BF16 |
|---|---:|---:|---:|---:|---:|---:|
| **Code** | 16,376 | **`10.09`** | `9.90` | **`97.58%`** | **`99.96%`** | `+0.28%` |
| **Math** | 16,376 | **`12.55`** | `12.91` | **`97.56%`** | **`99.95%`** | `-0.30%` |
| **Prose** | 16,376 | **`23.40`** | `23.73` | **`94.23%`** | **`99.85%`** | `+0.36%` |
| **Chat / Tools** | 16,376 | **`25.89`** | `26.09` | **`93.78%`** | **`99.87%`** | `-0.26%` |
| **WikiText-2 Test (`16×2048`)** | 32,752 | **`44.83`** | `44.82` | **`91.60%`** | **`99.73%`** | `-0.10%` |
| **Overall (5-Domain)** | **98,256** | **`26.93`** | **`27.04`** | **`94.39%`** | **`99.85%`** | **`-0.02%`** |

---

## Official 7-Lane `SparkModelBench` Results (`1× NVIDIA DGX Spark`, TP=1)

Unedited 7-lane run (`decode prefill c4 quality needles fidelity concurrency`, zero errors, all `SHA256SUMS` verified; submitted in [SparkModelBench PR #51](https://github.com/Enntity/sparkmodelbench/pull/51)) with `RadixArk/Qwen4-35B-A3B-Dflash2`:

| Pillar | Score | Measured Result |
|---|---:|---|
| **SparkIndex Composite** | **`93.5 / 100.0`** | **`#1 / 32 on 1× DGX Spark · #1 overall · #1 Staggered C4 · #1 vLLM`** on `Qwen4-35B-A3B` |
| **RigMark Quality** | **`21.7 / 25.0`** | **`10/12` tasks passed** (`214.4 s`; 4/4 coding incl. both Go `gofmt` checks) + **`15/15` decode gates** |
| **Distribution Fidelity & Needles** | **`20.0 / 20.0`** | **`24/24` 2-hop needles** (16K–128K, `122.6 s`) · **`1.31872` short / `0.61131` 32K NLL** (`0.91888` overall, `0` non-finite) |
| **SparkGLM Staggered C4** | **`20.0 / 20.0`** | **`18.56 s` median wall** (`18.40 s` best) · **`1.20 s` max visible gap** · all streams complete |
| **RigMark Prefill** | **`14.8 / 15.0`** | **`6,828` (8K) / `7,088` (32K) / `7,070` (64K) / `6,907` (128K) / `6,428` (262K) tok/s cold** · `0.09 s` warm replay |
| **RigMark Decode** | **`9.7 / 12.0`** | **`158.97` code** (`164.8` peak) / **`91.29` prose** (`95.6` peak) / **`277.42` structured** (`279.2` peak) tok/s · **`15/15` gates** |
| **RigMark Concurrency** | **`7.3 / 8.0`** | `126.9` (C1) / `161.2` (C2) / `237.0` (C4) / **`406.1` (C8, peak `416.1`)** aggregate tok/s |

---

## Quick Start (`1× NVIDIA DGX Spark`, Blackwell SM121a)

### 1. Build the Lex4 Qwen4 Container

```bash
git clone https://github.com/lex4-dev/lex4.git
cd lex4
docker build -f docker/Dockerfile.qwen4 -t lex4:qwen4-spark .
```

### 2. Check Fit & Speed Before Downloading (`< 5 ms`, Zero Dependencies)

```bash
python3 -m lex4.cli estimate qwen4-35b-a3b --gpu auto
# Or compare across GPUs (GB10, RTX 5090, RTX PRO 6000, H100, H200, B200):
python3 -m lex4.cli estimate qwen4-35b-a3b --all-gpus
```

### 3. Download the Checkpoint

```bash
hf download Lex4-dev/Qwen4-35B-A3B-LEX4-v3-4.25bpw --local-dir ~/models/Qwen4-35B-A3B-LEX4-v3-4.25bpw
```

### 4a. Serve (Zero `LEX4_*` Env Vars — Physics Auto-Planner + Native Apache-2.0 MTP)

Lex4's built-in physics planner automatically detects your GPU's SM count, SMEM size, and compute capability at startup (`< 1 ms`, zero autotuning) and arms all optimal `mma_v16` paths (`v45` FP8 MMA prefill, SM121a QSA FP8 tiling, W8A16/FP8 dense, split-K, hot-vocab drafter head, and `adapt_gear`) automatically — pass `LEX4_AUTO_PLAN=0` or any explicit `LEX4_*` flag to override.

```bash
docker run -d --name lex4-qwen4 --gpus all --ipc=host --network=host \
  --cpuset-cpus 5-9,15-19 \
  --entrypoint vllm \
  -v ~/models:/models:ro \
  -e VLLM_USE_RUST_FRONTEND=1 \
  lex4:qwen4-spark \
  serve /models/Qwen4-35B-A3B-LEX4-v3-4.25bpw \
  --served-model-name Qwen4-35B-A3B \
  --trust-remote-code --dtype bfloat16 \
  --max-model-len 300000 --gpu-memory-utilization 0.85 \
  --max-num-seqs 16 --max-num-batched-tokens 8192 --block-size 1344 \
  --disable-flashinfer-autotune --engram-config '{"cpu_offload":false}' \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --mamba-ssm-cache-dtype bfloat16 --async-scheduling --enable-prefix-caching \
  --enable-auto-tool-choice --reasoning-parser qwen4 --tool-call-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --port 8000
```

### 4b. Serve (Peak `SparkModelBench` Speed — Optional `RadixArk/Qwen4-35B-A3B-Dflash2` Drafter)

Download `RadixArk/Qwen4-35B-A3B-Dflash2` separately (`hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2`) and replace `--speculative-config` with (zero extra `LEX4_*` env vars needed — hot-vocab `49,152` and `adapt_gear` `2<->7` arm automatically!):

```bash
--speculative-config '{"method":"dflash","model":"/models/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7,"num_speculative_tokens_per_batch_size":[[1,1,7],[2,2,5],[3,8,3],[9,12,2],[13,1024,1]]}'
```

---

## Checkpoint Contents

- `lex4-layer-00000.lex4` … `lex4-layer-00039.lex4` — 40 Trellis-L14 v3 `.lex4` routed MoE layer files (`17.14 GB`)
- `lex4-manifest.json` — Layer table, per-expert convex RD bit allocations (`3.0–5.0 bpw`, `4.25 bpw` mean), and geometry
- `model-*.safetensors` + `model.safetensors.index.json` — Untouched BF16 non-MoE tensors (`40.96 GB` PLE N-gram table, `8.26 GB` dense GDN/QSA attention, hyper-connections, shared experts, routers, vision tower, embeddings, `lm_head`, and `mtp.layers.0`)
- Official Qwen4 tokenizer, processor, and chat template files (`encoding_qwen4.py`, `tokenization_qwen4.py`, `processing_qwen4.py`, `tiktoken.model`, `config.json`)

---

## License & Attribution

- **Model Weights:** Derivative of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), released under **Apache-2.0**.
- **Inference Engine & Format:** [`lex4-dev/lex4`](https://github.com/lex4-dev/lex4) is released under **Apache-2.0**.
- **Optional Drafter (Not Included Here):** `RadixArk/Qwen4-35B-A3B-Dflash2` is **not redistributed** in this repository and may be downloaded separately from Hugging Face under its own license.
