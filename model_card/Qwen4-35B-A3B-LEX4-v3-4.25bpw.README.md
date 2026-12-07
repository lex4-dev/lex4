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

**4.25 bpw convex rate-distortion Trellis-L14 `.lex4` v3 quantization of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)** — **100% RAM-resident** on a single 128 GB NVIDIA DGX Spark (Blackwell GB10 / SM121a), achieving **`26.93 mnat` multi-domain KL vs. BF16 gold** across all 248,320 vocabulary logits and **`92.2 / 100.0` (`#1 vLLM · #1 Staggered C4 · #2 / 26 overall`)** on the official 7-lane [SparkModelBench](https://enntity.github.io/sparkmodelbench/?model=Qwen4-35B-A3B) suite, powered by [**Lex4**](https://github.com/lex4-dev/lex4) ([lex4.dev](https://lex4.dev)).

| Spec | Value |
|---|---|
| **Base Model** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) *(Apache-2.0)* |
| **MoE Codec** | `.lex4` v3 (`trellis_l14_v3`) `4.25 bpw` convex rate-distortion Trellis-L14 across all 40 trunk MoE layers (`E=256, H=2048, I=512, top-8`, tiers `3.0–5.0 bpw`) |
| **Disk Footprint** | **`66.36 GB`** standalone (`17.14 GB` `.lex4` MoE layers + `40.96 GB` untouched BF16 PLE N-gram table + `8.26 GB` untouched BF16 dense/attention/HC/vision/vocab/MTP; strips `64.42 GB` of BF16 trunk experts) |
| **KV Cache Headroom (1× Spark)** | **`2.17M` FP8 KV tokens (`7.22×` @ 300K context)** or **`3.38M` native SM121a NVFP4 KV tokens (`11.28×` @ 300K)** |
| **Serving Engine** | Official vLLM (`vllm/vllm-openai:qwen4-arm64-cu132`) + Apache-2.0 [Lex4 v3 SM121a plugin](https://github.com/lex4-dev/lex4) (`mma_v14`) |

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

Unedited 7-lane run (`decode prefill c4 quality needles fidelity concurrency`, zero errors, all `SHA256SUMS` verified) with `RadixArk/Qwen4-35B-A3B-Dflash2`:

| Pillar | Score | Measured Result |
|---|---:|---|
| **SparkIndex Composite** | **`92.2 / 100.0`** | **`#1 vLLM · #1 Staggered C4 · #2 / 26 overall`** on `Qwen4-35B-A3B` |
| **RigMark Quality** | **`21.7 / 25.0`** | **`10/12` tasks passed** (`302.2 s`; both Go tasks incl. `gofmt`) + **`15/15` decode gates** |
| **Distribution Fidelity & Needles** | **`20.0 / 20.0`** | **`24/24` 2-hop needles** (16K–128K) · **`1.32011` short / `0.61274` 32K NLL** (`0.92029` overall, `0` non-finite) |
| **SparkGLM Staggered C4** | **`20.0 / 20.0`** | **`20.61 s` median wall** (`20.23 s` best) · **`1.43 s` max visible gap** · all streams complete |
| **RigMark Prefill** | **`13.4 / 15.0`** | `5,722` (8K) / `5,928` (32K) / `5,893` (64K) / `5,776` (128K) / `5,447` (262K) tok/s cold · `0.09 s` warm replay |
| **RigMark Decode** | **`10.1 / 12.0`** | `149.19` code / **`90.66` prose** / **`267.20` structured** tok/s · **`15/15` gates** |
| **RigMark Concurrency** | **`7.0 / 8.0`** | `125.2` (C1) / `163.2` (C2) / `265.6` (C4) / `364.1` (C8, peak `412.0`) aggregate tok/s |

---

## Quick Start (`1× NVIDIA DGX Spark`, Blackwell SM121a)

### 1. Build the Lex4 Qwen4 Container

```bash
git clone https://github.com/lex4-dev/lex4.git
cd lex4
docker build -f docker/Dockerfile.qwen4 -t lex4:qwen4-spark .
```

### 2. Download the Checkpoint

```bash
hf download Lex4-dev/Qwen4-35B-A3B-LEX4-v3-4.25bpw --local-dir ~/models/Qwen4-35B-A3B-LEX4-v3-4.25bpw
```

### 3a. Serve (100% Apache-2.0 — Native Qwen4 MTP Speculative Decoding)

```bash
docker run -d --name lex4-qwen4 --gpus all --ipc=host --network=host \
  --entrypoint vllm \
  -v ~/models:/models:ro \
  -e LEX4_PREFILL_CHUNK=8192 \
  -e LEX4_V3_PREFILL_FP8=1 \
  -e LEX4_W8A16_DENSE=1 \
  -e LEX4_W8A16_HC=1 \
  -e LEX4_W8A16_SHARED_EXPERT=1 \
  -e LEX4_PREFILL_DENSE_FP8=1 \
  -e LEX4_PREFILL_HC_BF16=1 \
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

### 3b. Serve (Peak `SparkModelBench` Speed — Optional `RadixArk/Qwen4-35B-A3B-Dflash2` Drafter)

Download `RadixArk/Qwen4-35B-A3B-Dflash2` separately (`hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2`), add `-e LEX4_DFLASH_HOT_VOCAB=49152 -e LEX4_ADAPT_GEAR=1 -e LEX4_ADAPT_LOW=2 -e LEX4_ADAPT_HIGH=7 -e LEX4_ADAPT_WINDOW=12 -e LEX4_ADAPT_DOWN_RATIO=0.20 -e LEX4_ADAPT_DOWN_INSTANT=0.12 -e LEX4_ADAPT_CONFIRM_DOWN=2 -e LEX4_ADAPT_UP_RATIO=0.82 -e LEX4_ADAPT_UP_INSTANT=0.82 -e LEX4_ADAPT_CONFIRM_UP=2`, and pass:

```bash
--speculative-config '{"method":"dflash","model":"/models/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7,"num_speculative_tokens_per_batch_size":[[1,2,7],[3,4,3],[5,8,3],[9,1024,1]]}'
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
