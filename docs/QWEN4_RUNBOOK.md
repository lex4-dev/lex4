# Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`) — Lex4 DGX Spark Runbook

Step-by-step recipe to calibrate, encode (`4.00 bpw` uniform or `4.25 bpw` convex RD `trellis_l14_v3`), verify exact 248,320-vocab FP64 KL against BF16 gold, and serve **`Qwen/Qwen4-35B-A3B`** natively inside vLLM on a single NVIDIA DGX Spark (GB10, 128 GB unified memory).

> **Verified `Lex4 v3` (`4.25 bpw` convex RD `trellis_l14_v3`) Results on `1× DGX Spark`:**
> - **Full-vocab FP64 KL vs. BF16 gold (`98,256` tokens, 5 domains):** **`26.93 mnat`** overall (`10.09` code / `12.55` math / `23.40` prose / `25.89` chat-tools / `44.83` WT2), **`94.39%` Top-1**, **`99.85%` Top-5**, **`-0.02%` ΔPPL**.
> - **Official 7-lane `SparkModelBench` (`mma_v16`):** **`93.5 / 100.0` (`#1 / 32 on 1× DGX Spark · #1 overall · #1 Staggered C4 · #1 vLLM`)** — `10/12` Quality (`214.4 s`) + `15/15` decode gates, `24/24` 2-hop needles (`122.6 s`), `1.31872 / 0.61131` NLL (`0.91888` overall), **`18.56 s`** staggered C4 (`1.20 s` max gap), **`7,088 tok/s`** cold prefill (32K; `6,428` @ 262K), **`159.0 / 91.3 / 277.4 tok/s`** decode, **`406.1`** (peak `416.1`) C8 concurrency.
> - See [model_card/Qwen4-35B-A3B-LEX4-v3-4.25bpw.README.md](../model_card/Qwen4-35B-A3B-LEX4-v3-4.25bpw.README.md) for the exact v3 serving flags (native MTP and optional DFlash2).

---

## Architecture & Memory Budget (`1 × DGX Spark`, `121.6 GiB` usable unified RAM)

| Component | BF16 (`Qwen/Qwen4-35B-A3B`) | `Lex4` `4.00 bpw` (Trellis-L14 Tier 4) |
|---|---:|---:|
| 40 Trunk MoE layers (`E=256, H=2048, I=512, top-8`) | `64.42 GB` | **`16.17 GB`** (100% resident, zero paging!) |
| Layer-1/2 PLE N-gram table (`10M × 2048`, BF16) | `40.96 GB` | `40.96 GB` *(untouched BF16)* |
| Dense backbone (30 GDN + 10 QSA + HC + shared + vocab + vision + MTP) | `8.27 GB` | `8.27 GB` *(untouched BF16)* |
| **Total footprint** | `113.65 GB` (`~105.8 GiB`) | **`~65.4 GB` (`~60.9 GiB`, ~60 GiB free!)** |

---

## Step 1 — Sync Repo & Build Qwen4 SM121a Container (~3 min)

```bash
cd ~/lex4 && git pull origin main
docker build -f docker/Dockerfile.qwen4 -t lex4:qwen4-spark .
```

Quick in-container smoke test (verifies all unit tests & plugin registration):

```bash
docker run --rm --gpus all --entrypoint python3 lex4:qwen4-spark \
  -m unittest discover -s /opt/lex4/src/tests -v
```

---

## Step 2 — Download BF16 `Qwen/Qwen4-35B-A3B` (~114 GB)

```bash
mkdir -p ~/models/qwen4_work
hf download Qwen/Qwen4-35B-A3B --local-dir ~/models/Qwen4-35B-A3B
```

---

## Step 3 — Build Deduplicated Multi-Domain Corpus & Capture BF16 Activations

First build the strictly disjoint `calib`, `heldout`, and `eval` JSONLs (including `wikitext2_test` `16 × 2,048` + `code` + `math` + `prose` + `chat_tools`):

```bash
docker run --rm --gpus all --ipc=host --shm-size=32g \
  -v ~/models:/models \
  --entrypoint python3 lex4:qwen4-spark \
  -c "import datasets" 2>/dev/null || echo "Install datasets once or pass --pip datasets"
```

Run corpus build + BF16 activation capture (`--language-model-only`, `--enforce-eager`, zero MTP -> fits comfortably in ~104 GiB):

```bash
docker run --rm --gpus all --ipc=host --shm-size=32g \
  -v ~/models:/models \
  --entrypoint bash lex4:qwen4-spark -lc '
    pip install -q --no-cache-dir datasets && \
    python3 /opt/lex4/src/scripts/qwen4_capture_calib.py \
      --model-dir /models/Qwen4-35B-A3B \
      --corpus-dir /models/qwen4_work/corpus \
      --out-dir /models/qwen4_work/captures \
      --domains prose,code,math,chat_tools \
      --seq-len 2048 --calib-docs 20 --heldout-docs 2 \
      --eval-wt2-docs 16 --eval-domain-docs 8 \
      --max-model-len 4096 --gpu-memory-utilization 0.88
  '
```

---

## Step 4 — Record Exact 248,320-Vocab BF16 Gold Reference Logits

Records exact BF16 gold logits (`FP16` memmap) on `wikitext2_test` (`16 × 2,048` = `32,752` scored positions) + `code` + `math` + `prose` (`~32 GB` temporary on NVMe):

```bash
docker run --rm --gpus all --ipc=host --shm-size=32g \
  -v ~/models:/models \
  --entrypoint python3 lex4:qwen4-spark \
  /opt/lex4/src/benchmarks/eval_kl_bf16.py record-ref \
    --model-dir /models/Qwen4-35B-A3B \
    --eval-files /models/qwen4_work/corpus/eval/wikitext2_test.jsonl,/models/qwen4_work/corpus/eval/code.jsonl,/models/qwen4_work/corpus/eval/math.jsonl,/models/qwen4_work/corpus/eval/prose.jsonl \
    --ref-dir /models/qwen4_work/bf16_ref \
    --max-docs 16 --max-model-len 4096 --gpu-memory-utilization 0.88 --micro-batch 256
```

---

## Step 5 — Encode `Qwen4-35B-A3B` to `4.00 bpw` `.lex4` (Trellis-L14 Tier 4 + `down_shift`)

### 5a. Emit Uniform Tier-4 (`4.00 bpw` code / `4.016 bpw` eff, `16.17 GB` MoE) Allocation

```bash
docker run --rm --gpus all -v ~/models:/models \
  --entrypoint python3 lex4:qwen4-spark \
  -m lex4.engine.encoder uniform \
    --source-dir /models/Qwen4-35B-A3B \
    --work-dir /models/qwen4_work \
    --tier 4 --codec trellis_l14
```

### 5b. Stage 2 Encode (~15–20 min total for all 40 layers, resumable per layer + GPU RT self-verify!)

```bash
docker run --rm --gpus all --ipc=host --shm-size=32g \
  -v ~/models:/models \
  --entrypoint python3 lex4:qwen4-spark \
  -m lex4.engine.encoder stage2 \
    --source-dir /models/Qwen4-35B-A3B \
    --capture-dir prose=/models/qwen4_work/captures/prose,code=/models/qwen4_work/captures/code,math=/models/qwen4_work/captures/math,chat_tools=/models/qwen4_work/captures/chat_tools \
    --alloc-json /models/qwen4_work/allocation_4.00bpw_uniform_trellis.json \
    --output-dir /models/qwen4_work/lex4_4.00bpw \
    --calib-tokens 32768 --eval-heldout-tokens 2048 \
    --base-damp 0.20 --boundary-damp 0.10 --cold-damp 0.50 \
    --codec trellis_l14
```

### 5c. Build Zero-Copy Test Overlay (0 GB extra disk)

```bash
docker run --rm -v ~/models:/models \
  --entrypoint python3 lex4:qwen4-spark \
  /opt/lex4/src/scripts/qwen4_export_checkpoint.py \
    --mode overlay \
    --source-dir /models/Qwen4-35B-A3B \
    --lex4-dir /models/qwen4_work/lex4_4.00bpw \
    --out-dir /models/Qwen4-35B-A3B-LEX4-4.0bpw-overlay
```

---

## Step 6 — Exact Full-Vocab FP64 KL Evaluation vs. BF16 Gold

```bash
docker run --rm --gpus all --ipc=host --shm-size=32g \
  -v ~/models:/models \
  -e LEX4_ENABLED=1 \
  --entrypoint python3 lex4:qwen4-spark \
  /opt/lex4/src/benchmarks/eval_kl_bf16.py score \
    --model-dir /models/Qwen4-35B-A3B-LEX4-4.0bpw-overlay \
    --ref-dir /models/qwen4_work/bf16_ref \
    --out-json /models/qwen4_work/kl_lex4_4.00bpw.json \
    --max-model-len 4096 --gpu-memory-utilization 0.85 --micro-batch 256
```

**Quality Decision Gate:**
- Published reference points on `Qwen4-35B-A3B` vs BF16 gold:
  - Official `Qwen4-35B-A3B-FP8`: `~0.0536` (`53.6 mnat`) multi-domain KL.
  - `EXLR8 K4 (4.00 bpw)`: `0.0430` (`WT2 16×2K`), `0.0348` (`WT2 64×4K`), `0.0612` (`80×4K` multi-domain).
  - `TFQ 4.60`: `0.0371` (`WT2 16×2K`), `0.0288` (`WT2 64×4K`), `0.0185` (`40×4K` 5-domain).
- If our `4.00 bpw` FP8-LUT `.lex4` hits **`<= 0.040` on WT2 `16×2K`** and **`<= 0.035` on multi-domain**, check whether we want to push even tighter with **Option B (`4.5–5.0 bpw` BF16-LUT Trellis-L14)** to break cleanly past the FP8 floor (`< 0.020–0.025` KL)!

---

## Step 7 — Live vLLM Serving & Speed Test (with Native Qwen4 MTP!)

```bash
docker run --rm -it --gpus all --ipc=host --shm-size=32g \
  -p 8000:8000 \
  -v ~/models:/models \
  -e LEX4_ENABLED=1 \
  lex4:qwen4-spark \
  --model /models/Qwen4-35B-A3B-LEX4-4.0bpw-overlay \
  --served-model-name Qwen4-35B-A3B \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len 262144 \
  --disable-flashinfer-autotune \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

---

## Step 8 — Export Clean Standalone `.lex4` Release (Strips 64.42 GB BF16 Experts)

Once verified:

```bash
docker run --rm -v ~/models:/models \
  --entrypoint python3 lex4:qwen4-spark \
  /opt/lex4/src/scripts/qwen4_export_checkpoint.py \
    --mode release \
    --source-dir /models/Qwen4-35B-A3B \
    --lex4-dir /models/qwen4_work/lex4_4.00bpw \
    --out-dir /models/Qwen4-35B-A3B-LEX4-4.0bpw
```
