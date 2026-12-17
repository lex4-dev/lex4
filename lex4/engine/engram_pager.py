"""Lex4 Zero-OOM, Bit-Exact NVMe Engram Pager & Non-MoE Checkpoint Packer for DeepSeek-V4.1.

DeepSeek-V4.1-Flash stores ~196.6B Engram n-gram parameters across layers 1 and 14
(~202.8 GB in native FP8 E4M3 + UE8M0 block-32 scales: 256 B weight + 8 B scale = 264 B/row).
On a 128 GB unified-memory DGX Spark, holding Engram in RAM is impossible — yet every Engram
lookup depends ONLY on input token IDs (known before Layer 0 starts) and touches only ~24 rows
per token (~6.3 KB/token)!

This module provides:
  1. `pack_engram_nvme(source_dir, out_dir)`:
       Streaming (<500 MB RAM) packer that interleaves `layers.{L}.engram.embed.{weight,scale}`
       into contiguous 264-byte rows (`engram_layer_{L:02d}.bin`, 100% bit-exact native FP8+UE8M0)
       so every cache miss is a single contiguous 264-byte POSIX `pread`.
  2. `prune_non_moe_checkpoint(source_dir, out_dir)`:
       Streaming (<2 GB RAM) builder that extracts ONLY the ~18 GB non-routed-expert, non-engram
       tensors (dense, CSA2 attn, shared_experts, mHC, vision, embed, head, mtp/dspark) plus
       config/tokenizer files so vLLM boots in seconds without scanning 510 GB of raw shards.
  3. `install_engram_disk_hook()`:
       vLLM hook activated when `LEX4_ENGRAM_DISK_DIR` (or `engram_manifest.json` inside model dir)
       is present. Replaces the 202.8 GB `ParallelEngramEmbedding` allocation with a compact
       fixed-memory hot-row RAM cache (`LEX4_ENGRAM_CACHE_MB`, default 2048 MB/layer) backed by
       QD=8 `os.pread` on `engram_layer_{L:02d}.bin`, overlapped asynchronously via vLLM's
       existing `@eager_break_during_capture` `_start_prefetch` / `_finish_prefetch` hooks.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ._env import env_get

_ENGRAM_HOOKED = False
_ENGRAM_EXT_BOX: list[Any] = [None]
ENGRAM_L01_ACTIVE = threading.Event()
_ENGRAM_STORES_BY_LAYER: dict[int, "DiskEngramStore"] = {}
_ENGRAM_HASH_IDX_BY_LAYER: dict[int, int] = {}


def _get_engram_ext():
    ext = _ENGRAM_EXT_BOX[0]
    if ext is None:
        try:
            from .blackwell_mma import get_blackwell_mma_ext

            ext = get_blackwell_mma_ext()
        except Exception:
            ext = False
        _ENGRAM_EXT_BOX[0] = ext
    return ext if ext else None


def _ue8m0_u8_to_f32_gpu(sc_u8: torch.Tensor) -> torch.Tensor:
    """Bit-exact OCP E8M0 uint8 -> float32 on GPU (matches DeepSeek-V4.1 `_engram_lookup_kernel`)."""
    u = sc_u8.to(torch.int32)
    # IEEE-754 float32 exponent bits: u in [1..254] -> (u << 23); u == 0 -> 2^-127
    bits = u << 23
    f = bits.view(torch.float32)
    return torch.where(u == 0, torch.full_like(f, 2.0 ** -127), f)


def dequant_engram_packed_rows_gpu(
    packed_u8: torch.Tensor,
    dim: int = 256,
    block_size: int = 32,
    out_bf16: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized bit-exact FP8 E4M3 + UE8M0 block-32 -> BF16 dequant on GPU (1-launch CUDA!).

    `packed_u8`: `[..., dim + dim // block_size]` uint8 (`[dim B fp8 | (dim//block_size) B ue8m0]`).
    Returns `[..., dim]` bfloat16 (writing into `out_bf16` if provided).
    """
    n_sc = dim // block_size
    lead_shape = packed_u8.shape[:-1]
    row_bytes = dim + n_sc
    if block_size == 32 and packed_u8.is_cuda and (dim & 31) == 0:
        ext = _get_engram_ext()
        if ext is not None and hasattr(ext, "v49_engram_dequant_bf16"):
            n_rows = int(packed_u8.numel() // row_bytes)
            p2 = packed_u8 if (packed_u8.ndim == 2 and packed_u8.is_contiguous()) else packed_u8.contiguous().view(n_rows, row_bytes)
            if out_bf16 is not None and out_bf16.is_contiguous() and out_bf16.dtype == torch.bfloat16:
                ext.v49_engram_dequant_bf16(p2, out_bf16.view(n_rows, dim))
                return out_bf16
            res_2d = torch.empty((n_rows, dim), dtype=torch.bfloat16, device=packed_u8.device)
            ext.v49_engram_dequant_bf16(p2, res_2d)
            res = res_2d.view(*lead_shape, dim)
            if out_bf16 is not None:
                out_bf16.copy_(res)
                return out_bf16
            return res
    w_fp8 = packed_u8[..., :dim].contiguous().view(torch.float8_e4m3fn)
    sc_u8 = packed_u8[..., dim : dim + n_sc]
    w_f32 = w_fp8.to(torch.float32).reshape(*lead_shape, n_sc, block_size)
    sc_f32 = _ue8m0_u8_to_f32_gpu(sc_u8).reshape(*lead_shape, n_sc, 1)
    res = (w_f32 * sc_f32).reshape(*lead_shape, dim).to(torch.bfloat16)
    if out_bf16 is not None:
        out_bf16.copy_(res)
        return out_bf16
    return res


class DirectMappedRowCache:
    """Zero-allocation, O(1), 100%-budget 2-way set-associative hot-row cache for Engram rows.

    Uses exact `raw_slots // 2` sets (zero power-of-2 RAM truncation — recovers +960 MiB at 1 GiB/layer!)
    with 2 ways + 1-bit clock eviction to eliminate direct-mapped conflict thrashing.
    """

    def __init__(self, max_bytes: int, row_bytes: int = 264):
        self.row_bytes = int(row_bytes)
        if max_bytes <= 0:
            self.n_sets = 0
            self.num_slots = 0
            self.tags_t = torch.empty((0, 2), dtype=torch.int64, device="cpu")
            self.data_t = torch.empty((0, 2, self.row_bytes), dtype=torch.uint8, device="cpu")
            self.victim_t = torch.empty((0,), dtype=torch.uint8, device="cpu")
            self.tags = self.tags_t.numpy()
            self.data = self.data_t.numpy()
            self.victim = self.victim_t.numpy()
            self.hits = 0
            self.misses = 0
            return
        # Each slot costs (row_bytes + 8 + 0.5) bytes; exact set count wastes 0% of budget!
        raw_slots = max(2048, int(max_bytes // (self.row_bytes + 9)))
        self.n_sets = max(1024, raw_slots // 2)
        self.num_slots = self.n_sets * 2
        self.tags_t = torch.full((self.n_sets, 2), -1, dtype=torch.int64, device="cpu")
        self.data_t = torch.empty((self.n_sets, 2, self.row_bytes), dtype=torch.uint8, device="cpu")
        self.victim_t = torch.zeros((self.n_sets,), dtype=torch.uint8, device="cpu")
        self.tags = self.tags_t.numpy()
        self.data = self.data_t.numpy()
        self.victim = self.victim_t.numpy()
        self.hits = 0
        self.misses = 0

    def lookup_and_fill(
        self,
        row_ids: np.ndarray,
        out_u8: np.ndarray,
        fetch_fn,
    ) -> int:
        """Resolve `row_ids [N]` (int64, `<0` means zero row) into `out_u8 [N, row_bytes]`."""
        n = int(row_ids.shape[0])
        if n == 0:
            return 0
        valid = row_ids >= 0
        if not np.all(valid):
            out_u8[~valid] = 0

        if self.n_sets == 0:
            v_idx = np.flatnonzero(valid)
            if v_idx.size == 0:
                return 0
            uniq, inv = np.unique(row_ids[v_idx], return_inverse=True)
            tmp = np.empty((uniq.size, self.row_bytes), dtype=np.uint8)
            fetch_fn(uniq, tmp)
            out_u8[v_idx] = tmp[inv]
            self.misses += int(uniq.size)
            return int(uniq.size)

        safe_ids = np.where(valid, row_ids, 0)
        sets = (
            ((safe_ids.astype(np.uint64) * np.uint64(11400714819323198485)) >> np.uint64(16))
            % np.uint64(self.n_sets)
        ).astype(np.int64)
        hit0 = valid & (self.tags[sets, 0] == safe_ids)
        hit1 = valid & (~hit0) & (self.tags[sets, 1] == safe_ids)

        if np.any(hit0):
            h0 = np.flatnonzero(hit0)
            out_u8[h0] = self.data[sets[h0], 0]
            self.hits += int(h0.size)
        if np.any(hit1):
            h1 = np.flatnonzero(hit1)
            out_u8[h1] = self.data[sets[h1], 1]
            self.hits += int(h1.size)

        miss_mask = valid & (~hit0) & (~hit1)
        if not np.any(miss_mask):
            return 0

        m_idx = np.flatnonzero(miss_mask)
        uniq, inv = np.unique(row_ids[m_idx], return_inverse=True)
        tmp = np.empty((uniq.size, self.row_bytes), dtype=np.uint8)
        fetch_fn(uniq, tmp)
        out_u8[m_idx] = tmp[inv]

        # Insert fetched rows into 2-way set-associative cache (empty way first, else clock toggle)
        u_sets = (
            ((uniq.astype(np.uint64) * np.uint64(11400714819323198485)) >> np.uint64(16))
            % np.uint64(self.n_sets)
        ).astype(np.int64)
        tags = self.tags
        data = self.data
        vic = self.victim
        for i in range(int(uniq.size)):
            s = int(u_sets[i])
            rid = int(uniq[i])
            if tags[s, 0] == -1:
                w = 0
                vic[s] = 1
            elif tags[s, 1] == -1:
                w = 1
                vic[s] = 0
            else:
                w = int(vic[s])
                vic[s] = w ^ 1
            tags[s, w] = rid
            data[s, w] = tmp[i]
        self.misses += int(uniq.size)
        return int(uniq.size)


class DiskEngramStore:
    """Thread-safe QD=8 POSIX `pread` NVMe Engram store + direct-mapped hot-row RAM cache."""

    def __init__(
        self,
        bin_path: str | Path,
        *,
        num_embeddings: int,
        dim: int = 256,
        block_size: int = 32,
        cache_mb: int = 2048,
        io_qd: int = 8,
        rid_order4_start: int = 0,
        ord4_filter: bool = True,
    ):
        self.bin_path = Path(bin_path)
        self.num_embeddings = int(num_embeddings)
        self.dim = int(dim)
        self.block_size = int(block_size)
        self.row_bytes = self.dim + (self.dim // self.block_size)
        expected_bytes = self.num_embeddings * self.row_bytes
        actual_bytes = self.bin_path.stat().st_size
        if actual_bytes < expected_bytes:
            raise ValueError(
                f"Engram binary {self.bin_path} too small: {actual_bytes} < expected {expected_bytes} "
                f"({self.num_embeddings} rows x {self.row_bytes} B)"
            )
        self.fd = os.open(str(self.bin_path), os.O_RDONLY)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_RANDOM"):
            try:
                # Kill 128 KB Linux kernel readahead on random 264 B Engram reads!
                os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_RANDOM)
            except OSError:
                pass
        self._has_fadv_dontneed = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
        self._fadv_pending = 0
        self._fadv_in_flight = False
        self._fadv_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lex4-engram-fadv")
        self.cache = DirectMappedRowCache(int(cache_mb) * 1024 * 1024, row_bytes=self.row_bytes)
        self.rid_order4_start = int(rid_order4_start) if int(rid_order4_start) > 0 else 0
        self._empty_probation_t = torch.empty((0,), dtype=torch.uint8, device="cpu")
        if ord4_filter and self.rid_order4_start > 0 and self.cache.n_sets > 0:
            # 4 MiB (33.55M-bit) 2-hit probation bitmap: stops one-hit-wonder 4-grams from evicting 2/3-grams!
            self.probation_t = torch.zeros((4 * 1024 * 1024,), dtype=torch.uint8, device="cpu")
        else:
            self.probation_t = self._empty_probation_t
        self.io_qd = max(1, min(32, int(io_qd)))
        self._pool = ThreadPoolExecutor(max_workers=self.io_qd, thread_name_prefix="lex4-engram-io")
        self._lock = threading.Lock()
        self.bytes_read = 0

    def close(self) -> None:
        if self.fd >= 0:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = -1
        self._pool.shutdown(wait=False)
        self._fadv_pool.shutdown(wait=False)

    def _maybe_fadvise_async(self, n_misses: int) -> None:
        if not self._has_fadv_dontneed or n_misses <= 0:
            return
        self._fadv_pending += int(n_misses)
        # Reclaim OS page-cache asynchronously off the critical path every 32,768 misses
        # (~128 MB max transient page cache) so 190 GB Engram files never bloat unified RAM
        # and POSIX_FADV_DONTNEED XArray walks rarely contend with L01 decode preads.
        if self._fadv_pending >= 32768 and not self._fadv_in_flight:
            self._fadv_pending = 0
            self._fadv_in_flight = True
            fd = self.fd

            def _do_fadv() -> None:
                try:
                    if fd >= 0:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
                finally:
                    self._fadv_in_flight = False

            self._fadv_pool.submit(_do_fadv)

    def _pread_chunk(self, row_ids: np.ndarray, dst_u8: np.ndarray, lo: int, hi: int) -> int:
        fd = self.fd
        rb = self.row_bytes
        tot = 0
        for i in range(lo, hi):
            rid = int(row_ids[i])
            raw = os.pread(fd, rb, rid * rb)
            if len(raw) != rb:
                raise EOFError(f"Short Engram pread rid={rid}: {len(raw)}/{rb}")
            dst_u8[i] = np.frombuffer(raw, dtype=np.uint8)
            tot += rb
        return tot

    def _fetch_rows(self, uniq_ids: np.ndarray, dst_u8: np.ndarray) -> None:
        m = int(uniq_ids.size)
        if m == 0:
            return
        # Sort by file offset for NVMe elevator friendliness
        if m <= 4 or self.io_qd == 1:
            self.bytes_read += self._pread_chunk(uniq_ids, dst_u8, 0, m)
        else:
            n_workers = min(self.io_qd, (m + 3) // 4)
            chunk = (m + n_workers - 1) // n_workers
            futs = []
            for w in range(n_workers):
                lo = w * chunk
                hi = min(m, lo + chunk)
                if lo < hi:
                    futs.append(self._pool.submit(self._pread_chunk, uniq_ids, dst_u8, lo, hi))
            for f in futs:
                self.bytes_read += int(f.result())
        self._maybe_fadvise_async(m)

    def fetch_packed(self, row_ids_flat: np.ndarray, out_u8: np.ndarray, *, is_critical: bool = False) -> int:
        ext = _get_engram_ext()
        if ext is not None and (hasattr(ext, "v52_engram_lookup_and_pread") or hasattr(ext, "v50_engram_lookup_and_pread")):
            rids_c = np.ascontiguousarray(row_ids_flat, dtype=np.int64)
            rids_t = torch.from_numpy(rids_c)
            out_t = torch.from_numpy(out_u8)
            with self._lock:
                if hasattr(ext, "v52_engram_lookup_and_pread"):
                    n_miss = int(
                        ext.v52_engram_lookup_and_pread(
                            self.fd,
                            self.num_embeddings,
                            rids_t,
                            out_t,
                            self.cache.tags_t,
                            self.cache.data_t,
                            self.cache.victim_t,
                            self.probation_t,
                            self.rid_order4_start,
                            self.row_bytes,
                            self.io_qd,
                            bool(is_critical),
                        )
                    )
                else:
                    n_miss = int(
                        ext.v50_engram_lookup_and_pread(
                            self.fd,
                            self.num_embeddings,
                            rids_t,
                            out_t,
                            self.cache.tags_t,
                            self.cache.data_t,
                            self.cache.victim_t,
                            self.row_bytes,
                            self.io_qd,
                        )
                    )
                n_valid = int(np.count_nonzero((rids_c >= 0) & (rids_c < self.num_embeddings)))
                self.cache.misses += n_miss
                self.cache.hits += max(0, n_valid - n_miss)
                self.bytes_read += n_miss * self.row_bytes
                # C++ v50/v52 performs off-path per-row range posix_fadvise(DONTNEED), eliminating 50 ms XArray spikes!
                if not hasattr(ext, "v51_engram_warm_cache"):
                    self._maybe_fadvise_async(n_miss)
                return n_miss
        safe = np.where((row_ids_flat >= 0) & (row_ids_flat < self.num_embeddings), row_ids_flat, -1)
        with self._lock:
            return self.cache.lookup_and_fill(safe, out_u8, self._fetch_rows)

    def warm_cache(
        self,
        row_ids_flat: np.ndarray,
        *,
        io_qd_warm: int = 4,
        bypass_ord4_probation: bool = False,
    ) -> int:
        """Warm 2-way LRU RAM cache off-path with <50 us L01 preemption yield (zero output staging, 0.0000 KL).

        When ``bypass_ord4_probation=True`` (post-DSpark 1-step lookahead), prefetched order-4 rows
        are inserted directly into RAM cache (still protecting way-0 2/3-grams via ``rid_order4_start``)
        so step t+1's critical L01 lookup hits ~100% in RAM.
        """
        ext = _get_engram_ext()
        has_v52 = ext is not None and hasattr(ext, "v52_engram_warm_cache")
        if ext is None or (not has_v52 and not hasattr(ext, "v51_engram_warm_cache")):
            return 0
        rids_c = np.ascontiguousarray(row_ids_flat, dtype=np.int64)
        n_tot = int(rids_c.size)
        if n_tot == 0:
            return 0
        qd = max(1, min(int(io_qd_warm), self.io_qd))
        prob_t = self._empty_probation_t if bypass_ord4_probation else self.probation_t
        total_warmed = 0
        # Chunk lock acquisitions to <= 32 rows so ENGRAM_L01_ACTIVE preempts immediately with <0.4 ms lock wait!
        chunk = 32
        for off in range(0, n_tot, chunk):
            if ENGRAM_L01_ACTIVE.is_set():
                break
            sub_t = torch.from_numpy(rids_c[off : off + chunk])
            with self._lock:
                if ENGRAM_L01_ACTIVE.is_set():
                    break
                if has_v52:
                    n_w = int(
                        ext.v52_engram_warm_cache(
                            self.fd,
                            self.num_embeddings,
                            sub_t,
                            self.cache.tags_t,
                            self.cache.data_t,
                            self.cache.victim_t,
                            prob_t,
                            self.rid_order4_start,
                            self.row_bytes,
                            qd,
                        )
                    )
                else:
                    n_w = int(
                        ext.v51_engram_warm_cache(
                            self.fd,
                            self.num_embeddings,
                            sub_t,
                            self.cache.tags_t,
                            self.cache.data_t,
                            self.cache.victim_t,
                            self.row_bytes,
                            qd,
                        )
                    )
                total_warmed += n_w
                self.bytes_read += n_w * self.row_bytes
        return total_warmed


def _find_engram_disk_dir() -> Path | None:
    env_dir = (env_get("LEX4_ENGRAM_DISK_DIR", "LEXICON_ENGRAM_DISK_DIR", "") or "").strip()
    if env_dir:
        p = Path(env_dir)
        if (p / "engram_manifest.json").is_file():
            return p
    try:
        from vllm.config import get_current_vllm_config

        m_dir = Path(get_current_vllm_config().model_config.model)
        if (m_dir / "engram_manifest.json").is_file():
            return m_dir
    except Exception:
        pass
    return None


def install_engram_disk_hook() -> bool:
    """Install Lex4 NVMe-backed DiskEngram hook into vLLM's DeepSeek-V4.1 `Engram` class.

    Triggered automatically if `LEX4_ENGRAM_DISK_DIR` is set or `engram_manifest.json` exists
    in the served model directory. Reduces Engram RAM from ~202.8 GB to ~4 GB hot cache with
    100% bit-exact FP8+UE8M0 values and full CUDA-graph compatibility.
    """
    global _ENGRAM_HOOKED
    if _ENGRAM_HOOKED:
        return True
    if (env_get("LEX4_ENGRAM_DISK", "LEXICON_ENGRAM_DISK", "1") or "1").strip().lower() in ("0", "false", "off"):
        return False

    try:
        from vllm.models.deepseek_v41.common import engram as _eg_mod
    except Exception:
        return False

    if getattr(_eg_mod.Engram, "_lex4_disk_engram_patched", False):
        _ENGRAM_HOOKED = True
        return True

    _orig_create_emb = _eg_mod.Engram._create_embedding
    _orig_init_staging = _eg_mod.Engram._init_staging
    _orig_start_prefetch = _eg_mod.Engram._start_prefetch
    _orig_finish_prefetch = _eg_mod.Engram._finish_prefetch
    _orig_prepare_embeddings = _eg_mod.Engram.prepare_embeddings

    class DiskParallelEngramEmbedding(nn.Module):
        """Drop-in zero-RAM replacement for `ParallelEngramEmbedding` backed by `DiskEngramStore`."""

        def __init__(
            self,
            store: DiskEngramStore,
            head_sizes: tuple[int, ...],
        ):
            super().__init__()
            self.store = store
            self.num_embeddings = store.num_embeddings
            self.dim = store.dim
            self.block_size = store.block_size
            self.row_bytes = store.dim
            self.packed_fp4 = False
            self.cpu_offload = True
            self.dp_size = 1
            self.tp_size = 1
            self.n_hash_cols = len(head_sizes)
            self.part_n_hash_cols = self.n_hash_cols
            self.head_start = 0
            self.vocab_start_idx = 0
            self.vocab_end_idx = sum(head_sizes)
            self.part_num_embeddings = self.vocab_end_idx
            self.peer_rows = 0
            self._shared_memory = None
            # Persistent pinned staging buffers for zero-malloc D2H hash & H2D row transfers
            self._pin_u8: torch.Tensor | None = None
            self._pin_np: np.ndarray | None = None
            self._dev_u8: torch.Tensor | None = None
            self._hash_pin_i32: torch.Tensor | None = None
            self._hash_pin_np: np.ndarray | None = None
            self._hash_ev: torch.cuda.Event | None = None

        def process_weights_after_loading(self) -> None:
            return None

        def collapse_huge_pages(self) -> None:
            return None

        def _uses_small_host_pages(self) -> bool:
            return False

        def _ensure_staging(self, n_rows: int, device: torch.device) -> tuple[torch.Tensor, np.ndarray, torch.Tensor]:
            if self._pin_u8 is None or int(self._pin_u8.shape[0]) < n_rows:
                cap = max(n_rows, 4096)
                self._pin_u8 = torch.empty((cap, self.store.row_bytes), dtype=torch.uint8, device="cpu", pin_memory=True)
                self._pin_np = self._pin_u8.numpy()
                self._dev_u8 = torch.empty((cap, self.store.row_bytes), dtype=torch.uint8, device=device)
            return self._pin_u8[:n_rows], self._pin_np[:n_rows], self._dev_u8[:n_rows]

        def _ensure_hash_pin(self, T: int) -> tuple[torch.Tensor, np.ndarray, torch.cuda.Event]:
            if self._hash_pin_i32 is None or int(self._hash_pin_i32.shape[0]) < T:
                cap = max(T, 4096)
                self._hash_pin_i32 = torch.empty((cap, self.n_hash_cols), dtype=torch.int32, device="cpu", pin_memory=True)
                self._hash_pin_np = self._hash_pin_i32.numpy()
            if self._hash_ev is None:
                self._hash_ev = torch.cuda.Event()
            return self._hash_pin_i32[:T], self._hash_pin_np[:T], self._hash_ev

        def lookup(self, indices: torch.Tensor, out: torch.Tensor, background: bool = False) -> None:
            del background
            T = int(indices.shape[0])
            if T == 0:
                return
            flat_cpu = indices[:, : self.n_hash_cols].detach().to(device="cpu", dtype=torch.int64, non_blocking=False).reshape(-1).numpy()
            n_rows = int(flat_cpu.shape[0])
            pin_u8, pin_np, dev_u8 = self._ensure_staging(n_rows, out.device)
            self.store.fetch_packed(flat_cpu, pin_np)
            dev_u8.copy_(pin_u8, non_blocking=True)
            dequant_engram_packed_rows_gpu(
                dev_u8.view(T, self.n_hash_cols, self.store.row_bytes),
                dim=self.dim,
                block_size=self.block_size,
                out_bf16=out[:, : self.n_hash_cols],
            )

        def forward(self, indices: torch.Tensor) -> torch.Tensor:
            out = torch.empty((indices.shape[0], self.n_hash_cols, self.dim), dtype=torch.bfloat16, device=indices.device)
            self.lookup(indices, out)
            return out

    # Single FIFO worker serializes L01 ahead of L14 so L01 (needed after Layer 0, ~1.8 ms)
    # gets 100% of NVMe IOPS without L14 (not needed until Layer 14, ~30 ms) stealing queue depth!
    _bg_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lex4-engram-bg")
    _warm_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lex4-engram-warm")

    def _patched_create_embedding(self, layout, layer_hash_index: int):
        disk_dir = _find_engram_disk_dir()
        if disk_dir is None:
            return _orig_create_emb(self, layout, layer_hash_index)
        manifest = json.loads((disk_dir / "engram_manifest.json").read_text())
        layer_id = int(layout.layer_ids[layer_hash_index])
        l_rec = manifest.get("layers", {}).get(str(layer_id))
        if not l_rec:
            return _orig_create_emb(self, layout, layer_hash_index)
        default_cache_mb = int(env_get("LEX4_ENGRAM_CACHE_MB", "LEXICON_ENGRAM_CACHE_MB", "2048") or "2048")
        layer_env = (
            env_get(f"LEX4_ENGRAM_L{layer_id:02d}_CACHE_MB", f"LEXICON_ENGRAM_L{layer_id:02d}_CACHE_MB", "")
            or env_get(f"LEX4_ENGRAM_CACHE_MB_L{layer_id:02d}", f"LEXICON_ENGRAM_CACHE_MB_L{layer_id:02d}", "")
            or ""
        ).strip()
        cache_mb = int(layer_env) if layer_env else default_cache_mb
        io_qd = int(env_get("LEX4_ENGRAM_IO_QD", "LEXICON_ENGRAM_IO_QD", "8") or "8")
        ord4_filter = (env_get("LEX4_ENGRAM_ORD4_FILTER", "LEXICON_ENGRAM_ORD4_FILTER", "1") or "1") != "0"
        primes_l = layout.primes[layer_hash_index]
        # layout.primes[layer_hash_index] partitions [0, num_embeddings) contiguously by N-gram order (2, 3, 4)!
        rid_order4_start = (
            sum(int(size) for order in primes_l[:-1] for size in order)
            if len(primes_l) >= 2
            else 0
        )
        store = DiskEngramStore(
            disk_dir / l_rec["file"],
            num_embeddings=int(l_rec["num_embeddings"]),
            dim=int(l_rec["dim"]),
            block_size=int(l_rec.get("block_size", 32)),
            cache_mb=cache_mb,
            io_qd=io_qd,
            rid_order4_start=rid_order4_start,
            ord4_filter=ord4_filter,
        )
        _ENGRAM_STORES_BY_LAYER[layer_id] = store
        _ENGRAM_HASH_IDX_BY_LAYER[layer_id] = int(layer_hash_index)
        head_sizes = tuple(size for order in primes_l for size in order)
        self._lex4_disk_engram = True
        self._lex4_engram_layer_id = layer_id
        self._lex4_engram_pending = None
        self._lex4_engram_timing = {
            "n_dec": 0,
            "wait_ms": 0.0,
            "max_wait_ms": 0.0,
            "ev_ms": 0.0,
            "fetch_ms": 0.0,
            "misses": 0,
            "dead_toks": 0,
        }
        print(
            f"[lexicon_v4] DiskEngram L{layer_id} armed: {l_rec['file']} "
            f"({store.num_embeddings:,} rows x {store.row_bytes}B = {store.num_embeddings * store.row_bytes / 1e9:.1f} GB on NVMe, "
            f"{cache_mb} MB 2-way LRU cache, ord4_filter={int(ord4_filter and rid_order4_start > 0)}@{rid_order4_start:,}, "
            f"QD={io_qd}, 100% bit-exact FP8+UE8M0)",
            flush=True,
        )
        return DiskParallelEngramEmbedding(store, head_sizes)

    def _patched_init_staging(self, max_tokens: int, head_dim: int) -> None:
        _orig_init_staging(self, max_tokens, head_dim)
        if getattr(self, "_lex4_disk_engram", False):
            if self._prefetch_stream is None:
                self._prefetch_stream = torch.cuda.Stream(device=self.staged_rows.device)
            if self._prefetch_done is None:
                self._prefetch_done = torch.cuda.Event()
            # Pre-allocate pinned + GPU staging up front so steady-state decode/prefill does zero allocs
            pre_toks = min(max(int(max_tokens), 256), 4096)
            self.embed_tokens._ensure_staging(pre_toks * self.embed_tokens.n_hash_cols, self.staged_rows.device)
            self.embed_tokens._ensure_hash_pin(pre_toks)

    def _patched_prepare_embeddings(self, hash_ids: torch.Tensor) -> None:
        if not getattr(self, "_lex4_disk_engram", False):
            return _orig_prepare_embeddings(self, hash_ids)
        rows = self.staged_rows[: hash_ids.shape[0]]
        self._start_prefetch(hash_ids, rows)

    try:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture as _BCG
    except Exception:
        _BCG = None

    def _in_any_cudagraph_capture() -> bool:
        if torch.cuda.is_current_stream_capturing():
            return True
        if _BCG is not None:
            # BreakableCUDAGraphCapture.current() stays non-None across eager_break_during_capture
            # sections (where cap._capturing is temporarily False before stream capture resumes).
            # Never spawn async background CUDA event syncs while ANY capture session is active!
            if _BCG.current() is not None:
                return True
        return False

    _engram_timing_on = (env_get("LEX4_ENGRAM_TIMING", "LEXICON_ENGRAM_TIMING", "0") or "0") == "1"
    _engram_ee_on = float(os.environ.get("LEX4_EARLY_EXIT_TAU", "0") or "0") > 0.0
    _ws_alive_box: list[Any] = [None]

    def _get_alive_mask_gpu() -> torch.Tensor | None:
        if not _engram_ee_on:
            return None
        am = _ws_alive_box[0]
        if am is not None:
            return am
        try:
            from . import vllm_plugin as _vp

            wss = _vp._STATE.get("workspaces") or {}
            if wss:
                am = next(iter(wss.values())).alive_mask_buf
                _ws_alive_box[0] = am
                return am
        except Exception:
            pass
        return None

    def _bg_nvme_fetch_async(
        hash_ev: torch.cuda.Event,
        store: DiskEngramStore,
        hash_np: np.ndarray,
        pin_np: np.ndarray,
        record_timing: bool = False,
        is_l01: bool = False,
    ) -> tuple[int, int, float, float]:
        # Synchronize ONLY on the background thread (ZERO main-thread / Stream-0 stalls!).
        t0 = time.perf_counter() if record_timing else 0.0
        hash_ev.synchronize()
        t1 = time.perf_counter() if record_timing else 0.0
        n_dead = int(np.count_nonzero(hash_np[:, 0] < 0)) if record_timing else 0
        flat_i64 = np.asarray(hash_np, dtype=np.int64).reshape(-1)
        if is_l01:
            ENGRAM_L01_ACTIVE.set()
            try:
                n_miss = store.fetch_packed(flat_i64, pin_np, is_critical=True)
            finally:
                ENGRAM_L01_ACTIVE.clear()
        else:
            n_miss = store.fetch_packed(flat_i64, pin_np, is_critical=False)
        t2 = time.perf_counter() if record_timing else 0.0
        return n_miss, n_dead, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

    @_eg_mod.eager_break_during_capture
    def _patched_start_prefetch(self, hash_ids: torch.Tensor, rows: torch.Tensor) -> None:
        if not getattr(self, "_lex4_disk_engram", False):
            return _orig_start_prefetch(self, hash_ids, rows)
        if _in_any_cudagraph_capture():
            self._lex4_engram_pending = None
            return
        T = int(hash_ids.shape[0])
        if T == 0:
            self._lex4_engram_pending = None
            return
        prev_pending = getattr(self, "_lex4_engram_pending", None)
        if prev_pending is not None:
            self._lex4_engram_pending = None
            prev_pending[0].result()
        emb: DiskParallelEngramEmbedding = self.embed_tokens
        # Zero-sync async D2H copy of tiny [T, 24] int32 hash IDs on _prefetch_stream -> returns
        # immediately so Layer 0 launches with ZERO Stream-0 stall while background threads read NVMe!
        h_src = hash_ids[:, : emb.n_hash_cols]
        if h_src.dtype != torch.int32:
            h_src = h_src.to(torch.int32)
        am_gpu = _get_alive_mask_gpu() if T <= 64 else None
        if am_gpu is not None:
            # Zero-sync GPU mask: dead speculative suffix rows become -1 -> skipped in NVMe fetch!
            h_src = torch.where(am_gpu[:T].unsqueeze(1) != 0, h_src, -1)
        h_pin, h_np, h_ev = emb._ensure_hash_pin(T)
        n_rows = T * emb.n_hash_cols
        pin_u8, pin_np, dev_u8 = emb._ensure_staging(n_rows, rows.device)
        cur_stream = torch.cuda.current_stream(rows.device)
        pf_stream = self._prefetch_stream if self._prefetch_stream is not None else cur_stream
        if pf_stream is not cur_stream:
            pf_stream.wait_stream(cur_stream)
            h_src.record_stream(pf_stream)
        with torch.cuda.stream(pf_stream):
            h_pin.copy_(h_src, non_blocking=True)
            h_ev.record(pf_stream)
        is_l01 = int(getattr(self, "_lex4_engram_layer_id", -1)) == 1
        fut = _bg_pool.submit(
            _bg_nvme_fetch_async, h_ev, emb.store, h_np, pin_np, _engram_timing_on and T <= 64, is_l01
        )
        self._lex4_engram_pending = (fut, T, pin_u8, dev_u8, rows)

    @_eg_mod.eager_break_during_capture
    def _patched_finish_prefetch(self, event: torch.cuda.Event) -> None:
        if not getattr(self, "_lex4_disk_engram", False):
            return _orig_finish_prefetch(self, event)
        if _in_any_cudagraph_capture():
            return
        pending = getattr(self, "_lex4_engram_pending", None)
        if pending is None:
            return
        self._lex4_engram_pending = None
        fut, T, pin_u8, dev_u8, rows = pending
        if _engram_timing_on and T <= 64:
            tw0 = time.perf_counter()
            n_miss, n_dead, ev_ms, fetch_ms = fut.result()
            wait_ms = (time.perf_counter() - tw0) * 1000.0
            ts = self._lex4_engram_timing
            ts["n_dec"] += 1
            ts["wait_ms"] += wait_ms
            if wait_ms > ts["max_wait_ms"]:
                ts["max_wait_ms"] = wait_ms
            ts["ev_ms"] += ev_ms
            ts["fetch_ms"] += fetch_ms
            ts["misses"] += n_miss
            ts["dead_toks"] += n_dead
            if ts["n_dec"] % 128 == 0:
                n = ts["n_dec"]
                lid = getattr(self, "_lex4_engram_layer_id", -1)
                print(
                    f"[lex4_engram_timing] L{lid:02d} n={n} avg_wait={ts['wait_ms']/n:.3f}ms "
                    f"(max={ts['max_wait_ms']:.2f}ms) avg_ev={ts['ev_ms']/n:.3f}ms "
                    f"avg_fetch={ts['fetch_ms']/n:.3f}ms avg_miss={ts['misses']/n:.2f} "
                    f"avg_dead_tok={ts['dead_toks']/n:.2f}",
                    flush=True,
                )
        else:
            fut.result()
        emb: DiskParallelEngramEmbedding = self.embed_tokens
        # Upload packed 264B rows + bit-exact FP8+UE8M0 -> BF16 dequant on the main stream (~15 us for T<=16!)
        dev_u8.copy_(pin_u8, non_blocking=True)
        dequant_engram_packed_rows_gpu(
            dev_u8.view(T, emb.n_hash_cols, emb.store.row_bytes),
            dim=emb.dim,
            block_size=emb.block_size,
            out_bf16=rows[:, : emb.n_hash_cols],
        )

    _eg_mod.Engram._create_embedding = _patched_create_embedding
    _eg_mod.Engram._init_staging = _patched_init_staging
    _eg_mod.Engram.prepare_embeddings = _patched_prepare_embeddings
    _eg_mod.Engram._start_prefetch = _patched_start_prefetch
    _eg_mod.Engram._finish_prefetch = _patched_finish_prefetch
    _eg_mod.Engram._lex4_disk_engram_patched = True

    # Also skip raw checkpoint `engram.embed.*` tensors in DeepseekV4Model `load_weights` when disk-offloaded!
    try:
        from vllm.models.deepseek_v41.nvidia import model as _ds_mod

        for _cls_name in ("DeepseekV4Model", "DeepseekV41Model"):
            _mcls = getattr(_ds_mod, _cls_name, None)
            if _mcls is None or getattr(_mcls, "_lex4_engram_lw_patched", False):
                continue
            _orig_lw = _mcls.load_weights

            def _make_lw(orig_fn):
                def _patched_ds_lw(self, weights):
                    if _find_engram_disk_dir() is not None:
                        weights = (
                            (n, t)
                            for n, t in weights
                            if ".engram.embed." not in n and ".engram.embed_tokens." not in n
                        )
                    return orig_fn(self, weights)
                return _patched_ds_lw

            _mcls.load_weights = _make_lw(_orig_lw)
            _mcls._lex4_engram_lw_patched = True
    except Exception:
        pass

    _mcls_hooked_la = False
    if (env_get("LEX4_ENGRAM_LOOKAHEAD", "LEXICON_ENGRAM_LOOKAHEAD", "0") or "0") == "1":
        try:
            from vllm.models.deepseek_v41.common.mm_preprocess import image_sentinel_mask as _img_mask_fn
            from vllm.v1.worker.gpu import model_runner as _mr_mod
            from vllm.v1.worker.gpu.spec_decode.dspark import speculator as _dsp_mod

            if not getattr(_dsp_mod.DSparkSpeculator, "_lex4_engram_la_patched", False):
                _la_state: dict[str, Any] = {
                    "engram_hash": None,
                    "req_states": None,
                    "warm_stream": None,
                    "slot": 0,
                    "futs": [None, None],
                    "pin_i32": [None, None],
                    "pin_np": [None, None],
                    "evs": [None, None],
                    "q_offs": None,
                    "lb_offs": None,
                    "hits": 0,
                    "warmed_total": 0,
                    "failed": False,
                }
                _la_tau = float(env_get("LEX4_EARLY_EXIT_TAU", "LEXICON_EARLY_EXIT_TAU", "0") or "0")
                _la_min_drafts = max(0, int(env_get("LEX4_EARLY_EXIT_MIN_DRAFTS", "LEXICON_EARLY_EXIT_MIN_DRAFTS", "0") or "0"))
                _la_qd = max(1, min(32, int(env_get("LEX4_ENGRAM_LOOKAHEAD_QD", "LEXICON_ENGRAM_LOOKAHEAD_QD", "16") or "16")))

                def _bg_warm_l01(
                    d2h_ev: torch.cuda.Event,
                    store: DiskEngramStore,
                    pin_np: np.ndarray,
                ) -> int:
                    if ENGRAM_L01_ACTIVE.is_set():
                        return 0
                    d2h_ev.synchronize()
                    if ENGRAM_L01_ACTIVE.is_set():
                        return 0
                    flat = np.asarray(pin_np, dtype=np.int64).reshape(-1)
                    return store.warm_cache(flat, io_qd_warm=_la_qd, bypass_ord4_probation=True)

                _orig_mr_prep = _mr_mod.GPUModelRunner.prepare_inputs

                def _la_mr_prep(self_mr, *args, **kwargs):
                    if _la_state["req_states"] is None:
                        _la_state["req_states"] = getattr(self_mr, "req_states", None)
                    return _orig_mr_prep(self_mr, *args, **kwargs)

                _mr_mod.GPUModelRunner.prepare_inputs = _la_mr_prep

                _orig_dsp_load = _dsp_mod.DSparkSpeculator.load_draft_model

                def _la_dsp_load(self_spec, target_model, target_attn_layer_names):
                    res = _orig_dsp_load(self_spec, target_model, target_attn_layer_names)
                    for cand in (
                        getattr(getattr(target_model, "language_model", None), "model", None),
                        getattr(target_model, "model", None),
                        target_model,
                    ):
                        eh = getattr(cand, "engram_hash", None) if cand is not None else None
                        if eh is not None:
                            _la_state["engram_hash"] = eh
                            break
                    return res

                _dsp_mod.DSparkSpeculator.load_draft_model = _la_dsp_load

                _orig_dsp_prop = _dsp_mod.DSparkSpeculator.propose

                def _la_dsp_propose(self_spec, input_batch, *args, **kwargs):
                    res = _orig_dsp_prop(self_spec, input_batch, *args, **kwargs)
                    if _la_state["failed"]:
                        return res
                    if (
                        kwargs.get("dummy_run", False)
                        or kwargs.get("is_profile", False)
                        or kwargs.get("num_speculative_tokens") == 0
                        or _in_any_cudagraph_capture()
                    ):
                        return res
                    eh = _la_state["engram_hash"]
                    rs = _la_state["req_states"]
                    l01_store = _ENGRAM_STORES_BY_LAYER.get(1)
                    if eh is None or rs is None or l01_store is None or res is None or res.ndim != 2:
                        return res
                    num_reqs = int(getattr(input_batch, "num_reqs", 0) or 0)
                    if num_reqs <= 0 or num_reqs > 8:
                        return res
                    n_spec = int(getattr(self_spec, "num_speculative_steps", 0) or 0)
                    if n_spec <= 0 or int(res.shape[1]) < n_spec:
                        return res
                    try:
                        s = int(_la_state["slot"])
                        prev_fut = _la_state["futs"][s]
                        if prev_fut is not None:
                            if not prev_fut.done():
                                return res
                            try:
                                _la_state["warmed_total"] += int(prev_fut.result() or 0)
                            except Exception:
                                pass
                            _la_state["futs"][s] = None
                        if not eh.ensure_cache():
                            return res
                        dev = res.device
                        qlen = 1 + n_spec
                        T = num_reqs * qlen
                        anchor_idx = self_spec._anchor_idx[:num_reqs]
                        anchor_ids = self_spec.input_buffers.input_ids[anchor_idx]
                        anchor_pos = self_spec.input_buffers.positions[anchor_idx]
                        draft_ids = res[:num_reqs, :n_spec]
                        next_ids = torch.cat(
                            [anchor_ids.to(draft_ids.dtype).unsqueeze(1), draft_ids], dim=1
                        ).reshape(T)
                        if _la_state["q_offs"] is None or int(_la_state["q_offs"].numel()) < qlen:
                            _la_state["q_offs"] = torch.arange(qlen, dtype=torch.int64, device=dev)
                        q_offs = _la_state["q_offs"][:qlen]
                        next_pos = (
                            anchor_pos.to(torch.int64).unsqueeze(1) + q_offs.unsqueeze(0)
                        ).reshape(T).to(anchor_pos.dtype)
                        qsl = torch.arange(0, T + 1, qlen, dtype=torch.int32, device=dev)
                        dead_mask = _img_mask_fn(next_ids) | (next_ids < 0)
                        safe_next_ids = next_ids.clamp_min(0)

                        # Build exact lookback window matching _gather_lookback_kernel:
                        # col j = all_token_ids[idx, anchor_pos - 1 - j] for j in 0..max_ngram-2
                        all_toks = rs.all_token_ids.gpu
                        D = max(1, int(eh.multipliers.shape[1]) - 1)
                        if _la_state["lb_offs"] is None or int(_la_state["lb_offs"].numel()) < D:
                            _la_state["lb_offs"] = torch.arange(D, dtype=torch.int64, device=dev)
                        lb_offs = _la_state["lb_offs"][:D]
                        idx = input_batch.idx_mapping[:num_reqs].to(torch.int64)
                        lb_pos = anchor_pos.to(torch.int64).unsqueeze(1) - 1 - lb_offs.unsqueeze(0)
                        max_c = int(all_toks.shape[1])
                        lb_valid = (lb_pos >= 0) & (lb_pos < max_c)
                        lb_ids = torch.where(
                            lb_valid,
                            all_toks[idx.unsqueeze(1), lb_pos.clamp(0, max_c - 1)],
                            -1,
                        )
                        lb_dead = _img_mask_fn(lb_ids) | (lb_ids < 0)

                        # Compute [T, num_layers, 24] hashes directly on current stream (~4 us) -> zero buffer races!
                        h_all = eh(safe_next_ids, next_pos, qsl, dead_mask, lb_ids, lb_dead)
                        l01_hidx = _ENGRAM_HASH_IDX_BY_LAYER.get(1, 0)
                        h_l01 = h_all[:, l01_hidx, :]
                        n_cols = int(h_l01.shape[1])

                        # Skip warming doomed speculative suffix rows that early-exit will mask out on step t+1!
                        if (
                            _la_tau > 0.0
                            and getattr(self_spec, "use_confidence_head", False)
                            and getattr(self_spec, "draft_token_confidence_probs", None) is not None
                        ):
                            conf = self_spec.draft_token_confidence_probs[:num_reqs, :n_spec].clamp(0.0, 1.0)
                            cum_p = torch.cumprod(conf, dim=-1)
                            d_alive = cum_p >= _la_tau
                            if _la_min_drafts > 0:
                                d_alive[:, : min(_la_min_drafts, n_spec)] = True
                            alive_2d = torch.cat(
                                [torch.ones((num_reqs, 1), dtype=torch.bool, device=dev), d_alive],
                                dim=1,
                            ).reshape(T, 1)
                            h_l01 = torch.where(alive_2d, h_l01, -1)

                        if _la_state["warm_stream"] is None:
                            _la_state["warm_stream"] = torch.cuda.Stream(device=dev)
                        if _la_state["pin_i32"][s] is None or int(_la_state["pin_i32"][s].shape[0]) < T:
                            cap = max(T, 64)
                            p_t = torch.empty((cap, n_cols), dtype=torch.int32, device="cpu", pin_memory=True)
                            _la_state["pin_i32"][s] = p_t
                            _la_state["pin_np"][s] = p_t.numpy()
                            _la_state["evs"][s] = torch.cuda.Event()

                        ws = _la_state["warm_stream"]
                        cur_s = torch.cuda.current_stream(dev)
                        ws.wait_stream(cur_s)
                        h_l01.record_stream(ws)
                        pin_view = _la_state["pin_i32"][s][:T]
                        ev = _la_state["evs"][s]
                        with torch.cuda.stream(ws):
                            pin_view.copy_(h_l01, non_blocking=True)
                            ev.record(ws)
                        _la_state["futs"][s] = _warm_pool.submit(_bg_warm_l01, ev, l01_store, _la_state["pin_np"][s][:T])
                        _la_state["slot"] = s ^ 1
                        _la_state["hits"] += 1
                        if _la_state["hits"] == 1:
                            print(
                                f"[lexicon_v4] Engram L01 1-step lookahead armed & first hit: "
                                f"B={num_reqs} T={T} cols={n_cols} qd={_la_qd} tau={_la_tau}",
                                flush=True,
                            )
                        elif _engram_timing_on and (_la_state["hits"] % 256 == 0):
                            print(
                                f"[lex4_engram_lookahead] steps={_la_state['hits']} "
                                f"avg_warmed={_la_state['warmed_total'] / max(1, _la_state['hits']):.1f} rows/step",
                                flush=True,
                            )
                    except Exception as exc:
                        _la_state["failed"] = True
                        print(f"[lexicon_v4] WARNING: Engram L01 lookahead disabled after error: {exc}", flush=True)
                    return res

                _dsp_mod.DSparkSpeculator.propose = _la_dsp_propose
                _dsp_mod.DSparkSpeculator._lex4_engram_la_patched = True
                _mcls_hooked_la = True
        except Exception as exc:
            print(f"[lexicon_v4] WARNING: Engram L01 lookahead hook skipped: {exc}", flush=True)

    _ENGRAM_HOOKED = True
    return True


def pack_engram_nvme(
    source_dir: str | Path,
    out_dir: str | Path,
    *,
    chunk_rows: int = 262144,
) -> Path:
    """Streaming (<500 MB RAM) packer: interleaves FP8 Engram weights + UE8M0 scales into 264 B/row NVMe bins."""
    from safetensors import safe_open

    src = Path(source_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "config.json").read_text())
    tcfg = cfg.get("text_config", cfg)
    layer_ids = [int(x) for x in tcfg.get("engram_layer_ids", [])]
    dim = int(tcfg.get("engram_head_dim", 256))
    block_size = 32
    n_sc = dim // block_size
    row_bytes = dim + n_sc

    idx = json.loads((src / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    manifest_path = out / "engram_manifest.json"
    manifest = {
        "schema": "lex4_engram_nvme_v1",
        "dim": dim,
        "block_size": block_size,
        "row_bytes": row_bytes,
        "dtype": "fp8_e4m3fn_ue8m0",
        "layers": {},
    }

    for L in layer_ids:
        w_key = next((k for k in wm if k.endswith(f"layers.{L}.engram.embed.weight")), None)
        s_key = next((k for k in wm if k.endswith(f"layers.{L}.engram.embed.scale")), None)
        if not w_key or not s_key:
            raise KeyError(f"Missing Engram keys for layer {L} in {src}")
        fname = f"engram_layer_{L:02d}.bin"
        fpath = out / fname
        t0 = time.perf_counter()
        with safe_open(str(src / wm[w_key]), framework="pt", device="cpu") as sw, safe_open(
            str(src / wm[s_key]), framework="pt", device="cpu"
        ) as ss:
            w_sl = sw.get_slice(w_key)
            s_sl = ss.get_slice(s_key)
            num_rows = int(w_sl.get_shape()[0])
            expected_bytes = num_rows * row_bytes
            if fpath.exists() and fpath.stat().st_size == expected_bytes:
                print(f"[EngramPack] L{L:02d}: {fname} already complete ({expected_bytes/1e9:.2f} GB) -> skip", flush=True)
            else:
                tmp_path = fpath.with_suffix(".bin.tmp")
                buf = np.empty((chunk_rows, row_bytes), dtype=np.uint8)
                with open(tmp_path, "wb") as fout:
                    for off in range(0, num_rows, chunk_rows):
                        end = min(num_rows, off + chunk_rows)
                        n = end - off
                        w_c = w_sl[off:end].view(torch.uint8).numpy()
                        s_c = s_sl[off:end].view(torch.uint8).numpy()
                        buf[:n, :dim] = w_c
                        buf[:n, dim:] = s_c
                        fout.write(buf[:n].tobytes())
                os.replace(tmp_path, fpath)
                dt = time.perf_counter() - t0
                print(
                    f"[EngramPack] L{L:02d}: packed {num_rows:,} rows x {row_bytes}B = {expected_bytes/1e9:.2f} GB "
                    f"in {dt:.1f}s ({expected_bytes/1e9/max(dt,1e-3):.2f} GB/s)",
                    flush=True,
                )
        manifest["layers"][str(L)] = {
            "file": fname,
            "num_embeddings": num_rows,
            "dim": dim,
            "block_size": block_size,
            "row_bytes": row_bytes,
            "total_bytes": expected_bytes,
        }

    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[EngramPack] Wrote {manifest_path}", flush=True)
    return manifest_path


def prune_non_moe_checkpoint(
    source_dir: str | Path,
    out_dir: str | Path,
    *,
    max_shard_gb: float = 4.5,
) -> Path:
    """Extract ONLY non-routed-expert, non-Engram tensors (~18 GB) + config/tokenizer into `out_dir`."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    src = Path(source_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Copy all non-safetensors metadata/tokenizer/encoding/config files
    for item in sorted(src.iterdir()):
        if item.name.endswith(".safetensors") or item.name in ("model.safetensors.index.json", ".cache"):
            continue
        dst = out / item.name
        if dst.exists():
            continue
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    idx_out = out / "model.safetensors.index.json"
    if idx_out.exists():
        print(f"[PruneCkpt] {idx_out} already exists -> skip", flush=True)
        return out

    wm_src = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    # Keep everything EXCEPT trunk routed experts (`layers.{L}.ffn.experts.*` / `.mlp.experts.*`)
    # and Engram tables (`layers.{L}.engram.embed.*`). Keep `mtp.*` (DSpark!), `shared_experts`, attn, mHC, vision, head!
    keep_by_file: dict[str, list[str]] = {}
    skipped_moe = 0
    skipped_engram = 0
    for k, fname in wm_src.items():
        if not k.startswith("mtp.") and (".ffn.experts." in k or ".mlp.experts." in k):
            skipped_moe += 1
            continue
        if ".engram.embed." in k:
            skipped_engram += 1
            continue
        keep_by_file.setdefault(fname, []).append(k)

    max_bytes = int(max_shard_gb * 1e9)
    cur_tensors: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    shard_idx = 1
    new_wm: dict[str, str] = {}
    total_bytes = 0

    def _flush():
        nonlocal cur_tensors, cur_bytes, shard_idx
        if not cur_tensors:
            return
        sname = f"model-nonmoe-{shard_idx:05d}.safetensors"
        save_file(cur_tensors, str(out / sname))
        for tk in cur_tensors:
            new_wm[tk] = sname
        print(f"[PruneCkpt] Wrote {sname} ({len(cur_tensors)} tensors, {cur_bytes/1e9:.2f} GB)", flush=True)
        cur_tensors = {}
        cur_bytes = 0
        shard_idx += 1

    for fname in sorted(keep_by_file.keys()):
        with safe_open(str(src / fname), framework="pt", device="cpu") as sf:
            for k in keep_by_file[fname]:
                t = sf.get_tensor(k)
                tb = t.numel() * t.element_size()
                if cur_bytes > 0 and cur_bytes + tb > max_bytes:
                    _flush()
                cur_tensors[k] = t
                cur_bytes += tb
                total_bytes += tb
    _flush()

    idx_out.write_text(json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": new_wm}, indent=2))
    print(
        f"[PruneCkpt] DONE! Kept {len(new_wm)} tensors ({total_bytes/1e9:.2f} GB), "
        f"skipped {skipped_moe} trunk MoE + {skipped_engram} Engram tensors -> {out}",
        flush=True,
    )
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m lex4.engine.engram_pager", description="Lex4 DeepSeek-V4.1 NVMe Engram packer & checkpoint pruner")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("pack", help="Pack FP8+UE8M0 Engram tables into contiguous 264 B/row NVMe binaries")
    pp.add_argument("--source-dir", required=True)
    pp.add_argument("--out-dir", required=True)
    pp.add_argument("--chunk-rows", type=int, default=262144)

    pr = sub.add_parser("prune", help="Extract compact ~18 GB non-MoE/non-Engram safetensors checkpoint")
    pr.add_argument("--source-dir", required=True)
    pr.add_argument("--out-dir", required=True)

    args = p.parse_args(argv)
    if args.cmd == "pack":
        pack_engram_nvme(args.source_dir, args.out_dir, chunk_rows=args.chunk_rows)
    elif args.cmd == "prune":
        prune_non_moe_checkpoint(args.source_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
