"""Lexicon v4 Universal Self-Describing Binary Container Format (.lex4).

100% model-agnostic (GLM, DeepSeek, Qwen3-MoE, Llama-4, Mixtral, OLMoE) and dual-purpose:
  - One single on-disk file per MoE layer IS BOTH the canonical compressed checkpoint AND the
    O_DIRECT page-aligned zero-prep GPU paging file (eliminating v1-v3's 2x disk duplication!).
  - Every expert payload starts on an exact 4096-byte O_DIRECT block boundary and holds pre-tiled
    K-contiguous `[K//64, N, ...]` bit-planes + `[K//128, N]` FP8/FP16 scales ready for direct H2D
    Copy-Engine DMA into GPU tables and zero-unpack Blackwell PTX `mma.m16n8k32` execution across
    all 5 half-bit tiers (2.0 / 2.5 / 3.0 / 3.5 / 4.0 bpw, all <=4 KiB FP8 LUTs).
  - Native TP=1/2/4/8 sharding: splitting along `intermediate_size` requires zero re-quantization.
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

MAGIC = b"LEX4"
VERSION = 1
VERSION_TRELLIS = 2
VERSION_TRELLIS_V3 = 3
SUPPORTED_VERSIONS = (1, 2, 3)
BLOCK_ALIGN = 4096

TIER_SPECS = {
    0: {"name": "sym8d_16", "bpw": 2.0, "vec_dim": 8, "full_sign": False, "n_centroids": 512},
    1: {"name": "sym4d_10", "bpw": 2.5, "vec_dim": 4, "full_sign": True, "n_centroids": 64},
    2: {"name": "sym4d_12", "bpw": 3.0, "vec_dim": 4, "full_sign": True, "n_centroids": 256},
    3: {"name": "sym4d_14", "bpw": 3.5, "vec_dim": 4, "full_sign": True, "n_centroids": 1024},
    4: {"name": "sym2d_8",  "bpw": 4.0, "vec_dim": 2, "full_sign": True, "n_centroids": 64},
}

TRELLIS_TIER_SPECS = {
    0: {"name": "trellis_l14_20", "bpw": 2.0, "vec_dim": 2, "b_step": 4, "n_centroids": 256},
    1: {"name": "trellis_l14_25", "bpw": 2.5, "vec_dim": 2, "b_step": 5, "n_centroids": 256},
    2: {"name": "trellis_l14_30", "bpw": 3.0, "vec_dim": 2, "b_step": 6, "n_centroids": 256},
    3: {"name": "trellis_l14_35", "bpw": 3.5, "vec_dim": 2, "b_step": 7, "n_centroids": 256},
    4: {"name": "trellis_l14_40", "bpw": 4.0, "vec_dim": 2, "b_step": 8, "n_centroids": 256},
}

TRELLIS_V3_TIER_SPECS = {
    0: {"name": "trellis_v3_20", "bpw": 2.0, "vec_dim": 2, "b_step": 4,  "n_centroids": 256},
    1: {"name": "trellis_v3_25", "bpw": 2.5, "vec_dim": 2, "b_step": 5,  "n_centroids": 256},
    2: {"name": "trellis_v3_30", "bpw": 3.0, "vec_dim": 2, "b_step": 6,  "n_centroids": 256},
    3: {"name": "trellis_v3_35", "bpw": 3.5, "vec_dim": 2, "b_step": 7,  "n_centroids": 256},
    4: {"name": "trellis_v3_40", "bpw": 4.0, "vec_dim": 2, "b_step": 8,  "n_centroids": 256},
    5: {"name": "trellis_v3_45", "bpw": 4.5, "vec_dim": 2, "b_step": 9,  "n_centroids": 256},
    6: {"name": "trellis_v3_50", "bpw": 5.0, "vec_dim": 2, "b_step": 10, "n_centroids": 256},
}


def is_trellis_codec(codec: str) -> bool:
    return codec in ("trellis_l14", "trellis_l14_v3")


def codec_num_tiers(codec: str) -> int:
    return 7 if codec == "trellis_l14_v3" else 5


def align_up(n: int, align: int = BLOCK_ALIGN) -> int:
    return ((int(n) + align - 1) // align) * align


def matrix_payload_bytes(
    N: int,
    K: int,
    tier: int,
    group_size: int = 0,
    scale_bytes: int = 2,
    codec: str = "symvq",
) -> int:
    """Exact byte length of one packed [N, K] matrix (planes + scales, each plane 16-byte aligned)."""
    assert K % 64 == 0
    if group_size > 0:
        assert K % group_size == 0
    if is_trellis_codec(codec):
        assert K % 128 == 0
        K128 = K // 128
        W64 = 4 + int(tier)
        planes_b = align_up(K128 * W64 * N * 8, 16)
    else:
        K64 = K // 64
        if tier == 0:    # Sym8D-16 (2.00 bpw): p0 [K//64, N, 8] uint16
            planes_b = align_up(K64 * N * 8 * 2, 16)
        elif tier == 1:  # Sym4D-10 (2.50 bpw): p0 [K//64, N, 16] u8 + p1 [K//64, N] i32
            planes_b = align_up(K64 * N * 16, 16) + align_up(K64 * N * 4, 16)
        elif tier == 2:  # Sym4D-12 (3.00 bpw): p0 [K//64, N, 16] u8 + p1 [K//64, N] i64
            planes_b = align_up(K64 * N * 16, 16) + align_up(K64 * N * 8, 16)
        elif tier == 3:  # Sym4D-14 (3.50 bpw): p0 [K//64, N, 16] u8 + p1 [K//64, N] i64 + p2 [K//64, N] i32
            planes_b = align_up(K64 * N * 16, 16) + align_up(K64 * N * 8, 16) + align_up(K64 * N * 4, 16)
        elif tier == 4:  # Sym2D-8  (4.00 bpw): p0 [K//64, N, 32] u8
            planes_b = align_up(K64 * N * 32, 16)
        else:
            raise ValueError(f"Unknown Lexicon v4 tier: {tier}")
    n_groups = 1 if group_size <= 0 else (K // group_size)
    sc_b = align_up(n_groups * N * scale_bytes, 16)
    return planes_b + sc_b


def serialize_matrix_payload(
    N: int,
    K: int,
    tier: int,
    p0: torch.Tensor | np.ndarray,
    p1: torch.Tensor | np.ndarray | None,
    p2: torch.Tensor | np.ndarray | None,
    w_sc: torch.Tensor | np.ndarray,
    group_size: int = 0,
    scale_bytes: int = 2,
    codec: str = "symvq",
) -> bytes:
    """Serialize pre-tiled GPU/CPU planes + scales into canonical 16-byte-aligned `.lex4` bytes."""
    parts: list[bytes] = []

    def _add(arr):
        if isinstance(arr, torch.Tensor):
            raw = arr.detach().cpu().contiguous().numpy().tobytes()
        else:
            raw = np.ascontiguousarray(arr).tobytes()
        parts.append(raw)
        pad = align_up(len(raw), 16) - len(raw)
        if pad:
            parts.append(b"\x00" * pad)

    _add(p0)
    if not is_trellis_codec(codec):
        if tier in (1, 2, 3):
            assert p1 is not None
            _add(p1)
        if tier == 3:
            assert p2 is not None
            _add(p2)
    _add(w_sc)
    blob = b"".join(parts)
    exp = matrix_payload_bytes(N, K, tier, group_size=group_size, scale_bytes=scale_bytes, codec=codec)
    assert len(blob) == exp, f"Payload size mismatch for codec={codec} tier={tier} ({N}x{K}): got {len(blob)}, expected {exp}"
    return blob


def deserialize_matrix_payload(
    buf: bytes | bytearray | memoryview,
    offset: int,
    N: int,
    K: int,
    tier: int,
    group_size: int = 0,
    scale_bytes: int = 2,
    codec: str = "symvq",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray, int]:
    """Zero-copy unpack one matrix from `.lex4` raw expert payload -> `(p0, p1, p2, w_sc, next_off)`."""
    mv = memoryview(buf)
    cur = offset

    def _take(shape, dtype):
        nonlocal cur
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        arr = np.frombuffer(mv[cur:cur + nbytes], dtype=dtype).reshape(shape)
        cur += align_up(nbytes, 16)
        return arr

    if is_trellis_codec(codec):
        K128 = K // 128
        W64 = 4 + int(tier)
        p0 = _take((K128, W64, N), np.int64)
        p1 = p2 = None
    else:
        K64 = K // 64
        if tier == 0:
            p0 = _take((K64, N, 8), np.uint16)
            p1 = p2 = None
        elif tier == 1:
            p0 = _take((K64, N, 16), np.uint8)
            p1 = _take((K64, N), np.int32)
            p2 = None
        elif tier == 2:
            p0 = _take((K64, N, 16), np.uint8)
            p1 = _take((K64, N), np.int64)
            p2 = None
        elif tier == 3:
            p0 = _take((K64, N, 16), np.uint8)
            p1 = _take((K64, N), np.int64)
            p2 = _take((K64, N), np.int32)
        elif tier == 4:
            p0 = _take((K64, N, 32), np.uint8)
            p1 = p2 = None
        else:
            raise ValueError(f"Unknown Lexicon v4 tier: {tier}")

    n_groups = 1 if group_size <= 0 else (K // group_size)
    sc_dt = np.float16 if scale_bytes == 2 else np.uint8
    sc_shape = (N,) if n_groups == 1 else (n_groups, N)
    w_sc = _take(sc_shape, sc_dt)
    return p0, p1, p2, w_sc, cur


def expert_payload_bytes(H: int, I: int, tier_fc1: int, tier_fc2: int,
                         group_size: int = 0, scale_bytes: int = 2, gated: bool = True,
                         codec: str = "symvq") -> int:
    """Exact byte length of one expert (gate_up [2*I, H] + down [H, I]) before 4 KiB O_DIRECT pad."""
    fc1_n = (2 * I) if gated else I
    b1 = matrix_payload_bytes(fc1_n, H, tier_fc1, group_size, scale_bytes, codec=codec)
    b2 = matrix_payload_bytes(H, I, tier_fc2, group_size, scale_bytes, codec=codec)
    return b1 + b2


@dataclass
class LayerHeader:
    magic: str
    version: int
    model_arch: str
    layer_index: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    activation: str
    swiglu_limit: float | None
    gated: bool
    group_size: int
    scale_dtype: str
    tp_size: int
    tp_rank: int
    rotation: dict[str, Any]
    codebooks: dict[str, Any]
    residual_6a: dict[str, Any] | None
    experts: list[dict[str, Any]]
    data_offset: int

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LayerHeader":
        return cls(**d)


def write_v4_layer(
    path: str,
    *,
    model_arch: str,
    layer_index: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    activation: str = "silu",
    swiglu_limit: float | None = None,
    gated: bool = True,
    group_size: int = 0,
    scale_dtype: str = "float16",
    tp_size: int = 1,
    tp_rank: int = 0,
    s_in: np.ndarray,
    s_mid: np.ndarray,
    codebooks_blob: dict[int, tuple[np.ndarray, float]],
    expert_blobs: list[tuple[int, int, bytes]],
    residual_6a_blobs: tuple[int, np.ndarray, np.ndarray] | None = None,
    codec: str = "symvq",
) -> dict[str, Any]:
    """Write a self-describing, O_DIRECT-aligned `.lex4` layer file atomically.

    `codec`: `"symvq"` (version 1), `"trellis_l14"` (version 2), or `"trellis_l14_v3"` (version 3).
    `expert_blobs`: list of length `num_experts`, each `(tier_fc1, tier_fc2, raw_payload_bytes)`.
    """
    assert len(expert_blobs) == num_experts
    if codec == "trellis_l14_v3":
        ver_num = VERSION_TRELLIS_V3
        specs_map = TRELLIS_V3_TIER_SPECS
    elif codec == "trellis_l14":
        ver_num = VERSION_TRELLIS
        specs_map = TRELLIS_TIER_SPECS
    else:
        ver_num = VERSION
        specs_map = TIER_SPECS
    # Build metadata blob (signs + codebooks + optional #6A) stored right after JSON header
    meta_parts: list[bytes] = []
    meta_cursor = 0

    def _add_meta(arr: np.ndarray) -> tuple[int, int]:
        nonlocal meta_cursor
        raw = np.ascontiguousarray(arr).tobytes()
        off = align_up(meta_cursor, 64)
        if off > meta_cursor:
            meta_parts.append(b"\x00" * (off - meta_cursor))
        meta_parts.append(raw)
        meta_cursor = off + len(raw)
        return off, len(raw)

    sin_off, sin_len = _add_meta(s_in.astype(np.int8))
    smid_off, smid_len = _add_meta(s_mid.astype(np.int8))
    rot_meta = {"type": "shared_rht128", "s_in_off": sin_off, "s_in_len": sin_len, "s_mid_off": smid_off, "s_mid_len": smid_len}

    cb_meta: dict[str, Any] = {}
    for tid, (cb_arr, cb_sc) in sorted(codebooks_blob.items()):
        if codec == "trellis_l14_v3":
            co, cl = _add_meta(cb_arr.astype(np.uint16))
            cb_meta[str(tid)] = {
                **specs_map[tid], "offset": co, "length": cl, "cb_scale": float(cb_sc), "lut_dtype": "bfloat16"
            }
        else:
            co, cl = _add_meta(cb_arr.astype(np.uint8))
            cb_meta[str(tid)] = {**specs_map[tid], "offset": co, "length": cl, "cb_scale": float(cb_sc)}

    r6a_meta = None
    if residual_6a_blobs is not None:
        rank, a_arr, b_arr = residual_6a_blobs
        ao, al = _add_meta(a_arr)
        bo, bl = _add_meta(b_arr)
        r6a_meta = {"rank": int(rank), "dtype": str(a_arr.dtype), "a_off": ao, "a_len": al, "b_off": bo, "b_len": bl}

    meta_bytes = b"".join(meta_parts)

    # First-pass header size estimate to place expert region on exact 4096-byte O_DIRECT boundary
    dummy_experts = [
        {"id": e, "tier_fc1": t1, "tier_fc2": t2, "offset": 10**12, "length": len(raw), "padded": align_up(len(raw))}
        for e, (t1, t2, raw) in enumerate(expert_blobs)
    ]
    header_stub = LayerHeader(
        magic="LEX4", version=ver_num, model_arch=model_arch, layer_index=layer_index,
        hidden_size=hidden_size, intermediate_size=intermediate_size, num_experts=num_experts,
        top_k=top_k, activation=activation, swiglu_limit=swiglu_limit, gated=gated,
        group_size=group_size, scale_dtype=scale_dtype, tp_size=tp_size, tp_rank=tp_rank,
        rotation=rot_meta, codebooks=cb_meta, residual_6a=r6a_meta,
        experts=dummy_experts, data_offset=10**12,
    )
    stub_json = json.dumps(header_stub.to_dict()).encode("utf-8")
    meta_offset = align_up(16 + len(stub_json) + 1024, 64)
    data_offset = align_up(meta_offset + len(meta_bytes), BLOCK_ALIGN)

    # Exact O_DIRECT-aligned offsets for every expert
    cur = data_offset
    experts_meta = []
    for e, (t1, t2, raw) in enumerate(expert_blobs):
        pad = align_up(len(raw), BLOCK_ALIGN)
        experts_meta.append({"id": e, "tier_fc1": int(t1), "tier_fc2": int(t2), "offset": cur, "length": len(raw), "padded": pad})
        cur += pad

    header = LayerHeader(
        magic="LEX4", version=ver_num, model_arch=model_arch, layer_index=layer_index,
        hidden_size=hidden_size, intermediate_size=intermediate_size, num_experts=num_experts,
        top_k=top_k, activation=activation, swiglu_limit=swiglu_limit, gated=gated,
        group_size=group_size, scale_dtype=scale_dtype, tp_size=tp_size, tp_rank=tp_rank,
        rotation=rot_meta, codebooks=cb_meta, residual_6a=r6a_meta,
        experts=experts_meta, data_offset=data_offset,
    )
    hdr_json = json.dumps(header.to_dict()).encode("utf-8")
    assert 16 + len(hdr_json) <= meta_offset

    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.truncate(cur)
        # 16-byte preamble: MAGIC(4) + VERSION(4) + JSON_LEN(4) + META_OFFSET(4)
        fh.write(MAGIC + struct.pack("<III", ver_num, len(hdr_json), meta_offset))
        fh.write(hdr_json)
        fh.seek(meta_offset)
        fh.write(meta_bytes)
        for em, (_, _, raw) in zip(experts_meta, expert_blobs):
            fh.seek(em["offset"])
            fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return {"path": path, "total_bytes": cur, "data_offset": data_offset, "num_experts": num_experts}


class V4LayerFile:
    """Zero-prep O_DIRECT-capable reader for a universal `.lex4` layer file (v1 SymVQ & v2 Trellis-L14)."""

    def __init__(self, path: str, direct: bool = True):
        self.path = str(path)
        with open(self.path, "rb") as fh:
            pre = fh.read(16)
            if len(pre) != 16 or pre[:4] != MAGIC:
                raise ValueError(f"{self.path} is not a Lexicon v4 (.lex4) file")
            ver, jlen, meta_off = struct.unpack("<III", pre[4:16])
            if ver not in SUPPORTED_VERSIONS:
                raise ValueError(f"Unsupported .lex4 version {ver}")
            self.header = LayerHeader.from_dict(json.loads(fh.read(jlen).decode("utf-8")))
            if int(ver) == VERSION_TRELLIS_V3:
                self.codec = "trellis_l14_v3"
            elif int(ver) == VERSION_TRELLIS:
                self.codec = "trellis_l14"
            else:
                self.codec = "symvq"
            self.meta_offset = int(meta_off)
            fh.seek(self.meta_offset)
            self._meta_raw = fh.read(self.header.data_offset - self.meta_offset)

        self.fd = None
        self.direct = False
        if direct and hasattr(os, "O_DIRECT"):
            try:
                self.fd = os.open(self.path, os.O_RDONLY | os.O_DIRECT)
                self.direct = True
            except OSError:
                pass
        if self.fd is None:
            self.fd = os.open(self.path, os.O_RDONLY)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def read_signs(self) -> tuple[np.ndarray, np.ndarray]:
        r = self.header.rotation
        s_in = np.frombuffer(self._meta_raw, dtype=np.int8, count=r["s_in_len"], offset=r["s_in_off"]).copy()
        s_mid = np.frombuffer(self._meta_raw, dtype=np.int8, count=r["s_mid_len"], offset=r["s_mid_off"]).copy()
        return s_in, s_mid

    def read_codebook(self, tier_id: int) -> tuple[np.ndarray, float]:
        cm = self.header.codebooks[str(tier_id)]
        if self.codec == "trellis_l14_v3":
            arr = np.frombuffer(
                self._meta_raw, dtype=np.uint16, count=cm["n_centroids"], offset=cm["offset"]
            ).copy()
            return arr.reshape(cm["n_centroids"]), float(cm["cb_scale"])
        arr = np.frombuffer(self._meta_raw, dtype=np.uint8, count=cm["length"], offset=cm["offset"]).copy()
        if self.codec == "trellis_l14":
            return arr.reshape(cm["n_centroids"]), float(cm["cb_scale"])
        return arr.reshape(cm["n_centroids"], cm["vec_dim"]), float(cm["cb_scale"])

    def read_expert_raw(self, expert_id: int) -> bytes:
        em = self.header.experts[int(expert_id)]
        buf = bytearray(em["padded"])
        got = 0
        while got < em["padded"]:
            n = os.pread(self.fd, em["padded"] - got, em["offset"] + got)
            if not n:
                break
            buf[got:got + len(n)] = n
            got += len(n)
        return bytes(buf[:em["length"]])
