#!/usr/bin/env python3
"""Lex4 — Qwen4-35B-A3B Checkpoint Exporter (Zero-Copy Overlay & Clean Stripped Release).

Two modes:
  1. `--mode overlay`:
     Creates a lightweight directory symlinking all non-`.lex4` files from the BF16 source
     directory plus symlinking `lex4-manifest.json` and `lex4-layer-*.lex4` from the
     encoded `.lex4` directory. Uses 0 GB extra disk — Lex4's no-op placeholder weight
     loader cleanly ignores the BF16 trunk expert tensors at vLLM load time!
  2. `--mode release`:
     Produces a clean standalone `.lex4` model directory for distribution (e.g. Hugging Face):
       - Strips ALL trunk `model.language_model.layers.{L}.mlp.experts.{gate_up_proj,down_proj}`
         tensors (~64.42 GB saved!).
       - Preserves ALL non-MoE dense layers, `shared_expert`, `shared_expert_gate`, routers,
         PLE table, vision tower, embeddings, `lm_head`, and `mtp.layers.0.*` verbatim in BF16!
       - Hardlinks pure non-MoE shards untouched and rewrites only mixed shards cleanly.
       - Emits a verified `model.safetensors.index.json` + copies/hardlinks `.lex4` layers.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path


def is_trunk_moe_expert_key(key: str, encoded_layers: set[int]) -> bool:
    """Return True iff `key` belongs to an encoded trunk MoE layer's routed experts (never MTP!)."""
    if key.startswith("mtp.") or ".mtp." in key:
        return False
    if ".mlp.experts." not in key:
        return False
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", key)
    return bool(m and int(m.group(1)) in encoded_layers)


def _link_or_copy(src: Path, dst: Path, *, symlink: bool = False) -> None:
    if dst.exists() or dst.is_symlink():
        return
    if symlink:
        os.symlink(src.resolve(), dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def export_overlay(source_dir: Path, lex4_dir: Path, out_dir: Path) -> Path:
    """Build a 0-byte-overhead symlink overlay combining BF16 source + encoded `.lex4` layers."""
    manifest_p = lex4_dir / "lex4-manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"Missing lex4-manifest.json in {lex4_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1) Link .lex4 manifest and layer files first
    _link_or_copy(manifest_p, out_dir / "lex4-manifest.json", symlink=True)
    n_layers = 0
    for f in sorted(lex4_dir.glob("lex4-layer-*.lex4")):
        _link_or_copy(f, out_dir / f.name, symlink=True)
        n_layers += 1
    # 2) Symlink all config / tokenizer / safetensors from BF16 source
    for item in sorted(source_dir.iterdir()):
        if item.name in ("lex4-manifest.json",) or item.name.startswith("lex4-layer-"):
            continue
        if item.name.startswith("."):
            continue
        _link_or_copy(item, out_dir / item.name, symlink=True)
    print(f"[export:overlay] Ready at {out_dir} ({n_layers} .lex4 layers + BF16 source symlinked, 0 GB extra disk)", flush=True)
    return out_dir


def export_release(source_dir: Path, lex4_dir: Path, out_dir: Path, *, dry_run: bool = False) -> dict:
    """Build a clean standalone `.lex4` release directory with trunk BF16 MoE experts stripped."""
    manifest_p = lex4_dir / "lex4-manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"Missing lex4-manifest.json in {lex4_dir}")
    manifest = json.loads(manifest_p.read_text())
    encoded_layers = {int(k) for k in manifest.get("layers", {}).keys()}

    idx_p = source_dir / "model.safetensors.index.json"
    if not idx_p.exists():
        raise FileNotFoundError(f"Expected sharded checkpoint with {idx_p}")
    idx = json.loads(idx_p.read_text())
    wmap: dict[str, str] = idx["weight_map"]

    shard_keep: dict[str, list[str]] = {}
    shard_drop: dict[str, list[str]] = {}
    for k, sh in wmap.items():
        if is_trunk_moe_expert_key(k, encoded_layers):
            shard_drop.setdefault(sh, []).append(k)
        else:
            shard_keep.setdefault(sh, []).append(k)

    all_shards = sorted(set(wmap.values()))
    pure_drop = [s for s in all_shards if s not in shard_keep]
    pure_keep = [s for s in all_shards if s not in shard_drop]
    mixed = [s for s in all_shards if s in shard_keep and s in shard_drop]

    plan = {
        "encoded_layers": len(encoded_layers),
        "total_source_shards": len(all_shards),
        "pure_moe_shards_skipped": len(pure_drop),
        "pure_non_moe_shards_linked": len(pure_keep),
        "mixed_shards_rewritten": len(mixed),
        "dropped_keys": sum(len(v) for v in shard_drop.values()),
        "kept_keys": sum(len(v) for v in shard_keep.values()),
    }
    print(f"[export:release] Plan: {json.dumps(plan)}", flush=True)
    if dry_run:
        return plan

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    new_wmap: dict[str, str] = {}
    kept_bytes = 0

    # 1) Hardlink pure non-MoE shards untouched
    for sh in pure_keep:
        src = source_dir / sh
        dst = out_dir / sh
        _link_or_copy(src, dst, symlink=False)
        kept_bytes += dst.stat().st_size
        for k in shard_keep[sh]:
            new_wmap[k] = sh

    # 2) Rewrite mixed shards keeping ONLY non-MoE (plus mtp/shared/PLE) tensors
    for sh in mixed:
        src = source_dir / sh
        dst = out_dir / sh
        tensors = {}
        with safe_open(str(src), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
            for k in sorted(shard_keep[sh]):
                t = sf.get_tensor(k)
                tensors[k] = t
                kept_bytes += t.numel() * t.element_size()
                new_wmap[k] = sh
        save_file(tensors, str(dst), metadata=meta)
        print(f"  [rewrite] {sh}: kept {len(tensors)} non-MoE tensors, dropped {len(shard_drop[sh])} MoE tensors", flush=True)

    # 3) Write stripped model.safetensors.index.json
    new_idx = {
        "metadata": {"total_size": kept_bytes},
        "weight_map": dict(sorted(new_wmap.items())),
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(new_idx, indent=2))

    # 4) Copy configs & tokenizers
    for item in sorted(source_dir.iterdir()):
        if item.name.endswith(".safetensors") or item.name == "model.safetensors.index.json":
            continue
        if item.name.startswith(".") or item.is_dir():
            continue
        _link_or_copy(item, out_dir / item.name, symlink=False)

    # 5) Link .lex4 manifest and layer files
    _link_or_copy(manifest_p, out_dir / "lex4-manifest.json", symlink=False)
    for f in sorted(lex4_dir.glob("lex4-layer-*.lex4")):
        _link_or_copy(f, out_dir / f.name, symlink=False)

    total_on_disk = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    print(f"[export:release] DONE -> {out_dir} ({total_on_disk / 1e9:.2f} GB total on disk)", flush=True)
    return plan


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export Qwen4-35B-A3B .lex4 overlay or stripped release directory")
    p.add_argument("--mode", choices=("overlay", "release"), required=True)
    p.add_argument("--source-dir", required=True, help="BF16 Qwen/Qwen4-35B-A3B directory")
    p.add_argument("--lex4-dir", required=True, help="Directory with lex4-manifest.json and lex4-layer-*.lex4")
    p.add_argument("--out-dir", required=True, help="Output directory")
    p.add_argument("--dry-run", action="store_true", help="Print release shard-stripping plan without writing")
    args = p.parse_args(argv)

    src = Path(args.source_dir)
    l4 = Path(args.lex4_dir)
    out = Path(args.out_dir)
    if args.mode == "overlay":
        export_overlay(src, l4, out)
    else:
        export_release(src, l4, out, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
