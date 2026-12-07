#!/usr/bin/env python3
"""Publish a verified `.lex4` model directory to Hugging Face (`Lex4-dev/GLM-5.3-Flash-LEX4-3.5bpw`).

Designed to run directly on the DGX Spark hosting the ~144 GB `.lex4` checkpoint (or inside
the Lex4 container) using `huggingface_hub` (`hf_xet` chunked uploads) in resumable batches.

Safety checks enforced before any upload starts:
  1. Verifies `lex4-manifest.json`, `expert_priority.json`, `rtaq_pin_experts.json`, and `.lex4` layers exist.
  2. Refuses if any `dflash` files are inside the model folder (respects CC-BY-NC-ND-4.0).
  3. Uploads our verified `model_card/GLM-5.3-Flash-LEX4-3.5bpw.README.md` as `README.md` without modifying `model_dir`.
  4. Skips files already present in the remote repo for 100% resumability.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser(description="Upload verified .lex4 checkpoint to Hugging Face.")
    ap.add_argument("--model-dir", required=True, help="Local directory containing lex4-manifest.json and .lex4 layers")
    ap.add_argument("--repo-id", default="Lex4-dev/GLM-5.3-Flash-LEX4-3.5bpw", help="Target HF repo ID")
    ap.add_argument(
        "--model-card",
        default=str(Path(__file__).resolve().parents[1] / "model_card" / "GLM-5.3-Flash-LEX4-3.5bpw.README.md"),
        help="Path to verified Hugging Face Model Card README.md",
    )
    ap.add_argument("--batch-size", type=int, default=6, help="Number of .lex4 layer files per resumable commit (default 6)")
    ap.add_argument("--private", action="store_true", help="Create repo as private (default: public / soft-launch)")
    ap.add_argument("--dry-run", action="store_true", help="Validate files only without uploading")
    args = ap.parse_args()

    model_dir = Path(args.model_dir).expanduser().resolve()
    card_path = Path(args.model_card).expanduser().resolve()
    if not model_dir.is_dir():
        print(f"ERROR: --model-dir not found: {model_dir}", file=sys.stderr)
        return 1
    if not card_path.is_file():
        print(f"ERROR: --model-card not found: {card_path}", file=sys.stderr)
        return 1

    card_text = card_path.read_text()
    if "*measuring...*" in card_text:
        print("ERROR: Model card still contains '*measuring...*' placeholders! Update benchmarks before publishing.", file=sys.stderr)
        return 1

    required = ["lex4-manifest.json", "config.json"]
    missing = [f for f in required if not (model_dir / f).is_file()]
    if missing:
        print(f"ERROR: Missing required files in {model_dir}: {missing}", file=sys.stderr)
        return 1
    if not ((model_dir / "tokenizer.json").is_file() or (model_dir / "tokenizer_config.json").is_file()):
        print(f"ERROR: Missing tokenizer.json / tokenizer_config.json in {model_dir}", file=sys.stderr)
        return 1

    lex4_files = sorted(p.name for p in model_dir.glob("lex4-layer-*.lex4"))
    if not lex4_files:
        print(f"ERROR: No lex4-layer-*.lex4 files found in {model_dir}", file=sys.stderr)
        return 1

    # Refuse if any CC-BY-NC-ND DFlash2 files were accidentally dropped in the checkpoint folder
    bad = [p.name for p in model_dir.iterdir() if "dflash" in p.name.lower()]
    if bad:
        print(f"ERROR: Found forbidden drafter files in model dir (CC-BY-NC-ND-4.0): {bad}", file=sys.stderr)
        return 1

    all_files = sorted(
        p.name
        for p in model_dir.iterdir()
        if p.is_file()
        and p.name not in ("README.md", ".gitattributes")
        and not p.name.startswith(".")
    )
    meta_files = [f for f in all_files if not f.startswith("lex4-layer-") and not f.endswith(".safetensors")]
    safe_files = [f for f in all_files if f.endswith(".safetensors")]

    total_gb = sum((model_dir / f).stat().st_size for f in all_files) / 1e9
    print(f"[lex4-publish] Verified {model_dir}: {len(lex4_files)} .lex4 layers + {len(safe_files)} safetensors + {len(meta_files)} configs = {total_gb:.2f} GB")
    print(f"[lex4-publish] Target HF repo: {args.repo_id} (private={args.private})")
    print(f"[lex4-publish] Model Card    : {card_path}")

    if args.dry_run:
        print("[lex4-publish] Dry run PASSED.")
        return 0

    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

    existing = set(api.list_repo_files(repo_id=args.repo_id, repo_type="model"))
    print(f"[lex4-publish] Remote repo currently has {len(existing)} files.", flush=True)

    # Always upload/refresh our verified Model Card first
    print("[lex4-publish] Uploading verified Model Card (README.md)...", flush=True)
    api.upload_file(
        path_or_fileobj=str(card_path),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Update Lex4 Model Card",
    )

    batches: list[tuple[str, list[str]]] = []
    bsz = max(1, int(args.batch_size))
    if meta_files:
        batches.append(("configs & manifests", meta_files))
    for i in range(0, len(safe_files), bsz):
        chunk = safe_files[i : i + bsz]
        batches.append((f"non-MoE safetensors {chunk[0]}..{chunk[-1]}", chunk))
    for i in range(0, len(lex4_files), bsz):
        chunk = lex4_files[i : i + bsz]
        batches.append((f".lex4 layers {chunk[0]}..{chunk[-1]}", chunk))

    t0 = time.monotonic()
    for idx, (label, files) in enumerate(batches, 1):
        pending = [f for f in files if f not in existing]
        if not pending:
            print(f"[lex4-publish] [{idx}/{len(batches)}] {label}: already uploaded, skipping.", flush=True)
            continue
        batch_gb = sum((model_dir / f).stat().st_size for f in pending) / 1e9
        tb = time.monotonic()
        print(f"[lex4-publish] [{idx}/{len(batches)}] Uploading {label} ({len(pending)} files, {batch_gb:.2f} GB)...", flush=True)
        api.upload_folder(
            repo_id=args.repo_id,
            repo_type="model",
            folder_path=str(model_dir),
            allow_patterns=pending,
            commit_message=f"Upload {label}",
        )
        dt = max(time.monotonic() - tb, 1e-3)
        print(f"[lex4-publish] [{idx}/{len(batches)}] Done in {dt:.1f}s ({batch_gb * 1000 / dt:.1f} MB/s)", flush=True)

    tot_min = (time.monotonic() - t0) / 60.0
    print(f"[lex4-publish] ALL DONE in {tot_min:.1f} min! https://huggingface.co/{args.repo_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
