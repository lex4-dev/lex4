#!/usr/bin/env python3
"""Publish a verified `.lex4` model directory to Hugging Face (`lex4-dev/GLM-5.3-Flash-LEX4-3.5bpw`).

Designed to run directly on the DGX Spark hosting the 134 GB `.lex4` checkpoint (or inside
the Lex4 container) using `huggingface_hub.HfApi.upload_large_folder` for resilient,
resumable multi-worker uploads.

Safety checks enforced before any upload starts:
  1. Verifies `lex4-manifest.json`, `expert_priority.json`, `rtaq_pin_experts.json`, and `.lex4` layers exist.
  2. Refuses if any `dflash` files are inside the model folder (respects CC-BY-NC-ND-4.0).
  3. Replaces the upstream README with our verified `model_card/GLM-5.3-Flash-LEX4-3.5bpw.README.md`.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile


def main() -> int:
    ap = argparse.ArgumentParser(description="Upload verified .lex4 checkpoint to Hugging Face.")
    ap.add_argument("--model-dir", required=True, help="Local directory containing lex4-manifest.json and .lex4 layers")
    ap.add_argument("--repo-id", default="lex4-dev/GLM-5.3-Flash-LEX4-3.5bpw", help="Target HF repo ID")
    ap.add_argument(
        "--model-card",
        default=str(Path(__file__).resolve().parents[1] / "model_card" / "GLM-5.3-Flash-LEX4-3.5bpw.README.md"),
        help="Path to verified Hugging Face Model Card README.md",
    )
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

    required = ["lex4-manifest.json", "expert_priority.json", "rtaq_pin_experts.json", "config.json", "tokenizer.json"]
    missing = [f for f in required if not (model_dir / f).is_file()]
    if missing:
        print(f"ERROR: Missing required files in {model_dir}: {missing}", file=sys.stderr)
        return 1

    lex4_files = sorted(model_dir.glob("lex4-layer-*.lex4"))
    if len(lex4_files) < 1:
        print(f"ERROR: No lex4-layer-*.lex4 files found in {model_dir}", file=sys.stderr)
        return 1

    # Refuse if any CC-BY-NC-ND DFlash2 files were accidentally dropped in the checkpoint folder
    bad = [p.name for p in model_dir.iterdir() if "dflash" in p.name.lower()]
    if bad:
        print(f"ERROR: Found forbidden drafter files in model dir (CC-BY-NC-ND-4.0): {bad}", file=sys.stderr)
        return 1

    total_gb = sum(p.stat().st_size for p in model_dir.iterdir() if p.is_file()) / 1e9
    print(f"[lex4-publish] Verified {model_dir}: {len(lex4_files)} .lex4 layers, {total_gb:.2f} GB total")
    print(f"[lex4-publish] Target HF repo: {args.repo_id} (private={args.private})")
    print(f"[lex4-publish] Model Card    : {card_path}")

    if args.dry_run:
        print("[lex4-publish] Dry run PASSED.")
        return 0

    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

    # Stage a symlink view so we never overwrite the upstream README.md on disk
    with tempfile.TemporaryDirectory(prefix="lex4_hf_stage_") as tmp:
        stage = Path(tmp)
        for item in sorted(model_dir.iterdir()):
            if not item.is_file() or item.name in ("README.md", ".gitattributes") or item.name.startswith("._"):
                continue
            os.symlink(item, stage / item.name)
        shutil.copy2(card_path, stage / "README.md")

        print(f"[lex4-publish] Starting resilient upload_large_folder to {args.repo_id} ...", flush=True)
        api.upload_large_folder(
            repo_id=args.repo_id,
            repo_type="model",
            folder_path=str(stage),
        )
    print(f"[lex4-publish] Published! https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
