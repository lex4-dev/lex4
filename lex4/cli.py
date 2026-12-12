#!/usr/bin/env python3
"""Lex4 CLI — zero-dependency host controller for desktop frontier MoE serving on DGX Spark."""
from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlparse

from . import __version__
from .presets import (
    DEFAULT_DOCKER_IMAGE,
    DEFAULT_DRAFTER_REPO,
    DEFAULT_INTERNAL_VLLM_PORT,
    DEFAULT_MODEL_REPO,
    DEFAULT_PORT,
    DEFAULT_SERVED_NAME,
    PRESETS,
    Preset,
    resolve_preset,
)

CONTAINER_NAME = "lex4-server"
WEBUI_CONTAINER_NAME = "lex4-webui"
WEBUI_IMAGE = "ghcr.io/open-webui/open-webui:main"


def _cache_root() -> Path:
    return Path(os.environ.get("LEX4_CACHE_DIR", str(Path.home() / ".cache" / "lex4"))).expanduser()


def _hf_cache_root() -> Path:
    return Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))).expanduser()


def _model_local_dir(model_ref: str) -> Path:
    p = Path(model_ref).expanduser()
    if p.exists():
        return p.resolve()
    safe = model_ref.strip().strip("/").replace("/", "--")
    return _cache_root() / "models" / safe


def _is_local_model_ready(model_dir: Path) -> bool:
    return model_dir.is_dir() and (model_dir / "lex4-manifest.json").is_file()


def _is_hf_repo_cached(repo_id: str) -> bool:
    """True if `repo_id` already has a populated snapshot inside the local Hugging Face hub cache."""
    safe = "models--" + repo_id.strip().strip("/").replace("/", "--")
    snaps = _hf_cache_root() / "hub" / safe / "snapshots"
    if not snaps.is_dir():
        return False
    for snap in snaps.iterdir():
        if snap.is_dir() and (snap / "config.json").exists():
            return True
    return False


def _http_get_json(url: str, timeout: float = 5.0) -> tuple[int, dict[str, Any] | None]:
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            data = None
        return resp.status, data
    except OSError:
        return 0, None
    finally:
        conn.close()


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def _read_meminfo() -> dict[str, float]:
    p = Path("/proc/meminfo")
    if not p.exists():
        return {}
    kv: dict[str, int] = {}
    for line in p.read_text().splitlines():
        parts = line.split(":", 1)
        if len(parts) == 2:
            tok = parts[1].strip().split()
            if tok and tok[0].isdigit():
                kv[parts[0]] = int(tok[0])
    if not kv:
        return {}
    return {
        "total_gib": kv.get("MemTotal", 0) / (1024 * 1024),
        "avail_gib": kv.get("MemAvailable", 0) / (1024 * 1024),
        "swap_used_mib": (kv.get("SwapTotal", 0) - kv.get("SwapFree", 0)) / 1024.0,
    }


def _find_repo_root() -> Path | None:
    here = Path(__file__).resolve().parent.parent
    if (here / "docker" / "Dockerfile").is_file():
        return here
    cwd = Path.cwd()
    if (cwd / "docker" / "Dockerfile").is_file():
        return cwd
    return None


def _run(cmd: list[str], *, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        check=check,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )


def _print_license_notice(model_ref: str, drafter: str | None) -> None:
    print("License summary:", flush=True)
    print("  - Lex4 engine & CLI: Apache-2.0", flush=True)
    if "GLM-5.3" in model_ref or model_ref == DEFAULT_MODEL_REPO:
        print(f"  - Weights ({model_ref}): NVIDIA Open Model License Agreement (commercial & non-commercial)", flush=True)
    if drafter:
        if "incoai/GLM-5.3-Flash-DFlash2" in drafter:
            print(
                f"  - Optional drafter ({drafter}): CC-BY-NC-ND-4.0 (personal/research only; "
                "pass --no-drafter for a 100% commercial-clean stack)",
                flush=True,
            )
        else:
            print(f"  - Drafter: {drafter}", flush=True)
    else:
        print("  - Drafter: disabled (--no-drafter, 100% commercial-clean stack)", flush=True)


def build_docker_run_cmd(
    preset: Preset,
    *,
    model_dir: Path,
    image: str = DEFAULT_DOCKER_IMAGE,
    served_name: str = DEFAULT_SERVED_NAME,
    port: int = DEFAULT_PORT,
    vllm_port: int = DEFAULT_INTERNAL_VLLM_PORT,
    drafter: str | None = DEFAULT_DRAFTER_REPO,
    auto_mode: bool = True,
    max_thinking_tokens: int = 512,
    container_name: str = CONTAINER_NAME,
    restart: str = "unless-stopped",
    extra_env: dict[str, str] | None = None,
) -> list[str]:
    """Construct the exact `docker run` command for Lex4 single-container serving."""
    cache = _cache_root()
    hf_cache = _hf_cache_root()

    cmd = [
        "docker", "run", "-d",
        "--name", container_name,
        "--restart", restart,
        "--gpus", "all",
        "--ipc=host",
        "--network=host",
        "-v", f"{model_dir}:/models/model:ro",
        "-v", f"{hf_cache}:/root/.cache/huggingface",
        "-v", f"{cache / 'vllm'}:/root/.cache/vllm",
        "-v", f"{cache / 'flashinfer'}:/root/.cache/flashinfer",
        "-v", f"{cache / 'triton'}:/root/.triton",
        "-v", f"{cache / 'b12x'}:/root/.cache/b12x",
    ]

    drafter_env = ""
    if drafter:
        dp = Path(drafter).expanduser()
        if dp.exists():
            cmd.extend(["-v", f"{dp.resolve()}:/models/drafter:ro"])
            drafter_env = "/models/drafter"
        else:
            drafter_env = drafter

    env_map: dict[str, str] = {
        "LEX4_MODEL_PATH": "/models/model",
        "LEX4_SERVED_NAME": served_name,
        "LEX4_CACHE_BUDGET_GB": f"{preset.cache_budget_gb:g}",
        "LEX4_KV_BYTES": str(preset.kv_cache_bytes),
        "LEX4_MAX_MODEL_LEN": str(preset.max_model_len),
        "LEX4_MAX_NUM_SEQS": str(preset.max_num_seqs),
        "LEX4_DEFAULT_MODE": preset.default_mode,
        "LEX4_PROXY_PORT": str(port),
        "LEX4_VLLM_PORT": str(vllm_port),
        "LEX4_AUTO_MODE": "true" if auto_mode else "false",
        "LEX4_MAX_THINKING_TOKENS": str(max_thinking_tokens),
        "LEX4_DRAFTER": drafter_env if drafter_env else "none",
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"),
    }
    if os.environ.get("HF_TOKEN"):
        env_map["HF_TOKEN"] = os.environ["HF_TOKEN"]
    if extra_env:
        env_map.update(extra_env)

    for k, v in env_map.items():
        cmd.extend(["-e", f"{k}={v}"])

    cmd.append(image)
    return cmd


def cmd_presets(_args: argparse.Namespace) -> int:
    print(f"Lex4 v{__version__} — DGX Spark (128 GB) Presets for GLM-5.3-Flash (.lex4 3.50 bpw)\n")
    print(f"{'Preset':14s} | {'Experts RAM':11s} | {'KV / Context':16s} | {'Free RAM':9s} | Description")
    print("-" * 104)
    for p in PRESETS.values():
        tag = f"{p.name}*" if p.recommended else p.name
        ctx_k = f"{p.max_model_len // 1000}K ({p.kv_cache_gib:g} GiB)"
        print(
            f"{tag:14s} | {p.cache_budget_gb:7.0f} GB  | {ctx_k:16s} | ~{p.approx_free_ram_gib:4.1f} GiB | {p.summary}"
        )
    print("\n* Default preset. Custom overrides: `lex4 up --ram-gb 76 --context 262144`")
    print("\nLive per-request mode dial (zero restarts):")
    print("  - auto (default): smart-routes quick logs/chat/compressions to `fast`, code/math/tools to `balanced`")
    print("  - /fast <msg>   : 0 GB NVMe, ~0.36s TTFT, instant answers")
    print("  - /balanced     : 30-39 tok/s warm adaptive NVMe paging")
    print("  - /exact        : 100% full-checkpoint quality (exact zero-miss NVMe waves, alias /ultra)")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    print(f"Lex4 v{__version__} System Doctor\n")
    ok_all = True

    # 1. GPU check
    smi = shutil.which("nvidia-smi")
    if smi:
        res = _run(
            [smi, "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
            check=False,
            capture=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            gpu_line = res.stdout.strip().splitlines()[0]
            print(f"[OK]   GPU: {gpu_line}")
            if "12.1" not in gpu_line and "10." not in gpu_line and "12.0" not in gpu_line:
                print("       Note: Lex4 SM121a kernels are tuned for NVIDIA Blackwell (DGX Spark GB10 / sm_121a).")
        else:
            print("[WARN] nvidia-smi returned no GPU info.")
            ok_all = False
    else:
        print("[WARN] nvidia-smi not found (expected on NVIDIA DGX Spark / Blackwell Linux host).")
        ok_all = False

    # 2. RAM check
    mem = _read_meminfo()
    if mem:
        tot = mem["total_gib"]
        avail = mem["avail_gib"]
        flag = "[OK]  " if tot >= 115.0 else "[WARN]"
        if tot < 115.0:
            ok_all = False
        print(f"{flag} RAM: {tot:.1f} GiB total, {avail:.1f} GiB available (swap used: {mem['swap_used_mib']:.0f} MiB)")
    else:
        print("[INFO] RAM: /proc/meminfo unavailable on this OS.")

    # 3. Disk check
    cache = _cache_root()
    probe_dir = cache if cache.exists() else Path.home()
    usage = shutil.disk_usage(probe_dir)
    free_gb = usage.free / 1e9
    dflag = "[OK]  " if free_gb >= 150.0 else "[WARN]"
    if free_gb < 150.0:
        ok_all = False
    print(f"{dflag} Disk ({probe_dir}): {free_gb:.1f} GB free (140+ GB recommended for GLM-5.3-Flash .lex4)")

    # 4. Docker check
    if shutil.which("docker"):
        dres = _run(["docker", "info", "--format", "{{.ServerVersion}}"], check=False, capture=True)
        if dres.returncode == 0:
            print(f"[OK]   Docker daemon: v{dres.stdout.strip()}")
        else:
            print("[FAIL] Docker daemon unreachable (check `docker ps` / docker group membership).")
            ok_all = False
    else:
        print("[FAIL] Docker not installed.")
        ok_all = False

    # 5. Model cache check
    model_dir = _model_local_dir(args.model)
    if _is_local_model_ready(model_dir):
        print(f"[OK]   Model cached: {model_dir}")
    else:
        print(f"[INFO] Model not downloaded yet ({model_dir}). Run `lex4 pull` or `lex4 up`.")

    # 6. Ports
    for label, p in (("Lex4 proxy", args.port), ("Internal vLLM", DEFAULT_INTERNAL_VLLM_PORT)):
        busy = _port_open("127.0.0.1", p)
        print(f"[INFO] Port :{p} ({label}): {'in use' if busy else 'free'}")

    print("\nSummary:", "Ready for `lex4 up --preset balanced`!" if ok_all else "Review warnings above before running `lex4 up`.")
    return 0 if ok_all else 1


def _pull_repo(repo_id: str, local_dir: Path | None, image: str) -> None:
    """Download an HF repo via host huggingface_hub (if available) or via the Lex4 container."""
    # Prefer host huggingface_hub if installed (fast, direct)
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
        print(f"[lex4] Downloading {repo_id} via host huggingface_hub...", flush=True)
        if local_dir is None:
            snapshot_download(repo_id=repo_id, token=token)
        else:
            local_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(repo_id=repo_id, local_dir=str(local_dir), token=token)
        return
    except ImportError:
        pass

    # Fallback: run inside the Lex4 container (zero host dependencies!)
    if not shutil.which("docker"):
        raise RuntimeError("Neither `huggingface_hub` nor `docker` is available to download models.")

    hf_cache = _hf_cache_root()
    hf_cache.mkdir(parents=True, exist_ok=True)
    cmd = ["docker", "run", "--rm", "-v", f"{hf_cache}:/root/.cache/huggingface"]
    if os.environ.get("HF_TOKEN"):
        cmd.extend(["-e", f"HF_TOKEN={os.environ['HF_TOKEN']}"])
    if local_dir is not None:
        local_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend(["-v", f"{local_dir}:/download_target", image, "pull", repo_id, "/download_target"])
    else:
        cmd.extend([image, "pull", repo_id, "CACHE"])
    print(f"[lex4] Downloading {repo_id} using container {image}...", flush=True)
    _run(cmd, check=True)


def cmd_pull(args: argparse.Namespace) -> int:
    drafter = None if args.no_drafter else args.drafter
    _print_license_notice(args.model, drafter)
    print("", flush=True)

    model_dir = _model_local_dir(args.model)
    if _is_local_model_ready(model_dir) and not args.force:
        print(f"[lex4] Model already present at {model_dir} (pass --force to re-verify).", flush=True)
    else:
        _pull_repo(args.model, model_dir, args.image)

    if drafter and not Path(drafter).expanduser().exists():
        _pull_repo(drafter, None, args.image)

    print(f"\n[lex4] Download complete! Start serving with:\n  lex4 up --preset balanced", flush=True)
    return 0


def _ensure_image(image: str, build_local: bool) -> None:
    if build_local:
        root = _find_repo_root()
        if root is None:
            raise RuntimeError("--build-local requires running from a cloned lex4 repository containing docker/Dockerfile.")
        print(f"[lex4] Building local Docker image {image} from {root}/docker/Dockerfile ...", flush=True)
        _run(["docker", "build", "-f", str(root / "docker" / "Dockerfile"), "-t", image, str(root)], check=True)
        return

    check = _run(["docker", "image", "inspect", image], check=False, capture=True)
    if check.returncode == 0:
        return
    print(f"[lex4] Pulling container image {image} ...", flush=True)
    pull = _run(["docker", "pull", image], check=False)
    if pull.returncode != 0:
        root = _find_repo_root()
        if root is not None:
            print(f"[lex4] Pull failed; building {image} locally from {root}/docker/Dockerfile ...", flush=True)
            _run(["docker", "build", "-f", str(root / "docker" / "Dockerfile"), "-t", image, str(root)], check=True)
        else:
            raise RuntimeError(
                f"Could not pull {image}. Check network/GHCR access or clone https://github.com/lex4-dev/lex4 and run with --build-local."
            )


def _start_webui(proxy_port: int, webui_port: int) -> None:
    cache = _cache_root() / "open-webui"
    cache.mkdir(parents=True, exist_ok=True)
    _run(["docker", "rm", "-f", WEBUI_CONTAINER_NAME], check=False, capture=True)
    cmd = [
        "docker", "run", "-d",
        "--name", WEBUI_CONTAINER_NAME,
        "--restart", "unless-stopped",
        "--network=host",
        "-e", f"PORT={webui_port}",
        "-e", f"OPENAI_API_BASE_URL=http://127.0.0.1:{proxy_port}/v1",
        "-e", "OPENAI_API_KEY=lex4-local",
        "-e", "WEBUI_AUTH=false",
        "-e", "ENABLE_OLLAMA_API=false",
        "-v", f"{cache}:/app/backend/data",
        WEBUI_IMAGE,
    ]
    print(f"[lex4] Starting Open WebUI on http://127.0.0.1:{webui_port} ...", flush=True)
    _run(cmd, check=True)


def cmd_up(args: argparse.Namespace) -> int:
    preset = resolve_preset(
        args.preset,
        ram_gb=args.ram_gb,
        context=args.context,
        kv_gib=args.kv_gib,
        max_num_seqs=args.max_num_seqs,
        default_mode=args.mode,
    )
    drafter = None if args.no_drafter else args.drafter
    model_dir = _model_local_dir(args.model)

    cmd = build_docker_run_cmd(
        preset,
        model_dir=model_dir,
        image=args.image,
        served_name=args.served_name,
        port=args.port,
        vllm_port=args.vllm_port,
        drafter=drafter,
        auto_mode=not args.no_auto_mode,
        max_thinking_tokens=args.max_thinking_tokens,
    )

    if args.dry_run:
        print(" ".join(cmd))
        return 0

    _print_license_notice(args.model, drafter)
    print(
        f"\n[lex4] Preset={preset.name} | Experts={preset.cache_budget_gb:g} GB | "
        f"KV={preset.kv_cache_gib:g} GiB (~{preset.approx_kv_tokens // 1000}K tok) | "
        f"MaxContext={preset.max_model_len:,} | DefaultMode={preset.default_mode}\n",
        flush=True,
    )

    _ensure_image(args.image, args.build_local)

    if not _is_local_model_ready(model_dir):
        if Path(args.model).expanduser().exists():
            raise RuntimeError(f"Local directory {model_dir} is missing lex4-manifest.json.")
        _pull_repo(args.model, model_dir, args.image)

    if drafter and not Path(drafter).expanduser().exists():
        # Ensure official HF drafter is cached before launching vLLM (skip network if already cached!)
        if not _is_hf_repo_cached(drafter):
            _pull_repo(drafter, None, args.image)

    cache = _cache_root()
    for sub in ("vllm", "flashinfer", "triton", "b12x"):
        (cache / sub).mkdir(parents=True, exist_ok=True)
    _hf_cache_root().mkdir(parents=True, exist_ok=True)

    _run(["docker", "rm", "-f", CONTAINER_NAME], check=False, capture=True)
    _run(cmd, check=True)

    if args.with_webui:
        _start_webui(args.port, args.webui_port)

    if args.no_wait:
        print(f"[lex4] Container `{CONTAINER_NAME}` started in background. Follow startup with `lex4 logs -f`.", flush=True)
        return 0

    print("[lex4] Waiting for engine to load .lex4 experts & capture Blackwell CUDA graphs...", flush=True)
    print("       (Normal boot: ~2 min. First-ever boot on a fresh Spark may autotune b12x kernels once.)", flush=True)
    t0 = time.monotonic()
    last_stage = ""
    timeout_s = max(60, int(args.wait_timeout))
    while time.monotonic() - t0 < timeout_s:
        status, data = _http_get_json(f"http://127.0.0.1:{args.port}/v1/models", timeout=2.0)
        if status == 200 and isinstance(data, dict) and data.get("data"):
            dt = time.monotonic() - t0
            print(f"\n[lex4] READY in {dt:.0f}s!", flush=True)
            print(f"  OpenAI API : http://127.0.0.1:{args.port}/v1  (model: {args.served_name})", flush=True)
            print(f"  Stats      : http://127.0.0.1:{args.port}/lex4/stats", flush=True)
            if args.with_webui:
                print(f"  Open WebUI : http://127.0.0.1:{args.webui_port}", flush=True)
            print("  Try now    : lex4 chat", flush=True)
            print("  Mode dial  : auto-routing active; prefix prompts with /fast, /balanced, or /exact", flush=True)
            return 0

        chk = _run(["docker", "ps", "-q", "-f", f"name=^/{CONTAINER_NAME}$"], check=False, capture=True)
        if not chk.stdout.strip():
            print("\n[lex4] ERROR: Container exited during startup. Last logs:\n", file=sys.stderr)
            _run(["docker", "logs", "--tail", "60", CONTAINER_NAME], check=False)
            return 1

        # Surface lightweight progress milestones without spamming
        logs = _run(["docker", "logs", "--tail", "5", CONTAINER_NAME], check=False, capture=True)
        for line in reversed((logs.stdout + "\n" + logs.stderr).splitlines()):
            s = line.strip()
            if any(k in s for k in ("b12x ", "loaded ", "Model loading took", "Capturing CUDA", "GPU KV cache")):
                if s != last_stage:
                    print(f"  [{time.monotonic() - t0:4.0f}s] {s[:110]}", flush=True)
                    last_stage = s
                break
        time.sleep(3)

    print(f"\n[lex4] Timed out after {timeout_s}s waiting for /v1/models. Run `lex4 logs -f` to inspect.", file=sys.stderr)
    return 1


def cmd_down(_args: argparse.Namespace) -> int:
    for name in (WEBUI_CONTAINER_NAME, CONTAINER_NAME):
        chk = _run(["docker", "ps", "-aq", "-f", f"name=^/{name}$"], check=False, capture=True)
        if chk.stdout.strip():
            _run(["docker", "rm", "-f", name], check=False, capture=True)
            print(f"[lex4] Stopped {name}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    print(f"Lex4 v{__version__} Status\n")
    _run(
        ["docker", "ps", "-a", "--filter", f"name=^/({CONTAINER_NAME}|{WEBUI_CONTAINER_NAME})$",
         "--format", "table {{.Names}}\t{{.Status}}\t{{.Image}}"],
        check=False,
    )
    print("")
    st_models, models = _http_get_json(f"http://127.0.0.1:{args.port}/v1/models", timeout=3.0)
    if st_models == 200 and models:
        ids = [m.get("id") for m in models.get("data", [])]
        print(f"API (:{args.port}) : HEALTHY  models={ids}")
    else:
        print(f"API (:{args.port}) : UNREACHABLE")

    st_stats, stats = _http_get_json(f"http://127.0.0.1:{args.port}/lex4/stats", timeout=3.0)
    if st_stats == 200 and stats:
        print(f"Smart Router : {json.dumps(stats)}")

    mem = _read_meminfo()
    if mem:
        print(
            f"Host Memory  : {mem['avail_gib']:.1f} / {mem['total_gib']:.1f} GiB available "
            f"(swap: {mem['swap_used_mib']:.0f} MiB)"
        )
    return 0 if st_models == 200 else 1


def cmd_logs(args: argparse.Namespace) -> int:
    cmd = ["docker", "logs", "--tail", str(args.tail)]
    if args.follow:
        cmd.append("-f")
    cmd.append(CONTAINER_NAME)
    res = _run(cmd, check=False)
    return res.returncode


def _stream_chat_turn(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    mode: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.6,
    show_thinking: bool = False,
    print_stream: bool = True,
) -> dict[str, Any]:
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    path = f"{prefix}/v1/chat/completions" if not prefix.endswith("/v1") else f"{prefix}/chat/completions"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if mode and mode != "auto":
        payload["lex4_mode"] = mode

    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=600)
    t0 = time.perf_counter()
    ttft: float | None = None
    content_parts: list[str] = []
    think_parts: list[str] = []
    n_chunks = 0
    completion_tokens = 0
    in_think = False
    x_mode = ""
    x_source = ""
    try:
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode("utf-8", "replace")
            raise RuntimeError(f"HTTP {resp.status}: {err[:300]}")
        x_mode = resp.getheader("X-Lex4-Mode") or resp.getheader("X-Lexicon-Mode") or ""
        x_source = resp.getheader("X-Lex4-Mode-Source") or resp.getheader("X-Lexicon-Mode-Source") or ""

        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except ValueError:
                continue
            usage = ev.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens"):
                completion_tokens = int(usage["completion_tokens"])
            for ch in ev.get("choices") or ():
                delta = ch.get("delta") or {}
                r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c_txt = delta.get("content") or ""
                if r_txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    n_chunks += 1
                    think_parts.append(r_txt)
                    if print_stream and show_thinking:
                        if not in_think:
                            print("\033[2m<think> ", end="", flush=True)
                            in_think = True
                        print(r_txt, end="", flush=True)
                if c_txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    n_chunks += 1
                    content_parts.append(c_txt)
                    if print_stream:
                        if in_think:
                            print(" </think>\033[0m\n", end="", flush=True)
                            in_think = False
                        print(c_txt, end="", flush=True)
        if print_stream:
            if in_think:
                print(" </think>\033[0m", flush=True)
            else:
                print("", flush=True)
    finally:
        conn.close()

    wall = time.perf_counter() - t0
    ttft_val = ttft if ttft is not None else wall
    dec_s = max(wall - ttft_val, 1e-3)
    eff_toks = completion_tokens if completion_tokens > 0 else n_chunks
    dec_tps = max(eff_toks - 1, 0) / dec_s if eff_toks > 1 else 0.0
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(think_parts),
        "chunks": n_chunks,
        "completion_tokens": eff_toks,
        "ttft_s": ttft_val,
        "wall_s": wall,
        "dec_tps": dec_tps,
        "x_mode": x_mode,
        "x_source": x_source,
    }


def cmd_chat(args: argparse.Namespace) -> int:
    url = args.url.rstrip("/")
    st, models = _http_get_json(f"{url}/v1/models", timeout=3.0)
    if st != 200 or not models or not models.get("data"):
        print(f"[lex4] Server not reachable at {url}. Run `lex4 up` first.", file=sys.stderr)
        return 1
    model = args.model or models["data"][0]["id"]
    print(f"Lex4 Interactive Chat — {model} @ {url}")
    print("Commands: /fast <msg>, /balanced <msg>, /exact <msg>, /reset, /stats, /quit\n")

    history: list[dict[str, Any]] = []
    if args.system:
        history.append({"role": "system", "content": args.system})

    while True:
        try:
            prompt = input("\033[1mYou>\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return 0
        if not prompt:
            continue
        if prompt in ("/quit", "/exit", "exit", "quit"):
            return 0
        if prompt == "/reset":
            history = [{"role": "system", "content": args.system}] if args.system else []
            print("[cleared history]\n")
            continue
        if prompt == "/stats":
            _, s = _http_get_json(f"{url}/lex4/stats", timeout=3.0)
            print(json.dumps(s, indent=2) if s else "[stats unavailable]")
            print("")
            continue

        history.append({"role": "user", "content": prompt})
        print("\033[36mLex4>\033[0m ", end="", flush=True)
        try:
            res = _stream_chat_turn(
                url,
                model,
                history,
                mode=args.mode,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                show_thinking=args.show_thinking,
                print_stream=True,
            )
            history.append({"role": "assistant", "content": res["content"]})
            badge = f"{res['x_mode']} ({res['x_source']})" if res["x_mode"] else (args.mode or "auto")
            print(
                f"\033[2m[{badge} | TTFT {res['ttft_s']:.2f}s | {res['dec_tps']:.1f} tok/s | wall {res['wall_s']:.2f}s]\033[0m\n"
            )
        except Exception as exc:
            history.pop()
            print(f"\n[error] {exc}\n", file=sys.stderr)


def cmd_bench(args: argparse.Namespace) -> int:
    url = args.url.rstrip("/")
    st, models = _http_get_json(f"{url}/v1/models", timeout=3.0)
    if st != 200 or not models or not models.get("data"):
        print(f"[lex4] Server not reachable at {url}. Run `lex4 up` first.", file=sys.stderr)
        return 1
    model = args.model or models["data"][0]["id"]
    print(f"Lex4 Live Mode-Dial Smoke Benchmark — {model} @ {url}\n")
    cases = [
        ("fast", "Explain in two sentences why NVMe SSDs are faster than HDDs."),
        ("balanced", "Write a concise Python function for binary search with docstring."),
        ("exact", "Compute 17 * 23 + 19 * 11. Give only the final exact integer."),
        ("fast", "Name three countries in South America."),
    ]
    print(f"{'Mode':10s} | {'Header':18s} | {'TTFT':7s} | {'Decode':10s} | {'Wall':7s} | Output preview")
    print("-" * 105)
    for mode, prompt in cases:
        res = _stream_chat_turn(
            url,
            model,
            [{"role": "user", "content": prompt}],
            mode=mode,
            max_tokens=256,
            temperature=0.0,
            print_stream=False,
        )
        hdr = res["x_mode"] or "n/a"
        if res["x_source"]:
            hdr = f"{hdr}:{res['x_source']}"
        preview = " ".join(res["content"].strip().split())[:42]
        print(
            f"{mode:10s} | {hdr:18s} | {res['ttft_s']:5.2f}s  | {res['dec_tps']:6.1f} t/s | {res['wall_s']:5.2f}s  | {preview}"
        )
    return 0


def cmd_estimate(args: argparse.Namespace) -> int:
    from .physics import (
        GPU_CATALOG,
        detect_gpu_spec,
        estimate_performance,
        format_estimate_report,
        resolve_gpu_spec,
        resolve_model_spec,
    )

    model = resolve_model_spec(args.model, bpw_override=args.bpw)

    if args.all_gpus:
        rows = []
        for gkey in ("gb10", "rtx5090", "rtx6000-blackwell", "rtx4090", "a100", "h100", "h200", "b200"):
            gpu = GPU_CATALOG[gkey]
            est = estimate_performance(
                model,
                gpu,
                context=args.context,
                gpu_mem_util=args.gpu_mem_util,
                kv_dtype=args.kv_dtype,
                use_dflash=not args.no_dflash,
                vision=args.vision,
            )
            rows.append(est)
        if args.json:
            print(json.dumps(rows, indent=2))
            return 0
        print(f"Lex4 Physics Estimator — {model.name} (ctx={args.context or model.max_context_default:,}, kv={args.kv_dtype})\n")
        print(
            f"{'GPU':34s} | {'Placement':18s} | {'KV (GiB)':8s} | {'PF 32K':8s} | "
            f"{'Code':7s} | {'Prose':7s} | {'C8 Agg':8s}"
        )
        print("-" * 106)
        for est in rows:
            g = est["gpu"]
            mem = est["memory"]
            tp = est["throughput"]
            if mem["resident_expert_pct"] <= 0:
                print(
                    f"{g['name'][:34]:34s} | {'Needs TP>=2':18s} | {'—':>8s} | "
                    f"{'—':>8s} | {'—':>7s} | {'—':>7s} | {'—':>8s}"
                )
            else:
                place = "100% resident" if mem["fits_resident"] else f"NVMe {mem['resident_expert_pct']:.0f}%"
                print(
                    f"{g['name'][:34]:34s} | {place:18s} | {mem['kv_budget_gib']:8.1f} | "
                    f"{tp['prefill_cold_tok_s']['32768']:8,.0f} | "
                    f"{tp['decode_code_tok_s']:7.1f} | {tp['decode_prose_tok_s']:7.1f} | "
                    f"{tp['concurrency']['8']['aggregate_tok_s']:8.1f}"
                )
        return 0

    gpu = detect_gpu_spec() if args.gpu.strip().lower() == "auto" else resolve_gpu_spec(args.gpu)
    est = estimate_performance(
        model,
        gpu,
        context=args.context,
        gpu_mem_util=args.gpu_mem_util,
        kv_dtype=args.kv_dtype,
        use_dflash=not args.no_dflash,
        vision=args.vision,
    )
    if args.json:
        print(json.dumps(est, indent=2))
    else:
        print(format_estimate_report(est))
    return 0


def cmd_encode(args: argparse.Namespace) -> int:
    print("Lex4 `.lex4` Trellis-L14 Quantizer / Encoder\n")
    print("Python API entry point: `lex4.engine.encoder` (`run_stage1_sensitivity`, `allocate_global_rd`, `run_stage2_encode`)")
    if args.encoder_args:
        try:
            import torch  # noqa: F401
        except ImportError:
            print("[lex4] Host has no PyTorch/CUDA; forwarding `lex4 encode` into container...", flush=True)
            _run(["docker", "run", "--rm", "--gpus", "all", args.image, "encode", *args.encoder_args], check=True)
            return 0
    print("See README.md#quantizing-your-own-moe-model for full 2-stage calibration & encoding usage.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lex4",
        description="Lex4 — Sub-4-bit Blackwell MoE inference engine & .lex4 format for desktop frontier AI.",
    )
    p.add_argument("--version", action="version", version=f"lex4 {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sp_presets = sub.add_parser("presets", help="List built-in DGX Spark RAM/context presets and mode dial")
    sp_presets.set_defaults(func=cmd_presets)

    sp_doc = sub.add_parser("doctor", help="Check DGX Spark GPU, RAM, NVMe, Docker, and model cache")
    sp_doc.add_argument("--model", default=DEFAULT_MODEL_REPO)
    sp_doc.add_argument("--port", type=int, default=DEFAULT_PORT)
    sp_doc.set_defaults(func=cmd_doctor)

    sp_pull = sub.add_parser("pull", help="Download .lex4 model weights (and optional DFlash2 drafter)")
    sp_pull.add_argument("model", nargs="?", default=DEFAULT_MODEL_REPO, help="HF repo ID to download")
    sp_pull.add_argument("--drafter", default=DEFAULT_DRAFTER_REPO, help="Speculative drafter HF repo ID")
    sp_pull.add_argument("--no-drafter", action="store_true", help="Skip CC-BY-NC-ND-4.0 DFlash2 (100%% commercial-clean)")
    sp_pull.add_argument("--image", default=DEFAULT_DOCKER_IMAGE)
    sp_pull.add_argument("--force", action="store_true", help="Re-verify/re-download even if local manifest exists")
    sp_pull.set_defaults(func=cmd_pull)

    sp_up = sub.add_parser("up", help="Start Lex4 single-container server (vLLM + smart mode-dial proxy)")
    sp_up.add_argument("--preset", default="balanced", help="Preset: balanced (83GB/262K), low-ram (64GB/262K), max-quality (86GB/102K)")
    sp_up.add_argument("--ram-gb", type=float, default=None, help="Override resident MoE RAM budget in GB (24-112)")
    sp_up.add_argument("--context", type=int, default=None, help="Override max context length in tokens (e.g. 131072, 262144)")
    sp_up.add_argument("--kv-gib", type=float, default=None, help="Override explicit FP8 KV cache size in GiB")
    sp_up.add_argument("--max-num-seqs", type=int, default=None, help="Override max concurrent sequences (default 2)")
    sp_up.add_argument("--mode", default=None, help="Default pager mode: fast, balanced, or exact")
    sp_up.add_argument("--model", default=DEFAULT_MODEL_REPO, help="HF repo ID or local path containing lex4-manifest.json")
    sp_up.add_argument("--served-name", default=DEFAULT_SERVED_NAME, help="Served OpenAI model ID")
    sp_up.add_argument("--drafter", default=DEFAULT_DRAFTER_REPO, help="HF repo ID or local path for DFlash2 drafter")
    sp_up.add_argument("--no-drafter", action="store_true", help="Disable DFlash2 drafter (100%% commercial-clean Apache-2.0 + NVIDIA Open Model)")
    sp_up.add_argument("--port", type=int, default=DEFAULT_PORT, help="External OpenAI API & smart proxy port (default 8888)")
    sp_up.add_argument("--vllm-port", type=int, default=DEFAULT_INTERNAL_VLLM_PORT, help="Internal vLLM port (default 8000)")
    sp_up.add_argument("--no-auto-mode", action="store_true", help="Disable automatic fast/balanced routing in proxy")
    sp_up.add_argument("--max-thinking-tokens", type=int, default=512, help="Runaway-thinking soft cap (0 to disable)")
    sp_up.add_argument("--with-webui", action="store_true", help="Also launch Open WebUI pre-wired to Lex4 on :3000")
    sp_up.add_argument("--webui-port", type=int, default=3000, help="Port for optional Open WebUI (default 3000)")
    sp_up.add_argument("--image", default=DEFAULT_DOCKER_IMAGE, help="Container image")
    sp_up.add_argument("--build-local", action="store_true", help="Build container locally from docker/Dockerfile")
    sp_up.add_argument("--no-wait", action="store_true", help="Return immediately without waiting for READY")
    sp_up.add_argument("--wait-timeout", type=int, default=1200, help="Seconds to wait for READY (default 1200)")
    sp_up.add_argument("--dry-run", action="store_true", help="Print the docker run command and exit")
    sp_up.set_defaults(func=cmd_up)

    sp_down = sub.add_parser("down", help="Stop Lex4 server (and Open WebUI if running)")
    sp_down.set_defaults(func=cmd_down)

    sp_st = sub.add_parser("status", help="Show container health, live router stats, and host RAM")
    sp_st.add_argument("--port", type=int, default=DEFAULT_PORT)
    sp_st.set_defaults(func=cmd_status)

    sp_logs = sub.add_parser("logs", help="View Lex4 server logs")
    sp_logs.add_argument("-f", "--follow", action="store_true")
    sp_logs.add_argument("-n", "--tail", type=int, default=80)
    sp_logs.set_defaults(func=cmd_logs)

    sp_chat = sub.add_parser("chat", help="Interactive streaming terminal chat with live mode-dial telemetry")
    sp_chat.add_argument("--url", default=f"http://127.0.0.1:{DEFAULT_PORT}")
    sp_chat.add_argument("--model", default="")
    sp_chat.add_argument("--mode", default="auto", choices=["auto", "fast", "balanced", "exact"])
    sp_chat.add_argument("--system", default="")
    sp_chat.add_argument("--max-tokens", type=int, default=2048)
    sp_chat.add_argument("--temperature", type=float, default=0.6)
    sp_chat.add_argument("--show-thinking", action="store_true", help="Display <think> reasoning tokens inline")
    sp_chat.set_defaults(func=cmd_chat)

    sp_bench = sub.add_parser("bench", help="Run a live 4-prompt fast/balanced/exact smoke & speed check")
    sp_bench.add_argument("--url", default=f"http://127.0.0.1:{DEFAULT_PORT}")
    sp_bench.add_argument("--model", default="")
    sp_bench.set_defaults(func=cmd_bench)

    sp_est = sub.add_parser(
        "estimate",
        help="Predict VRAM fit, KV headroom, tok/s, and auto-plan in <5 ms before downloading",
    )
    sp_est.add_argument(
        "model",
        nargs="?",
        default="qwen4-35b-a3b",
        help="Model preset (qwen4-35b-a3b, glm-5.3-flash, qwen3-235b-a22b, deepseek-v3, mixtral-8x22b) or local path/config.json",
    )
    sp_est.add_argument(
        "--gpu",
        default="auto",
        help="Target GPU preset: auto, gb10, rtx5090, rtx6000-blackwell, rtx4090, h100, h200, b200",
    )
    sp_est.add_argument("--all-gpus", action="store_true", help="Print a side-by-side comparison across all catalog GPUs")
    sp_est.add_argument("--bpw", type=float, default=None, help="Override average MoE bits-per-weight (e.g. 3.5, 4.0, 4.25)")
    sp_est.add_argument("--context", type=int, default=None, help="Target context length in tokens (e.g. 262144, 300000)")
    sp_est.add_argument("--kv-dtype", default="fp8", choices=["fp8", "nvfp4", "bf16"], help="KV cache dtype (default fp8)")
    sp_est.add_argument("--gpu-mem-util", type=float, default=0.85, help="Target GPU memory utilization fraction (default 0.85)")
    sp_est.add_argument("--no-dflash", action="store_true", help="Estimate without DFlash2 speculative decoding")
    sp_est.add_argument("--vision", action="store_true", help="Include vision encoder memory overhead")
    sp_est.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    sp_est.set_defaults(func=cmd_estimate)

    sp_enc = sub.add_parser("encode", help="Encode an MoE checkpoint to .lex4 (Trellis-L14)")
    sp_enc.add_argument("--image", default=DEFAULT_DOCKER_IMAGE)
    sp_enc.add_argument("encoder_args", nargs=argparse.REMAINDER)
    sp_enc.set_defaults(func=cmd_encode)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"[lex4] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
