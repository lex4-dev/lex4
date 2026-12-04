#!/usr/bin/env bash
# Build (and optionally push) the pre-compiled DGX Spark SM121a Lex4 container image.
#
# Usage (run on an ARM64 DGX Spark):
#   ./scripts/build_image.sh
#   ./scripts/build_image.sh --seed-b12x ~/.cache/lex4/b12x --push
set -euo pipefail

IMAGE="${LEX4_IMAGE:-ghcr.io/lex4-dev/lex4:spark}"
VERSION_TAG="${LEX4_VERSION_TAG:-ghcr.io/lex4-dev/lex4:0.4.4-spark}"
SEED_B12X=""
PUSH=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --version-tag) VERSION_TAG="$2"; shift 2 ;;
    --seed-b12x) SEED_B12X="$2"; shift 2 ;;
    --push) PUSH=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

cleanup() {
  if [[ -n "$SEED_B12X" ]]; then
    find docker/seed_b12x -mindepth 1 ! -name '.gitkeep' -exec rm -rf {} + 2>/dev/null || \
      docker run --rm -v "$ROOT/docker/seed_b12x:/dst" --entrypoint sh eugr/spark-vllm-b12x:nightly-20261015 \
        -c 'find /dst -mindepth 1 ! -name .gitkeep -exec rm -rf {} +' 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [[ -n "$SEED_B12X" ]]; then
  if [[ ! -d "$SEED_B12X" ]]; then
    echo "ERROR: --seed-b12x directory not found: $SEED_B12X" >&2
    exit 1
  fi
  echo "[lex4-build] Copying SM121a b12x seed cache from $SEED_B12X ..."
  if ! cp -a "$SEED_B12X/." docker/seed_b12x/ 2>/dev/null; then
    docker run --rm -v "$(realpath "$SEED_B12X"):/src:ro" -v "$ROOT/docker/seed_b12x:/dst" \
      --entrypoint sh eugr/spark-vllm-b12x:nightly-20261015 \
      -c 'cp -a /src/. /dst/ && chmod -R a+rX /dst'
  fi
fi

echo "[lex4-build] Building $IMAGE (and $VERSION_TAG)..."
docker build -f docker/Dockerfile -t "$IMAGE" -t "$VERSION_TAG" .

echo "[lex4-build] Verifying lex4 & pre-compiled SM121a extensions inside image..."
docker run --rm --entrypoint python3 "$IMAGE" -c "
import lex4, glob
sos = glob.glob('/opt/lex4/ext_cache/**/*.so', recursive=True)
print('lex4 version:', lex4.__version__, '| pre-compiled .so files:', len(sos), sos)
assert len(sos) >= 2, 'Expected >= 2 pre-compiled SM121a extensions!'
"

if [[ "$PUSH" == "1" ]]; then
  echo "[lex4-build] Pushing $IMAGE and $VERSION_TAG..."
  docker push "$IMAGE"
  docker push "$VERSION_TAG"
fi
echo "[lex4-build] Done!"
