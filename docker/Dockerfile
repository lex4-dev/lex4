# Lex4 DGX Spark (Blackwell SM121a) All-in-One Container
#
# Layers the Apache-2.0 Lex4 engine, pre-compiled SM121a CUDA/PTX kernels, and
# the smart Fast/Balanced/Exact OpenAI proxy (:8888) on top of the community
# DGX Spark vLLM + b12x runtime image.
#
# Build (on ARM64/DGX Spark):
#   docker build -f docker/Dockerfile -t ghcr.io/lex4-dev/lex4:spark .
#
# Optional: pass `--build-arg SEED_B12X_CACHE=1` with a populated `docker/seed_b12x/`
# directory to pre-warm non-MoE SM121a b12x autotune tables inside the image.

ARG BASE_IMAGE=eugr/spark-vllm-b12x:nightly-20261015
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="Lex4 Blackwell MoE Inference Engine" \
      org.opencontainers.image.description="Sub-4-bit .lex4 engine + O_DIRECT NVMe pager + SM121a kernels + smart mode-dial proxy for DGX Spark" \
      org.opencontainers.image.url="https://lex4.dev" \
      org.opencontainers.image.source="https://github.com/lex4-dev/lex4" \
      org.opencontainers.image.licenses="Apache-2.0"

ARG LEX4_CUDA_ARCH=sm_121a
ENV LEX4_CUDA_ARCH=${LEX4_CUDA_ARCH} \
    TORCH_CUDA_ARCH_LIST="12.1a" \
    LEX4_EXT_CACHE=/opt/lex4/ext_cache \
    TORCH_EXTENSIONS_DIR=/opt/lex4/ext_cache \
    PYTHONUNBUFFERED=1

WORKDIR /opt/lex4/src
COPY pyproject.toml LICENSE NOTICE README.md ./
COPY lex4 ./lex4

# Install lex4 into the container's Python environment without disturbing vLLM/PyTorch
RUN pip install --no-cache-dir --no-deps --no-build-isolation . && \
    mkdir -p /opt/lex4/ext_cache /opt/lex4/seed_b12x

# Optional pre-warmed SM121a b12x cache (empty by default in git; populated via scripts/build_image.sh --seed-b12x)
COPY docker/seed_b12x/ /opt/lex4/seed_b12x/
RUN rm -f /opt/lex4/seed_b12x/.gitkeep

# Pre-compile SM121a Blackwell MMA & Trellis-L14 Viterbi CUDA extensions at build time
# (nvcc does not require a live GPU during `docker build`, giving users zero-compile startup!)
RUN python3 -c "\
import os; \
os.environ['LEX4_CUDA_ARCH'] = os.environ.get('LEX4_CUDA_ARCH', 'sm_121a'); \
os.environ['LEX4_EXT_CACHE'] = '/opt/lex4/ext_cache'; \
from lex4.engine.blackwell_mma import get_blackwell_mma_ext; \
from lex4.engine.codebooks import get_viterbi_l14_ext; \
get_blackwell_mma_ext(); \
get_viterbi_l14_ext(); \
print('[lex4-build] pre-compiled SM121a CUDA extensions into /opt/lex4/ext_cache')"

COPY docker/entrypoint.sh /usr/local/bin/lex4-entrypoint.sh
RUN chmod +x /usr/local/bin/lex4-entrypoint.sh

EXPOSE 8888 8000

ENTRYPOINT ["/usr/local/bin/lex4-entrypoint.sh"]
