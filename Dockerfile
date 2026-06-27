FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu20.04

ARG DEBIAN_FRONTEND=noninteractive
ARG MINICONDA_VERSION=py310_24.11.1-0
ARG MINICONDA_SHA256=7a3cdbb78a642b2b6dd0687c9e09824e53330368ab57406e27d88e25c4fe4e40

ENV PATH=/opt/conda/bin:${PATH} \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/models \
    TRANSFORMERS_CACHE=/workspace/models \
    RUNPOD_DATA_DIR=/app/open \
    RUNPOD_MODEL=Qwen/Qwen3.5-9B \
    RUNPOD_MODEL_CACHE=/workspace/models \
    RUNPOD_BATCH_SIZE=2 \
    RUNPOD_MAX_NEW_TOKENS=4 \
    RUNPOD_MAX_IMAGE_PIXELS=501760 \
    RUNPOD_ATTN_IMPLEMENTATION=sdpa \
    RUNPOD_LOCAL_FILES_ONLY=false \
    RUNPOD_OUTPUT=/workspace/outputs/submission.csv \
    RUNPOD_POD_ACTION=stop \
    AUTO_TERMINATE_POD=false \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        libgl1 \
        libglib2.0-0 \
    && curl -fsSL \
        "https://repo.anaconda.com/miniconda/Miniconda3-${MINICONDA_VERSION}-Linux-x86_64.sh" \
        -o /tmp/miniconda.sh \
    && printf '%s  %s\n' "${MINICONDA_SHA256}" /tmp/miniconda.sh | sha256sum -c - \
    && bash /tmp/miniconda.sh -b -p /opt/conda \
    && rm /tmp/miniconda.sh \
    && /opt/conda/bin/python -m pip install --upgrade pip setuptools wheel \
    && apt-get purge -y --auto-remove curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-docker.txt /tmp/requirements-docker.txt
RUN python -m pip install \
        torch==2.6.0 \
        torchvision==0.21.0 \
        --index-url https://download.pytorch.org/whl/cu124 \
    && python -m pip install -r /tmp/requirements-docker.txt \
    && rm /tmp/requirements-docker.txt \
    && python -c "import sys, torch; assert sys.version_info[:2] == (3, 10); assert torch.__version__.startswith('2.6.0+cu124'), torch.__version__"

COPY main.py /app/main.py
COPY runpod_job.py /app/runpod_job.py
COPY open /app/open
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN chmod +x /usr/local/bin/docker-entrypoint.sh \
    && python -c "from pathlib import Path; p=Path('/app/open/test/test.csv'); assert p.is_file(), 'Bundled competition data is missing'"

ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh", "/usr/local/bin/docker-entrypoint.sh"]
CMD []
