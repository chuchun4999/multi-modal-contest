FROM runpod/pytorch:0.7.0-cu1241-torch260-ubuntu2004

ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONUNBUFFERED=1 \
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
        git \
        libgl1 \
        libglib2.0-0 \
    && python3.10 -m pip install --upgrade pip setuptools wheel \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-docker.txt /tmp/requirements-docker.txt
RUN python3.10 -m pip install -r /tmp/requirements-docker.txt \
    && rm /tmp/requirements-docker.txt \
    && python3.10 -c "import sys, torch; assert sys.version_info[:2] == (3, 10); assert torch.__version__.startswith('2.6.0+cu124'), torch.__version__"

COPY main.py /app/main.py
COPY runpod_job.py /app/runpod_job.py
COPY open /app/open
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN chmod +x /usr/local/bin/docker-entrypoint.sh \
    && python3.10 -c "from pathlib import Path; p=Path('/app/open/test/test.csv'); assert p.is_file(), 'Bundled competition data is missing'"

ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh", "/usr/local/bin/docker-entrypoint.sh"]
CMD []
