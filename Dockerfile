# MusicBoxGift Fast 30s Preview Worker — ACE-Step 1.5 (MIT License)
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/runpod-volume/hf \
    HUGGINGFACE_HUB_CACHE=/runpod-volume/hf/hub \
    ACESTEP_CHECKPOINT_DIR=/runpod-volume/acestep-checkpoints \
    ACESTEP_CONFIG_PATH=acestep-v15-turbo \
    ACESTEP_API_PORT=8001 \
    PATH="/root/.local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    ffmpeg \
    libsndfile1 \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast, reproducible ACE-Step 1.5 dependency sync
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

WORKDIR /app

# Clone official ACE-Step 1.5 repo and install dependencies
RUN git clone --depth 1 https://github.com/ACE-Music/ACE-Step-1.5.git /app/ace-step \
    && cd /app/ace-step \
    && uv sync --no-dev --frozen \
    && uv pip install runpod requests

RUN mkdir -p /runpod-volume/hf /runpod-volume/acestep-checkpoints

COPY handler.py /app/handler.py

CMD ["/app/ace-step/.venv/bin/python", "-u", "/app/handler.py"]
