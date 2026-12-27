# MusicBoxGift Fast 30s Preview Worker — ACE-Step 1.5 XL (4B DiT + 5Hz LM, MIT License)
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/runpod-volume/hf \
    HUGGINGFACE_HUB_CACHE=/runpod-volume/hf/hub \
    ACESTEP_CHECKPOINT_DIR=/runpod-volume/acestep-checkpoints \
    ACESTEP_CONFIG_PATH=acestep-v15-xl-turbo \
    ACESTEP_INIT_LLM=true \
    ACESTEP_LM_BACKEND=pt \
    ACESTEP_LM_MODEL_PATH=acestep-5Hz-lm-0.6B \
    ACESTEP_API_PORT=8001 \
    PATH="/root/.local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    ffmpeg \
    libsndfile1 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv and a STABLE Python 3.11 (avoids Ubuntu 22.04's buggy python3.11.0rc1 segfaults)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && uv python install 3.11

WORKDIR /app

# Clone official ACE-Step 1.5 repo and sync dependencies using uv's stable Python 3.11
RUN git clone --depth 1 https://github.com/ACE-Music/ACE-Step-1.5.git /app/ace-step \
    && cd /app/ace-step \
    && uv sync --python 3.11 --no-dev --frozen \
    && uv pip install --python .venv/bin/python runpod requests

RUN mkdir -p /runpod-volume/hf /runpod-volume/acestep-checkpoints

COPY handler.py /app/handler.py

CMD ["/app/ace-step/.venv/bin/python", "-u", "/app/handler.py"]
