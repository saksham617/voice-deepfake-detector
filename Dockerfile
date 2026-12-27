# Production image for the FastAPI backend: voice detection (live calls and uploads), speaker
# and message checks, reports. The React frontend is deployed separately (see DEPLOYMENT.md).
#
# Models are downloaded while building, so a container starts without network access.

FROM python:3.12-slim

# ffmpeg converts browser recordings (webm, m4a, ogg); libsndfile can't read them.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV HF_HOME=/opt/huggingface PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# CPU-only builds from PyTorch's own index: the default ones bundle multi-GB CUDA packages.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.13.0 torchaudio==2.11.0
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# Speech encoder (~1.2 GB). Only these files: the repo also offers the same weights in a second
# format, which transformers would otherwise fetch too.
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download('facebook/wav2vec2-xls-r-300m', \
allow_patterns=['config.json', 'preprocessor_config.json', 'pytorch_model.bin'])"

# .dockerignore lets through only what the backend needs.
COPY src src
RUN python -c "from src.models import speaker_verification as sv; sv.ensure_model_loaded()"
COPY config config
COPY backend backend
COPY frontend/live-call frontend/live-call
COPY data/processed/models data/processed/models

# Reports and enrolled voiceprints are written to /data; mount a volume there to keep them.
RUN useradd --create-home --uid 1000 app && mkdir /data && chown app /data
USER app

# Without a speech-to-text key the app would show placeholder transcripts, so they are off here.
ENV VG_AUTH__ENABLED=true VG_DATA_DIR=/data VG_TRANSCRIPTION__ENGINE=off HF_HUB_OFFLINE=1 PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import os, urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"

# One worker: call rooms and transcripts live in memory, and each worker would load its own models.
CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT}"]
