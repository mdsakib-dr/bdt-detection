# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — Bangladeshi Taka Note Detection API
# Phase-2: REST API served via FastAPI + Uvicorn inside Docker
#
# Build:
#   c .
#
# Run (CPU):
#   docker run -p 8000:8000 bdt-detection:latest
#
# Run (with GPU):
#   docker run --gpus all -p 8000:8000 bdt-detection:latest
# ─────────────────────────────────────────────────────────────────────────────

# ── Base image ────────────────────────────────────────────────────────────────
# python:3.11-slim keeps the image small while still having pip + C build tools.
# Use python:3.11 (full) if you hit missing system library errors.
FROM python:3.11-slim

# ── Metadata ─────────────────────────────────────────────────────────────────
LABEL maintainer="Your Name <your@email.com>"
LABEL description="Bangladeshi Taka Note Detection REST API (YOLOv8)"
LABEL version="1.0.0"

# ── Prevent Python from writing .pyc files and enable unbuffered logs ─────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# ── Set working directory inside the container ────────────────────────────────
WORKDIR /app

# ── System dependencies ───────────────────────────────────────────────────────
# libgl1 + libglib2.0-0 are required by OpenCV (headless build still needs them)
# libgomp1 is required by some torch/ultralytics native extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ───────────────────────────────────────────────────────
# Copy requirements first to leverage Docker layer cache:
# as long as requirements.txt doesn't change, this layer won't be rebuilt.
COPY requirements.txt .

# Install CPU-only torch to keep the image size manageable (~2 GB vs ~5 GB GPU).
# Remove the --index-url flag below if you need GPU support and have CUDA drivers.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        torch==2.3.1 \
        torchvision==0.18.1 \
        --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# ── Copy source code ──────────────────────────────────────────────────────────
COPY app/      ./app/
COPY model/    ./model/

# ── Expose the API port ───────────────────────────────────────────────────────
EXPOSE 8000

# ── Health-check (used by Docker Compose / Kubernetes) ───────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# ── Entrypoint ────────────────────────────────────────────────────────────────
# 0.0.0.0 binds to all interfaces so the host can reach the container.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
