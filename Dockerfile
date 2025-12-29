# Local NotebookLM - Air-Gapped Docker Image
# This Dockerfile creates a fully self-contained image with all models baked in.
# Build this on a machine with internet, then transfer to offline environment.

FROM python:3.11-slim

# Prevent Python from writing .pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# Install system dependencies
# - build-essential: for compiling Python packages
# - ffmpeg: for audio processing (pydub)
# - wget: for downloading models
# - cmake: for llama-cpp-python compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ffmpeg \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (for Docker layer caching)
COPY requirements.txt .

# Install Python dependencies
# CMAKE_ARGS enables AVX2/AVX512 optimizations for llama.cpp
RUN CMAKE_ARGS="-DGGML_AVX2=ON" pip install --no-cache-dir -r requirements.txt

# Create model directories
RUN mkdir -p /models/llm /models/embeddings /models/tts /app/data

# Download LLM model (Llama 3.2 3B Instruct - Quantized)
# This is ~2GB and will be baked into the image
RUN wget -q --show-progress \
    "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf" \
    -O /models/llm/model.gguf

# Pre-download embedding model (all-MiniLM-L6-v2)
# This caches the model files in the image
RUN python -c "\
from sentence_transformers import SentenceTransformer; \
model = SentenceTransformer('all-MiniLM-L6-v2'); \
model.save('/models/embeddings/all-MiniLM-L6-v2')"

# Download Piper TTS models (optional - for podcast generation)
# Using en_US-lessac-medium as default voices
RUN mkdir -p /models/tts && \
    wget -q "https://github.com/rhasspy/piper/releases/download/v1.2.0/piper_amd64.tar.gz" \
    -O /tmp/piper.tar.gz && \
    tar -xzf /tmp/piper.tar.gz -C /usr/local/bin && \
    rm /tmp/piper.tar.gz && \
    wget -q "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx" \
    -O /models/tts/en_US-lessac-medium.onnx && \
    wget -q "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json" \
    -O /models/tts/en_US-lessac-medium.onnx.json

# Copy application code
COPY app/ /app/

# Set environment variables for the application
ENV LLM_MODEL_PATH=/models/llm/model.gguf
ENV EMBEDDING_MODEL_PATH=/models/embeddings/all-MiniLM-L6-v2
ENV DATA_DIR=/app/data
ENV PIPER_PATH=/usr/local/bin/piper/piper
ENV TTS_MODEL_PATH=/models/tts/en_US-lessac-medium.onnx

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD wget --no-verbose --tries=1 --spider http://localhost:8501/_stcore/health || exit 1

# Run Streamlit
CMD ["streamlit", "run", "main.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]

