#!/bin/bash
# Download models for local development
# Run this script to fetch all required models

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"

echo "Downloading models for Local NotebookLM..."
echo ""

# Create directories
mkdir -p "${PROJECT_DIR}/models/llm"
mkdir -p "${PROJECT_DIR}/models/embeddings"
mkdir -p "${PROJECT_DIR}/models/tts"

# Download LLM (Llama 3.2 3B Instruct - Q4_K_M quantized)
LLM_PATH="${PROJECT_DIR}/models/llm/model.gguf"
if [ ! -f "${LLM_PATH}" ]; then
    echo "Downloading Llama 3.2 3B Instruct (Q4_K_M)..."
    echo "This is about 2GB and may take a while..."
    wget -q --show-progress \
        "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf" \
        -O "${LLM_PATH}"
    echo "LLM downloaded: ${LLM_PATH}"
else
    echo "LLM already exists: ${LLM_PATH}"
fi

# Download embedding model using Python
echo ""
echo "Downloading embedding model (all-MiniLM-L6-v2)..."
python3 -c "
from sentence_transformers import SentenceTransformer
import os
model_path = '${PROJECT_DIR}/models/embeddings/all-MiniLM-L6-v2'
if not os.path.exists(model_path):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    model.save(model_path)
    print(f'Embedding model saved to: {model_path}')
else:
    print(f'Embedding model already exists: {model_path}')
"

# Download Piper TTS (optional)
echo ""
echo "Downloading Piper TTS (optional, for podcast generation)..."

PIPER_PATH="${PROJECT_DIR}/models/tts/piper"
if [ ! -f "${PIPER_PATH}" ]; then
    # Detect architecture
    ARCH=$(uname -m)
    case "${ARCH}" in
        x86_64)
            PIPER_URL="https://github.com/rhasspy/piper/releases/download/v1.2.0/piper_amd64.tar.gz"
            ;;
        aarch64|arm64)
            PIPER_URL="https://github.com/rhasspy/piper/releases/download/v1.2.0/piper_arm64.tar.gz"
            ;;
        *)
            echo "Warning: Unsupported architecture ${ARCH} for Piper TTS"
            PIPER_URL=""
            ;;
    esac
    
    if [ -n "${PIPER_URL}" ]; then
        wget -q --show-progress "${PIPER_URL}" -O /tmp/piper.tar.gz
        tar -xzf /tmp/piper.tar.gz -C "${PROJECT_DIR}/models/tts"
        rm /tmp/piper.tar.gz
        echo "Piper downloaded to: ${PROJECT_DIR}/models/tts/piper"
    fi
else
    echo "Piper already exists: ${PIPER_PATH}"
fi

# Download Piper voice
VOICE_PATH="${PROJECT_DIR}/models/tts/en_US-lessac-medium.onnx"
if [ ! -f "${VOICE_PATH}" ]; then
    echo "Downloading Piper voice model..."
    wget -q --show-progress \
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx" \
        -O "${VOICE_PATH}"
    wget -q \
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json" \
        -O "${VOICE_PATH}.json"
    echo "Voice model downloaded: ${VOICE_PATH}"
else
    echo "Voice model already exists: ${VOICE_PATH}"
fi

echo ""
echo "All models downloaded successfully."
echo ""
echo "Total model sizes:"
du -sh "${PROJECT_DIR}/models/"*

