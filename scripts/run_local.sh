#!/bin/bash
# Run Local NotebookLM in development mode (without Docker)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"

# Activate virtual environment
source "${PROJECT_DIR}/venv/bin/activate"

# Set environment variables for local development
export LLM_MODEL_PATH="${PROJECT_DIR}/models/llm/model.gguf"
export EMBEDDING_MODEL_PATH="${PROJECT_DIR}/models/embeddings"
export DATA_DIR="${PROJECT_DIR}/data"
export PIPER_PATH="piper"
export TTS_MODEL_PATH="${PROJECT_DIR}/models/tts"
export CPU_THREADS="${CPU_THREADS:-4}"

# Change to app directory
cd "${PROJECT_DIR}/app"

echo "Starting Local NotebookLM..."
echo "LLM Model: ${LLM_MODEL_PATH}"
echo "Data Directory: ${DATA_DIR}"
echo ""

# Run Streamlit
streamlit run main.py \
    --server.port=8501 \
    --server.address=localhost \
    --browser.gatherUsageStats=false

