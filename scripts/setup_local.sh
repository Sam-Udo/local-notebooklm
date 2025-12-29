#!/bin/bash
# Local development setup script
# Run this to test Local NotebookLM without Docker

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"

echo "Setting up Local NotebookLM for development..."
echo "Project directory: ${PROJECT_DIR}"
echo ""

# Create virtual environment if it doesn't exist
if [ ! -d "${PROJECT_DIR}/venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "${PROJECT_DIR}/venv"
fi

# Activate virtual environment
source "${PROJECT_DIR}/venv/bin/activate"

# Install dependencies
echo "Installing Python dependencies..."
pip install --upgrade pip
CMAKE_ARGS="-DGGML_AVX2=ON" pip install -r "${PROJECT_DIR}/requirements.txt"

# Create directories
mkdir -p "${PROJECT_DIR}/models/llm"
mkdir -p "${PROJECT_DIR}/models/embeddings"
mkdir -p "${PROJECT_DIR}/models/tts"
mkdir -p "${PROJECT_DIR}/data"

echo ""
echo "Setup complete."
echo ""
echo "Next steps:"
echo "1. Download the LLM model:"
echo "   wget https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf -O models/llm/model.gguf"
echo ""
echo "2. Run the application:"
echo "   ./scripts/run_local.sh"

