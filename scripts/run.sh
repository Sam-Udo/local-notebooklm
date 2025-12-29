#!/bin/bash
# Run Local NotebookLM container
# Use this script to start the application

set -e

IMAGE_NAME="local-notebooklm"
VERSION="${1:-latest}"
PORT="${2:-8501}"
CPU_THREADS="${3:-4}"

echo "Starting Local NotebookLM..."
echo "Port: ${PORT}"
echo "CPU Threads: ${CPU_THREADS}"
echo ""

docker run \
    --rm \
    -p "${PORT}:8501" \
    -v notebooklm_data:/app/data \
    -e CPU_THREADS="${CPU_THREADS}" \
    --memory="8g" \
    "${IMAGE_NAME}:${VERSION}"

