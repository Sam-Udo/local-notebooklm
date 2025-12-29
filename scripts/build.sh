#!/bin/bash
# Build script for Local NotebookLM
# Run this on a machine with internet access

set -e

IMAGE_NAME="local-notebooklm"
VERSION="${1:-latest}"

echo "Building Local NotebookLM Docker image..."
echo "Image: ${IMAGE_NAME}:${VERSION}"
echo ""

# Build the image
docker build \
    -t "${IMAGE_NAME}:${VERSION}" \
    -f Dockerfile \
    .

echo ""
echo "Build complete."
echo "Image size: $(docker images ${IMAGE_NAME}:${VERSION} --format '{{.Size}}')"
echo ""
echo "To save for air-gapped transfer, run:"
echo "  ./scripts/export.sh ${VERSION}"

