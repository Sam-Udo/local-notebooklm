#!/bin/bash
# Export Docker image for air-gapped transfer
# Creates a compressed tar file that can be copied to offline machines

set -e

IMAGE_NAME="local-notebooklm"
VERSION="${1:-latest}"
OUTPUT_DIR="${2:-.}"
OUTPUT_FILE="${OUTPUT_DIR}/local-notebooklm-${VERSION}.tar.gz"

echo "Exporting ${IMAGE_NAME}:${VERSION}..."
echo "Output: ${OUTPUT_FILE}"
echo ""

# Save and compress the image
docker save "${IMAGE_NAME}:${VERSION}" | gzip > "${OUTPUT_FILE}"

# Show file info
SIZE=$(ls -lh "${OUTPUT_FILE}" | awk '{print $5}')
echo ""
echo "Export complete."
echo "File: ${OUTPUT_FILE}"
echo "Size: ${SIZE}"
echo ""
echo "Transfer this file to your air-gapped VM and run:"
echo "  ./scripts/import.sh local-notebooklm-${VERSION}.tar.gz"

