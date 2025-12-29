#!/bin/bash
# Import Docker image on air-gapped machine
# Run this on the target VM after transferring the tar file

set -e

TAR_FILE="${1}"

if [ -z "${TAR_FILE}" ]; then
    echo "Usage: ./import.sh <tar-file>"
    echo "Example: ./import.sh local-notebooklm-latest.tar.gz"
    exit 1
fi

if [ ! -f "${TAR_FILE}" ]; then
    echo "Error: File not found: ${TAR_FILE}"
    exit 1
fi

echo "Importing Docker image from ${TAR_FILE}..."
echo ""

# Load the image
gunzip -c "${TAR_FILE}" | docker load

echo ""
echo "Import complete."
echo ""
echo "To run the application:"
echo "  docker run -p 8501:8501 -v notebooklm_data:/app/data local-notebooklm:latest"
echo ""
echo "Then open http://localhost:8501 in your browser."

