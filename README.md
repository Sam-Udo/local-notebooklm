# Local NotebookLM

A fully offline clone of Google's NotebookLM. Runs on CPU without internet connection.

## Features

- **Document Upload**: PDF, DOCX, TXT, and Markdown files
- **RAG Chat**: Ask questions and get answers grounded in your documents
- **Podcast Generation**: Create audio overviews with two AI hosts (like NotebookLM)
- **100% Offline**: All processing happens locally - your data never leaves your machine

## Quick Start

### Option 1: Docker (Recommended)

```bash
# Build the image (requires internet)
./scripts/build.sh

# Run the container
./scripts/run.sh
```

Then open http://localhost:8501 in your browser.

### Option 2: Local Development

```bash
# Setup virtual environment and dependencies
./scripts/setup_local.sh

# Download required models
source venv/bin/activate
./scripts/download_models.sh

# Run the application
./scripts/run_local.sh
```

## Air-Gapped Deployment

For deploying to machines without internet access:

### On a machine with internet:

```bash
# Build the complete image with all models
./scripts/build.sh latest

# Export to a tar file
./scripts/export.sh latest
```

This creates `local-notebooklm-latest.tar.gz` (approximately 4-5GB).

### On the air-gapped machine:

```bash
# Copy the tar file to the machine, then:
./scripts/import.sh local-notebooklm-latest.tar.gz

# Run the application
docker run -p 8501:8501 -v notebooklm_data:/app/data local-notebooklm:latest
```

## Technical Stack

| Component | Technology | Why |
|-----------|------------|-----|
| LLM | Llama 3.2 3B (via llama.cpp) | Best CPU inference performance |
| Embeddings | all-MiniLM-L6-v2 | Fast, accurate, only 80MB |
| Vector DB | ChromaDB | Lightweight, no server needed |
| TTS | Piper | CPU-optimized, human-like voices |
| Frontend | Streamlit | Simple, single-process |

## Hardware Requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| RAM | 8GB | 16GB |
| CPU Cores | 4 | 8+ |
| Disk | 10GB | 20GB |

### Performance Expectations

- **Document Ingestion**: ~1-2 seconds per page
- **Chat Response**: ~15-20 tokens/second
- **Podcast Generation**: 2-5 minutes for a 5-minute podcast

## Configuration

Environment variables:

```bash
LLM_MODEL_PATH=/models/llm/model.gguf
EMBEDDING_MODEL_PATH=/models/embeddings/all-MiniLM-L6-v2
DATA_DIR=/app/data
PIPER_PATH=/usr/local/bin/piper/piper
TTS_MODEL_PATH=/models/tts/en_US-lessac-medium.onnx
CPU_THREADS=4  # Adjust based on your CPU
```

## Project Structure

```
local_notebooklm/
├── app/
│   ├── main.py              # Streamlit frontend
│   ├── document_processor.py # PDF/DOCX parsing and chunking
│   ├── rag_engine.py        # Embeddings and vector search
│   ├── llm_engine.py        # LLM wrapper (llama.cpp)
│   └── podcast_generator.py # TTS and audio generation
├── scripts/
│   ├── build.sh             # Build Docker image
│   ├── export.sh            # Export for air-gap transfer
│   ├── import.sh            # Import on air-gapped machine
│   ├── run.sh               # Run Docker container
│   ├── setup_local.sh       # Local dev setup
│   ├── run_local.sh         # Run locally (no Docker)
│   └── download_models.sh   # Download models for local dev
├── Dockerfile               # Production image (with models)
├── Dockerfile.dev           # Development image (lighter)
├── docker-compose.yml       # Docker Compose config
└── requirements.txt         # Python dependencies
```

## Using a Different LLM

You can swap the LLM model by:

1. Download a different GGUF model (recommended: 3B-7B parameters, Q4_K_M quantization)
2. Place it in `/models/llm/` (or update `LLM_MODEL_PATH`)
3. Update the chat prompt format in `llm_engine.py` if the model uses different tokens

## Troubleshooting

### "Out of memory" errors
- Reduce `n_ctx` in llm_engine.py (try 2048 instead of 4096)
- Use a smaller quantization (Q3_K_M instead of Q4_K_M)
- Allocate more RAM to Docker

### Slow responses
- Increase `CPU_THREADS` to match your physical cores
- Use a smaller model
- Check that AVX2 is enabled (most modern CPUs support it)

### Podcast audio not generating
- Piper TTS requires specific voice files
- Check that the voice model files exist in `/models/tts/`
- The script is still generated even if TTS fails - copy it to an external TTS service

## License

MIT License - Use freely for personal and commercial projects.

