#!/usr/bin/env bash
# Legal RAG — one-time setup script
# Run: bash setup.sh

set -e

echo ""
echo "╔══════════════════════════════════════╗"
echo "║     Legal RAG — Offline Setup        ║"
echo "╚══════════════════════════════════════╝"
echo ""

# Check Python
PYTHON=$(command -v python3 || command -v python || echo "")
if [ -z "$PYTHON" ]; then
  echo "✗ Python 3.10+ not found. Install from https://python.org"
  exit 1
fi

PY_VER=$($PYTHON -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "✓ Python $PY_VER"

# Create virtual environment
if [ ! -d ".venv" ]; then
  echo "→ Creating virtual environment…"
  $PYTHON -m venv .venv
fi

# Activate
source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate 2>/dev/null

# Upgrade pip
pip install --upgrade pip --quiet

# Install dependencies
echo "→ Installing dependencies (this may take a few minutes)…"
pip install -r requirements.txt --quiet

# Install the package itself in editable mode
pip install -e . --quiet

echo ""
echo "✓ Installation complete."
echo ""
echo "Next steps:"
echo "  1. Edit config/config.yaml — set your LLM backend"
echo "  2. Activate venv: source .venv/bin/activate"
echo "  3. Ingest a document: legal-rag ingest mycontract.pdf --matter acme_nda"
echo "  4. Ask a question:    legal-rag query \"What are the termination conditions?\""
echo "  5. Start web UI:      legal-rag serve"
echo ""
echo "LLM backend options:"
echo "  Ollama (easiest):  https://ollama.com → ollama pull llama3"
echo "  LM Studio:         https://lmstudio.ai  (set backend: openai_compat)"
echo "  Jan:               https://jan.ai       (set backend: openai_compat)"
echo "  LlamaCpp:          pip install llama-cpp-python (set backend: llamacpp)"
echo ""
