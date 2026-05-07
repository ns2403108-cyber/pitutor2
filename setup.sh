#!/bin/bash
# PiTutor v2 — Setup Script for Raspberry Pi 5
# Run: chmod +x setup.sh && ./setup.sh
set -e

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
log() { echo -e "${GREEN}[PiTutor]${NC} $1"; }
warn() { echo -e "${YELLOW}[warn]${NC} $1"; }

log "=== PiTutor v2 Setup ==="

# System packages
log "Installing system packages…"
sudo apt update -q
sudo apt install -y python3-pip python3-venv git cmake build-essential \
  libopenblas-dev wget libgomp1

# Determine current directory
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Virtual environment inside the cloned repo
log "Creating virtual environment…"
python3 -m venv "$DIR/venv"
source "$DIR/venv/bin/activate"

# Python packages
log "Installing Python packages (this takes a few minutes)…"
pip install --upgrade pip -q
pip install fastapi uvicorn python-multipart pypdf -q
pip install sentence-transformers faiss-cpu -q
pip install psutil libzim -q

# llama-cpp-python — compile for Pi 5 ARM (no CUDA)
log "Building llama-cpp-python for ARM (5–10 min)…"
CMAKE_ARGS="-DLLAMA_BLAS=ON -DLLAMA_BLAS_VENDOR=OpenBLAS" \
  pip install llama-cpp-python --no-binary llama-cpp-python

# Create app directories inside repo
mkdir -p "$DIR/models" "$DIR/docs"

# Download Phi-3 Mini models (Q8 and Q4) into repo models directory
MODEL_Q4="$DIR/models/Phi-3-mini-4k-instruct-q4.gguf"
MODEL_Q8="$DIR/models/Phi-3-mini-4k-instruct-q8_0.gguf"

if [ ! -f "$MODEL_Q4" ]; then
  log "Downloading Phi-3 Mini Q4 model (~2.4 GB)…"
  wget -c --show-progress \
    -O "$MODEL_Q4" \
    "https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/resolve/main/Phi-3-mini-4k-instruct-q4.gguf"
fi

if [ ! -f "$MODEL_Q8" ]; then
  log "Downloading Phi-3 Mini Q8 model (~4.1 GB)…"
  wget -c --show-progress \
    -O "$MODEL_Q8" \
    "https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/resolve/main/Phi-3-mini-4k-instruct-q8_0.gguf"
fi

# Create systemd service (optional auto-start)
log "Creating systemd service…"
cat > /tmp/pitutor.service << EOF
[Unit]
Description=PiTutor Offline AI Tutor
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$DIR
Environment=PATH=$DIR/venv/bin
ExecStart=$DIR/venv/bin/uvicorn main:app --host 0.0.0.0 --port 8080 --workers 1
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo cp /tmp/pitutor.service /etc/systemd/system/pitutor.service
sudo systemctl daemon-reload
sudo systemctl enable pitutor.service

PI_IP=$(hostname -I | awk '{print $1}')

echo ""
echo "════════════════════════════════════════"
echo "  PiTutor v2 setcup complete!"
echo "════════════════════════════════════════"
echo ""
echo "  Manual start:"
echo "    cd $DIR"
echo "    source venv/bin/activate"
echo "    uvicorn main:app --host 0.0.0.0 --port 8080"
echo ""
echo "  Auto-start (runs on boot):"
echo "    sudo systemctl start pitutor"
echo ""
echo "  Open in browser:"
echo "    http://${PI_IP}:8080"
echo ""
echo "  Keyboard shortcuts:"
echo "    Ctrl+N    New chat"
echo "    Ctrl+B    Toggle sidebar"
echo "    Ctrl+E    Export conversation"
echo "════════════════════════════════════════"
