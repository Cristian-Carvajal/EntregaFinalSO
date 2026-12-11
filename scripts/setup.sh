#!/usr/bin/env bash
# Prepara el entorno de Python del proyecto (.venv) y verifica la pila GPU.
# No instala el driver de NVIDIA ni Ollama: ver docs/instalacion.md.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
if [ "${1:-}" = "--nube" ]; then
  .venv/bin/pip install -r requirements-nube.txt
fi

echo
echo "== Verificación =="
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv \
  || echo "AVISO: nvidia-smi no encontrado (¿driver instalado?)"
.venv/bin/python -c "import torch; print('torch', torch.__version__, '| CUDA disponible:', torch.cuda.is_available())"
command -v ollama >/dev/null && ollama --version || echo "AVISO: ollama no encontrado (ver docs/instalacion.md)"
