#!/usr/bin/env bash
# Demostración en vivo (5 minutos). Antes de empezar, abrir 'nvitop' en otra terminal,
# al lado de esta, para que se vea cómo reacciona la GPU en cada paso.
# Cada paso espera Enter. Tiempos objetivo entre corchetes.
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
M="${MODELO:-llama3.2:3b}"
paso() { printf '\n\033[1;34m━━ %s\033[0m\n' "$1"; read -rp "   [Enter] "; }

paso "1. La GPU vista por el sistema [40 s]"
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,pstate,clocks.sm,power.draw,temperature.gpu --format=csv
lsmod | grep -E '^nvidia' || echo "(sin módulos nvidia: ¿WSL2? la GPU llega por /dev/dxg)"
modinfo -F license nvidia 2>/dev/null; modinfo nvidia 2>/dev/null | grep -E '^signer'
mokutil --sb-state 2>/dev/null
ls -l /dev/nvidia* /dev/dxg 2>/dev/null

paso "2. Solo el kernel toca el hardware: ioctl sobre /dev/nvidia* [40 s]"
if command -v strace >/dev/null; then
  strace -f -e trace=openat,ioctl -o /tmp/demo_strace.txt "$PY" -c \
    "import torch; x=torch.empty(2**28,dtype=torch.uint8,device='cuda'); torch.cuda.synchronize()"
  grep -E 'openat.*/dev/(nvidia|dxg)' /tmp/demo_strace.txt | awk '{print $2, $3}' | sort -u | head -6
  echo "llamadas ioctl: $(grep -c 'ioctl(' /tmp/demo_strace.txt)"
else
  echo "strace no instalado"
fi

paso "3. Reservar 2 GiB de VRAM y liberarlos (mirar nvitop) [40 s]"
"$PY" scripts/02_vram.py hold --gib 2 --seconds 10 --out /tmp/demo_resultados

paso "4. Multiplicación de matrices 4096×4096: CPU, GPU FP32, GPU FP16 [60 s]"
"$PY" scripts/03_matmul.py --sizes 4096 --reps 3 --warmup 1 --cases cpu-fp32 gpu-fp32 gpu-fp16 \
  --out /tmp/demo_resultados 2>&1 | grep -E '^N='

paso "5. Modelo de lenguaje en la GPU [50 s]"
"$PY" scripts/demo_llm.py --model "$M"

paso "6. El mismo modelo solo en la CPU [50 s]"
"$PY" scripts/demo_llm.py --model "$M" --cpu --num-predict 60

paso "7. Estado final: la GPU vuelve a reposo"
nvidia-smi --query-gpu=pstate,clocks.sm,power.draw,temperature.gpu,memory.used --format=csv
echo "Fin de la demostración."
