#!/usr/bin/env bash
# Demostración en vivo de la sustentación (minutos 3 a 8), siguiendo los puntos de la
# propuesta. Antes de empezar, abrir 'nvitop' en otra terminal, al lado de esta, para
# que se vea cómo reacciona la GPU en cada paso. Cada paso espera Enter.
#
# Uso:
#   scripts/demo.sh --revisar     # comprueba todo lo que la demostración necesita
#   scripts/demo.sh               # demostración de 5 minutos
#   CON_GEMMA=1 scripts/demo.sh   # agrega gemma3:4b en la GPU (~25 s más)
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
M="${MODELO:-llama3.2:3b}"
M2="${MODELO2:-gemma3:4b}"
NUBE="${MODELO_NUBE:-gemini-3.5-flash-lite}"
D=${DEMO_DIR:-/tmp/demo_resultados}   # carpeta de salida de la demostración
mkdir -p "$D"
paso() { printf '\n\033[1;34m━━ %s\033[0m\n' "$1"; read -rp "   [Enter] "; }
descargar() { "$PY" -c "import sys; sys.path.insert(0, 'scripts'); import ollama_client as oc; print('Modelos descargados de la VRAM:', oc.unload_all())" || true; }

if [ "${1:-}" = "--revisar" ]; then
  mal=0
  ver() { if eval "$2" > /dev/null 2>&1; then echo "  bien   $1"; else echo "  FALTA  $1 → $3"; mal=1; fi; }
  ver "GPU visible" "nvidia-smi" "revisar el driver (en WSL2, el de Windows)"
  ver "cargador conectado" "[ \"\$(cat /sys/class/power_supply/A*/online | head -1)\" = 1 ]" "conectar el portátil"
  ver "PyTorch ve la GPU" "'$PY' -c 'import torch; assert torch.cuda.is_available()'" "bash scripts/setup.sh"
  ver "servidor de Ollama" "curl -sf -m 5 http://127.0.0.1:11434/api/version" "arrancar 'ollama serve' en otra terminal"
  ver "modelo $M" "curl -sf -m 5 http://127.0.0.1:11434/api/tags | grep -q '$M'" "ollama pull $M"
  ver "strace (paso 2)" "command -v strace" "sudo apt install strace | sudo dnf install strace"
  ver "clave y modelo de nube ($NUBE)" "cd scripts && '../$PY' -c \"import importlib; from common import load_env; load_env(); importlib.import_module('07_local_vs_nube').Gemini('$NUBE').warm()\"" "revisar internet y .env; sin nube, el paso 7 muestra respuestas guardadas"
  echo "  VRAM ocupada ahora: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) (con más de ~1500 MiB, cerrar programas)"
  [ $mal = 0 ] && echo "Todo listo." || echo "Hay puntos por resolver."
  exit $mal
fi

descargar   # un modelo de Ollama que quedó cargado ocupa VRAM: se empieza desde el reposo

paso "1. La GPU y su estado de reposo"
nvidia-smi --query-gpu=name,memory.total,memory.used,pstate,power.draw,clocks.sm,temperature.gpu --format=csv

paso "2. El driver: por dónde pasa un programa para llegar a la GPU"
lsmod | grep -E '^nvidia' || echo "(sin módulos nvidia: en WSL2 la GPU llega por /dev/dxg)"
modinfo -F version nvidia 2>/dev/null; modinfo -F license nvidia 2>/dev/null
modinfo nvidia 2>/dev/null | grep -E '^signer'
mokutil --sb-state 2>/dev/null
ls -l /dev/nvidia* /dev/dxg 2>/dev/null
if command -v strace > /dev/null; then
  strace -f -y -e trace=openat,ioctl -o "$D/strace.txt" "$PY" -c \
    "import torch; x=torch.empty(2**28,dtype=torch.uint8,device='cuda'); torch.cuda.synchronize()"
  echo "El programa carga:  $(grep -E 'openat.*libcuda\.so' "$D/strace.txt" | grep -v ENOENT | grep -oE '"[^"]+"' | head -1 | tr -d '"')"
  echo "El programa abre:   $(grep -E 'openat.*/dev/(nvidia|dxg)' "$D/strace.txt" | grep -v ENOENT | grep -oE '/dev/[a-z0-9-]+' | sort -u | tr '\n' ' ')"
  echo "Peticiones ioctl:   $(grep -cE 'ioctl\([0-9]+</dev/(nvidia|dxg)' "$D/strace.txt")"
fi

paso "3. Reservar 2 GiB de VRAM y liberarlos (mirar nvitop)"
"$PY" scripts/03_vram.py --gib 2 --seconds 8 --out "$D" | grep -v '^Resultados'

paso "4. La misma multiplicación de matrices: CPU, GPU y Tensor Cores"
"$PY" scripts/04_matmul.py --sizes 4096 --reps 3 --warmup 1 --cases cpu-fp32 gpu-fp32 gpu-tf32 gpu-fp16 \
  --out "$D" 2>&1 | grep -E '^N=|omite'

paso "5a. $M en la GPU (mirar nvitop)"
"$PY" scripts/demo_llm.py --model "$M" --num-predict 90

paso "5b. $M solo en la CPU"
"$PY" scripts/demo_llm.py --model "$M" --cpu --num-predict 50

if [ "${CON_GEMMA:-0}" = 1 ]; then
  paso "5c. Un modelo más grande: $M2 en la GPU"
  "$PY" scripts/demo_llm.py --model "$M2" --num-predict 60
fi

if [ "$(findmnt -no FSTYPE -T /)" = btrfs ]; then   # en WSL2 la raíz es ext4: el punto 6 no aplica
  paso "6. Los modelos en un subvolumen Btrfs"
  bash scripts/06_btrfs.sh --verificar
fi

paso "7. La misma pregunta al modelo local y a la nube ($NUBE)"
"$PY" scripts/demo_nube.py --local "$M" --nube "$NUBE"

paso "Fin: se descargan los modelos y la GPU vuelve a reposo"
descargar
timeout 9 nvidia-smi --query-gpu=pstate,power.draw,clocks.sm,temperature.gpu,memory.used --format=csv -l 2 || true   # timeout corta el muestreo
