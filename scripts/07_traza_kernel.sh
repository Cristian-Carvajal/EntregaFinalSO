#!/usr/bin/env bash
# E7 · La frontera usuario/kernel de un programa CUDA.
#
# 1) strace -f -c: cuenta las llamadas al sistema de un programa que reserva VRAM.
#    Se espera ver muchas ioctl(): es la forma en que el driver de usuario (libcuda)
#    le pide al módulo del kernel que reserve memoria o lance trabajo en la GPU.
# 2) strace -e openat,ioctl,mmap: muestra qué archivos de dispositivo abre
#    (/dev/nvidiactl, /dev/nvidia0, /dev/nvidia-uvm en Linux nativo; /dev/dxg en WSL2).
# 3) perf stat (si existe): ciclos, instrucciones, cambios de contexto y fallos de
#    página de la multiplicación de matrices en CPU.
#
# Requiere: strace (sudo dnf install strace) y opcionalmente perf (sudo dnf install perf).
# Uso: scripts/07_traza_kernel.sh [carpeta_resultados]
set -u
OUT_DIR="${1:-${RUN_DIR:-results/$(hostname)_$(date +%Y%m%d-%H%M%S)}}"
mkdir -p "$OUT_DIR"
PY="${PYTHON:-.venv/bin/python}"
HERE="$(cd "$(dirname "$0")" && pwd)"

PROG="import torch,time; x=torch.empty(512*2**20,dtype=torch.uint8,device='cuda'); x.fill_(1); torch.cuda.synchronize(); del x"

if command -v strace >/dev/null; then
  echo "== strace -c (resumen de llamadas al sistema) =="
  strace -f -c -o "$OUT_DIR/strace_resumen.txt" "$PY" -c "$PROG"
  head -30 "$OUT_DIR/strace_resumen.txt"

  echo; echo "== Archivos de dispositivo abiertos y ioctl por descriptor =="
  strace -f -e trace=openat,ioctl,mmap -o "$OUT_DIR/strace_detalle.txt" "$PY" -c "$PROG"
  grep -E '/dev/(nvidia|dxg)' "$OUT_DIR/strace_detalle.txt" | grep openat | sort -u | head -20
  echo "ioctl totales: $(grep -c 'ioctl(' "$OUT_DIR/strace_detalle.txt")"
  echo "mmap totales:  $(grep -c 'mmap(' "$OUT_DIR/strace_detalle.txt")"
  # Línea base: el mismo programa sin GPU no debe tocar /dev/nvidia*
  strace -f -c -o "$OUT_DIR/strace_resumen_cpu.txt" "$PY" -c "import torch; x=torch.empty(512*2**20,dtype=torch.uint8); x.fill_(1); del x"
  echo "ioctl (programa sin GPU): $(awk '$NF=="ioctl"{print $4}' "$OUT_DIR/strace_resumen_cpu.txt")"

  echo; echo "== ¿Cada lanzamiento de trabajo a la GPU es una llamada al sistema? =="
  for L in 10 1000; do
    strace -f -c -o "$OUT_DIR/strace_lanzamientos_$L.txt" "$PY" -c \
      "import torch; a=torch.randn(256,256,device='cuda'); torch.cuda.synchronize(); [torch.mm(a,a) for _ in range($L)]; torch.cuda.synchronize()"
    echo "lanzamientos=$L  ioctl=$(awk '$NF=="ioctl"{print $4}' "$OUT_DIR/strace_lanzamientos_$L.txt")"
  done | tee "$OUT_DIR/strace_lanzamientos.txt"
else
  echo "strace no está instalado: sudo dnf install strace (Fedora) | sudo apt install strace (Ubuntu)"
fi

echo
if command -v perf >/dev/null; then
  echo "== perf stat: multiplicación de matrices 2048x2048 en CPU =="
  perf stat -e cycles:u,instructions:u,context-switches,cpu-migrations,page-faults \
    -o "$OUT_DIR/perf_matmul_cpu.txt" \
    "$PY" -c "import torch; a=torch.randn(2048,2048); b=torch.randn(2048,2048); [torch.mm(a,b) for _ in range(10)]"
  cat "$OUT_DIR/perf_matmul_cpu.txt"
else
  echo "perf no está instalado: sudo dnf install perf (Fedora). En WSL2 suele no estar disponible."
fi
