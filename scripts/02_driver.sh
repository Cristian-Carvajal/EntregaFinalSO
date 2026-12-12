#!/usr/bin/env bash
# Punto 2 de la propuesta · El driver: qué está instalado, cómo está firmado y por
# dónde pasa un programa para llegar a la GPU.
#
# 1) Inventario: módulo del kernel (versión, licencia, firma), Secure Boot, paquetes
#    instalados, bibliotecas del driver de usuario y archivos de dispositivo.
# 2) Capas: strace sobre un programa que usa la GPU. Se espera que abra /dev/nvidia*
#    (en WSL2, /dev/dxg) y haga ioctl(): así el driver de usuario (libcuda) le pide
#    trabajo al módulo del kernel, que es el único que toca el hardware. Línea base:
#    el mismo programa sin GPU.
#
# No modifica nada. Algunos datos (firma del módulo, mokutil) pueden pedir sudo: si no
# hay permisos, se anota y se sigue. strace: sudo dnf install strace.
# Uso: scripts/02_driver.sh [carpeta_resultados]
set -u
OUT_DIR="${1:-${RUN_DIR:-results/$(hostname)_$(date +%Y%m%d-%H%M%S)}}"
mkdir -p "$OUT_DIR"
PY="${PYTHON:-.venv/bin/python}"
OUT="$OUT_DIR/driver.txt"

sec() { printf '\n===== %s =====\n' "$1"; }
run() { printf '$ %s\n' "$*"; bash -c "$*" 2>&1 || true; }

{
  sec "Sistema"
  run "cat /etc/os-release | head -4"
  run "uname -r"
  run "grep -qi microsoft /proc/version && echo 'WSL2: sí (GPU paravirtualizada por Windows, /dev/dxg)' || echo 'WSL2: no (Linux nativo)'"
  run "lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|Core'"
  run "free -h | head -2"

  sec "Hardware PCI de la GPU y driver del kernel que la controla"
  run "lspci -nnk 2>/dev/null | grep -A3 -Ei 'vga|3d controller' || echo 'lspci no disponible'"

  sec "Módulos del kernel NVIDIA cargados"
  run "lsmod | grep -E '^nvidia|^nouveau' || echo 'ningún módulo nvidia/nouveau cargado'"
  run "cat /proc/driver/nvidia/version 2>/dev/null || echo '/proc/driver/nvidia no existe'"

  sec "Metadatos del módulo nvidia (versión, licencia, firma)"
  run "modinfo -F version nvidia"
  run "modinfo -F license nvidia"
  run "modinfo -F filename nvidia"
  run "modinfo nvidia 2>/dev/null | grep -Ei '^(signer|sig_key|sig_hashalgo)'"

  sec "Secure Boot y claves propias (MOK)"
  run "mokutil --sb-state 2>/dev/null || echo 'mokutil no disponible'"
  run "mokutil --list-enrolled 2>/dev/null | grep -Ei 'subject|issuer' | head -6"

  sec "Cómo se instaló (paquetes del driver)"
  run "rpm -qa 2>/dev/null | grep -Ei 'nvidia|akmod' | sort || true"
  run "dpkg -l 2>/dev/null | grep -Ei 'nvidia' | awk '{print \$2, \$3}' | head -10 || true"

  sec "Driver de usuario (bibliotecas que cargan las aplicaciones)"
  run "ldconfig -p | grep -E 'libcuda\\.so|libnvidia-ml\\.so' || ls /usr/lib/wsl/lib/ 2>/dev/null | grep -E 'libcuda|libnvidia-ml'"

  sec "Archivos de dispositivo (interfaz usuario → kernel)"
  run "ls -l /dev/nvidia* /dev/dxg 2>/dev/null; true"

  sec "nvidia-smi (consulta por NVML)"
  run "nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,pstate --format=csv"
} | tee "$OUT"

echo
if command -v strace >/dev/null; then
  PROG="import torch; x=torch.empty(256*2**20,dtype=torch.uint8,device='cuda'); x.fill_(1); torch.cuda.synchronize(); del x"
  BASE="import torch; x=torch.empty(256*2**20,dtype=torch.uint8); x.fill_(1); del x"
  # -y escribe la ruta de cada descriptor: así se separan los ioctl que van a la GPU de los que
  # Python hace sobre cualquier archivo que abre (TCGETS)
  T=$(mktemp -d)
  strace -f -y -e trace=openat,ioctl -o "$T/gpu.txt" "$PY" -c "$PROG"
  strace -f -y -e trace=openat,ioctl -o "$T/cpu.txt" "$PY" -c "$BASE"
  DEV='ioctl\([0-9]+</dev/(nvidia|dxg)'
  # se guardan solo las líneas del driver; la traza completa son miles de archivos de Python
  grep -E "$DEV|openat.*(/dev/nvidia|/dev/dxg|libcuda\.so|libdxcore|libnvidia-ml)" "$T/gpu.txt" > "$OUT_DIR/strace_detalle.txt"
  {
    echo "== Bibliotecas del driver de usuario que carga el programa con GPU =="
    grep -E 'openat.*(libcuda\.so|libdxcore|libnvidia-ml)' "$T/gpu.txt" | grep -v ENOENT | grep -oE '"[^"]+"' | tr -d '"' | awk '!v[$0]++'
    echo "== Archivos de dispositivo que abre =="
    echo "programa con GPU: $(grep -E 'openat.*/dev/(nvidia|dxg)' "$T/gpu.txt" | grep -v ENOENT | grep -oE '/dev/[a-z0-9-]+' | sort -u | tr '\n' ' ')"
    echo "programa sin GPU: $(grep -E 'openat.*/dev/(nvidia|dxg)' "$T/cpu.txt" | grep -v ENOENT | grep -oE '/dev/[a-z0-9-]+' | sort -u | tr '\n' ' ' | grep . || echo ninguno)"
    echo "== Llamadas ioctl a esos archivos =="
    echo "programa con GPU: $(grep -cE "$DEV" "$T/gpu.txt")"
    echo "programa sin GPU: $(grep -cE "$DEV" "$T/cpu.txt")"
  } | tee "$OUT_DIR/strace_capas.txt"
  rm -rf "$T"
else
  echo "strace no está instalado (sudo dnf install strace | sudo apt install strace): se omite la traza." \
    | tee "$OUT_DIR/strace_capas.txt"
fi
echo "Inventario en $OUT"
