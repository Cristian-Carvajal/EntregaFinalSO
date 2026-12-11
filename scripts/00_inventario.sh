#!/usr/bin/env bash
# E0 · Inventario del sistema: cómo está montada la pila GPU en este equipo.
#
# Recoge evidencia de cada capa: hardware PCI, módulo del kernel (versión, licencia,
# firma), Secure Boot, archivos de dispositivo, gestión de energía, CUDA y Ollama.
# No modifica nada. Algunos datos (firma del módulo, mokutil) pueden pedir sudo:
# si no hay permisos, se anota y se sigue.
#
# Uso: scripts/00_inventario.sh [carpeta_resultados]
set -u
OUT_DIR="${1:-${RUN_DIR:-results/$(hostname)_$(date +%Y%m%d-%H%M%S)}}"
mkdir -p "$OUT_DIR"
OUT="$OUT_DIR/inventario.txt"

sec() { printf '\n===== %s =====\n' "$1"; }
run() { printf '$ %s\n' "$*"; bash -c "$*" 2>&1 || true; }

{
  sec "Sistema"
  run "cat /etc/os-release | head -4"
  run "uname -r"
  run "cat /proc/cmdline"
  run "lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|Core|MHz'"
  run "free -h"

  sec "Virtualización (WSL2 usa GPU paravirtualizada por /dev/dxg)"
  run "grep -qi microsoft /proc/version && echo 'WSL2: sí' || echo 'WSL2: no (Linux nativo)'"
  run "systemd-detect-virt 2>/dev/null || echo 'systemd-detect-virt no disponible'"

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
  run "modinfo -F parm nvidia 2>/dev/null | head -20"

  sec "Secure Boot y modo lockdown del kernel"
  run "mokutil --sb-state 2>/dev/null || echo 'mokutil no disponible'"
  run "cat /sys/kernel/security/lockdown 2>/dev/null || echo 'sin interfaz lockdown'"
  run "mokutil --list-enrolled 2>/dev/null | grep -Ei 'subject|issuer' | head -6"

  sec "Archivos de dispositivo (interfaz usuario → kernel)"
  run "ls -l /dev/nvidia* /dev/dxg 2>/dev/null || echo 'sin /dev/nvidia* ni /dev/dxg'"
  run "ls -l /dev/dri 2>/dev/null"

  sec "Gestión de energía de la GPU (runtime PM de PCI)"
  for d in /sys/bus/pci/devices/*; do
    if [ "$(cat "$d/vendor" 2>/dev/null)" = "0x10de" ]; then
      echo "$d: clase $(cat "$d/class") control=$(cat "$d/power/control" 2>/dev/null) estado=$(cat "$d/power/runtime_status" 2>/dev/null) D=$(cat "$d/power_state" 2>/dev/null)"
    fi
  done
  run "cat /proc/driver/nvidia/gpus/*/power 2>/dev/null"

  sec "nvidia-smi (consulta por NVML)"
  run "nvidia-smi"
  run "nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,pstate,clocks.sm,clocks.max.sm,clocks.mem,temperature.gpu,power.draw,power.limit,pcie.link.gen.current,pcie.link.width.current --format=csv"

  sec "Sistema de archivos de los modelos"
  run "findmnt -no SOURCE,FSTYPE,OPTIONS /"
  run "findmnt -no SOURCE,FSTYPE,OPTIONS -T /usr/share/ollama 2>/dev/null"
  run "sudo -n btrfs subvolume list / 2>/dev/null | head -20 || echo 'btrfs subvolume list requiere sudo o no es Btrfs'"

  sec "Software de usuario"
  run "python3 --version"
  run "${PYTHON:-python3} -c 'import torch; print(\"torch\", torch.__version__, \"CUDA\", torch.version.cuda, \"disponible\", torch.cuda.is_available())'"
  run "ollama --version"
  run "systemctl is-active ollama 2>/dev/null"
  run "systemctl show ollama -p Environment 2>/dev/null"
  run "powerprofilesctl get 2>/dev/null"
  run "cat /sys/class/power_supply/A*/online 2>/dev/null | sed 's/^/conectado_a_corriente=/'"
} | tee "$OUT"

echo
echo "Inventario guardado en $OUT"
