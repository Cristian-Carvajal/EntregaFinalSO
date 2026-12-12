#!/usr/bin/env bash
# Punto 6 de la propuesta · Los modelos de IA en un subvolumen Btrfs propio, sin
# reinstalar ni tocar particiones (Fedora usa Btrfs por defecto).
#
# Un subvolumen es un árbol de archivos con su propia raíz dentro del mismo sistema de
# archivos y de la misma partición. Se conserva la ruta que ya usa el servicio de
# Ollama, así no cambia su configuración ni el contexto SELinux.
#
# Modos:
#   --plan       (por defecto) muestra los comandos sin ejecutar nada.
#   --aplicar    ejecuta la migración con sudo (detiene y reinicia ollama).
#   --verificar  muestra la evidencia: tipo de sistema de archivos, si la carpeta es
#                subvolumen, que está en la misma partición que / y que Ollama ve
#                los modelos. No cambia nada.
# Uso: scripts/06_btrfs.sh [--plan|--aplicar|--verificar] [carpeta_resultados]
set -euo pipefail
MODE="${1:---plan}"
OUT_DIR="${2:-${RUN_DIR:-}}"

# Carpeta de modelos del servicio: OLLAMA_MODELS si está definida; si no, el hogar del usuario ollama.
ENV_MODELS=$(systemctl show ollama -p Environment 2>/dev/null | tr ' ' '\n' | sed -n 's/^OLLAMA_MODELS=//p' || true)
HOME_OLLAMA=$(getent passwd ollama | cut -d: -f6 || true)
MODELS="${OLLAMA_MODELS:-${ENV_MODELS:-${HOME_OLLAMA:-/usr/share/ollama}/.ollama/models}}"
# servidor iniciado por el usuario (no como servicio): los modelos quedan en su hogar
[ -d "$MODELS" ] || [ ! -d "$HOME/.ollama/models" ] || MODELS="$HOME/.ollama/models"

# findmnt da el tipo real (ext4); stat -f informa "ext2/ext3" para ext2, ext3 y ext4
tipo_fs() { findmnt -no FSTYPE -T "$1" 2>/dev/null || stat -f -c %T "$1"; }

verificar() {
  echo "Carpeta de modelos: $MODELS"
  [ -d "$MODELS" ] || { echo "No existe $MODELS"; return 0; }
  FS=$(tipo_fs "$MODELS")
  echo "Sistema de archivos: $FS"
  if [ "$FS" != "btrfs" ]; then
    echo "No es Btrfs: el punto 6 aplica en el equipo con Fedora."; return 0
  fi
  # la raíz de un subvolumen Btrfs tiene el número de inodo 256
  [ "$(stat -c %i "$MODELS")" = "256" ] && echo "¿Es subvolumen?: sí" || echo "¿Es subvolumen?: no"
  echo "--- Subvolumen (sudo btrfs subvolume show)"
  sudo -n btrfs subvolume show "$MODELS" 2>/dev/null || echo "(requiere sudo)"
  echo "--- Misma partición que la raíz (findmnt)"
  findmnt -no SOURCE,FSTYPE,OPTIONS -T /
  findmnt -no SOURCE,FSTYPE,OPTIONS -T "$MODELS"
  echo "--- Particiones (lsblk): no cambian"
  lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS
  echo "--- Modelos que ve Ollama"
  ollama list 2>/dev/null || echo "(ollama no responde)"
}

if [ "$MODE" = "--verificar" ]; then
  if [ -n "$OUT_DIR" ]; then mkdir -p "$OUT_DIR"; verificar | tee "$OUT_DIR/btrfs.txt"; else verificar; fi
  exit 0
fi

echo "Carpeta de modelos: $MODELS"
[ -d "$MODELS" ] || { echo "No existe $MODELS. ¿Está instalado Ollama como servicio?"; exit 1; }
FS=$(tipo_fs "$MODELS")
[ "$FS" = "btrfs" ] || { echo "La carpeta está en $FS, no en Btrfs: este punto aplica en Fedora."; exit 1; }
if [ "$(stat -c %i "$MODELS")" = "256" ]; then echo "Nada que hacer: ya es un subvolumen."; exit 0; fi

PLAN=$(cat <<EOF
sudo systemctl stop ollama
sudo mv "$MODELS" "$MODELS.antes"
sudo btrfs subvolume create "$MODELS"
sudo cp -a --reflink=always "$MODELS.antes/." "$MODELS/"
sudo chown -R ollama:ollama "$MODELS"
sudo restorecon -R "$MODELS"
sudo systemctl start ollama
ollama list
EOF
)

if [ "$MODE" = "--plan" ]; then
  echo; echo "Comandos que ejecutaría --aplicar:"; echo "$PLAN"
  echo; echo "Si 'ollama list' muestra los modelos, borrar la copia: sudo rm -rf \"$MODELS.antes\""
  exit 0
fi

if [ "$MODE" = "--aplicar" ]; then
  while IFS= read -r cmd; do echo "+ $cmd"; bash -c "$cmd"; done <<< "$PLAN"
  echo "Listo. Verificar con: scripts/06_btrfs.sh --verificar"
  echo "Luego borrar la copia: sudo rm -rf \"$MODELS.antes\""
fi
