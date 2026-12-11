#!/usr/bin/env bash
# E8 · Modelos de IA en un subvolumen Btrfs propio (Fedora usa Btrfs por defecto).
#
# Idea: los modelos ocupan varios GB, cambian poco y conviene poder respaldarlos o
# revertirlos sin tocar particiones. Un subvolumen es un árbol de archivos con su
# propia raíz dentro del mismo sistema de archivos: se le pueden sacar instantáneas
# (snapshots) por copia en escritura (CoW), casi instantáneas y sin duplicar datos.
#
# Se conserva la ruta que ya usa el servicio de Ollama, así no hay que cambiar su
# configuración ni el contexto SELinux.
#
# Modos:
#   --plan      (por defecto) muestra los comandos sin ejecutar nada.
#   --aplicar   ejecuta la migración con sudo (detiene y reinicia ollama).
#   --snapshot  crea una instantánea de solo lectura del subvolumen.
#   --medir     mide qué tanto se comprimen los modelos (sin cambiar nada).
set -euo pipefail
MODE="${1:---plan}"
PY="${PYTHON:-.venv/bin/python}"

# Carpeta de modelos del servicio: OLLAMA_MODELS si está definida; si no, el hogar del usuario ollama.
ENV_MODELS=$(systemctl show ollama -p Environment 2>/dev/null | tr ' ' '\n' | sed -n 's/^OLLAMA_MODELS=//p')
HOME_OLLAMA=$(getent passwd ollama | cut -d: -f6 || true)
MODELS="${ENV_MODELS:-${HOME_OLLAMA:-/usr/share/ollama}/.ollama/models}"
echo "Carpeta de modelos: $MODELS"

if [ ! -d "$MODELS" ]; then
  echo "No existe $MODELS. ¿Está instalado Ollama como servicio?"; exit 1
fi
FS=$(stat -f -c %T "$MODELS")
echo "Sistema de archivos: $FS"

if [ "$MODE" = "--medir" ]; then
  BLOB=$(sudo find "$MODELS/blobs" -type f -size +100M -printf '%s %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2)
  [ -z "$BLOB" ] && { echo "No hay blobs de modelos grandes."; exit 1; }
  echo "Midiendo compresión zstd (nivel 3) de los primeros 256 MiB de: $BLOB"
  sudo cat "$BLOB" | head -c $((256*1024*1024)) | "$PY" -c "
import sys, zstandard as z
d = sys.stdin.buffer.read()
c = z.ZstdCompressor(level=3).compress(d)
print(f'original {len(d)/2**20:.0f} MiB -> comprimido {len(c)/2**20:.0f} MiB, razón {len(d)/len(c):.3f}')
"
  command -v compsize >/dev/null && sudo compsize "$MODELS" || echo "(compsize no instalado: sudo dnf install compsize)"
  exit 0
fi

if [ "$FS" != "btrfs" ]; then
  echo "La carpeta no está en Btrfs ($FS): este experimento solo aplica en Fedora con Btrfs."; exit 1
fi

IS_SUBVOL=no
[ "$(stat -c %i "$MODELS")" = "256" ] && IS_SUBVOL=yes   # la raíz de un subvolumen Btrfs tiene inodo 256
echo "¿Ya es subvolumen?: $IS_SUBVOL"

if [ "$MODE" = "--snapshot" ]; then
  [ "$IS_SUBVOL" = yes ] || { echo "Primero ejecute --aplicar."; exit 1; }
  SNAP="$(dirname "$MODELS")/models-snap-$(date +%Y%m%d-%H%M%S)"
  time sudo btrfs subvolume snapshot -r "$MODELS" "$SNAP"
  sudo btrfs subvolume list -o "$(dirname "$MODELS")" || true
  exit 0
fi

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

if [ "$IS_SUBVOL" = yes ]; then echo "Nada que hacer: ya es un subvolumen."; exit 0; fi

if [ "$MODE" = "--plan" ]; then
  echo; echo "Comandos que ejecutaría --aplicar:"; echo "$PLAN"
  echo; echo "Al verificar que 'ollama list' muestra los modelos, borre la copia: sudo rm -rf \"$MODELS.antes\""
  exit 0
fi

if [ "$MODE" = "--aplicar" ]; then
  while IFS= read -r cmd; do echo "+ $cmd"; bash -c "$cmd"; done <<< "$PLAN"
  echo "Listo. Verifique los modelos y luego borre la copia: sudo rm -rf \"$MODELS.antes\""
fi
