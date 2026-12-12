#!/usr/bin/env bash
# Ejecuta las mediciones de los puntos 1 a 7 y deja los datos crudos en results/<equipo>_<fecha>/.
#
# Uso:
#   scripts/run_all.sh rapido      # prueba de humo: verifica que todo funcione
#   scripts/run_all.sh completo    # corrida para el informe (19 min en la GTX 1650 Ti; la nube suma ~5 min)
#
# Variables opcionales:
#   MODELOS="llama3.2:3b gemma3:4b"                          modelos de los puntos 5 y 7
#   NUBE="gemini:gemini-3.5-flash-lite"                     proveedores de nube del punto 7
#
# Antes de correr: portátil conectado a la corriente, perfil de energía fijo, sin otros
# programas pesados abiertos. No editar este script mientras corre: bash lo lee por partes.
set -euo pipefail
cd "$(dirname "$0")/.."
PERFIL="${1:-rapido}"
export PYTHON="${PYTHON:-.venv/bin/python}"
export RUN_DIR="${RUN_DIR:-results/$(hostname)_$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$RUN_DIR"
MODELOS="${MODELOS:-llama3.2:3b gemma3:4b}"
NUBE="${NUBE:-}"

if [ "$PERFIL" = "rapido" ]; then
  REPOSO=3; HOLD=3; REPS=2; WARMUP=1; SIZES="512 2048"; LLM_REPS=1; NPRED=64; TAREAS_REPS=1
else
  REPOSO=10; HOLD=15; REPS=10; WARMUP=3; SIZES="1024 2048 4096 8192"; LLM_REPS=3; NPRED=256; TAREAS_REPS=3
fi
echo "Perfil: $PERFIL | resultados en $RUN_DIR"
# notas.md se crea solo si no existe, para no borrar notas escritas a mano
[ -f "$RUN_DIR/notas.md" ] || cat > "$RUN_DIR/notas.md" <<EOF
# Condiciones de la corrida $(basename "$RUN_DIR")

- Fecha y hora de inicio: $(date '+%Y-%m-%d %H:%M')
- Perfil: $PERFIL
- Cargador conectado (detectado): $(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1 || echo desconocido)
- Perfil de energía (detectado): $(powerprofilesctl get 2>/dev/null || echo desconocido)
- Temperatura de la GPU al inicio: $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader 2>/dev/null) °C
- Programas abiertos durante la corrida: (completar)
- Observaciones: (completar)
EOF

paso() { printf '\n\033[1m### %s\033[0m\n' "$1"; }
OLLAMA_OK=no
curl -s "${OLLAMA_HOST:-http://127.0.0.1:11434}/api/version" > /dev/null && OLLAMA_OK=si
# Un modelo de Ollama cargado ocupa VRAM y consume energía: se descargan antes de medir.
if [ "$OLLAMA_OK" = si ]; then
  $PYTHON -c "import sys; sys.path.insert(0, 'scripts'); import ollama_client as oc; print('Modelos descargados de la VRAM:', oc.unload_all())" || true
fi

paso "Punto 1 · La GPU y su consumo en reposo"; $PYTHON scripts/01_gpu.py --reposo-s "$REPOSO" > /dev/null
paso "Punto 2 · El driver y sus capas";        bash scripts/02_driver.sh "$RUN_DIR" > /dev/null
paso "Punto 3 · Acceso a CUDA y VRAM";         $PYTHON scripts/03_vram.py --gib 2 --seconds "$HOLD"
paso "Punto 4 · Matrices: CPU, GPU y Tensor Cores"
$PYTHON scripts/04_matmul.py --sizes $SIZES --reps "$REPS" --warmup "$WARMUP"
if command -v perf > /dev/null; then   # ciclos de reloj de la CPU contados por hardware
  perf stat -e cycles,instructions -o "$RUN_DIR/perf_matmul_cpu.txt" \
    $PYTHON -c "import torch; a=torch.randn(4096,4096); b=torch.randn(4096,4096); [torch.mm(a,b) for _ in range(3)]" \
    || echo "perf stat falló (en Fedora puede requerir: sudo sysctl kernel.perf_event_paranoid=1)"
fi

if [ "$OLLAMA_OK" = si ]; then
  paso "Punto 5 · Modelo de IA: GPU contra CPU"
  $PYTHON scripts/05_ollama.py --models $MODELOS --reps "$LLM_REPS" --num-predict "$NPRED" --pull
  PROV=""; for m in $MODELOS; do PROV="$PROV ollama:$m"; done
  paso "Punto 7 · Local contra nube por tarea"
  $PYTHON scripts/07_local_vs_nube.py --providers $PROV $NUBE --reps "$TAREAS_REPS"
else
  echo "AVISO: no hay servidor Ollama; se omiten los puntos 5 y 7."
fi

paso "Punto 6 · Modelos en un subvolumen Btrfs (verificación)"; bash scripts/06_btrfs.sh --verificar "$RUN_DIR" || true
paso "Análisis"; $PYTHON scripts/analizar.py "$RUN_DIR"
echo; echo "Listo: $RUN_DIR"
