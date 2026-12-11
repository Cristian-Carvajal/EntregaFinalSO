#!/usr/bin/env bash
# Ejecuta todos los experimentos y deja los datos crudos en results/<host>_<fecha>/.
#
# Uso:
#   scripts/run_all.sh rapido      # prueba de humo, ~10 min: verifica que todo funcione
#   scripts/run_all.sh completo    # corrida para el informe, ~1-2 h
#
# Variables opcionales:
#   MODELOS="llama3.2:3b gemma3:4b"   modelos para E4/E6
#   NUBE="claude:claude-opus-5-5 gemini:gemini-3.8-flash"   proveedores de nube para E6
#   OLLAMA_NUM_PARALLEL               valor con que se inició el servidor (para E5)
#
# Condiciones a controlar y anotar (afectan los resultados): portátil conectado a la
# corriente, perfil de energía, sin otros programas pesados abiertos, temperatura inicial.
set -euo pipefail
cd "$(dirname "$0")/.."
PERFIL="${1:-rapido}"
export PYTHON="${PYTHON:-.venv/bin/python}"
export RUN_DIR="${RUN_DIR:-results/$(hostname)_$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$RUN_DIR"
MODELOS="${MODELOS:-llama3.2:3b gemma3:4b}"
NUBE="${NUBE:-}"
PRIMERO="${MODELOS%% *}"

if [ "$PERFIL" = "rapido" ]; then
  REPS=1; SIZES="512 2048"; LLM_REPS=1; NPRED=64; CLIENTES="1 2"; CAPAS="0 8 16"; HILOS="2 4"
else
  REPS=10; SIZES="256 512 1024 2048 4096 8192"; LLM_REPS=3; NPRED=256; CLIENTES="1 2 4 8"
  CAPAS="0 4 8 12 16 20 24"; HILOS="1 2 4 8"
fi
echo "Perfil: $PERFIL | resultados en $RUN_DIR"
echo "$PERFIL" > "$RUN_DIR/perfil.txt"
# notas.md se crea solo si no existe, para no borrar notas escritas a mano
[ -f "$RUN_DIR/notas.md" ] || cat > "$RUN_DIR/notas.md" <<EOF
# Condiciones de la corrida $(basename "$RUN_DIR")

- Fecha y hora de inicio: $(date '+%Y-%m-%d %H:%M')
- Perfil: $PERFIL
- Cargador conectado (detectado): $(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1 || echo desconocido)
- Perfil de energía (detectado): $(powerprofilesctl get 2>/dev/null || echo desconocido)
- Temperatura GPU al inicio: $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader 2>/dev/null) °C
- OLLAMA_NUM_PARALLEL del servidor: ${OLLAMA_NUM_PARALLEL:-desconocido}
- Programas abiertos durante la corrida: (completar)
- Observaciones: (completar)
EOF

paso() { printf '\n\033[1m### %s\033[0m\n' "$1"; }

paso "E0 inventario";            bash scripts/00_inventario.sh "$RUN_DIR" > /dev/null
paso "E1 características GPU";   $PYTHON scripts/01_gpu_info.py > /dev/null
# La VRAM que ocupe un modelo de Ollama cargado contaminaría E2 y E3: se descargan todos.
$PYTHON -c "import sys; sys.path.insert(0, 'scripts'); import ollama_client as oc; print('Modelos descargados de la VRAM:', oc.unload_all())" || true
paso "E2 VRAM y transferencias"; $PYTHON scripts/02_vram.py all --max-gib 12 --reps "$REPS"
paso "E3 matmul CPU vs GPU";     $PYTHON scripts/03_matmul.py --sizes $SIZES --reps "$REPS"

if curl -s "${OLLAMA_HOST:-http://127.0.0.1:11434}/api/version" > /dev/null; then
  paso "E4a LLM GPU vs CPU";      $PYTHON scripts/04_llm_bench.py --tag llm --models $MODELOS --reps "$LLM_REPS" --num-predict "$NPRED" --pull
  paso "E4b descarga parcial";    $PYTHON scripts/04_llm_bench.py --tag offload --models "$PRIMERO" --modes --layers $CAPAS --reps 1 --num-predict "$NPRED"
  paso "E4c hilos de CPU";        $PYTHON scripts/04_llm_bench.py --tag hilos --models "$PRIMERO" --modes --threads $HILOS --reps 1 --num-predict "$NPRED"
  paso "E5 concurrencia";         $PYTHON scripts/05_concurrencia.py --model "$PRIMERO" --clients $CLIENTES --reps "$LLM_REPS" \
                                    --server-parallel "${OLLAMA_NUM_PARALLEL:-desconocido}"
  PROV=""; for m in $MODELOS; do PROV="$PROV ollama:$m"; done
  paso "E6 local vs nube";        $PYTHON scripts/06_local_vs_nube.py --providers $PROV $NUBE --reps "$LLM_REPS"
else
  echo "AVISO: no hay servidor Ollama; se omiten E4, E5 y E6."
fi

paso "E7 traza del kernel";      bash scripts/07_traza_kernel.sh "$RUN_DIR" || true
paso "Análisis";                 $PYTHON scripts/analizar.py "$RUN_DIR"
echo; echo "Listo: $RUN_DIR"
