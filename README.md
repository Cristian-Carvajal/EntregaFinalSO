# Linux y la GPU NVIDIA: del driver a un modelo de IA local

Proyecto final de Sistemas Operativos (2026-2). Mide qué hace Linux para que un programa use una GPU
NVIDIA (módulo del kernel firmado, archivos de dispositivo, llamadas al sistema, memoria, energía) y
cuánto cambian el rendimiento, la energía y el costo al ejecutar IA en la GPU local, en la CPU local
o en la nube.

- Propuesta: [docs/propuesta.md](docs/propuesta.md)
- Informe técnico: [docs/informe.md](docs/informe.md)
- Análisis de viabilidad: [docs/analisis_viabilidad.md](docs/analisis_viabilidad.md)
- Hoja de ruta: [docs/hoja_de_ruta.md](docs/hoja_de_ruta.md)
- Instalación (Fedora y WSL2): [docs/instalacion.md](docs/instalacion.md)
- Guion de la sustentación: [docs/sustentacion.md](docs/sustentacion.md)

## Requisitos

- Linux x86_64 con GPU NVIDIA y driver instalado (`nvidia-smi` funciona), o WSL2 con driver NVIDIA en Windows.
- Python 3.10 o superior.
- [Ollama](https://ollama.com) para E4–E6.
- Opcional: `strace` y `perf` (E7), Btrfs (E8), credenciales de Claude o Gemini (E6 en la nube).

Pasos detallados en [docs/instalacion.md](docs/instalacion.md).

## Reproducir

```bash
bash scripts/setup.sh
```

Prueba de humo (~10 minutos):

```bash
bash scripts/run_all.sh rapido
```

Corrida completa para el informe (~45 minutos en una GTX 1650 Ti):

```bash
OLLAMA_NUM_PARALLEL=2 bash scripts/run_all.sh completo
```

Con modelos en la nube en E6 (requiere `bash scripts/setup.sh --nube` y credenciales):

```bash
NUBE="claude:claude-opus-5-5 gemini:gemini-3.8-flash" bash scripts/run_all.sh completo
```

Cada corrida crea `results/<equipo>_<fecha>/` con los CSV crudos, la telemetría, `RESUMEN.md` y
`figuras/`. Antes de cada corrida: cargador conectado, perfil de energía fijo, sin otros programas
pesados. `run_all.sh` crea `results/<corrida>/notas.md` con las condiciones detectadas; completar a
mano los campos marcados. No editar `run_all.sh` mientras corre: bash lee el script por partes.

Corrida disponible: `results/Cristian_20261211-113443` (equipo de comparación, WSL2, GTX 1650 Ti).

### Regenerar el análisis sin GPU

Las tablas y figuras salen solo de los CSV, así que cualquiera puede verificarlas:

```bash
.venv/bin/python scripts/analizar.py results/<corrida>
```

Comparar dos equipos (por ejemplo Fedora nativo contra WSL2):

```bash
.venv/bin/python scripts/analizar.py results/<A> results/<B> --comparar results/comparacion
```

## Experimentos

| ID | Script | Qué mide |
|---|---|---|
| E0 | `scripts/00_inventario.sh` | Pila instalada: módulo, versión, licencia, firma, Secure Boot, `/dev/nvidia*`, energía PCI |
| E1 | `scripts/01_gpu_info.py` | GPU vista por CUDA y NVML: SM, VRAM, capacidad de cómputo, relojes, estado P |
| E2 | `scripts/02_vram.py` | Reserva de VRAM hasta agotarla; ancho de banda con memoria paginable y fijada |
| E3 | `scripts/03_matmul.py` | Multiplicación de matrices CPU, GPU FP32, GPU FP16 y GPU con copias; energía y ciclos estimados |
| E4 | `scripts/04_llm_bench.py` | Ollama: GPU contra CPU (a), descarga parcial de capas (b), hilos de CPU (c) |
| E5 | `scripts/05_concurrencia.py` | Clientes simultáneos: rendimiento agregado y latencia |
| E6 | `scripts/06_local_vs_nube.py` | 20 tareas verificables: acierto, latencia, costo y energía, local contra Claude/Gemini |
| E7 | `scripts/07_traza_kernel.sh` | `strace` (ioctl, mmap, archivos de dispositivo) y `perf stat` |
| E8 | `scripts/08_btrfs_modelos.sh` | Modelos en un subvolumen Btrfs: plan, migración, instantánea, compresibilidad |

Apoyo: `telemetry.py` (muestreo de GPU y CPU en un proceso aparte), `ollama_client.py`,
`analizar.py`, `demo.sh` y `demo_llm.py` (demostración en vivo), `run_all.sh`.

## Estructura

```
config/      prompts de E4, banco de tareas de E6, precios
docs/        propuesta, informe, instalación, guion, hoja de ruta, análisis de viabilidad
results/     una carpeta por corrida (datos crudos, RESUMEN.md, figuras)
scripts/     experimentos, telemetría, análisis y demostración
```

Las lecturas del curso (`docs/lecturas/concurrencia/` y `docs/lecturas/unidades1y2/`) están excluidas
del repositorio por derechos de autor; el PDF de la propuesta original sí se incluye.
