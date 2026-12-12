# Linux y la tarjeta gráfica NVIDIA: del driver a un modelo de IA local

Proyecto final de Sistemas Operativos (2026-2). Muestra con mediciones cómo Linux controla una GPU
NVIDIA, desde el driver hasta un modelo de IA que corre en ella, y compara un modelo local con
uno en la nube (Gemini) por tipo de tarea, como recomendó el profesor.

- Propuesta aprobada: [docs/propuesta.pdf](docs/propuesta.pdf)
- Informe técnico: [docs/informe.md](docs/informe.md)
- Instalación en Fedora y en WSL2: [docs/instalacion.md](docs/instalacion.md)

## Qué se mide

| Punto de la propuesta | Script | Qué mide |
|---|---|---|
| 1. La GPU y sus características | `scripts/01_gpu.py` | modelo, VRAM, capacidad de cómputo, SM, reloj máximo; estado P, potencia y reloj en reposo |
| 2. El driver | `scripts/02_driver.sh` | módulo, versión, licencia, firma, Secure Boot, paquetes, `/dev/nvidia*`; `strace` de un programa CUDA |
| 3. Acceso a CUDA y VRAM | `scripts/03_vram.py` | reserva de 2 GiB de VRAM vista por el driver (la misma que muestra `nvitop`) |
| 4. CPU contra GPU | `scripts/04_matmul.py` | la misma multiplicación de matrices en CPU, GPU FP32, Tensor Cores (TF32, FP16) y GPU con copias |
| 5. Modelo de IA | `scripts/05_ollama.py` | llama3.2:3b y gemma3:4b en GPU y en CPU: tokens/s, memoria en VRAM (`ollama ps`), J/token |
| 6. Almacenamiento | `scripts/06_btrfs.sh` | los modelos en un subvolumen Btrfs propio, sin tocar particiones |
| 7. Recomendaciones del profesor | `scripts/07_local_vs_nube.py` | 20 tareas verificables: acierto, latencia y costo, local contra `gemini-3.5-flash-lite` |

Los puntos 1, 3, 4 y 5 registran además reloj, temperatura, potencia y uso de CPU (`scripts/telemetry.py`).

Mediciones adicionales en un tercer equipo (RTX 5070: Tensor Cores, modelo de 8B y energía de la CPU):
[docs/anexo_rtx5070.md](docs/anexo_rtx5070.md).

## Requisitos

- Linux x86_64 con GPU NVIDIA y driver instalado (`nvidia-smi` funciona), o WSL2 con el driver de NVIDIA en Windows.
- Python 3.10 o superior y [Ollama](https://ollama.com).
- Opcional: `strace` y `perf` (puntos 2 y 4), Btrfs (punto 6), clave de la API de Gemini (punto 7; el script también admite Claude).

Pasos detallados en [docs/instalacion.md](docs/instalacion.md).

## Reproducir

```bash
bash scripts/setup.sh
```

Prueba de humo, con menos repeticiones y tamaños:

```bash
bash scripts/run_all.sh rapido
```

Corrida completa para el informe (19 minutos en la GTX 1650 Ti, sin nube):

```bash
bash scripts/run_all.sh completo
```

Con Gemini en el punto 7 (requiere `bash scripts/setup.sh --nube` y la clave en `.env`, ver `.env.example`; suma unos 5 minutos):

```bash
NUBE="gemini:gemini-3.5-flash-lite" bash scripts/run_all.sh completo
```

Agregar Gemini a una corrida que ya tiene los modelos locales, sin repetir lo medido:

```bash
.venv/bin/python scripts/07_local_vs_nube.py --providers gemini:gemini-3.5-flash-lite --out results/<corrida>
```

Cada corrida crea `results/<equipo>_<fecha>/` con los datos crudos, `RESUMEN.md`, `figuras/` y
`notas.md` (condiciones de la corrida; completar a mano los campos marcados). Antes de correr:
cargador conectado, sin otros programas pesados. No editar `run_all.sh` mientras corre.

Regenerar las tablas y figuras desde los datos crudos (no necesita GPU):

```bash
.venv/bin/python scripts/analizar.py results/<corrida>
```

Comparar los dos equipos:

```bash
.venv/bin/python scripts/analizar.py results/<fedora> results/<wsl2> --comparar results/comparacion
```

## Demostración de la sustentación

Antes, comprobar que no falte nada (servidor de Ollama, modelo, `strace`, clave de la nube):

```bash
bash scripts/demo.sh --revisar
```

Abrir `nvitop` en una terminal (`.venv/bin/nvitop`) y en otra:

```bash
bash scripts/demo.sh
```

Recorre los puntos de la propuesta paso a paso y termina con la misma pregunta al modelo local y a
Gemini (`scripts/demo_nube.py`). Cada paso espera Enter. El paso de Btrfs solo aparece si la raíz es Btrfs.

## Estructura

```
config/    prompts del punto 5, tareas del punto 7, precios de la nube y tarifa de energía
docs/      propuesta aprobada, informe e instalación
results/   una carpeta por corrida
scripts/   un script por punto, telemetría, análisis y demostración
```

Las lecturas del curso (`docs/lecturas/`) están excluidas del repositorio por derechos de autor.
