# Análisis de viabilidad

Fecha: 2026-12-11. Documento base: `docs/lecturas/Linux y tarjeta gráfica NVIDIA.pdf`.

## 1. Qué propone el documento

Mostrar cómo Linux controla una GPU NVIDIA, desde el driver hasta un modelo de IA, en un portátil
con Fedora, RTX 4070 Laptop (8 GB de VRAM) y Secure Boot activo. Seis partes: características de
la GPU, driver, acceso a CUDA y VRAM, multiplicación de matrices CPU contra GPU, modelo de lenguaje
con Ollama y almacenamiento en Btrfs. El profesor agregó tres recomendaciones:

1. Comparar con una herramienta de IA en la nube para ver cuál sirve mejor en cada tarea.
2. Evaluar si conviene una IA en el PC en lugar de pagar tokens de Gemini o Claude.
3. Medir ciclos de reloj, temperatura y rendimiento del equipo.

## 2. Verificación de los datos de la propuesta

| Dato de la propuesta | Estado | Evidencia |
|---|---|---|
| Driver 615.71.09 | Existe. Publicado en septiembre de 2026 como rama de funciones nuevas; GamingOnLinux remite a la serie 595 para estabilidad. | [Phoronix](https://www.phoronix.com/news/NVIDIA-615.71.09-Linux-Driver), [GamingOnLinux](https://www.gamingonlinux.com/2026/09/nvidia-driver-615-71-09-released-for-linux-with-vulkan-proton-improvements-with-nvidia-reflex/) |
| Módulo abierto "Dual MIT/GPL" | Coincide: los archivos son MIT y el módulo enlazado queda con licencia dual MIT/GPLv2. Confirmar en el equipo con `modinfo -F license nvidia`. | [COPYING del repositorio](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/COPYING) |
| RTX 4070 Laptop: 36 SM, capacidad de cómputo 8.9 | Coincide: 4608 núcleos CUDA (36 × 128), CC 8.9, chip AD106, 144 Tensor Cores. | [NVIDIA](https://www.nvidia.com/en-us/geforce/laptops/compare/), [Notebookcheck](https://www.notebookcheck.net/NVIDIA-GeForce-RTX-4070-Laptop-GPU-GPU-Benchmarks-and-Specs.675690.0.html), [TechPowerUp (ficha Max-Q/Laptop)](https://www.techpowerup.com/gpu-specs/geforce-rtx-4070-max-q.c3954) |
| Estados P5/P8 en reposo | Concepto correcto: P0 es rendimiento máximo y P12 mínimo (`nvidia-smi --help-query-gpu`). Los vatios son una medición del equipo; E1 y la telemetría los registran. | documentación local de nvidia-smi |
| Matmul: 2,2 s CPU, 118 ms GPU, 31 ms Tensor Cores | No reproducible tal como está: falta el tamaño N, la precisión, el número de repeticiones y si incluye copias. E3 lo mide con protocolo. | — |
| llama3.2: 101 tokens/s GPU contra 10 en CPU | Medición única sin condiciones registradas. E4 la repite con n ≥ 9 por configuración. | — |
| llama3.2 ocupa 2,6 GB en VRAM | Posible: el archivo de `llama3.2:3b` pesa 2,0 GB; `ollama ps` también cuenta el contexto. E4 lo registra con `/api/ps`. | [Ollama llama3.2:3b](https://ollama.com/library/llama3.2:3b) |
| gemma3: 2,9 GB | **Discrepancia**: la etiqueta por defecto `gemma3:4b` figura con 3,3 GB. No se sabe qué etiqueta se usó ni si 2,9 GB es tamaño de archivo o de memoria. Registrar la etiqueta exacta. | [Ollama gemma3:4b](https://ollama.com/library/gemma3:4b) |
| "Comparo con un modelo más grande" | gemma3:4b tiene más parámetros que llama3.2:3b, pero es otra arquitectura: la comparación no aísla el efecto del tamaño. E4b (descarga parcial) aísla el efecto de la memoria con un solo modelo. | — |
| Duración de 20 minutos | No cabe: la sustentación dura 15 minutos y 4 son de preguntas. Quedan 11: 3 de problema, 5 de demostración y 3 de resultados. | enunciado del curso |

## 3. Viabilidad técnica

**Viable.** En esta sesión se montó la misma pila en un segundo equipo y funcionó sin permisos de
administrador:

- Equipo de desarrollo: Ubuntu 24.04 en WSL2, Intel i5-10300H, GTX 1650 Ti con 4 GB, driver 592.82
  en Windows, CUDA 13.1.
- PyTorch 2.15 (CUDA 13.2) detecta la GPU (capacidad de cómputo 7.5, 16 SM).
- Ollama 0.40.22 detecta la GPU por CUDA.
- E1, E2 y E3 corrieron y produjeron datos y figuras.

Datos obtenidos en este equipo (prueba de humo; los datos de la corrida completa están en `docs/informe.md` §4.1):

- E3, N = 4096: CPU 681 ms, GPU FP32 80 ms (8,5 veces), GPU FP16 344 ms. En esta GPU FP16 es **más
  lento** que FP32: la serie GTX 16 no tiene Tensor Cores
  ([Wikipedia, GeForce 16](https://en.wikipedia.org/wiki/GeForce_16_series)). La causa exacta de la
  lentitud queda por verificar; en la RTX 4070, con Tensor Cores, se espera lo contrario. Ese
  contraste sirve al análisis. *Actualización (corrida completa del 2026-12-11):* el perfilador
  muestra que cuBLAS elige el kernel `volta_fp16_s884gemm_…`; una issue de PyTorch (#206832) reporta
  el mismo caso en una GTX 1660 Ti. Detalle en `docs/informe.md` §5.
- E2: en WSL2 el proceso reservó 10 GiB en una GPU de 4 GiB sin error. Pasado el límite físico, cada
  bloque de 512 MiB tardó 0,5–2,3 s en lugar de 22 ms. NVIDIA documenta que en Windows (WDDM)
  `cudaMalloc` puede pasar la capacidad de la GPU usando memoria del sistema, y que en Linux nativo
  devuelve error de memoria agotada
  ([NVIDIA, DGX Station Windows guide](https://docs.nvidia.com/dgx/dgx-station-windows-guide/latest/coherency.html)).
  La corrida en Fedora sirve para comprobarlo en el equipo nativo.

## 4. Pros y contras

### Pros

- El hardware ya está disponible, igual que el software (driver, CUDA, Ollama, PyTorch), y no cuesta.
- Toca varias unidades del curso con evidencia medible: llamadas al sistema y archivos de dispositivo,
  módulos del kernel y su firma, memoria (paginable contra fijada, DMA, VRAM agotada, descarga parcial
  como jerarquía de memoria), planificación y concurrencia (hilos de CPU, cola de peticiones), energía
  (estados P, DVFS) y sistemas de archivos (subvolúmenes Btrfs).
- La demostración en vivo con `nvitop` es visual y corta.
- Las recomendaciones del profesor caben como experimentos (E6 y telemetría), no como anexos.
- Un segundo equipo (WSL2) da una comparación nativo contra virtualizado sin hardware adicional.

### Contras

- Depende de un solo portátil. Si falla el día de la sustentación, no hay demostración.
- Tal como está, la propuesta es un recorrido descriptivo: no tiene pregunta, línea base con
  repeticiones ni análisis de limitaciones. Eso pesa en "Análisis de resultados" (20 %).
- Un evaluador sin GPU NVIDIA no puede reproducir E2–E5. Hay que entregar datos crudos y un análisis
  que se regenere desde ellos.
- Las mediciones de un portátil varían con la temperatura, el cargador y el perfil de energía.
- La comparación con la nube cuesta dinero (Claude no tiene nivel gratuito; Gemini sí) y exige
  credenciales.
- Instalar el driver no se puede mostrar en vivo (requiere reinicio y enrolar la clave MOK).
- La parte de Btrfs está desconectada del resto si no se mide algo.

## 5. Riesgos y mitigaciones

| Riesgo | Mitigación |
|---|---|
| Falla el portátil o el driver el día de la sustentación | Video de respaldo de la demostración; datos y figuras ya generados; segundo equipo (WSL2) listo |
| Actualización del kernel rompe el módulo firmado | No actualizar Fedora la semana de la sustentación; anotar versión de kernel y driver en E0 |
| Resultados ruidosos | Repeticiones, mediana e IQR; cargador conectado; perfil de energía fijo; anotar temperatura inicial |
| Pasarse de tiempo | Guion cronometrado (`docs/sustentacion.md`), tres ensayos con reloj |
| Preguntas a cada integrante | Cada integrante domina al menos dos experimentos y la fundamentación general |
| Costo de la API en la nube | 20 tareas × 3 repeticiones; precios en `config/precios.json`; Gemini tiene nivel gratuito |
| Precios de Gemini cambian el 2027-01-01 | Registrar fecha de la corrida y la tabla de precios vigente ese día |

## 6. Cambios recomendados a la propuesta

1. Plantear una pregunta: *¿Qué hace el sistema operativo para que un programa de usuario use la GPU,
   y cuánto cambia el rendimiento, la energía y el costo al ejecutar IA en la GPU local, en la CPU
   local o en la nube?*
2. Cada experimento con línea base, repeticiones y métricas definidas (tabla en `docs/propuesta.md`).
3. Relacionar cada experimento con un concepto del curso y su lectura.
4. Usar dos equipos: Fedora nativo como equipo principal y WSL2 como comparación de virtualización.
5. Convertir las recomendaciones del profesor en E6 (local contra nube) y en la telemetría de todos los experimentos.
6. Dejar Btrfs como experimento corto con una medición (compresibilidad de los modelos e
   instantánea), o retirarlo si falta tiempo.
7. Mostrar la instalación del driver con capturas, no en vivo.
