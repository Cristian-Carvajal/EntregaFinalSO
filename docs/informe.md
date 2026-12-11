# Linux y la GPU NVIDIA: del driver a un modelo de IA local

**Informe técnico · Sistemas Operativos 2026-2** · Integrantes: _(completar)_

> Estado del documento: las secciones 1–3 están completas. La sección 4 tiene los resultados del
> equipo de comparación (WSL2); los del equipo principal (Fedora) se completan con
> `results/<corrida_fedora>/RESUMEN.md`. Las marcas **[FEDORA]** indican qué falta.

## 1. Introducción

Un programa de usuario no puede programar la GPU directamente: corre en modo usuario y el acceso al
hardware lo tiene el kernel. Esa ruta (aplicación → biblioteca CUDA → llamada al sistema → módulo del
kernel → dispositivo PCIe) sostiene hoy la ejecución local de modelos de IA, una alternativa a pagar
por tokens en servicios en la nube.

**Pregunta.** ¿Qué mecanismos del sistema operativo permiten que un programa use la GPU, y cuánto
cambian el rendimiento, la energía y el costo al ejecutar IA en la GPU local, en la CPU local o en la nube?

**Objetivo.** Caracterizar la pila Linux–driver–CUDA–aplicación en dos equipos y medir su efecto en
cargas de cómputo y de IA, siempre contra una línea base.

## 2. Fundamentación

### 2.1 Modo usuario, modo kernel y llamadas al sistema

El SO virtualiza la CPU con *ejecución directa limitada*: el proceso corre en modo usuario y, para
hacer operaciones privilegiadas como E/S, ejecuta una instrucción *trap* que pasa al modo kernel por
un punto de entrada definido (OSTEP, cap. 6). Los dispositivos se exponen como archivos en `/dev`;
`ioctl` es la llamada al sistema para operaciones propias de un dispositivo. La biblioteca de usuario de
NVIDIA (`libcuda`) abre los archivos de dispositivo del driver (en Linux nativo se esperan
`/dev/nvidiactl`, `/dev/nvidia0` y `/dev/nvidia-uvm`) y pide al módulo, con `ioctl` y `mmap`, operaciones
como crear el contexto o reservar memoria. E7 cuenta esas llamadas con `strace` y compara un
programa con 10 lanzamientos de trabajo a la GPU contra uno con 1000. **Hipótesis a contrastar:** si
el número de `ioctl` no crece con los lanzamientos, el envío de trabajo no pasa por una llamada al
sistema en cada lanzamiento, sino por memoria que el kernel mapeó antes en el proceso.
**[FEDORA]**: confirmar los nombres de los dispositivos en `strace_detalle.txt`.

### 2.2 Drivers como módulos del kernel

El driver es el software del SO que conoce los detalles de un dispositivo y los oculta detrás de una
interfaz (OSTEP, cap. 36). En Linux, el de NVIDIA se carga como módulos: `nvidia.ko`,
`nvidia-modeset.ko`, `nvidia-drm.ko` y `nvidia-uvm.ko`. La variante abierta funciona en GPU Turing o
posteriores, y al enlazarse queda con licencia dual MIT/GPLv2
([NVIDIA open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules)). El módulo se
comunica con la GPU mediante registros mapeados en memoria y transferencias DMA (OSTEP, §36.5–36.7).

### 2.3 Secure Boot y firma de módulos

Con Secure Boot, el kernel solo carga módulos firmados con una clave de confianza. En Fedora,
`akmods` compila el módulo de NVIDIA para el kernel instalado y lo firma con una clave local que el
usuario registra una vez como MOK (*Machine Owner Key*); sin ese registro el driver no carga
([RPM Fusion, Secure Boot](https://rpmfusion.org/Howto/Secure%20Boot);
[RPM Fusion, NVIDIA](https://rpmfusion.org/Howto/NVIDIA)). E0 registra el estado de Secure Boot, el
firmante del módulo y el modo *lockdown* del kernel.

### 2.4 Memoria: espacio de direcciones, DMA y memoria fijada

Cada proceso ve un espacio de direcciones virtual que el SO traduce a memoria física por páginas
(OSTEP, caps. 13, 15 y 18). El SO puede mover o desalojar páginas a disco cuando la memoria física no
alcanza (cap. 21). Una copia por DMA, en cambio, necesita páginas físicas que no cambien mientras dura
la copia. Por eso la GPU no copia directamente desde memoria *paginable*: el driver copia primero a un
búfer *fijado* (page-locked) y desde allí transfiere a la GPU; reservar el búfer del programa como
memoria fijada evita la copia intermedia ([Harris, NVIDIA, 2012](https://developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/)).
E2 mide esa diferencia.

La VRAM es una memoria aparte que administra el driver. En Linux nativo, una reserva que excede la
VRAM libre falla con error de memoria agotada. En Windows con el modelo de drivers WDDM, y en WSL2
sobre él, `cudaMalloc` puede exceder la VRAM usando memoria del sistema del host
([NVIDIA, DGX Station Windows guide](https://docs.nvidia.com/dgx/dgx-station-windows-guide/latest/coherency.html)).
E2 reserva hasta agotar la VRAM y registra el comportamiento en cada equipo.

**Descarga parcial como jerarquía de memoria.** Ollama reparte las capas del modelo entre VRAM y RAM
(`num_gpu` = capas en la GPU). Cada token generado atraviesa todas las capas, de modo que las capas
en el nivel lento (RAM y CPU) dominan el tiempo. Es la misma relación que estudia el cap. 21 entre
memoria física y disco: el rendimiento depende de qué fracción del conjunto de trabajo está en el
nivel rápido. E4b mide la curva.

### 2.5 Planificación, hilos y concurrencia

La inferencia en CPU reparte el cómputo de cada capa entre hilos que el planificador del kernel
asigna a núcleos (OSTEP, caps. 7, 8 y 26); el número de hilos útiles está limitado por los núcleos
físicos y por el ancho de banda de memoria. El servidor de Ollama atiende hasta `OLLAMA_NUM_PARALLEL`
peticiones por modelo a la vez y encola las demás en orden de llegada (máximo `OLLAMA_MAX_QUEUE`)
([FAQ de Ollama](https://docs.ollama.com/faq)): es un esquema productor/consumidor con un búfer
acotado (caps. 30 y 31). E4c varía los hilos y E5 los clientes simultáneos; el cliente de E5 usa una
barrera de hilos para que todas las peticiones salgan a la vez.

### 2.6 Gestión de energía

La GPU cambia de estado de rendimiento según la carga: de P0 (máximo) a P12 (mínimo)
(`nvidia-smi --help-query-gpu`). Con cada estado cambian la frecuencia de los SM y de la memoria y la
potencia (escalado dinámico de voltaje y frecuencia). La telemetría de todos los experimentos
registra estado P, relojes, potencia, temperatura y los motivos de limitación de reloj que reporta NVML.

NVML entrega esos motivos como una máscara de bits. Algunos bits son:
- 0x1: GPU inactiva;
- 0x4: límite de potencia por software;
- 0x8: freno por hardware;
- 0x20 y 0x40: limitación térmica.

Con ellos se distingue un reloj bajo por falta de trabajo de uno bajo porque el driver aplica un
límite de potencia o temperatura. Por eso los ciclos estimados (∫ f_SM dt) se interpretan junto con
el trabajo hecho (FLOP por ciclo), no solos.

### 2.7 Sistema de archivos: subvolúmenes Btrfs

Fedora usa Btrfs por defecto en sus ediciones de escritorio desde Fedora 33
([Fedora Wiki](https://www.fedoraproject.org/wiki/Changes/BtrfsByDefault)). Un subvolumen es una
parte del sistema de archivos con su propia jerarquía y su propio espacio de inodos; una instantánea
es un subvolumen que comparte al inicio todos los bloques de datos con el original, por copia en
escritura ([documentación de Btrfs](https://btrfs.readthedocs.io/en/latest/Subvolumes.html)). E8
coloca los modelos en un subvolumen propio, sin reparticionar, y mide si conviene comprimirlos.

### 2.8 Virtualización de la GPU en WSL2

En WSL2 no hay driver de NVIDIA dentro de Linux. El kernel de la máquina virtual trae `dxgkrnl`, que
expone `/dev/dxg` y reenvía las operaciones por el VM Bus al driver de Windows; `libcuda.so` se monta
desde Windows en `/usr/lib/wsl/lib`
([Microsoft, DirectX ❤ Linux](https://devblogs.microsoft.com/directx/directx-heart-linux/);
[NVIDIA, CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)). Comparar los dos
equipos muestra qué cambia cuando la GPU llega a Linux paravirtualizada.

## 3. Metodología

### 3.1 Equipos

| | Principal | Comparación |
|---|---|---|
| SO | Fedora **[FEDORA: versión y kernel de E0]** | Ubuntu 24.04.5 en WSL2, kernel 6.6.87.2 |
| CPU | **[FEDORA]** | Intel Core i5-10300H (4 núcleos, 8 hilos) |
| GPU | RTX 4070 Laptop, 8 GB, CC 8.9, 36 SM | GTX 1650 Ti (portátil), 4 GB, CC 7.5, 16 SM |
| Driver | 615.71.09 (módulo abierto, firmado) **[FEDORA: confirmar en E0]** | 592.82 en Windows (CUDA 13.1) |
| Software | PyTorch, Ollama **[FEDORA: versiones]** | PyTorch 2.15.0 (CUDA 13.2), Ollama 0.40.22 |

### 3.2 Experimentos

| ID | Variable | Línea base | Métricas |
|---|---|---|---|
| E2 | tamaño de copia; memoria paginable o fijada; VRAM pedida | memoria paginable | GB/s; ms por reserva; error o no |
| E3 | N ∈ {256…8192}; CPU FP32, GPU FP32, GPU FP16, GPU con copias | CPU FP32 | ms, GFLOP/s = 2N³/t, J, ciclos de SM estimados |
| E4a | GPU o CPU; llama3.2:3b, gemma3:4b | CPU (`num_gpu=0`) | tokens/s de generación y de prompt, TTFT, J/token |
| E4b | capas en GPU 0…todas | 0 capas | tokens/s |
| E4c | hilos de CPU 1, 2, 4, 8 | 1 hilo | tokens/s |
| E5 | clientes simultáneos 1, 2, 4, 8 | 1 cliente | tokens/s agregados, latencia mediana y máxima |
| E6 | proveedor: modelos locales, Claude, Gemini | proveedor en la nube | % de acierto por categoría, latencia, USD, J |
| E7 | programa con o sin GPU | programa sin GPU | número de ioctl y mmap; ciclos, instrucciones, fallos de página |
| E8 | carpeta de modelos | carpeta normal | razón de compresión zstd, tiempo de instantánea |

### 3.3 Protocolo y decisiones de diseño

- **Repeticiones y estadística.** Cómputo: 3 de calentamiento y 10 medidas por punto. IA: 3 prompts × 3
  repeticiones por configuración. Se reporta mediana e IQR: la mediana resiste valores atípicos
  causados por otros procesos o por cambios de frecuencia.
- **Misma biblioteca en CPU y GPU.** E3 usa PyTorch en ambos lados (cuBLAS en GPU, bibliotecas
  optimizadas en CPU) para comparar dispositivos y no implementaciones. TF32 desactivado: FP32 estricto.
- **Copias incluidas y excluidas.** E3 mide la GPU con y sin copiar los datos, porque un programa
  real paga las copias.
- **Telemetría en un proceso aparte** (NVML para GPU; `/proc` y `/sys` para CPU; RAPL si es legible),
  a 5–10 Hz, para no competir por el intérprete de Python con la carga medida. Energía = integral
  trapezoidal de la potencia; ciclos de SM ≈ ∫ f_SM dt.
- **Inferencia determinista.** Temperatura 0, semilla fija, `num_ctx` = 4096 (el contexto fija la
  memoria del caché KV), tope de 256 tokens y prompts que piden textos largos para llegar al tope.
  Antes de cada configuración se descarga y recarga el modelo.
- **Calificación automática en E6.** 20 tareas con respuesta verificable (número, opción, salida de
  código, JSON, etiqueta). Las respuestas esperadas de aritmética y código se comprobaron ejecutando
  Python. En la nube no se usa respaldo automático a otro modelo, para no mezclar modelos.
- **Condiciones.** Cargador conectado, perfil de energía fijo, sin otros programas pesados; se
  registran en cada corrida.

## 4. Resultados

Fuente de cada tabla: `results/<corrida>/RESUMEN.md`, generado por `scripts/analizar.py`.

### 4.1 Equipo de comparación (WSL2, GTX 1650 Ti)

Corrida `results/Cristian_20261211-113443` (perfil completo, 2026-12-11, cargador conectado). Las
condiciones y las incidencias están en el archivo `notas.md` de la corrida:

- E2 y E3 se repitieron con la GPU libre, porque en el primer intento seguía cargado un modelo de
  Ollama. Los datos descartados están en `descartado_e2_e3_ollama_cargado/`.
- E7 no se ejecutó: WSL2 no tiene `strace` ni `perf`.
- E8 no aplica: la raíz es ext4.

**E1.** CC 7.5, 16 SM, 4096 MiB, límite de potencia 50 W, estado P8 en reposo, enlace PCIe Gen3 x8
(según NVML).

**E2 · Reserva de VRAM.**
- El proceso pidió bloques de 256 MiB hasta 11 008 MiB (10,75 GiB asignados por PyTorch) antes del
  primer error de memoria, en una GPU de 4096 MiB.
- La VRAM usada según NVML se detuvo en 3908 MiB a partir de 3584 MiB pedidos.
- Tiempo por bloque: mediana de 12 ms hasta 3072 MiB pedidos; mediana de 495 ms desde 3584 MiB
  (rango 240–1594 ms).
- Memoria que ocupa crear el contexto CUDA: 56 MiB.

**E2 · Ancho de banda CPU↔GPU** (GB/s, mediana de 10):

| Tamaño | H2D paginable | H2D fijada | D2H paginable | D2H fijada |
|---:|---:|---:|---:|---:|
| 1 MiB | 1,28 | 1,45 | 1,03 | 1,49 |
| 16 MiB | 1,55 | 5,89 | 1,56 | 5,97 |
| 256 MiB | 5,93 | 6,39 | 6,37 | 6,45 |
| 1024 MiB | 3,31 (IQR 3,07–4,54) | 6,39 | 4,07 (IQR 3,54–4,85) | 6,51 |

El máximo, 6,51 GB/s, es el 83 % del límite teórico de PCIe 3.0 x8. Ese límite es
8 GT/s × 128/130 × 8 carriles ÷ 8 bit ≈ 7,88 GB/s por dirección (codificación 128b/130b).

**E3 · Multiplicación de matrices** (ms, mediana de 10; CPU con 4 hilos de PyTorch):

| N | CPU FP32 | GPU FP32 | GPU FP32 + copias | GPU FP16 |
|---:|---:|---:|---:|---:|
| 256 | 0,14 | 0,09 | 0,40 | 0,18 |
| 512 | 1,11 | 0,23 | 1,19 | 0,99 |
| 1024 | 9,65 | 1,48 | 4,11 | 7,38 |
| 2048 | 65,45 | 9,46 | 16,27 | 41,12 |
| 4096 | 534,05 | 76,53 | 126,37 | 329,73 |
| 8192 | — | 624,75 | 865,00 | 2622,49 |

- **Rendimiento.**
  - GPU FP32: máximo de 1817 GFLOP/s (N=2048).
  - CPU: 222–262 GFLOP/s.
  - Aceleración en N=4096: 6,98 veces sin copias y 4,23 veces con copias.
  - Las copias son el 77 % del tiempo de "GPU + copias" en N=256 y el 39 % en N=4096.
- **FP16.**
  - Rendimiento de 417–419 GFLOP/s para N ≥ 2048, 4,3 veces menos que FP32.
  - Error relativo máximo frente a FP64: 4,9 × 10⁻⁴, contra 1,3 × 10⁻⁶ de FP32.
  - El perfilador de PyTorch (N=2048) muestra los kernels de cuBLAS: `volta_fp16_s884gemm_fp16_128x256_ldg8_f2f_nn`
    en FP16 y `volta_sgemm_32x128_nn` en FP32.
- **Energía y ciclos por multiplicación en N=4096.** Son estimaciones: potencia media × tiempo y
  reloj medio × tiempo.

  | Caso | J (GPU) | Reloj SM medio | Ciclos de SM |
  |---|---:|---:|---:|
  | FP32 | 3,07 | 1364 MHz | 104 × 10⁶ |
  | FP32 + copias | 4,96 | 1627 MHz | 206 × 10⁶ |
  | FP16 | 11,66 | 1890 MHz | 623 × 10⁶ |

  La operación tiene 2·4096³ = 1,37 × 10¹¹ FLOP. Eso da 1317 FLOP por ciclo en FP32 (82 por SM) y
  220 FLOP por ciclo en FP16 (14 por SM).
- **Motivos de reducción del reloj (NVML).**
  - FP32 con N=8192: el bit 0x4 (límite de potencia por software) aparece en el 100 % de las
    muestras. Potencia mediana 49,7 W (límite 50 W) y reloj 1485 MHz, con un máximo de 2100 MHz.
  - FP16: no aparece el límite de potencia; la GPU trabaja a 1890 MHz y 36 W. En el 100 % de las
    muestras NVML marca el bit 0x1 ("GPU inactiva") con uso de 100 %; no tenemos explicación para
    esa contradicción.
  - Temperatura máxima de E3: 73 °C, sin bits térmicos.
- **Límites de la medición.** La energía de la CPU no está disponible, porque WSL2 no expone RAPL.
  La frecuencia de la CPU tampoco es observable: `/proc/cpuinfo` muestra 2496 MHz fijos.

**E4a · Modelo local, GPU contra CPU** (3 prompts × 3 repeticiones, 256 tokens):

| Modelo | Modo | Capas en GPU | tokens/s generación (IQR) | tokens/s prompt | TTFT | W GPU |
|---|---|---:|---:|---:|---:|---:|
| llama3.2:3b | GPU (automático) | 21/29 (79 %) | 26,6 (25,6–26,9) | 193,1 | 0,39 s | 28,1 |
| llama3.2:3b | CPU | 0 | 9,4 (9,1–9,6) | 42,6 | 1,71 s | 4,3 |
| gemma3:4b | GPU (automático) | 12/35 (49 %) | 10,4 (10,0–10,6) | 57,1 | 0,90 s | 18,1 |
| gemma3:4b | CPU | 0 | 7,9 (7,3–8,4) | 25,4 | 2,01 s | 4,4 |

- Las capas en GPU salen del registro del servidor (`load_tensors: offloaded 21/29 layers to GPU`).
- El mismo registro muestra el cálculo de Ollama antes de cargar:
  `gpu memory … available="2.8 GiB" free="3.2 GiB" minimum="457.0 MiB"`.
- Con todas las capas, llama3.2:3b ocupa 2890 MiB, más que esos 2,8 GiB.
- En modo CPU, la columna W GPU es la potencia de la GPU sin carga, no la energía del cálculo.

**E4b · Descarga parcial de capas** (llama3.2:3b, tokens/s de generación):

| Capas en GPU | 0 | 4 | 8 | 12 | 16 | 20 | 24 | 29 (todas) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tokens/s | 10,1 | 10,2 | 10,0 | 12,8 | 15,1 | 23,3 | 36,7 | 59,4 |

Con las 29 capas: 100 % en GPU, 2890 MiB de VRAM, 48,8 W y 0,84 J/token (solo GPU).

**E4c · Hilos de CPU** (llama3.2:3b): 1 hilo 4,7; 2 hilos 7,6; 4 hilos 10,7; 8 hilos 6,7 tokens/s.
Uso de CPU: 13, 26, 51 y 100 %.

**E5 · Concurrencia** (llama3.2:3b, `OLLAMA_NUM_PARALLEL=2`, 3 lotes por punto):

| Clientes | tokens/s agregados | tokens/s por cliente | Latencia mediana | Latencia máxima |
|---:|---:|---:|---:|---:|
| 1 | 28,2 | 28,6 | 4,5 s | 4,5 s |
| 2 | 40,1 | 20,6 | 6,4 s | 6,4 s |
| 4 | 36,2 | 18,9 | 10,5 s | 14,2 s |
| 8 | 38,1 | 19,2 | 16,6 s | 26,9 s |

**E6 · Banco de 20 tareas, solo modelos locales.** La nube no se ejecutó: requiere credenciales y
gasto, pendiente de autorización.
- Acierto total: llama3.2:3b 60 %; gemma3:4b 50 %.
- Latencia mediana: 0,45 s y 1,09 s.
- Energía de GPU de las 60 respuestas: 713 J y 2056 J.
- Por categoría (llama / gemma):
  - clasificación 100 / 100;
  - conceptos de SO 100 / 75;
  - extracción JSON 75 / 50;
  - salida de código 25 / 25;
  - aritmética 0 / 0.
- Con temperatura 0, las 3 repeticiones dieron el mismo veredicto en cada tarea. Las repeticiones
  solo aportan información sobre la latencia.
- Ejemplos de error en aritmética:
  - llama3.2:3b respondió 1825 donde se esperaba 46 800.
  - En ar2 (1500/101 redondeado a 2 decimales = 14,85), gemma3:4b respondió 14,84. Truncó en vez de
    redondear, y el calificador lo cuenta como error.

### 4.2 Equipo principal (Fedora, RTX 4070 Laptop) **[FEDORA]**

Completar con la corrida completa en Fedora, siguiendo el mismo orden de 4.1.

### 4.3 Comparación entre equipos **[FEDORA]**

`python scripts/analizar.py results/<fedora> results/<wsl> --comparar results/comparacion`.

## 5. Análisis

Para cada hipótesis de la propuesta se separa el **hecho** (lo medido), la **interpretación** (la
explicación propuesta) y lo **pendiente** (lo que falta para confirmarla). Por ahora solo hay datos
de WSL2. Fedora puede contradecir cualquiera de estas lecturas.

**H1. La GPU supera a la CPU solo por encima de un tamaño, por el costo de copiar.**
- *Hecho.* Sin copias, la GPU es más rápida desde N=256. Con copias, la CPU gana en N=256
  (0,14 contra 0,40 ms) y en N=512 (1,11 contra 1,19 ms); la GPU gana desde N=1024 (9,65 contra
  4,11 ms).
- *Hecho.* La proporción de tiempo en copias baja del 77 % (N=256) al 39 % (N=4096). Mover N×N datos
  cuesta O(N²) y multiplicar cuesta O(N³), así que el cálculo pesa más a medida que N crece.
- *Interpretación.* Se confirma en este equipo, con el punto de cruce entre N=512 y N=1024.
- *Pendiente.* El cruce en Fedora, con otro bus y otra CPU.

**H2. La memoria fijada da más ancho de banda que la paginable.**
- *Hecho.* La memoria fijada iguala o supera a la paginable en todos los tamaños. La diferencia
  depende del tamaño:
  - 3,8 veces en 16 MiB;
  - 1,6 a 1,9 veces en 1024 MiB, con IQR amplio en la paginable;
  - 8 % o menos en 64 y 256 MiB.
- *Interpretación.* Coincide con el mecanismo documentado: el driver copia la memoria paginable a un
  búfer fijado temporal antes del DMA (Harris, 2012). No sabemos por qué la penalización casi
  desaparece en 64–256 MiB.
- *Pendiente.* Repetir en Fedora para separar el efecto de la capa de virtualización de WSL2.

**H3. La velocidad cae al bajar la fracción de capas en VRAM.**
- *Hecho.* La velocidad crece con las capas en GPU, pero no de forma lineal. Con 0 a 8 capas
  (0–35 % del modelo) no hay ganancia: 10,0–10,2 tokens/s. Con todas, 59,4 tokens/s, 5,9 veces más
  que con ninguna.
- *Hecho.* El modo automático de Ollama colocó 21 de 29 capas (26,6 tokens/s). El registro muestra
  por qué: Ollama toma la VRAM libre (3,2 GiB), le resta un mínimo de reserva (457 MiB) y quedan
  2,8 GiB, menos de los 2890 MiB que ocupa el modelo completo. Al forzar las 29 capas, el modelo sí
  cupo y fue 2,2 veces más rápido. Esto explica la diferencia "forzado contra automático" que vimos
  en las pruebas preliminares.
- *Interpretación* (OSTEP cap. 21, memoria más allá de la física). Cada token atraviesa todas las
  capas en orden. Mientras parte de ellas esté en la CPU, esa parte marca el ritmo, como cuando parte
  del conjunto de trabajo de un proceso está en swap.
- *Interpretación.* En gemma3:4b solo el 49 % cupo en 4 GB, y por eso la GPU apenas mejora a la CPU
  (1,3 veces).

**H4. El rendimiento agregado crece con los clientes hasta `OLLAMA_NUM_PARALLEL` y luego solo crece
la latencia.**
- *Hecho.* Rendimiento agregado:
  - de 1 a 2 clientes sube 42 % (28,2 → 40,1 tokens/s);
  - con 4 y 8 clientes no sube (36,2 y 38,1).
- *Hecho.* La latencia mediana pasa de 4,5 s a 16,6 s, y la máxima llega a 26,9 s con 8 clientes.
- *Interpretación.* Encaja con la documentación de Ollama: hay 2 ranuras de ejecución, y las demás
  peticiones esperan en una cola en orden de llegada. Es un problema de productor/consumidor con
  búfer acotado (OSTEP cap. 30).
- *Interpretación.* Con 2 clientes, cada uno recibe 20,6 tokens/s en vez de 28,6: las dos ranuras
  comparten la misma GPU.

**H5. El modelo local iguala a la nube en clasificación y falla más en aritmética y código.**
- *Hecho* (solo la parte local). Ambos modelos aciertan el 100 % en clasificación, el 0 % en
  aritmética y el 25 % en salida de código.
- *Pendiente.* La comparación con la nube y el costo por tarea. Requieren ejecutar E6 con Claude y
  Gemini (autorización de gasto).

**H6. En Linux nativo, pedir más VRAM de la que hay produce error; en WSL2 se atiende con memoria del
host, a costa de latencia.**
- *Hecho* (parte WSL2). Ocurrieron tres cosas:
  - no hubo error hasta 10,75 GiB pedidos en una GPU de 4 GiB;
  - NVML se quedó en 3908 MiB;
  - cada reserva pasó de 12 ms a 495 ms de mediana, 41 veces más.
- *Interpretación.* Coincide con el comportamiento de WDDM documentado por NVIDIA. No sabemos qué fija
  el límite de 11 008 MiB. Una hipótesis por verificar es la "memoria compartida de GPU" que reporta
  el Administrador de tareas de Windows.
- *Pendiente.* La parte de Fedora.

**Hallazgos no previstos**

1. **FP16 es más lento que FP32 en esta GPU.**
   - *Hecho.* FP16 rinde 4,3 veces menos que FP32, con más reloj (1890 contra 1364 MHz), sin límite
     de potencia y con 6 veces más ciclos de SM por multiplicación.
   - *Hecho.* cuBLAS elige el kernel `volta_fp16_s884gemm_fp16_128x256_ldg8_f2f_nn`. La GTX 1650 Ti
     no tiene Tensor Cores.
   - *Hecho.* Una issue de PyTorch reporta el mismo kernel y la misma lentitud en una GTX 1660 Ti
     (pytorch/pytorch#206832). Su autor identifica ese kernel como uno de instrucciones HMMA (Tensor
     Cores) y le atribuye la lentitud. Nadie de NVIDIA ni de PyTorch lo confirmó, y la issue se cerró
     como duplicada de #203966.
   - *Interpretación* (no verificada). El límite viene de la biblioteca y no del hardware.
   - *Predicción para Fedora.* La RTX 4070 tiene Tensor Cores, así que allí FP16 debería superar a
     FP32.
2. **El reloj no mide el trabajo útil.**
   - *Hecho.* En FP32 grande la GPU llega al límite de potencia (50 W) y el driver baja el reloj
     (bit 0x4 en el 100 % de las muestras). FP16 corre con el reloj más alto y hace 6 veces menos
     FLOP por ciclo.
   - *Interpretación.* Esto responde a la recomendación del profesor sobre ciclos de reloj: con DVFS,
     la frecuencia la decide la política de energía del driver según la potencia y la temperatura.
     Para comparar eficiencia sirven los FLOP por ciclo o por julio, no los MHz.
3. **Más hilos no es más rápido.**
   - *Hecho.* Con 8 hilos la CPU llega al 100 % y genera 37 % menos tokens/s que con 4. El
     i5-10300H tiene 4 núcleos físicos y 8 hilos.
   - *Interpretación* (no verificada). Los hilos hermanos de SMT compiten por las mismas unidades de
     ejecución. El planificador del hipervisor de WSL2 también puede influir.
   - *Pendiente.* Repetir en Fedora.

**Costo: ¿IA local o tokens pagados?** La respuesta completa requiere los datos de la nube (E6) y la
tarifa de energía, que el equipo debe completar en `config/precios.json`. El costo local de energía
por token es J/token × tarifa (COP/kWh) ÷ 3,6 × 10⁶. En este equipo el mejor caso fue 0,84 J/token
(solo GPU, modelo completo en VRAM). Ese valor no incluye la CPU ni el resto del portátil.

- **Un equipo por tipo.** Los resultados describen dos portátiles concretos; no se generalizan a
  otras GPU sin medirlas. La diferencia entre equipos mezcla GPU, CPU, driver y virtualización.
- **Telemetría muestreada.** NVML entrega la potencia como un valor promediado por el driver y se lee
  a 5–10 Hz: las fases más cortas que el periodo de muestreo no tienen energía confiable. Los ciclos de
  SM son una estimación (∫ f dt), no un contador de hardware.
- **Energía de la CPU.** RAPL requiere permisos de administrador en kernels recientes y no existe en
  WSL2; sin él, J/token solo cuenta la GPU. En modo CPU eso subestima el consumo total.
- **En WSL2, NVML ve la GPU completa**, incluida la memoria que usa Windows; las cifras de VRAM usada
  incluyen otros procesos del host.
- **Modelos cuantizados (Q4) y pequeños** (3–4 mil millones de parámetros). La comparación con la
  nube enfrenta modelos de tamaños muy distintos; mide qué se obtiene con cada opción, no qué
  arquitectura es mejor.
- **Banco de 20 tareas.** Sirve para detectar diferencias grandes por categoría; no estima con
  precisión diferencias pequeñas. Con 4 tareas por categoría, un acierto equivale a 25 puntos.
- **Prompts y salida fijos** (256 tokens, contexto 4096): otras longitudes cambian el peso relativo de
  la lectura del prompt y de la generación.
- **Condiciones térmicas.** Corridas largas calientan el portátil; la telemetría registra la
  temperatura y los motivos de limitación de reloj para detectarlo, pero no se controla la temperatura ambiente.

## 7. Conclusiones

> **Provisionales.** Se basan solo en el equipo de comparación (WSL2). Se revisan con la corrida de
> Fedora **[FEDORA]** y con E6 en la nube **[NUBE]**.

1. **La GPU solo compensa por encima de un tamaño de trabajo.** En este equipo, con las copias
   incluidas, el punto de cruce está entre N=512 y N=1024. Debajo de él, mover los datos por PCIe y
   lanzar el trabajo cuesta más que calcular en la CPU.
2. **En la IA local, la VRAM decide la velocidad.** El modelo es 5,9 veces más rápido cuando cabe
   entero en la GPU. Con menos de un tercio de las capas en VRAM no hay ganancia. Con 4 GB, gemma3:4b
   no cabe y la GPU apenas mejora a la CPU. El modo automático de Ollama reserva 457 MiB y coloca
   menos capas de las que caben.
3. **La concurrencia la limita el servidor, no el número de clientes.** Por encima de
   `OLLAMA_NUM_PARALLEL` solo crecen la cola y la latencia.
4. **Los modelos locales pequeños sirven para unas tareas y no para otras.** Clasifican bien, extraen
   datos a medias y fallan en aritmética y en predecir la salida de un programa. Comparar con la nube
   y calcular el costo por tarea depende de E6 **[NUBE]**.
5. **El reloj de la GPU no mide el trabajo útil.** Bajo carga FP32 la GPU llega a su límite de
   potencia y el driver baja la frecuencia. FP16, en cambio, corre a más frecuencia y rinde 6 veces
   menos por ciclo. Para medir eficiencia sirven los FLOP por ciclo y por julio.
6. **WSL2 oculta el agotamiento de la VRAM.** Atiende el pedido con memoria del host y cada reserva
   tarda 41 veces más. En Linux nativo esperamos un error de memoria **[FEDORA]**.

## Referencias

- Arpaci-Dusseau, R. H. y Arpaci-Dusseau, A. C. *Operating Systems: Three Easy Pieces*. Caps. 2, 6, 7, 8, 13, 15, 18, 21, 26, 30, 31 y 36. https://pages.cs.wisc.edu/~remzi/OSTEP/
- Harris, M. (2012). *How to Optimize Data Transfers in CUDA C/C++*. NVIDIA Technical Blog.
- NVIDIA. *open-gpu-kernel-modules* (README y COPYING). GitHub.
- NVIDIA. *CUDA on WSL User Guide*.
- NVIDIA. *DGX Station Windows guide: Mixed Coherency Environment*.
- Microsoft (2020). *DirectX ❤ Linux*. DirectX Developer Blog.
- RPM Fusion. *Howto/NVIDIA* y *Howto/Secure Boot*.
- Ollama. *API reference* y *FAQ*. https://docs.ollama.com
- Btrfs. *Subvolumes*. https://btrfs.readthedocs.io
- Fedora Project. *Changes/BtrfsByDefault*.
- Anthropic. *Pricing*. https://platform.claude.com/docs/en/about-claude/pricing (consultado 2026-12-11).
- Google. *Gemini API pricing*. https://aistudio.google.com/docs/pricing (consultado 2026-12-11).
- PyTorch. Issue #206832, *fp16 GEMM ~5x slower than fp32 on GTX 16-series (TU116/TU117, no tensor cores)* (abierta el 2026-11-26, cerrada como duplicada de #203966). https://github.com/pytorch/pytorch/issues/206832
- Basler. *Transfer Speeds Explained: Gigatransfers per Second (GT/s)* (PCIe 3.0: 8 GT/s, 128b/130b, 984,6 MB/s por carril). https://docs.baslerweb.com/knowledge/transfer-speeds-explained-gigatransfers-per-second-gts
- NVIDIA. *nvidia-ml-py* (`pynvml`): constantes `nvmlClocksEventReason*` (0x1 GPU inactiva, 0x4 límite de potencia por software, 0x8 freno por hardware, 0x20/0x40 térmico).
