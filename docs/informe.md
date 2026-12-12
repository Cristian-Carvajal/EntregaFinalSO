# Linux y la tarjeta gráfica NVIDIA: del driver a un modelo de IA local

**Informe técnico · Sistemas Operativos 2026-2** 

> Las mediciones son del portátil con WSL2 y, en el punto 7, también de la API de Gemini. Las cifras del
> portátil con Fedora y la RTX 4070 son las que trae la propuesta; no se volvieron a medir con estos scripts.

## 1. Introducción

Un programa de usuario no puede manejar la GPU por sí mismo: corre en modo usuario, y el único que toca
el hardware es el kernel. Este proyecto sigue esa ruta, desde el driver hasta un modelo de IA que corre
en la GPU, en los seis puntos de la propuesta (`docs/propuesta.pdf`):

1. la GPU y sus características, incluido su consumo en reposo;
2. el driver: qué está instalado, cómo está firmado y por qué capas pasa un programa;
3. el acceso a CUDA y a la VRAM;
4. la misma multiplicación de matrices en la CPU, en la GPU y con Tensor Cores;
5. un modelo de IA con Ollama en la GPU y en la CPU;
6. los modelos guardados en un subvolumen Btrfs propio.

Un punto 7 responde las recomendaciones del profesor: qué herramienta de IA resuelve mejor cada tipo de
tarea y si conviene tener la IA en el PC en vez de pagar tokens de Gemini o Claude. Su tercera
recomendación (ciclos de reloj, temperatura y rendimiento del equipo) se mide en los puntos 1, 3, 4 y 5.

**Objetivo.** Mostrar con mediciones cómo Linux controla una GPU NVIDIA, desde el driver hasta un modelo
de IA, y decidir para qué tareas conviene un modelo local frente a uno en la nube.

Hay dos portátiles: uno con Fedora y una RTX 4070 Laptop, el equipo de la propuesta, y otro con Ubuntu en
WSL2 y una GTX 1650 Ti, donde se hicieron las mediciones de este informe.

## 2. Fundamentación

### 2.1 Modo usuario, modo kernel y llamadas al sistema (punto 2)

El SO ejecuta los procesos con *ejecución directa limitada*: el proceso corre en modo usuario y, para
operaciones privilegiadas como la E/S, ejecuta una instrucción *trap* que pasa a modo kernel por un punto
de entrada definido (OSTEP, cap. 6). Los dispositivos se exponen como archivos en `/dev`, e `ioctl` es la
llamada al sistema para las operaciones propias de un dispositivo. La propuesta describe las capas así: la
aplicación usa CUDA, CUDA llama al driver de usuario (`libcuda`) y este le habla al módulo del kernel por
`/dev/nvidia*`. En Linux nativo se espera que el programa abra `/dev/nvidiactl`, `/dev/nvidia0` y
`/dev/nvidia-uvm`; el punto 2 lo comprueba con `strace`.

### 2.2 El driver: módulo del kernel, licencia y firma (punto 2)

El driver es el software del SO que conoce los detalles de un dispositivo y los oculta detrás de una
interfaz (OSTEP, cap. 36). En Linux, el de NVIDIA se carga como módulos del kernel (`nvidia`,
`nvidia-modeset`, `nvidia-drm`, `nvidia-uvm`). La variante abierta funciona en GPU Turing o posteriores y
tiene licencia dual MIT/GPLv2 (NVIDIA, *open-gpu-kernel-modules*). Con Secure Boot, el kernel solo carga
módulos firmados con una clave de confianza. En Fedora, `akmods` compila el módulo para el kernel
instalado y lo firma con una clave local que el usuario registra una vez como MOK (*Machine Owner Key*);
sin ese registro el driver no carga (RPM Fusion, *Secure Boot* y *NVIDIA*).

### 2.3 La VRAM y el contexto CUDA (punto 3)

La VRAM es una memoria aparte de la RAM y la administra el driver. Un programa CUDA trabaja dentro de
un *contexto* del driver, al que quedan asociados sus módulos y sus reservas de memoria; la API de
CUDA que usa PyTorch comparte un contexto primario por GPU (NVIDIA, *CUDA Driver API: Context
Management* y *Primary Context Management*). El punto 3 mide cuánta VRAM ocupa ese contexto y cuánta la
reserva. `nvidia-smi` y `nvitop` consultan al driver por NVML (`nvitop` depende de `nvidia-ml-py`, la
biblioteca de NVML), y por eso muestran el proceso y su memoria mientras existe.

### 2.4 CPU, GPU y Tensor Cores (punto 4)

Multiplicar dos matrices N×N cuesta 2N³ operaciones de punto flotante (FLOP) y cada elemento del
resultado se calcula por separado, así que el trabajo se reparte bien entre muchas unidades. Una CPU de
portátil tiene unos pocos núcleos; una GPU tiene decenas de multiprocesadores (SM) que ejecutan miles de
hilos. Los Tensor Cores son unidades de la GPU que multiplican bloques de matrices en precisión reducida.
PyTorch los usa con TF32 (entradas FP32 redondeadas) desde la arquitectura Ampere (PyTorch, *CUDA
semantics*), y la arquitectura Ada de la RTX 4070 trae Tensor Cores de cuarta generación para FP16, BF16 y
TF32 (NVIDIA, *Ada GPU Architecture*). La GTX 1650 Ti pertenece a la serie GTX 16, que no tiene Tensor
Cores (Tom's Hardware). Usar la GPU tiene un costo que la CPU no paga: copiar los datos por PCIe a la VRAM
y traer el resultado.

### 2.5 Modelos de lenguaje en la GPU (punto 5)

Ollama ejecuta modelos cuantizados: según su biblioteca, llama3.2:3b ocupa 2,0 GB y gemma3:4b 3,3 GB
(la propuesta dice 2,9 GB para gemma3). Para generar cada token el modelo recorre todas sus capas. Si el
modelo no cabe en la VRAM, Ollama reparte las capas entre GPU y CPU; `ollama ps` y la API `/api/ps`
informan qué parte del modelo quedó en VRAM (Ollama, *API reference*).

### 2.6 Gestión de energía, relojes y temperatura (puntos 1, 4 y 5)

La GPU cambia de estado de rendimiento según la carga, de P0 (máximo rendimiento) a P12 (mínimo)
(`nvidia-smi --help-query-gpu`). Con cada estado cambian la frecuencia del reloj de los SM y la potencia.
NVML informa además por qué el driver limita el reloj, con una máscara de bits: 0x1 GPU inactiva, 0x4
límite de potencia por software, 0x8 freno por hardware, 0x20 y 0x40 limitación térmica (constantes de
`nvidia-ml-py`). Los ciclos de reloj de la GPU se estiman como ∫ f_SM dt a partir de la telemetría; los de
la CPU los cuenta el hardware y se leen con `perf stat` donde está disponible.

### 2.7 Subvolúmenes Btrfs (punto 6)

Fedora usa Btrfs por defecto en sus ediciones de escritorio desde Fedora 33 (Fedora Wiki,
*BtrfsByDefault*). Un subvolumen es una parte del sistema de archivos con su propia jerarquía y su propio
espacio de inodos (documentación de Btrfs, *Subvolumes*); la raíz de un subvolumen tiene el inodo 256.
Está dentro de la misma partición, así que crear uno no exige reparticionar ni reinstalar.

### 2.8 La GPU en WSL2 (segundo equipo)

En WSL2 no se instala un driver de NVIDIA dentro de Linux: el driver de Windows se expone en WSL como
`libcuda.so` (NVIDIA, *CUDA on WSL*). El kernel de WSL2 trae el driver `dxgkrnl`, que expone `/dev/dxg` y
se comunica con el host Windows por el VM Bus (Microsoft, *DirectX ❤ Linux*). En este equipo la carpeta
`/usr/lib/wsl/lib` contiene `libcuda.so.1` (punto 2). Es otra ruta hacia el hardware: el kernel de Linux
no maneja la GPU, la reenvía a Windows.

### 2.9 IA local o pagada por tokens (punto 7)

Los servicios en la nube cobran por millón de tokens de entrada y de salida. Al 2026-12-11, Claude Opus 5.5
cuesta 4 USD de entrada y 20 USD de salida por millón de tokens (Anthropic, *Pricing*), y
gemini-3.5-flash-lite 0,30 y 2,50 USD. Gemini tiene un nivel gratuito en el que Google usa el contenido para
mejorar sus productos; en el nivel pagado no lo usa (Google, *Gemini 3.5 Flash-Lite*). El modelo local no
cobra por token: su costo variable es la energía, J por tarea × tarifa (COP/kWh) ÷ 3,6·10⁶, sobre un equipo
que ya se tiene, y los datos no salen de él.

## 3. Metodología

### 3.1 Equipos

| | WSL2 (medido) | Fedora (según la propuesta) |
|---|---|---|
| SO y kernel | Ubuntu 24.04.5 en WSL2, kernel 6.6.87.2 | Fedora, con Secure Boot |
| CPU | Intel Core i5-10300H (4 núcleos, 8 hilos) | no indicada |
| GPU | GTX 1650 Ti (portátil), 4 GB, CC 7.5, 16 SM | RTX 4070 Laptop, 8 GB, CC 8.9, 36 SM |
| Driver | 592.82 en Windows (CUDA 13.1) | 615.71.09, módulo abierto firmado con clave propia |
| Software | PyTorch 2.15.0 (CUDA 13.2), Ollama 0.40.22 | Ollama |

### 3.2 Qué se mide en cada punto

| Punto | Script | Medición | Línea base |
|---|---|---|---|
| 1 | `01_gpu.py` | modelo, VRAM, CC, SM, reloj máximo; estado P, potencia y reloj en reposo (10 s) | — |
| 2 | `02_driver.sh` | módulo, versión, licencia, firma, Secure Boot, paquetes, bibliotecas, `/dev`; `strace` de un programa CUDA | el mismo programa sin GPU |
| 3 | `03_vram.py` | VRAM usada antes, con el contexto, con 2 GiB reservados y tras liberar; tiempo de reserva | VRAM usada antes |
| 4 | `04_matmul.py` | ms por multiplicación y GFLOP/s, N = 1024…8192; reloj, potencia, temperatura | CPU FP32 |
| 5 | `05_ollama.py` | tokens/s, tiempo al primer token, memoria en VRAM (`ollama ps`), J/token | el mismo modelo en CPU |
| 6 | `06_btrfs.sh` | tipo de sistema de archivos, subvolumen, partición, modelos visibles | carpeta normal |
| 7 | `07_local_vs_nube.py` | % de acierto en 20 tareas verificables, latencia, USD y J por tarea | gemini-3.5-flash-lite en la nube |

`scripts/run_all.sh completo` ejecuta todo y `scripts/analizar.py` genera las tablas y figuras de
`results/<corrida>/RESUMEN.md` desde los datos crudos.

### 3.3 Protocolo

- **Repeticiones.** Punto 4: 3 de calentamiento y 10 medidas por caso. Puntos 5 y 7: 3 repeticiones. Se
  reporta la mediana y el rango intercuartílico (IQR), porque la mediana resiste valores atípicos causados
  por otros procesos o por cambios de frecuencia.
- **Misma biblioteca en CPU y GPU.** El punto 4 usa PyTorch en ambos lados, para comparar dispositivos y
  no implementaciones. La GPU se mide con y sin las copias de datos, porque un programa real las paga.
- **Telemetría en un proceso aparte** (NVML para la GPU; `/proc` y `/sys` para la CPU) cada 0,1–0,2 s.
  Energía = integral de la potencia en el tiempo.
- **Muestreo fijo en local**: servidor de Ollama con su configuración por defecto, temperatura 0,
  semilla fija, contexto de 4096 tokens, tope de 256
  tokens generados (punto 5: prompts que piden textos largos). Gemini corre con los valores por defecto del
  modelo, incluido el razonamiento en nivel *minimal*, porque Google recomienda no cambiar la temperatura en
  los Gemini 3 anteriores a 3.6.
- **Peticiones a la nube**: una cada 4 s para no pasar el límite del servicio. La latencia es la de la
  petición completa e incluye la red. El costo es el de los tokens usados al precio de lista del nivel pagado.
- **Calificación automática en el punto 7**: 20 tareas en 5 tipos (aritmética, salida de código,
  extracción a JSON, conceptos de SO y clasificación), cada una con una respuesta verificable.
- **Condiciones**: cargador conectado, sin otros programas pesados y sin modelos cargados en la VRAM
  antes de medir; `notas.md` de cada corrida las registra.

## 4. Resultados y análisis

Corrida `results/Cristian_20261211-180432` (perfil completo, 2026-12-11, con el cargador conectado). Las
tablas completas están en su `RESUMEN.md`. En cada punto, **Hecho** es lo medido e **Interpretación** es
la lectura que hace el equipo.

### 4.1 Propuesta frente a lo medido

| Punto | Propuesta (RTX 4070, Fedora) | GTX 1650 Ti, WSL2 |
|---|---|---|
| 1. Reposo | P5/P8, 3–8 W | P8, 5,6 W, 300 MHz, 57 °C |
| 2. Driver | módulo abierto 615.71.09 firmado; `/dev/nvidia*` | sin módulo en Linux; `libcuda` de Windows y `/dev/dxg` |
| 3. VRAM | 2 GiB que aparecen y se liberan en `nvitop` | +2056 MiB en 0,11 s; se liberan |
| 4. Matrices | CPU 2,2 s; GPU 118 ms (19×); Tensor Cores 31 ms (72×) | N = 8192: CPU 4,68 s; GPU 621 ms (7,5×); sin Tensor Cores |
| 5. llama3.2:3b | GPU 101 tokens/s, CPU 10; 2,6 GB en VRAM | GPU 45,1, CPU 11,7 (3,9×); 80 % en VRAM |
| 5. gemma3:4b | GPU 75 tokens/s; 2,9 GB | GPU 13,6, CPU 9,3 (1,5×); 55 % en VRAM |
| 6. Btrfs | modelos en un subvolumen propio | ext4: no aplica |
| 7. Local y nube | — | acierto: llama 60 %, gemma 50 %, Gemini 97 % |

La propuesta no dice el tamaño N ni la precisión de sus cifras de matrices, así que las dos columnas del
punto 4 no se pueden comparar cifra a cifra.

### 4.2 Punto 1: la GPU

**Hecho.** GTX 1650 Ti, 4096 MiB, CC 7.5, 16 SM, reloj SM máximo de 2100 MHz, límite de potencia de 50 W,
PCIe Gen3 x8. En 10 s de reposo: estado P8 (también apareció P0), 5,57 W, 300 MHz, 57 °C y 694 MiB de VRAM
ocupados antes de correr cualquier programa del proyecto, con Ollama sin modelos cargados.

**Interpretación.** El consumo en reposo cae dentro del rango de la propuesta (3–8 W). Ningún proceso de
Linux usaba la GPU, así que los 694 MiB corresponden a Windows, que comparte la GPU con WSL2.

### 4.3 Punto 2: el driver

**Hecho.** `lsmod` no muestra módulos `nvidia` ni `nouveau`, `modinfo nvidia` falla y no existe
`/dev/nvidia*`. Existe `/dev/dxg`, y `ldconfig` encuentra `libcuda.so.1` y `libnvidia-ml.so.1` en
`/usr/lib/wsl/lib`. La traza con `strace` compara el mismo programa con y sin GPU:

| | Con GPU | Sin GPU |
|---|---|---|
| Biblioteca del driver que carga | `/usr/lib/wsl/lib/libcuda.so.1` | — |
| Archivo de dispositivo que abre | `/dev/dxg` | ninguno |
| Llamadas `ioctl` a ese archivo | 470 | 0 |

**Interpretación.** La traza muestra las capas de la propuesta en funcionamiento: el programa carga el
driver de usuario, abre un archivo de dispositivo y le pide el trabajo al kernel con `ioctl`. Sin GPU, esas
peticiones no existen. En WSL2 quien las recibe es `dxgkrnl`, que las reenvía a Windows (§2.8); en Fedora es
el módulo de NVIDIA, por `/dev/nvidia*`. La licencia, la firma y Secure Boot son propiedades de ese módulo,
que aquí no existe: se explican en §2.2 y los pasos de instalación están en `docs/instalacion.md`.

### 4.4 Punto 3: CUDA y VRAM

![VRAM al reservar 2 GiB](../results/Cristian_20261211-180432/figuras/p3_vram.png)

**Hecho.** VRAM usada: 694 MiB antes, 749 MiB con el contexto CUDA (55 MiB), 2805 MiB con la reserva de
2 GiB (+2056 MiB, escrita en 0,107 s) y 757 MiB tras liberar. NVML lista el proceso, pero en WSL2 no informa
la memoria de cada proceso. Al crear el contexto y reservar, la potencia sube de 5,5 a 16,4 W y el reloj a 1350 MHz.
6,7 s después de la reserva vuelven a 5,5 W y 300 MHz, aunque los 2 GiB siguen reservados.

**Interpretación.** El driver administra la VRAM: la memoria liberada vuelve a él y deja 8 MiB por encima
del contexto solo. El estado de energía depende de que la GPU tenga trabajo, no de la memoria reservada.

### 4.5 Punto 4: CPU contra GPU

![Tiempo por multiplicación](../results/Cristian_20261211-180432/figuras/p4_matmul_tiempo.png)

| Caso | ms, N = 4096 | ms, N = 8192 | GFLOP/s, N = 8192 | Veces frente a CPU, N = 8192 | J de la GPU por multiplicación, N = 8192 |
|---|---:|---:|---:|---:|---:|
| cpu-fp32 | 522,6 | 4676,1 | 235 | 1,0 | — |
| gpu-fp32 | 77,1 | 620,6 | 1772 | 7,5 | 30,4 |
| gpu-fp32+copia | 126,1 | 849,6 | 1294 | 5,5 | 36,3 |
| gpu-fp16 | 329,2 | 2630,0 | 418 | 1,8 | 93,0 |

**Hecho.**
- GPU FP32 es entre 6,7 y 7,5 veces más rápida que la CPU para N de 1024 a 8192. Con las copias por PCIe la
  ventaja baja a 2,6× en N = 1024 y a 5,5× en N = 8192.
- TF32 se omite: requiere CC 8.0 y esta GPU es 7.5.
- FP16 es entre 4,2 y 5,1 veces más lenta que FP32. Su error relativo frente a FP64 es 4,9·10⁻⁴; el de
  FP32 es 1,3·10⁻⁶.
- En gpu-fp32 con N = 8192 la GPU consume 49,6 W de mediana, con un límite de 50 W. NVML marca el límite de
  potencia por software en el 98,8 % de las muestras, y el reloj queda en 1500 MHz de 2100. En FP16 la GPU
  usa 35,4 W a 1890 MHz, sin ese límite. La temperatura máxima es 70 °C.
- Ciclos de reloj de los SM por multiplicación con N = 8192: 928 millones en FP32 y 4971 millones en FP16.
- En las fases FP16, NVML marca «GPU inactiva» (bit 0x1) con una utilización del 100 %. Es una
  contradicción de la lectura, y ese bit no se usa.
- PyTorch usa 4 hilos en la CPU, que tiene 8 procesadores lógicos: la utilización medida es del 51 %.
- En WSL2 la frecuencia de la CPU se lee fija en 2496 MHz, la temperatura y la energía de la CPU no están
  disponibles, y `perf` no está instalado. Por eso no se informan los ciclos ni la energía de la CPU.

![Telemetría de las multiplicaciones](../results/Cristian_20261211-180432/figuras/p4_telemetria.png)

**Interpretación.** La GPU gana porque reparte el cálculo entre sus SM, pero en este portátil el límite de
potencia de 50 W la frena: el driver baja el reloj para no pasarlo. Una comparación justa incluye las
copias, porque cuestan más en proporción cuanto menor es la matriz. La lentitud de FP16 en la serie GTX 16
coincide con lo reportado en el issue #206832 de PyTorch (FP16 unas 5 veces más lento que FP32); la medición
no establece la causa. Los 31 ms con Tensor Cores de la propuesta no se pueden reproducir en esta GPU, que no los tiene.

### 4.6 Punto 5: modelo de IA con Ollama

![Tokens por segundo](../results/Cristian_20261211-180432/figuras/p5_tokens.png)

**Hecho.**
- llama3.2:3b genera 45,1 tokens/s en GPU (IQR 44,7–45,6) y 11,7 en CPU (3,9×). El primer token tarda
  0,30 s en GPU y 1,37 s en CPU.
- gemma3:4b genera 13,6 tokens/s en GPU y 9,3 en CPU (1,5×).
- `ollama ps` informa para llama3.2:3b 2799 MiB, de los cuales 2238 MiB (80 %) están en VRAM: 26 de sus 29
  capas. Para gemma3:4b informa 2802 MiB, con 1530 MiB (55 %) en VRAM: 14 de 35 capas.
- En modo GPU, llama3.2:3b lleva el reloj SM a 1875 MHz de mediana, con 47 W de potencia media y hasta
  76 °C. gemma3:4b lo deja en 555 MHz, con 19 W y 34 % de utilización mediana.
- Energía de la GPU por token: 1,06 J con llama3.2:3b y 1,44 J con gemma3:4b. La energía de la CPU no se
  puede medir en WSL2.
- Al pedirle a Ollama que reserve dos contextos en vez de uno, llama3.2:3b baja a 21 capas en la GPU y a
  29,4 tokens/s; en CPU queda en 11,5 (`ollama_contexto_doble.csv`).

![Telemetría de la inferencia](../results/Cristian_20261211-180432/figuras/p5_telemetria.png)

**Interpretación.** Con 4 GB ninguno de los dos modelos cabe entero en la VRAM. Ollama reparte las capas entre
GPU y CPU, y cada token espera a la parte que corre en la CPU. La prueba de los dos contextos lo confirma: con
el mismo modelo, quitar 5 capas de la GPU reduce la velocidad un 35 %. Por eso gemma3:4b, con menos de la
mitad de las capas en la GPU, gana poco, y su GPU pasa la mayor parte del tiempo con el reloj bajo. La
propuesta mide 10× con 8 GB de VRAM.

### 4.7 Punto 6: Btrfs

**Hecho.** En WSL2 los modelos están en `~/.ollama/models`, sobre ext4 en la partición raíz (`/dev/sdd`).

**Interpretación.** El subvolumen es la parte de la propuesta que no se probó, porque este equipo no usa
Btrfs. Queda preparado `06_btrfs.sh` para Fedora: `--plan` muestra los pasos, `--aplicar` los ejecuta y
`--verificar` comprueba el subvolumen (inodo 256 y `btrfs subvolume show`), que está en la misma partición
(`findmnt`), que las particiones no cambian (`lsblk`) y que Ollama ve los modelos (`ollama list`).

### 4.8 Punto 7: local frente a nube

![Acierto por tipo de tarea](../results/Cristian_20261211-180432/figuras/p7_acierto.png)

**Hecho.** Se hicieron 3 repeticiones de las 20 tareas por modelo. Las respuestas esperadas de aritmética y
de salida de código se comprobaron con Python. Las 60 peticiones a Gemini respondieron sin errores.

| Herramienta | Acierto | Latencia mediana | J de la GPU por tarea | USD por tarea |
|---|---:|---:|---:|---:|
| llama3.2:3b (local) | 60 % | 0,34 s | 16,0 | — |
| gemma3:4b (local) | 50 % | 1,03 s | 36,3 | — |
| gemini-3.5-flash-lite (nube) | 97 % (58 de 60) | 0,52 s | — | 0,0000523 |

| Acierto por tipo de tarea | llama3.2:3b | gemma3:4b | gemini-3.5-flash-lite |
|---|---:|---:|---:|
| Clasificación | 100 % | 100 % | 100 % |
| Conceptos de SO | 100 % | 75 % | 100 % |
| Extracción a JSON | 75 % | 50 % | 100 % |
| Salida de código | 25 % | 25 % | 83 % |
| Aritmética | 0 % | 0 % | 100 % |

- Los dos fallos de Gemini son de la misma tarea, contar las letras «s» de un texto: acertó en una repetición
  y falló en dos. En los modelos locales el texto varió en 3 tareas de llama3.2:3b, pero el acierto
  de cada tarea fue el mismo en las tres repeticiones.

| Costo de 1000 tareas | Consumo | COP |
|---|---|---:|
| llama3.2:3b (local) | 0,0044 kWh de la GPU | 4,7 |
| gemma3:4b (local) | 0,0101 kWh de la GPU | 10,7 |
| gemini-3.5-flash-lite, precio de lista | 0,052 USD | 185 |
| gemini-3.5-flash-lite, nivel gratuito (el usado aquí) | dentro de la cuota | 0 |

El costo local usa como referencia la tarifa de EPM de noviembre de 2026 (1062,80 COP/kWh, costo unitario
residencial), y la conversión, la TRM del 2026-12-11 (3530,93 COP).

**Interpretación.** En clasificación los tres modelos empatan, y en conceptos de SO llama3.2:3b iguala a
Gemini: ahí el modelo local basta. En aritmética, salida de código y extracción a JSON, Gemini acierta más.
La latencia no decide: llama3.2:3b y Gemini responden en medio segundo o menos. El costo tampoco decide en
tareas cortas: a precio de lista Gemini cuesta unas 40 veces la energía de la GPU con llama3.2:3b, pero son
menos de 200 COP por cada mil tareas. Deciden el acierto y la privacidad: en el nivel gratuito, Google usa el
contenido para mejorar sus productos.

## 5. Conclusiones

1. **El programa nunca toca la GPU.** CUDA llama a `libcuda`, y esta a un driver del kernel. En WSL2 ese
   driver es `dxgkrnl`, que reenvía a Windows. La traza lo muestra: 470 llamadas `ioctl` a `/dev/dxg` con
   GPU y ninguna sin ella.
2. **El driver administra la VRAM y la energía.** El contexto CUDA ocupa 55 MiB. 2 GiB se reservan en
   0,1 s y vuelven al driver al liberarlos. La GPU regresa a P8 y 5,5 W unos segundos después de terminar el
   trabajo, aunque conserve la memoria.
3. **La GPU multiplica matrices 7,5 veces más rápido que la CPU en FP32 (N = 8192), y 5,5 veces contando las
   copias.** En el portátil la limita la potencia: con 50 W el driver baja el reloj a 1500 MHz. Sin Tensor
   Cores, FP16 resulta más lento que FP32, así que bajar la precisión solo ayuda si el hardware la acelera.
4. **En un modelo de lenguaje decide la VRAM.** Con 4 GB ninguno de los dos modelos cabe entero, y la ganancia
   sobre la CPU es de 3,9× con 26 de 29 capas en la GPU (llama3.2:3b) y de 1,5× con 14 de 35 (gemma3:4b).
5. **Local o nube, según la tarea.** El modelo local conviene para clasificar y para preguntas cortas de
   conceptos, donde llama3.2:3b iguala a Gemini, y cuando los datos no deben salir del equipo. Para
   aritmética (0 % frente a 100 %), salida de código (25 % frente a 83 %) y extracción a JSON conviene
   Gemini, que a precio de lista cuesta 185 COP por cada mil tareas cortas.

**Limitaciones.** Las mediciones son de un solo equipo, sin repetir la corrida completa. El equipo con Fedora
no se midió: la firma del módulo, Secure Boot, los Tensor Cores y el subvolumen Btrfs se explican, pero no se
comprueban aquí. En WSL2 no se pueden leer la energía, la frecuencia ni la
temperatura de la CPU, ni la memoria de cada proceso en la GPU. El costo local cuenta solo la energía de
la GPU. El punto 7 usa 20 tareas cortas, 4 por tipo, y un solo modelo de nube, de la gama
liviana *Flash-Lite*; sus porcentajes no se extienden a tareas largas ni a otros modelos. Claude no se midió.

## Referencias

- EPM. *Tarifas y costo de energía eléctrica, mercado regulado, noviembre de 2026*. https://www.epm.com.co/content/dam/epm/clientes-y-usuarios/energia/tarifas-energia/Tarifas%202026/11.PublicacionTarifasNoviembre182026_ANT_OM.pdf
- Superintendencia Financiera de Colombia. *TRM vigente el 2026-12-11*, en datos.gov.co. https://www.datos.gov.co/resource/32sa-8pi3.json
- Arpaci-Dusseau, R. H. y Arpaci-Dusseau, A. C. *Operating Systems: Three Easy Pieces*, caps. 6 y 36. https://pages.cs.wisc.edu/~remzi/OSTEP/
- NVIDIA. *open-gpu-kernel-modules* (README y COPYING). https://github.com/NVIDIA/open-gpu-kernel-modules
- RPM Fusion. *Howto/Secure Boot* y *Howto/NVIDIA*. https://rpmfusion.org/Howto/NVIDIA
- NVIDIA. *CUDA Driver API: Context Management* y *Primary Context Management*. https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html
- NVIDIA. *NVIDIA Ada GPU Architecture* (whitepaper): "Compared to Ampere, Ada delivers more than double the FP16, BF16, TF32, INT8, and INT4 Tensor TFLOPS". https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf
- PyTorch. *CUDA semantics*, sección "TensorFloat-32 (TF32) on Ampere (and later) devices" (versión 2.15). https://docs.pytorch.org/docs/2.15/notes/cuda.html
- Tom's Hardware. *Nvidia GeForce GTX 1660 Review: Turing TU116* (la serie GTX 16 no tiene Tensor Cores). https://www.tomshardware.com/reviews/nvidia-geforce-gtx-1660-turing-tu116,6027.html
- PyTorch. Issue #206832, *fp16 GEMM ~5x slower than fp32 on GTX 16-series* (cerrada como duplicada de #203966). https://github.com/pytorch/pytorch/issues/206832
- Ollama. *API reference* y *FAQ*. https://docs.ollama.com
- NVIDIA. *nvidia-ml-py* (`pynvml`): constantes `nvmlClocksEventReason*`. https://pypi.org/project/nvidia-ml-py/
- Fedora Project. *Changes/BtrfsByDefault*. https://www.fedoraproject.org/wiki/Changes/BtrfsByDefault
- Btrfs. *Subvolumes*. https://btrfs.readthedocs.io/en/latest/Subvolumes.html
- NVIDIA. *CUDA on WSL User Guide*. https://docs.nvidia.com/cuda/wsl-user-guide/index.html
- Microsoft (2020). *DirectX ❤ Linux*. https://devblogs.microsoft.com/directx/directx-heart-linux/
- Anthropic. *Pricing* y *API versions* (consultados 2026-12-11). https://platform.claude.com/docs/en/about-claude/pricing
- Google. *Gemini 3.5 Flash-Lite* (precios y uso de datos), *Thinking* y *Prompting strategies* (consultados 2026-12-11). https://aistudio.google.com/docs/models/gemini-3.5-flash-lite
