# Anexo: mediciones en un tercer equipo (RTX 5070)

Este anexo agrega al [informe](informe.md) las mediciones de un PC de escritorio con una RTX 5070. No cambia
la propuesta ni los resultados del informe. Usa los mismos scripts y las mismas versiones de PyTorch (2.15.0)
y Ollama (0.40.22).

Aporta tres cosas que no se midieron en el equipo con la GTX 1650 Ti:

1. los **Tensor Cores** (TF32 y FP16 acelerado) del punto 4;
2. los modelos del punto 5 **completos en la VRAM**, más uno de 8B;
3. la **potencia y la temperatura de la CPU**, registradas desde Windows con HWiNFO64.

Además responde cuatro preguntas que quedaron abiertas, con `scripts/08_ampliacion.py`: cuántas llamadas `ioctl`
cuesta el trabajo, por qué cuestan las copias, cuánto pesan las capas en la GPU y cómo influye la instrucción del
punto 7.

## 1. Equipo

| | GTX 1650 Ti (informe) | RTX 5070 (este anexo) |
|---|---|---|
| SO | Ubuntu 24.04.5 en WSL2 | Ubuntu 26.04.1 en WSL2 |
| CPU | Intel Core i5-10300H, 4 núcleos | AMD Ryzen 5 5600X, 6 núcleos |
| VRAM | 4 GB | 12 GB |
| Capacidad de cómputo / SM | 7.5 / 16 | 12.0 / 48 |
| Límite de potencia | 50 W | 250 W |
| Tensor Cores | no | sí |

Datos crudos: [corrida completa](../results/DavidArango_20261211-232431/RESUMEN.md),
[mediciones de energía](../results/DavidArango_energia/),
[ampliación](../results/DavidArango_ampliacion/) y
[comparación entre equipos](../results/comparacion/COMPARACION.md).

## 2. Puntos 1 a 3: GPU, driver y VRAM

- **Driver.** Se repite lo visto en el informe: el programa con GPU carga `libcuda.so.1`, abre `/dev/dxg` y hace
  528 llamadas `ioctl`; sin GPU hace 0. El número cambia un poco entre ejecuciones (533 en una prueba previa).
- **El kernel interviene en cada envío de trabajo (WSL2).** Con 0, 1000, 2000 y 5000 multiplicaciones hubo 438, 2455,
  4453 y 10 454 `ioctl`: unas 2 por multiplicación. Con 5000, 10 258 fueron `LX_DXSUBMITCOMMANDTOHWQUEUE` (código
  0x34 en [d3dkmthk.h](https://github.com/microsoft/WSL2-Linux-Kernel/blob/linux-msft-wsl-6.6.y/include/uapi/misc/d3dkmthk.h)),
  que pone trabajo en la cola de la GPU. No se puede extender a Linux nativo sin medirlo allí.

![Llamadas ioctl según el trabajo](../results/DavidArango_ampliacion/figuras/ioctl.png)

- **VRAM.** El contexto CUDA ocupa 152 MiB (55 en la GTX 1650 Ti). La reserva de 2 GiB suma 2092 MiB, tarda
  0,041 s y se libera.
- **Reposo.** La GPU no bajó a P8: marcó 24,5 W y P0 en la corrida y otra vez tras 45 s sin carga. El equipo tenía
  el escritorio de Windows y otros programas abiertos. Este valor **no es comparable** con los 5,6 W del
  portátil; no se determinó la causa.

## 3. Punto 4: los Tensor Cores

| Caso, N = 8192 | ms | GFLOP/s | Veces frente a la CPU | Veces frente a GPU FP32 | Error relativo (N = 1024) |
|---|---:|---:|---:|---:|---:|
| CPU FP32 | 2230,4 | 493 | 1,0 | — | — |
| GPU FP32 | 47,4 | 23 175 | 47,0 | 1,0 | 5,3·10⁻⁷ |
| GPU FP32 + copias | 237,3 | 4 634 | 9,4 | 0,2 | — |
| GPU TF32 | 33,6 | 32 727 | 66,4 | 1,4 | 2,9·10⁻⁴ |
| GPU FP16 | 16,6 | 66 095 | 134,1 | 2,9 | 4,9·10⁻⁴ |

![Tiempo por multiplicación en los dos equipos](../results/comparacion/figuras/comparacion_matmul.png)

En la gráfica derecha, la línea rosa es TF32, que solo existe en la RTX 5070.

- **Bajar la precisión ayuda si el hardware la acelera.** FP16 es 2,9 veces más rápido que FP32 en esta GPU; en la
  GTX 1650 Ti es 4,2 veces más lento. El costo es un error relativo cerca de mil veces mayor.
- **Las copias reducen la ventaja**, de 47× a 9,4×. Buena parte de ese costo es de memoria, no de la GPU:

| N = 8192, mediana de 20 | ms | Fallos de página |
|---|---:|---:|
| Bajar el resultado a RAM nueva | 131,0 | 65 537 |
| Bajar el resultado a RAM reutilizada | 23,3 | 0 |
| Bajar el resultado a RAM fijada (*pinned*) | 9,5 | 0 |
| Subir + multiplicar + bajar, RAM nueva (como en el punto 4) | 220,1 | 65 537 |
| Subir + multiplicar + bajar, RAM reutilizada | 113,3 | 0 |
| Subir + multiplicar + bajar, RAM fijada | 74,1 | 0 |

El resultado ocupa 256 MiB, es decir, 65 536 páginas de 4 KiB: el kernel entrega una página en cada fallo. Con memoria
fijada, la ventaja sobre la CPU con copias incluidas es de unas 30×.

## 4. Punto 5: modelos completos en la VRAM

| Modelo | GTX 1650 Ti, GPU | RTX 5070, GPU | RTX 5070, CPU | GPU frente a CPU (RTX 5070) | Capas en la RTX 5070 |
|---|---:|---:|---:|---:|---:|
| llama3.2:3b | 45,1 | 211,8 | 17,4 | 12,2× | 29 de 29 |
| gemma3:4b | 13,6 | 157,1 | 14,1 | 11,1× | 35 de 35 |
| llama3.1:8b | — | 111,4 | 8,1 | 13,7× | 33 de 33 |

Valores en tokens/s (mediana de 9). En el portátil, gemma3:4b ganaba 1,5× con 14 de 35 capas en la GPU; aquí, con
todas, gana 11,1×. Esa comparación no aísla la VRAM, porque también cambian la GPU, la CPU y la potencia. Las capas salen del registro de Ollama
([ollama_capas.txt](../results/DavidArango_20261211-232431/ollama_capas.txt)).

Para aislarla se cambió solo el número de capas en la GPU, con el mismo modelo y equipo (gemma3:4b, mediana de 9):

| Capas en la GPU (de 35) | 0 | 7 | 14 | 21 | 28 | 34 | 35 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tokens/s | 14,3 | 21,4 | 26,9 | 36,6 | 57,7 | 127,4 | 156,4 |

![Tokens/s según las capas en la GPU](../results/DavidArango_ampliacion/figuras/cap.png)

Dejar 7 capas en la CPU baja la velocidad a cerca de un tercio. Esto respalda la conclusión 4 del informe.

## 5. Energía de la CPU y de la GPU

Potencia media de HWiNFO64 (una muestra cada 2 s) por la duración de cada operación. Para las matrices se repitió la
medición con 15 multiplicaciones en CPU y 700 en GPU, porque en la corrida completa cada fase de GPU duraba menos
de 1 s.

| Tarea | Dispositivo | CPU (W) | GPU (W) | CPU máx. (°C) | J CPU + GPU |
|---|---|---:|---:|---:|---:|
| Matriz N = 8192 | CPU FP32 | 76,1 | 25,2 | 79 | 229,2 |
| Matriz N = 8192 | GPU FP32 | 37,2 | 237,7 | 70 | 13,8 |
| Matriz N = 8192 | GPU TF32 | 37,9 | 185,2 | 62 | 7,9 |
| Matriz N = 8192 | GPU FP16 | 38,2 | 250,8 | 61 | 5,1 |
| Token, gemma3:4b | CPU | 59,8 | 11,5 | 70 | 5,27 |
| Token, gemma3:4b | GPU | 40,7 | 139,9 | 62 | 1,20 |
| Token, llama3.1:8b | CPU | 60,6 | 11,5 | 74 | 9,35 |
| Token, llama3.1:8b | GPU | 39,5 | 175,1 | 61 | 1,97 |

**La GPU consume más potencia, pero menos energía por tarea, porque termina antes.** Una multiplicación FP32 gasta
17 veces menos energía en la GPU que en la CPU, y 45 veces menos con FP16. Por token, entre 4 y 5 veces menos.

llama3.2:3b no aparece: el registro empezó cuando su fase en GPU ya había terminado.

## 6. Punto 7: el modelo, el hardware y la instrucción

Con la instrucción del informe («No agregues explicaciones»), llama3.2:3b y gemma3:4b repiten aquí sus porcentajes:
**la GPU cambia la velocidad, no el acierto.** Pero esa instrucción impide hacer la cuenta paso a paso. Se repitieron las
20 tareas, 3 veces, dejando razonar antes de responder:

| Acierto, directa → razonando | llama3.2:3b | gemma3:4b | llama3.1:8b | gemini-3.5-flash-lite |
|---|---:|---:|---:|---:|
| Aritmética | 0 → 50 % | 0 → 75 % | 0 → 50 % | 100 → 100 % |
| Salida de código | 25 → 50 % | 25 → 67 % | 25 → 42 % | 75 → 83 % |
| Extracción a JSON | 75 → 50 % | 50 → 75 % | 50 → 50 % | 100 → 100 % |
| Conceptos de SO | 100 → 100 % | 75 → 75 % | 75 → 100 % | 100 → 100 % |
| Clasificación | 100 → 33 % | 100 → 100 % | 100 → 100 % | 100 → 100 % |
| **Total** | **60 → 57 %** | **50 → 78 %** | **50 → 68 %** | **95 → 97 %** |
| Latencia mediana | 0,04 → 0,68 s | 0,08 → 0,68 s | 0,06 → 1,02 s | 0,54 → 0,86 s |

![Acierto con cada instrucción](../results/DavidArango_ampliacion/figuras/raz.png)

- **El 0 % en aritmética de los modelos locales se debía en buena parte a la instrucción.** A gemma3:4b y llama3.1:8b les
  ayudó razonar; a llama3.2:3b, en total, no.
- **Se mantiene la recomendación del informe, con menos distancia:** Gemini acierta más en aritmética, código y JSON. En
  clasificación basta un modelo local.
- **Razonar cuesta:** mil tareas en Gemini pasan de 0,05 a 0,38 USD a precio de lista.
- **Calificación.** El calificador del informe rechaza respuestas correctas con otro formato, como «12.» o «1.048.576».
  La tabla usa uno más flexible, igual para todos; con la instrucción directa los dos dan el mismo resultado.
  `razonar.csv` guarda ambos y las respuestas completas.
- Son 4 tareas por tipo: un fallo repetido mueve 25 puntos.

## 7. Limitaciones

- Una sola corrida, en un equipo de escritorio con otros programas abiertos. HWiNFO64 también estuvo activo desde
  el punto 5.
- La energía incluye el consumo base de la CPU (unos 31 W en reposo) y de la GPU, pero no el resto del equipo ni las pérdidas de
  la fuente.
- Las fases cortas tienen pocas muestras: 6 en FP16 y 7 en gemma3:4b con GPU.
- También es WSL2: la firma del módulo, Secure Boot, `/dev/nvidia*` y Btrfs siguen pendientes en Fedora.

## Reproducir

Ampliación, con Ollama activo y `strace` instalado. Para Gemini hace falta la clave en `.env`:

```bash
.venv/bin/python scripts/08_ampliacion.py ioctl copias capas razonar --nube gemini-3.5-flash-lite --out results/<carpeta>
```

Energía, con HWiNFO64 registrando en Windows mientras corren las mediciones:

```bash
.venv/bin/python scripts/energia_hwinfo.py filtrar Registro.CSV results/DavidArango_energia/hwinfo.csv
```

```bash
.venv/bin/python scripts/energia_hwinfo.py calcular results/DavidArango_energia/hwinfo.csv results/DavidArango_energia/cpu results/DavidArango_energia/gpu results/DavidArango_20261211-232431
```
