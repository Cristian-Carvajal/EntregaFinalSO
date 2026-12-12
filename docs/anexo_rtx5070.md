# Anexo: mediciones en un tercer equipo (RTX 5070)

Este anexo agrega al [informe](informe.md) las mediciones de un PC de escritorio con una RTX 5070. No cambia
la propuesta ni los resultados del informe. Usa los mismos scripts y las mismas versiones de PyTorch (2.15.0)
y Ollama (0.40.22).

Aporta tres cosas que el equipo con la GTX 1650 Ti no puede medir:

1. los **Tensor Cores** (TF32 y FP16 acelerado) del punto 4;
2. los modelos del punto 5 **completos en la VRAM**, más uno de 8B;
3. la **potencia y la temperatura de la CPU**, registradas desde Windows con HWiNFO64.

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
[mediciones de energía](../results/DavidArango_energia/) y
[comparación entre equipos](../results/comparacion/COMPARACION.md).

## 2. Puntos 1 a 3: GPU, driver y VRAM

- **Driver.** Se repite lo visto en el informe: el programa con GPU carga `libcuda.so.1`, abre `/dev/dxg` y hace
  528 llamadas `ioctl`; sin GPU hace 0. El número cambia un poco entre ejecuciones (533 en una prueba previa).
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
- **Las copias pesan más cuanto más rápida es la GPU.** La ventaja sobre la CPU baja de 47× a 9,4×: cerca del
  80 % del tiempo se va en mover datos.

## 4. Punto 5: modelos completos en la VRAM

| Modelo | GTX 1650 Ti, GPU | RTX 5070, GPU | RTX 5070, CPU | GPU frente a CPU (RTX 5070) | Capas en la RTX 5070 |
|---|---:|---:|---:|---:|---:|
| llama3.2:3b | 45,1 | 211,8 | 17,4 | 12,2× | 29 de 29 |
| gemma3:4b | 13,6 | 157,1 | 14,1 | 11,1× | 35 de 35 |
| llama3.1:8b | — | 111,4 | 8,1 | 13,7× | 33 de 33 |

Valores en tokens/s (mediana de 9). En el portátil, gemma3:4b ganaba 1,5× con 14 de 35 capas en la GPU; aquí, con
todas, gana 11,1×. Es coherente con la conclusión 4 del informe (decide la VRAM), pero no la aísla: entre los dos
equipos también cambian la GPU, la CPU y la potencia. Las capas salen del registro de Ollama
([ollama_capas.txt](../results/DavidArango_20261211-232431/ollama_capas.txt)).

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

## 6. Punto 7: ¿acierta más un modelo más grande?

| Acierto por tipo de tarea | llama3.2:3b | gemma3:4b | llama3.1:8b |
|---|---:|---:|---:|
| Clasificación | 100 % | 100 % | 100 % |
| Conceptos de SO | 100 % | 75 % | 75 % |
| Extracción a JSON | 75 % | 50 % | 50 % |
| Salida de código | 25 % | 25 % | 25 % |
| Aritmética | 0 % | 0 % | 0 % |
| **Total** | **60 %** | **50 %** | **50 %** |
| Latencia mediana | 0,04 s | 0,08 s | 0,06 s |

- Los dos modelos del informe repiten aquí sus porcentajes. **La GPU cambia la velocidad, no el acierto.**
- **El modelo de 8B no acertó más que el de 3B** en estas 20 tareas, y sigue en 0 % en aritmética. Para esas
  tareas se mantiene la recomendación del informe: usar la nube. Gemini no se volvió a medir.
- Son 4 tareas por tipo: un solo fallo mueve 25 puntos. No alcanza para ordenar los modelos en general.

## 7. Limitaciones

- Una sola corrida, en un equipo de escritorio con otros programas abiertos. HWiNFO64 también estuvo activo desde
  el punto 5.
- La energía incluye el consumo base de la CPU (unos 31 W) y de la GPU, pero no el resto del equipo ni las pérdidas de
  la fuente.
- Las fases cortas tienen pocas muestras: 6 en FP16 y 7 en gemma3:4b con GPU.
- También es WSL2: la firma del módulo, Secure Boot, `/dev/nvidia*` y Btrfs siguen pendientes en Fedora.

## Reproducir la parte de energía

Con HWiNFO64 registrando en Windows mientras corren las mediciones:

```bash
.venv/bin/python scripts/energia_hwinfo.py filtrar Registro.CSV results/DavidArango_energia/hwinfo.csv
```

```bash
.venv/bin/python scripts/energia_hwinfo.py calcular results/DavidArango_energia/hwinfo.csv results/DavidArango_energia/cpu results/DavidArango_energia/gpu results/DavidArango_20261211-232431
```
