# Resumen de la corrida `DavidArango_20261211-232431`

Generado por `scripts/analizar.py` a partir de los datos crudos de esta carpeta.

## Punto 1 · La GPU y sus características

| Dato                             | Valor                                                  |
|:---------------------------------|:-------------------------------------------------------|
| Equipo                           | DavidArango                                            |
| SO / kernel                      | Ubuntu 26.04.1 LTS / 6.18.58.1-microsoft-standard-WSL2 |
| WSL2                             | True                                                   |
| CPU                              | AMD Ryzen 5 5600X 6-Core Processor                     |
| GPU                              | NVIDIA GeForce RTX 5070                                |
| Driver                           | 621.40                                                 |
| CUDA (driver / runtime)          | 13.5 / 13.2                                            |
| VRAM total (MiB)                 | 12227                                                  |
| Capacidad de cómputo             | 12.0                                                   |
| Multiprocesadores (SM)           | 48                                                     |
| Reloj SM máximo (MHz)            | 3090                                                   |
| Límite de potencia (W)           | 250.0                                                  |
| PCIe actual                      | Gen4 x16                                               |
| Reposo (10.0 s): estado P        | P0 (vistos: P0, P3, P5)                                |
| Reposo: potencia mediana (W)     | 24.54                                                  |
| Reposo: reloj SM mediano (MHz)   | 1529.5                                                 |
| Reposo: temperatura mediana (°C) | 42.5                                                   |
| Reposo: VRAM usada (MiB)         | 2137.0                                                 |

## Punto 2 · El driver

| Dato                     | Valor                                                                                                                                 |
|:-------------------------|:--------------------------------------------------------------------------------------------------------------------------------------|
| WSL2                     | WSL2: sí (GPU paravirtualizada por Windows, /dev/dxg)                                                                                 |
| Módulos cargados (lsmod) | ningún módulo nvidia/nouveau cargado                                                                                                  |
| Versión del módulo       | modinfo: ERROR: Module nvidia not found.                                                                                              |
| Licencia del módulo      | modinfo: ERROR: Module nvidia not found.                                                                                              |
| Firma del módulo         | —                                                                                                                                     |
| Secure Boot              | mokutil no disponible                                                                                                                 |
| Paquetes (rpm)           | —                                                                                                                                     |
| Driver de usuario        | libnvidia-ml.so.1 (libc6,x86-64) => /usr/lib/wsl/lib/libnvidia-ml.so.1 · libcuda.so.1 (libc6,x86-64) => /usr/lib/wsl/lib/libcuda.so.1 |
| Archivos de dispositivo  | crw-rw-rw- 1 root root 10, 258 Dec 11 23:15 /dev/dxg                                                                                  |

### Capas: llamadas al sistema de un programa que usa la GPU (strace)

```
== Bibliotecas del driver de usuario que carga el programa con GPU ==
/usr/lib/wsl/lib/libcuda.so.1
/usr/lib/wsl/lib/libdxcore.so
/usr/lib/wsl/drivers/nv_dispi.inf_amd64_a627cd0923d8a1e4/libcuda.so.1.1
/usr/lib/wsl/lib/libnvidia-ml.so.1
== Archivos de dispositivo que abre ==
programa con GPU: /dev/dxg 
programa sin GPU: ninguno
== Llamadas ioctl a esos archivos ==
programa con GPU: 528
programa sin GPU: 0
```

## Punto 3 · Acceso a CUDA y VRAM

| Dato                                        | Valor                           |
|:--------------------------------------------|:--------------------------------|
| GPU                                         | NVIDIA GeForce RTX 5070         |
| VRAM total según CUDA (MiB)                 | 12199                           |
| VRAM libre según CUDA (MiB)                 | 11017                           |
| VRAM usada antes (MiB)                      | 2050                            |
| con el contexto CUDA (MiB)                  | 2202                            |
| costo del contexto CUDA (MiB)               | 152                             |
| GiB pedidos                                 | 2.0                             |
| tiempo de reservar y escribir (s)           | 0.041                           |
| VRAM usada con la reserva (MiB)             | 4294                            |
| incremento por la reserva (MiB)             | 2092                            |
| VRAM usada tras liberar (MiB)               | 2223                            |
| ¿El driver lista el proceso con la reserva? | sí, sin dato de MiB por proceso |

![VRAM](figuras/p3_vram.png)

## Punto 4 · La misma multiplicación en CPU, GPU y Tensor Cores

CPU con 6 hilos · GPU NVIDIA GeForce RTX 5070 (CC 12.0) · TF32 soportado: sí · 10 repeticiones tras 3 de calentamiento.

| caso           |    n |   t_mediana_ms |   t_q1_ms |   t_q3_ms |   gflops |   veces_vs_cpu |   veces_vs_gpu_fp32 |   sm_mhz_media |   Mciclos_sm_por_op |   gpu_w_media |   J_gpu_por_op |   gpu_temp_max |   cpu_util_media |   cpu_mhz_media |   cpu_temp_max |
|:---------------|-----:|---------------:|----------:|----------:|---------:|---------------:|--------------------:|---------------:|--------------------:|--------------:|---------------:|---------------:|-----------------:|----------------:|---------------:|
| cpu-fp32       | 1024 |           5.48 |      5.27 |      5.63 |   391.70 |           1.00 |              nan    |         277.00 |              nan    |          8.98 |         nan    |          42.00 |            37.70 |         3693.10 |            nan |
| gpu-fp32       | 1024 |           0.17 |      0.17 |      0.18 | 12583.90 |          32.06 |              nan    |        1477.00 |              nan    |         13.53 |         nan    |          42.00 |             8.32 |         3693.10 |            nan |
| gpu-fp32+copia | 1024 |           1.24 |      1.20 |      1.27 |  1725.90 |           4.41 |              nan    |         nan    |              nan    |        nan    |         nan    |         nan    |           nan    |          nan    |            nan |
| gpu-tf32       | 1024 |           0.14 |      0.13 |      0.14 | 15652.70 |          40.02 |                1.25 |         nan    |              nan    |        nan    |         nan    |         nan    |           nan    |          nan    |            nan |
| gpu-fp16       | 1024 |           0.08 |      0.08 |      0.08 | 26989.10 |          68.54 |                2.14 |        2518.50 |                0.20 |         24.18 |           0.00 |          43.00 |             9.25 |         3693.10 |            nan |
| cpu-fp32       | 2048 |          33.22 |     26.30 |     42.43 |   517.20 |           1.00 |              nan    |        2530.75 |              nan    |         32.18 |         nan    |          43.00 |            43.33 |         3693.10 |            nan |
| gpu-fp32       | 2048 |           0.80 |      0.79 |      0.80 | 21514.30 |          41.57 |              nan    |         nan    |              nan    |        nan    |         nan    |         nan    |           nan    |          nan    |            nan |
| gpu-fp32+copia | 2048 |           4.99 |      4.88 |      5.24 |  3445.10 |           6.66 |              nan    |        2535.00 |              nan    |         34.59 |         nan    |          43.00 |            12.60 |         3693.10 |            nan |
| gpu-tf32       | 2048 |           0.64 |      0.64 |      0.65 | 26913.40 |          52.07 |                1.25 |         nan    |              nan    |        nan    |         nan    |         nan    |           nan    |          nan    |            nan |
| gpu-fp16       | 2048 |           0.34 |      0.33 |      0.34 | 51270.30 |          99.16 |                2.39 |         nan    |              nan    |        nan    |         nan    |         nan    |           nan    |          nan    |            nan |
| cpu-fp32       | 4096 |         282.55 |    268.06 |    291.36 |   486.40 |           1.00 |              nan    |        2518.86 |              nan    |         32.38 |         nan    |          44.00 |            47.52 |         3693.10 |            nan |
| gpu-fp32       | 4096 |           5.84 |      5.83 |      5.89 | 23522.30 |          48.36 |              nan    |        2520.00 |              nan    |         32.11 |         nan    |          43.00 |             8.30 |         3693.10 |            nan |
| gpu-fp32+copia | 4096 |          53.75 |     53.40 |     54.07 |  2557.00 |           5.26 |              nan    |        2352.57 |              126.45 |         67.48 |           3.63 |          45.00 |             8.33 |         3693.10 |            nan |
| gpu-tf32       | 4096 |           4.31 |      4.30 |      4.31 | 31911.10 |          65.60 |                1.36 |        2100.00 |              nan    |         50.91 |         nan    |          43.00 |             8.50 |         3693.10 |            nan |
| gpu-fp16       | 4096 |           2.14 |      2.13 |      2.14 | 64344.50 |         132.28 |                2.74 |         nan    |              nan    |        nan    |         nan    |         nan    |           nan    |          nan    |            nan |
| cpu-fp32       | 8192 |        2230.41 |   2196.54 |   2249.70 |   493.00 |           1.00 |              nan    |         371.19 |              nan    |         11.79 |         nan    |          43.00 |            49.26 |         3693.10 |            nan |
| gpu-fp32       | 8192 |          47.44 |     46.87 |     47.68 | 23175.20 |          47.01 |              nan    |        1690.00 |               80.18 |         68.22 |           3.24 |          42.00 |             8.87 |         3693.10 |            nan |
| gpu-fp32+copia | 8192 |         237.26 |    236.00 |    240.06 |  4634.30 |           9.40 |              nan    |        2693.39 |              639.02 |         81.86 |          19.42 |          48.00 |             8.76 |         3693.10 |            nan |
| gpu-tf32       | 8192 |          33.60 |     33.46 |     33.82 | 32726.90 |          66.39 |                1.41 |        2806.50 |              nan    |         93.14 |         nan    |          50.00 |             9.12 |         3693.10 |            nan |
| gpu-fp16       | 8192 |          16.64 |     16.57 |     16.77 | 66094.50 |         134.08 |                2.85 |        2808.50 |              nan    |         83.26 |         nan    |          45.00 |             9.15 |         3693.10 |            nan |

![tiempos](figuras/p4_matmul_tiempo.png)

Error relativo máximo frente a FP64 en CPU (N=1024): gpu-fp32 5.3e-07, gpu-tf32 2.9e-04, gpu-fp16 4.9e-04

![telemetría](figuras/p4_telemetria.png)

### Por qué el driver limita el reloj de la GPU (% de muestras de cada fase)

Bits de `nvmlDeviceGetCurrentClocksEventReasons`: 0x1 GPU inactiva, 0x4 límite de potencia por software, 0x8 freno por hardware, 0x20/0x40 térmico, 0x80 freno de potencia por hardware. Fases con al menos 3 muestras.

| fase                |   muestras |   gpu_util_mediana |   sm_mhz_mediana |   gpu_w_mediana |   gpu_temp_max |   pct_lim_potencia_sw |
|:--------------------|-----------:|-------------------:|-----------------:|----------------:|---------------:|----------------------:|
| gpu-fp32-1024       |          4 |               3.50 |          1477.00 |           13.50 |             42 |                  0.00 |
| gpu-fp16-1024       |          6 |               0.00 |          2520.00 |           24.20 |             43 |                  0.00 |
| cpu-fp32-2048       |          4 |               2.50 |          2534.50 |           32.25 |             43 |                  0.00 |
| cpu-fp32-4096       |         37 |               0.00 |          2520.00 |           31.11 |             44 |                  0.00 |
| gpu-fp32+copia-4096 |          7 |              25.00 |          2347.00 |           69.10 |             45 |                  0.00 |
| cpu-fp32-8192       |        290 |               1.00 |           307.00 |            9.15 |             43 |                  7.93 |
| gpu-fp32-8192       |          6 |              96.00 |          1680.00 |           67.70 |             42 |                 33.33 |
| gpu-tf32-8192       |          4 |              61.50 |          2812.00 |           90.61 |             50 |                  0.00 |
| gpu-fp32+copia-8192 |         31 |              36.00 |          2700.00 |           85.07 |             48 |                  0.00 |

## Punto 5 · Modelo de IA local con Ollama: GPU contra CPU

`pct_gpu` y `en_vram_mib` son lo que reporta `ollama ps` (parte del modelo en la VRAM).

| modelo      | modo   |   tokens_s |   tokens_s_q1 |   tokens_s_q3 |   tokens_s_prompt |   primer_token_s |   carga_s |   modelo_mib |   en_vram_mib |   pct_gpu |   sm_mhz |   gpu_w |   j_token_gpu |   gpu_temp_max |   cpu_util |   cpu_mhz |   cpu_temp_max |   n |
|:------------|:-------|-----------:|--------------:|--------------:|------------------:|-----------------:|----------:|-------------:|--------------:|----------:|---------:|--------:|--------------:|---------------:|-----------:|----------:|---------------:|----:|
| llama3.2:3b | gpu    |     211.82 |        211.13 |        214.04 |           5837.94 |             0.02 |      3.10 |         2442 |          2442 |    100.00 |  2775.00 |  168.77 |          0.67 |          59.00 |      11.02 |   3693.10 |            nan |   9 |
| llama3.2:3b | cpu    |      17.38 |         17.11 |         17.58 |            119.14 |             0.63 |      4.07 |         2448 |             0 |      0.00 |   641.76 |   14.17 |          0.82 |          47.00 |      50.77 |   3693.10 |            nan |   9 |
| gemma3:4b   | gpu    |     157.15 |        156.73 |        157.48 |           1598.69 |             0.04 |      3.56 |         2748 |          2748 |    100.00 |  2775.78 |  157.10 |          0.87 |          58.00 |      10.00 |   3693.10 |            nan |   9 |
| gemma3:4b   | cpu    |      14.13 |         14.11 |         14.15 |             69.16 |             0.72 |      4.60 |         2754 |             0 |      0.00 |   481.16 |   10.58 |          0.77 |          46.00 |      50.71 |   3693.10 |            nan |   9 |
| llama3.1:8b | gpu    |     111.37 |        111.17 |        111.40 |           2749.53 |             0.03 |      3.88 |         5035 |          5035 |    100.00 |  2776.91 |  189.03 |          1.61 |          61.00 |       9.68 |   3693.10 |            nan |   9 |
| llama3.1:8b | cpu    |       8.14 |          8.04 |          8.16 |             39.32 |             1.54 |      8.08 |         5325 |             0 |      0.00 |   430.65 |    9.80 |          1.25 |          46.00 |      50.61 |   3693.10 |            nan |   9 |

| modelo      |   veces_gpu_vs_cpu |
|:------------|-------------------:|
| llama3.2:3b |              12.19 |
| gemma3:4b   |              11.12 |
| llama3.1:8b |              13.68 |

![tokens/s](figuras/p5_tokens.png)

![telemetría](figuras/p5_telemetria.png)

## Punto 6 · Modelos en un subvolumen Btrfs

```
Carpeta de modelos: /home/usuario/.ollama/models
Sistema de archivos: ext4
No es Btrfs: el punto 6 aplica en el equipo con Fedora.
```

## Punto 7 · Recomendaciones del profesor: local contra nube por tipo de tarea

| proveedor          |   acierto_pct |   latencia_mediana_s |   tokens_salida_medianos |   usd_por_tarea |   gpu_j_por_tarea |   n |   cop_por_tarea |
|:-------------------|--------------:|---------------------:|-------------------------:|----------------:|------------------:|----:|----------------:|
| ollama:llama3.2:3b |            60 |               0.035  |                      3   |               0 |             7.772 |  60 |        0.002294 |
| ollama:gemma3:4b   |            50 |               0.0795 |                      4.5 |               0 |            15.64  |  60 |        0.004617 |
| ollama:llama3.1:8b |            50 |               0.0565 |                      3   |               0 |            17.96  |  60 |        0.005302 |

### % de acierto por tipo de tarea

| categoria       |   ollama:llama3.2:3b |   ollama:gemma3:4b |   ollama:llama3.1:8b |
|:----------------|---------------------:|-------------------:|---------------------:|
| aritmetica      |                    0 |                  0 |                    0 |
| clasificacion   |                  100 |                100 |                  100 |
| codigo_salida   |                   25 |                 25 |                   25 |
| conceptos_so    |                  100 |                 75 |                   75 |
| extraccion_json |                   75 |                 50 |                   50 |

![acierto](figuras/p7_acierto.png)
