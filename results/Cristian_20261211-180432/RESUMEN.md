# Resumen de la corrida `Cristian_20261211-180432`

Generado por `scripts/analizar.py` a partir de los datos crudos de esta carpeta.

## Punto 1 · La GPU y sus características

| Dato                             | Valor                                                 |
|:---------------------------------|:------------------------------------------------------|
| Equipo                           | Cristian                                              |
| SO / kernel                      | Ubuntu 24.04.5 LTS / 6.6.87.2-microsoft-standard-WSL2 |
| WSL2                             | True                                                  |
| CPU                              | Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz             |
| GPU                              | NVIDIA GeForce GTX 1650 Ti                            |
| Driver                           | 592.82                                                |
| CUDA (driver / runtime)          | 13.1 / 13.2                                           |
| VRAM total (MiB)                 | 4096                                                  |
| Capacidad de cómputo             | 7.5                                                   |
| Multiprocesadores (SM)           | 16                                                    |
| Reloj SM máximo (MHz)            | 2100                                                  |
| Límite de potencia (W)           | 50.0                                                  |
| PCIe actual                      | Gen3 x8                                               |
| Reposo (10.0 s): estado P        | P8 (vistos: P0, P8)                                   |
| Reposo: potencia mediana (W)     | 5.57                                                  |
| Reposo: reloj SM mediano (MHz)   | 300.0                                                 |
| Reposo: temperatura mediana (°C) | 57.0                                                  |
| Reposo: VRAM usada (MiB)         | 694.0                                                 |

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
| Archivos de dispositivo  | crw-rw-rw- 1 root root 10, 125 Dec 11 10:33 /dev/dxg                                                                                  |

### Capas: llamadas al sistema de un programa que usa la GPU (strace)

```
== Bibliotecas del driver de usuario que carga el programa con GPU ==
/usr/lib/wsl/lib/libcuda.so.1
/usr/lib/wsl/lib/libdxcore.so
/usr/lib/wsl/drivers/nvhm.inf_amd64_f0c4c3905d48bee7/libcuda.so.1.1
/usr/lib/wsl/lib/libnvidia-ml.so.1
== Archivos de dispositivo que abre ==
programa con GPU: /dev/dxg 
programa sin GPU: ninguno
== Llamadas ioctl a esos archivos ==
programa con GPU: 470
programa sin GPU: 0
```

## Punto 3 · Acceso a CUDA y VRAM

| Dato                                        | Valor                           |
|:--------------------------------------------|:--------------------------------|
| GPU                                         | NVIDIA GeForce GTX 1650 Ti      |
| VRAM total según CUDA (MiB)                 | 4095                            |
| VRAM libre según CUDA (MiB)                 | 3290                            |
| VRAM usada antes (MiB)                      | 694                             |
| con el contexto CUDA (MiB)                  | 749                             |
| costo del contexto CUDA (MiB)               | 55                              |
| GiB pedidos                                 | 2.0                             |
| tiempo de reservar y escribir (s)           | 0.1067                          |
| VRAM usada con la reserva (MiB)             | 2805                            |
| incremento por la reserva (MiB)             | 2056                            |
| VRAM usada tras liberar (MiB)               | 757                             |
| ¿El driver lista el proceso con la reserva? | sí, sin dato de MiB por proceso |

![VRAM](figuras/p3_vram.png)

## Punto 4 · La misma multiplicación en CPU, GPU y Tensor Cores

CPU con 4 hilos · GPU NVIDIA GeForce GTX 1650 Ti (CC 7.5) · TF32 soportado: no · 10 repeticiones tras 3 de calentamiento.

| caso           |    n |   t_mediana_ms |   t_q1_ms |   t_q3_ms |   gflops |   veces_vs_cpu |   veces_vs_gpu_fp32 |   sm_mhz_media |   Mciclos_sm_por_op |   gpu_w_media |   J_gpu_por_op |   gpu_temp_max |   cpu_util_media |   cpu_mhz_media |   cpu_temp_max |
|:---------------|-----:|---------------:|----------:|----------:|---------:|---------------:|--------------------:|---------------:|--------------------:|--------------:|---------------:|---------------:|-----------------:|----------------:|---------------:|
| cpu-fp32       | 1024 |           9.62 |      9.47 |      9.75 |   223.30 |           1.00 |              nan    |         300.00 |              nan    |          5.33 |         nan    |          56.00 |            35.80 |         2496.00 |            nan |
| gpu-fp32       | 1024 |           1.44 |      1.44 |      1.46 |  1488.10 |           6.67 |              nan    |        1350.00 |              nan    |         12.53 |         nan    |          57.00 |            10.00 |         2496.00 |            nan |
| gpu-fp32+copia | 1024 |           3.70 |      3.65 |      3.74 |   580.30 |           2.60 |              nan    |        1545.00 |              nan    |         19.07 |         nan    |          57.00 |            12.70 |         2496.00 |            nan |
| gpu-fp16       | 1024 |           7.38 |      6.97 |      7.41 |   291.20 |           1.30 |                0.20 |        1350.00 |              nan    |         20.57 |         nan    |          57.00 |            13.80 |         2496.00 |            nan |
| cpu-fp32       | 2048 |          65.80 |     64.58 |     70.50 |   261.10 |           1.00 |              nan    |        1545.00 |              nan    |         17.40 |         nan    |          58.00 |            51.05 |         2496.00 |            nan |
| gpu-fp32       | 2048 |           9.56 |      9.52 |      9.64 |  1797.50 |           6.88 |              nan    |        1545.00 |              nan    |         24.50 |         nan    |          58.00 |            16.00 |         2496.00 |            nan |
| gpu-fp32+copia | 2048 |          16.30 |     16.22 |     16.42 |  1054.20 |           4.04 |              nan    |        1897.50 |              nan    |         35.42 |         nan    |          60.00 |            12.25 |         2496.00 |            nan |
| gpu-fp16       | 2048 |          41.12 |     41.08 |     41.28 |   417.80 |           1.60 |                0.23 |        1902.00 |               78.22 |         32.16 |           1.32 |          60.00 |            14.34 |         2496.00 |            nan |
| cpu-fp32       | 4096 |         522.58 |    516.68 |    537.83 |   263.00 |           1.00 |              nan    |         884.14 |              nan    |         11.94 |         nan    |          60.00 |            51.39 |         2496.00 |            nan |
| gpu-fp32       | 4096 |          77.13 |     77.02 |     77.40 |  1782.00 |           6.78 |              nan    |        1482.27 |              114.32 |         44.37 |           3.42 |          65.00 |            12.67 |         2496.00 |            nan |
| gpu-fp32+copia | 4096 |         126.07 |    125.42 |    126.83 |  1090.20 |           4.15 |              nan    |        1636.88 |              206.37 |         38.93 |           4.91 |          65.00 |            12.70 |         2496.00 |            nan |
| gpu-fp16       | 4096 |         329.24 |    329.21 |    329.28 |   417.40 |           1.59 |                0.23 |        1890.00 |              622.26 |         34.38 |          11.32 |          64.00 |            13.19 |         2496.00 |            nan |
| cpu-fp32       | 8192 |        4676.09 |   4598.20 |   4752.19 |   235.10 |           1.00 |              nan    |         329.29 |              nan    |          6.06 |         nan    |          63.00 |            51.75 |         2496.00 |            nan |
| gpu-fp32       | 8192 |         620.56 |    619.49 |    621.68 |  1771.80 |           7.54 |              nan    |        1495.00 |              927.74 |         48.93 |          30.36 |          67.00 |            13.06 |         2496.00 |            nan |
| gpu-fp32+copia | 8192 |         849.58 |    846.74 |    881.96 |  1294.20 |           5.50 |              nan    |        1588.54 |             1349.60 |         42.72 |          36.29 |          70.00 |            13.88 |         2496.00 |            nan |
| gpu-fp16       | 8192 |        2629.99 |   2627.82 |   2631.26 |   418.10 |           1.78 |                0.24 |        1890.00 |             4970.68 |         35.35 |          92.97 |          67.00 |            13.71 |         2496.00 |            nan |

![tiempos](figuras/p4_matmul_tiempo.png)

Error relativo máximo frente a FP64 en CPU (N=1024): gpu-fp32 1.3e-06, gpu-fp16 4.9e-04

![telemetría](figuras/p4_telemetria.png)

### Por qué el driver limita el reloj de la GPU (% de muestras de cada fase)

Bits de `nvmlDeviceGetCurrentClocksEventReasons`: 0x1 GPU inactiva, 0x4 límite de potencia por software, 0x8 freno por hardware, 0x20/0x40 térmico, 0x80 freno de potencia por hardware. Fases con al menos 3 muestras.

| fase                |   muestras |   gpu_util_mediana |   sm_mhz_mediana |   gpu_w_mediana |   gpu_temp_max |   pct_inactiva |   pct_lim_potencia_sw |
|:--------------------|-----------:|-------------------:|-----------------:|----------------:|---------------:|---------------:|----------------------:|
| cpu-fp32-2048       |          8 |              11.00 |          1545.00 |           17.37 |             58 |           0.00 |                  0.00 |
| gpu-fp16-2048       |          5 |               7.00 |          1905.00 |           33.96 |             60 |           0.00 |                 20.00 |
| cpu-fp32-4096       |         70 |               0.00 |           345.00 |            8.57 |             60 |          54.29 |                  0.00 |
| gpu-fp32-4096       |         11 |              13.00 |          1515.00 |           49.20 |             65 |          18.18 |                 81.82 |
| gpu-fp16-4096       |         43 |             100.00 |          1890.00 |           34.82 |             64 |         100.00 |                  0.00 |
| gpu-fp32+copia-4096 |         16 |              72.00 |          1650.00 |           37.75 |             65 |           0.00 |                100.00 |
| cpu-fp32-8192       |        594 |               0.00 |           300.00 |            5.50 |             63 |         100.00 |                  0.00 |
| gpu-fp32-8192       |         81 |             100.00 |          1500.00 |           49.63 |             67 |           1.23 |                 98.77 |
| gpu-fp16-8192       |        341 |             100.00 |          1890.00 |           35.40 |             67 |         100.00 |                  0.00 |
| gpu-fp32+copia-8192 |        113 |              86.00 |          1485.00 |           49.02 |             70 |          13.27 |                 86.73 |

_Contradicción en los datos: NVML marcó «GPU inactiva» en más de la mitad de las muestras de gpu-fp16-4096, gpu-fp16-8192 aunque la utilización mediana superó el 50 %. En esas fases el bit 0x1 no se usa para explicar el reloj._

## Punto 5 · Modelo de IA local con Ollama: GPU contra CPU

`pct_gpu` y `en_vram_mib` son lo que reporta `ollama ps` (parte del modelo en la VRAM).

| modelo      | modo   |   tokens_s |   tokens_s_q1 |   tokens_s_q3 |   tokens_s_prompt |   primer_token_s |   carga_s |   modelo_mib |   en_vram_mib |   pct_gpu |   sm_mhz |   gpu_w |   j_token_gpu |   gpu_temp_max |   cpu_util |   cpu_mhz |   cpu_temp_max |   n |
|:------------|:-------|-----------:|--------------:|--------------:|------------------:|-----------------:|----------:|-------------:|--------------:|----------:|---------:|--------:|--------------:|---------------:|-----------:|----------:|---------------:|----:|
| llama3.2:3b | gpu    |      45.13 |         44.70 |         45.58 |            253.84 |             0.30 |      4.02 |         2799 |          2238 |     80.00 |  1852.97 |   46.84 |          1.06 |          76.00 |      29.31 |   2496.00 |            nan |   9 |
| llama3.2:3b | cpu    |      11.67 |         11.54 |         11.77 |             53.64 |             1.37 |      3.07 |         2448 |             0 |      0.00 |   300.00 |    4.18 |          0.38 |          67.00 |      51.48 |   2496.00 |            nan |   9 |
| gemma3:4b   | gpu    |      13.55 |         13.49 |         13.59 |             66.34 |             0.72 |     11.92 |         2802 |          1530 |     54.60 |   748.45 |   18.85 |          1.44 |          67.00 |      39.46 |   2496.00 |            nan |   9 |
| gemma3:4b   | cpu    |       9.34 |          9.33 |          9.39 |             29.33 |             1.71 |     10.37 |         2754 |             0 |      0.00 |   309.52 |    5.43 |          0.61 |          63.00 |      51.66 |   2496.00 |            nan |   9 |

| modelo      |   veces_gpu_vs_cpu |
|:------------|-------------------:|
| llama3.2:3b |               3.87 |
| gemma3:4b   |               1.45 |

![tokens/s](figuras/p5_tokens.png)

![telemetría](figuras/p5_telemetria.png)

## Punto 6 · Modelos en un subvolumen Btrfs

```
Carpeta de modelos: /home/cristian/.ollama/models
Sistema de archivos: ext4
No es Btrfs: el punto 6 aplica en el equipo con Fedora.
```

## Punto 7 · Recomendaciones del profesor: local contra nube por tipo de tarea

| proveedor                    |   acierto_pct |   latencia_mediana_s |   tokens_salida_medianos |   usd_por_tarea |   gpu_j_por_tarea |   n |   cop_por_tarea |
|:-----------------------------|--------------:|---------------------:|-------------------------:|----------------:|------------------:|----:|----------------:|
| ollama:llama3.2:3b           |         60    |                0.336 |                      3.5 |        0        |             15.96 |  60 |        0.004713 |
| ollama:gemma3:4b             |         50    |                1.026 |                      4.5 |        0        |             36.27 |  60 |        0.01071  |
| gemini:gemini-3.5-flash-lite |         96.67 |                0.523 |                      2.5 |        5.23e-05 |            nan    |  60 |        0.1847   |

### Tarifa de equilibrio

Tarifa de energía a la que la GPU local costaría lo mismo por tarea que la nube a precio de lista: USD por tarea ÷ (J por tarea ÷ 3,6·10⁶). Cuenta solo la energía de la GPU, no la de la CPU.

| local              | nube                         |   kwh_por_1000_tareas |   usd_por_1000_tareas_nube |   equilibrio_usd_kwh |
|:-------------------|:-----------------------------|----------------------:|---------------------------:|---------------------:|
| ollama:llama3.2:3b | gemini:gemini-3.5-flash-lite |               0.00443 |                     0.0523 |                11.8  |
| ollama:gemma3:4b   | gemini:gemini-3.5-flash-lite |               0.0101  |                     0.0523 |                 5.19 |

### % de acierto por tipo de tarea

| categoria       |   ollama:llama3.2:3b |   ollama:gemma3:4b |   gemini:gemini-3.5-flash-lite |
|:----------------|---------------------:|-------------------:|-------------------------------:|
| aritmetica      |                    0 |                  0 |                            100 |
| clasificacion   |                  100 |                100 |                            100 |
| codigo_salida   |                   25 |                 25 |                             83 |
| conceptos_so    |                  100 |                 75 |                            100 |
| extraccion_json |                   75 |                 50 |                            100 |

![acierto](figuras/p7_acierto.png)
