# Resumen de la corrida `Cristian_20261211-113443`

Generado por `scripts/analizar.py` a partir de los CSV de esta carpeta.

## E1 · Características de la GPU

| Dato                    | Valor                                                 |
|:------------------------|:------------------------------------------------------|
| Equipo                  | Cristian                                              |
| SO / kernel             | Ubuntu 24.04.5 LTS / 6.6.87.2-microsoft-standard-WSL2 |
| WSL2                    | True                                                  |
| CPU                     | Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz             |
| GPU                     | NVIDIA GeForce GTX 1650 Ti                            |
| Driver                  | 592.82                                                |
| CUDA (driver / runtime) | 13.1 / 13.2                                           |
| VRAM total (MiB)        | 4096                                                  |
| Capacidad de cómputo    | 7.5                                                   |
| Multiprocesadores (SM)  | 16                                                    |
| Reloj SM máx (MHz)      | 2100                                                  |
| Límite de potencia (W)  | 50.0                                                  |
| Estado P en reposo      | P8                                                    |
| PCIe actual             | Gen3 x8                                               |

## E2 · Reserva de VRAM

|   antes_mib |   contexto_cuda_mib |   overhead_contexto_mib |   maximo_pedido_mib |   nvml_pico_mib |   nvml_tras_liberar_mib | oom                |
|------------:|--------------------:|------------------------:|--------------------:|----------------:|------------------------:|:-------------------|
|         480 |                 536 |                      56 |               11008 |            3906 |                     514 | CUDA out of memory |

![reserva](figuras/e2_vram_reserva.png)

### Ancho de banda CPU↔GPU

| direccion   | memoria_host   |   tam_mib |   gbs_mediana |   gbs_q1 |   gbs_q3 |   n |
|:------------|:---------------|----------:|--------------:|---------:|---------:|----:|
| H2D         | paginable      |         1 |          1.28 |     1.20 |     1.30 |  10 |
| D2H         | paginable      |         1 |          1.03 |     1.02 |     1.04 |  10 |
| H2D         | fijada         |         1 |          1.45 |     1.44 |     1.45 |  10 |
| D2H         | fijada         |         1 |          1.49 |     1.48 |     1.50 |  10 |
| H2D         | paginable      |        16 |          1.55 |     1.53 |     1.56 |  10 |
| D2H         | paginable      |        16 |          1.56 |     1.55 |     1.57 |  10 |
| H2D         | fijada         |        16 |          5.89 |     5.85 |     5.94 |  10 |
| D2H         | fijada         |        16 |          5.97 |     5.91 |     6.01 |  10 |
| H2D         | paginable      |        64 |          6.01 |     5.69 |     6.11 |  10 |
| D2H         | paginable      |        64 |          6.37 |     6.32 |     6.38 |  10 |
| H2D         | fijada         |        64 |          6.32 |     6.24 |     6.40 |  10 |
| D2H         | fijada         |        64 |          6.39 |     6.39 |     6.41 |  10 |
| H2D         | paginable      |       256 |          5.93 |     5.86 |     6.01 |  10 |
| D2H         | paginable      |       256 |          6.37 |     6.24 |     6.41 |  10 |
| H2D         | fijada         |       256 |          6.39 |     6.31 |     6.46 |  10 |
| D2H         | fijada         |       256 |          6.45 |     6.40 |     6.54 |  10 |
| H2D         | paginable      |      1024 |          3.31 |     3.07 |     4.54 |  10 |
| D2H         | paginable      |      1024 |          4.07 |     3.54 |     4.85 |  10 |
| H2D         | fijada         |      1024 |          6.39 |     6.33 |     6.46 |  10 |
| D2H         | fijada         |      1024 |          6.51 |     6.47 |     6.55 |  10 |

![ancho de banda](figuras/e2_ancho_banda.png)

## E3 · Multiplicación de matrices CPU contra GPU

| caso           |    n |   t_mediana_ms |   t_q1_ms |   t_q3_ms |   gflops |   aceleracion_vs_cpu |   gpu_w_media |   j_gpu_por_op_est |   sm_mhz_media |   Mciclos_sm_por_op_est |   gpu_temp_max |   cpu_util_media |   cpu_energia_j |
|:---------------|-----:|---------------:|----------:|----------:|---------:|---------------------:|--------------:|-------------------:|---------------:|------------------------:|---------------:|-----------------:|----------------:|
| cpu-fp32       |  256 |           0.14 |      0.13 |      0.17 |   242.30 |                 1.00 |        nan    |             nan    |         nan    |                  nan    |         nan    |           nan    |             nan |
| gpu-fp16       |  256 |           0.18 |      0.18 |      0.18 |   188.50 |                 0.78 |        nan    |             nan    |         nan    |                  nan    |         nan    |           nan    |             nan |
| gpu-fp32       |  256 |           0.09 |      0.09 |      0.10 |   375.60 |                 1.56 |        nan    |             nan    |         nan    |                  nan    |         nan    |           nan    |             nan |
| gpu-fp32+copia |  256 |           0.40 |      0.39 |      0.40 |    84.30 |                 0.35 |         11.64 |             nan    |        1350.00 |                  nan    |          61.00 |            16.00 |             nan |
| cpu-fp32       |  512 |           1.11 |      1.08 |      1.16 |   241.80 |                 1.00 |        nan    |             nan    |         nan    |                  nan    |         nan    |           nan    |             nan |
| gpu-fp16       |  512 |           0.99 |      0.99 |      1.00 |   271.30 |                 1.12 |        nan    |             nan    |         nan    |                  nan    |         nan    |           nan    |             nan |
| gpu-fp32       |  512 |           0.23 |      0.23 |      0.23 |  1172.20 |                 4.85 |        nan    |             nan    |         nan    |                  nan    |         nan    |           nan    |             nan |
| gpu-fp32+copia |  512 |           1.19 |      1.14 |      1.21 |   226.30 |                 0.94 |        nan    |             nan    |         nan    |                  nan    |         nan    |           nan    |             nan |
| cpu-fp32       | 1024 |           9.65 |      9.10 |      9.72 |   222.50 |                 1.00 |         17.48 |             nan    |        1350.00 |                  nan    |          61.00 |            36.50 |             nan |
| gpu-fp16       | 1024 |           7.38 |      7.38 |      7.40 |   290.80 |                 1.31 |         16.49 |             nan    |        1350.00 |                  nan    |          61.00 |            13.80 |             nan |
| gpu-fp32       | 1024 |           1.48 |      1.47 |      1.48 |  1455.00 |                 6.54 |        nan    |             nan    |         nan    |                  nan    |         nan    |           nan    |             nan |
| gpu-fp32+copia | 1024 |           4.11 |      3.92 |      4.34 |   522.10 |                 2.35 |         22.80 |             nan    |        1350.00 |                  nan    |          61.00 |            11.20 |             nan |
| cpu-fp32       | 2048 |          65.45 |     63.49 |     67.00 |   262.50 |                 1.00 |         22.89 |             nan    |        1890.00 |                  nan    |          62.00 |            48.59 |             nan |
| gpu-fp16       | 2048 |          41.12 |     41.10 |     41.13 |   417.80 |                 1.59 |         35.75 |               1.47 |        1882.50 |                   77.41 |          66.00 |            13.10 |             nan |
| gpu-fp32       | 2048 |           9.46 |      8.58 |      9.73 |  1816.80 |                 6.92 |         29.60 |             nan    |        1500.00 |                  nan    |          66.00 |            12.70 |             nan |
| gpu-fp32+copia | 2048 |          16.27 |     16.19 |     16.41 |  1056.10 |                 4.02 |         35.09 |             nan    |        1890.00 |                  nan    |          64.00 |            12.85 |             nan |
| cpu-fp32       | 4096 |         534.05 |    525.79 |    540.49 |   257.40 |                 1.00 |         12.79 |             nan    |        1009.19 |                  nan    |          64.00 |            50.70 |             nan |
| gpu-fp16       | 4096 |         329.73 |    329.66 |    329.76 |   416.80 |                 1.62 |         35.37 |              11.66 |        1890.00 |                  623.20 |          67.00 |            12.91 |             nan |
| gpu-fp32       | 4096 |          76.53 |     76.43 |     76.91 |  1795.90 |                 6.98 |         40.05 |               3.07 |        1363.64 |                  104.36 |          68.00 |            12.89 |             nan |
| gpu-fp32+copia | 4096 |         126.37 |    125.20 |    127.99 |  1087.60 |                 4.23 |         39.26 |               4.96 |        1626.56 |                  205.55 |          68.00 |            12.70 |             nan |
| gpu-fp16       | 8192 |        2622.49 |   2621.22 |   2631.07 |   419.30 |               nan    |         36.20 |              94.93 |        1890.00 |                 4956.51 |          70.00 |            12.82 |             nan |
| gpu-fp32       | 8192 |         624.75 |    623.15 |    626.11 |  1759.90 |               nan    |         49.39 |              30.86 |        1485.19 |                  927.87 |          70.00 |            12.82 |             nan |
| gpu-fp32+copia | 8192 |         865.00 |    854.91 |    893.94 |  1271.10 |               nan    |         42.93 |              37.13 |        1572.48 |                 1360.20 |          73.00 |            12.89 |             nan |

![matmul](figuras/e3_matmul_gflops.png)

Error relativo máximo frente a FP64 (N=1024, referencia en CPU): `{'gpu-fp32': 1.334082280778494e-06, 'gpu-fp16': 0.0004903750494293506}`

![telemetría](figuras/e3_telemetria.png)

### Motivos de reducción del reloj de la GPU por fase (% de muestras)

Bits que devuelve NVML (`nvmlDeviceGetCurrentClocksEventReasons`): 0x1 GPU inactiva, 0x4 límite de potencia por software, 0x8 freno por hardware, 0x20/0x40 térmico, 0x80 freno de potencia por hardware. Fases con al menos 3 muestras.

| fase                |   muestras |   sm_mhz_mediana |   gpu_w_mediana |   gpu_util_mediana |   pct_inactiva |   pct_lim_potencia_sw |
|:--------------------|-----------:|-----------------:|----------------:|-------------------:|---------------:|----------------------:|
| cpu-fp32-2048       |          9 |          1890.00 |           22.96 |              21.00 |           0.00 |                  0.00 |
| gpu-fp16-2048       |          6 |          1890.00 |           34.14 |               3.00 |           0.00 |                 33.33 |
| cpu-fp32-4096       |         68 |          1350.00 |           16.66 |               0.00 |          45.59 |                  0.00 |
| gpu-fp32-4096       |         11 |          1500.00 |           49.08 |               0.00 |          27.27 |                 72.73 |
| gpu-fp16-4096       |         42 |          1890.00 |           35.59 |             100.00 |         100.00 |                  0.00 |
| gpu-fp32+copia-4096 |         16 |          1567.50 |           40.12 |              81.00 |           0.00 |                100.00 |
| gpu-fp32-8192       |         81 |          1485.00 |           49.71 |             100.00 |           0.00 |                100.00 |
| gpu-fp16-8192       |        342 |          1890.00 |           36.26 |             100.00 |         100.00 |                  0.00 |
| gpu-fp32+copia-8192 |        113 |          1470.00 |           48.55 |              85.00 |          10.62 |                 89.38 |

## E4a · Modelo de lenguaje local: GPU contra CPU

| modelo      | config   |   tok_s_gen |   tok_s_q1 |   tok_s_q3 |   tok_s_prompt |   ttft_s |   carga_s |   n |   modelo_mib |   vram_mib |   pct_gpu |   gpu_w |   j_token_gpu |   j_token_cpu |   temp_max |   cpu_util |
|:------------|:---------|------------:|-----------:|-----------:|---------------:|---------:|----------:|----:|-------------:|-----------:|----------:|--------:|--------------:|--------------:|-----------:|-----------:|
| llama3.2:3b | gpu      |       26.61 |      25.55 |      26.92 |         193.10 |     0.39 |     12.04 |   9 |         2763 |       2194 |     79.40 |   28.12 |          1.11 |           nan |      74.00 |      38.11 |
| llama3.2:3b | cpu      |        9.36 |       9.06 |       9.56 |          42.63 |     1.71 |      4.65 |   9 |         2979 |          0 |      0.00 |    4.34 |          0.50 |           nan |      68.00 |      51.02 |
| gemma3:4b   | gpu      |       10.42 |       9.99 |      10.63 |          57.12 |     0.90 |     13.28 |   9 |         2977 |       1464 |     49.20 |   18.06 |          1.78 |           nan |      69.00 |      38.81 |
| gemma3:4b   | cpu      |        7.91 |       7.28 |       8.37 |          25.39 |     2.01 |     17.48 |   9 |         3137 |          0 |      0.00 |    4.37 |          0.60 |           nan |      64.00 |      50.80 |

![llm](figuras/e4a_tokens_gpu_cpu.png)

## E4b · Descarga parcial de capas a la GPU

| modelo      | config      |   tok_s_gen |   tok_s_q1 |   tok_s_q3 |   tok_s_prompt |   ttft_s |   carga_s |   n |   modelo_mib |   vram_mib |   pct_gpu |   gpu_w |   j_token_gpu |   j_token_cpu |   temp_max |   cpu_util |
|:------------|:------------|------------:|-----------:|-----------:|---------------:|---------:|----------:|----:|-------------:|-----------:|----------:|--------:|--------------:|--------------:|-----------:|-----------:|
| llama3.2:3b | capas-0/29  |       10.13 |       9.96 |      10.20 |          57.10 |     1.32 |      6.61 |   3 |         2979 |          0 |      0.00 |    4.30 |          0.44 |           nan |      63.00 |      51.16 |
| llama3.2:3b | capas-4/29  |       10.17 |      10.04 |      10.20 |         110.14 |     0.67 |      3.80 |   3 |         2947 |        683 |     23.20 |   10.94 |          1.12 |           nan |      65.00 |      41.16 |
| llama3.2:3b | capas-8/29  |        9.98 |       9.18 |      10.03 |         115.85 |     0.65 |      2.51 |   3 |         2947 |       1041 |     35.30 |   14.10 |          1.47 |           nan |      66.00 |      40.40 |
| llama3.2:3b | capas-12/29 |       12.76 |      10.31 |      12.94 |         135.59 |     0.55 |      5.50 |   3 |         2364 |       1399 |     59.20 |   18.20 |          1.45 |           nan |      67.00 |      40.28 |
| llama3.2:3b | capas-16/29 |       15.08 |      11.02 |      16.05 |         129.95 |     0.58 |      2.90 |   3 |         2594 |       1757 |     67.70 |   19.56 |          1.33 |           nan |      69.00 |      38.70 |
| llama3.2:3b | capas-20/29 |       23.26 |      21.94 |      23.41 |         176.70 |     0.43 |      2.68 |   3 |         2763 |       2108 |     76.30 |   25.21 |          1.12 |           nan |      70.00 |      38.15 |
| llama3.2:3b | capas-24/29 |       36.68 |      35.34 |      36.82 |         235.57 |     0.34 |      4.10 |   3 |         2763 |       2459 |     89.00 |   43.32 |          1.24 |           nan |      76.00 |      34.88 |
| llama3.2:3b | capas-29/29 |       59.38 |      59.27 |      59.46 |         287.22 |     0.27 |      2.57 |   3 |         2890 |       2890 |    100.00 |   48.78 |          0.84 |           nan |      74.00 |      13.76 |

![offload](figuras/e4b_descarga_parcial.png)

## E4c · Escalamiento con hilos de CPU

| modelo      | config     |   tok_s_gen |   tok_s_q1 |   tok_s_q3 |   tok_s_prompt |   ttft_s |   carga_s |   n |   modelo_mib |   vram_mib |   pct_gpu |   gpu_w |   j_token_gpu |   j_token_cpu |   temp_max |   cpu_util |
|:------------|:-----------|------------:|-----------:|-----------:|---------------:|---------:|----------:|----:|-------------:|-----------:|----------:|--------:|--------------:|--------------:|-----------:|-----------:|
| llama3.2:3b | cpu-1hilos |        4.73 |       4.66 |       4.76 |          19.20 |     4.19 |      9.10 |   3 |         2979 |          0 |      0.00 |    5.50 |          1.25 |           nan |      65.00 |      13.06 |
| llama3.2:3b | cpu-2hilos |        7.57 |       7.43 |       7.62 |          27.47 |     2.74 |      3.84 |   3 |         2979 |          0 |      0.00 |    4.38 |          0.62 |           nan |      60.00 |      25.65 |
| llama3.2:3b | cpu-4hilos |       10.72 |      10.29 |      10.73 |          52.54 |     1.47 |      3.33 |   3 |         2979 |          0 |      0.00 |    4.36 |          0.42 |           nan |      62.00 |      50.86 |
| llama3.2:3b | cpu-8hilos |        6.71 |       6.22 |       6.81 |          42.14 |     1.69 |      3.09 |   3 |         2979 |          0 |      0.00 |    5.56 |          0.87 |           nan |      63.00 |      99.98 |

![hilos](figuras/e4c_hilos_cpu.png)

## E5 · Peticiones concurrentes (OLLAMA_NUM_PARALLEL=2)

|   clientes |   tok_s_agregado |   latencia_mediana_s |   latencia_max_s |   tok_s_por_cliente |   gpu_w |    n |
|-----------:|-----------------:|---------------------:|-----------------:|--------------------:|--------:|-----:|
|       1.00 |            28.22 |                 4.54 |             4.54 |               28.60 |   26.86 | 3.00 |
|       2.00 |            40.10 |                 6.36 |             6.38 |               20.63 |   23.73 | 3.00 |
|       4.00 |            36.19 |                10.51 |            14.15 |               18.89 |   23.43 | 3.00 |
|       8.00 |            38.10 |                16.61 |            26.88 |               19.21 |   23.18 | 3.00 |

![concurrencia](figuras/e5_concurrencia.png)

## E6 · Local contra nube

| proveedor          |   acierto_pct |   latencia_mediana_s |   tokens_salida_medianos |   costo_total_usd |   gpu_energia_total_j |   n |
|:-------------------|--------------:|---------------------:|-------------------------:|------------------:|----------------------:|----:|
| ollama:gemma3:4b   |            50 |               1.093  |                      4.5 |                 0 |                2056   |  60 |
| ollama:llama3.2:3b |            60 |               0.4455 |                      3.5 |                 0 |                 712.6 |  60 |

### % de acierto por categoría

| categoria       |   ollama:gemma3:4b |   ollama:llama3.2:3b |
|:----------------|-------------------:|---------------------:|
| aritmetica      |                  0 |                    0 |
| clasificacion   |                100 |                  100 |
| codigo_salida   |                 25 |                   25 |
| conceptos_so    |                 75 |                  100 |
| extraccion_json |                 50 |                   75 |

![acierto](figuras/e6_acierto.png)
