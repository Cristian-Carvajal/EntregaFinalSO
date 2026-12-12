# Comparación entre equipos

## Punto 1 · Reposo

| equipo                            | estado_P_reposo   |   W_reposo |
|:----------------------------------|:------------------|-----------:|
| NVIDIA GeForce GTX 1650 Ti (WSL2) | P8                |       5.57 |
| NVIDIA GeForce RTX 5070 (WSL2)    | P0                |      24.54 |

## Punto 4 · ms por multiplicación (mediana)

| caso           |    n |   NVIDIA GeForce GTX 1650 Ti (WSL2) |   NVIDIA GeForce RTX 5070 (WSL2) |
|:---------------|-----:|------------------------------------:|---------------------------------:|
| cpu-fp32       | 1024 |                                9.62 |                             5.48 |
| cpu-fp32       | 2048 |                               65.80 |                            33.22 |
| cpu-fp32       | 4096 |                              522.58 |                           282.55 |
| cpu-fp32       | 8192 |                             4676.09 |                          2230.41 |
| gpu-fp16       | 1024 |                                7.38 |                             0.08 |
| gpu-fp16       | 2048 |                               41.12 |                             0.34 |
| gpu-fp16       | 4096 |                              329.24 |                             2.14 |
| gpu-fp16       | 8192 |                             2629.99 |                            16.64 |
| gpu-fp32       | 1024 |                                1.44 |                             0.17 |
| gpu-fp32       | 2048 |                                9.56 |                             0.80 |
| gpu-fp32       | 4096 |                               77.13 |                             5.84 |
| gpu-fp32       | 8192 |                              620.56 |                            47.44 |
| gpu-fp32+copia | 1024 |                                3.70 |                             1.24 |
| gpu-fp32+copia | 2048 |                               16.30 |                             4.99 |
| gpu-fp32+copia | 4096 |                              126.07 |                            53.75 |
| gpu-fp32+copia | 8192 |                              849.58 |                           237.26 |
| gpu-tf32       | 1024 |                              nan    |                             0.14 |
| gpu-tf32       | 2048 |                              nan    |                             0.64 |
| gpu-tf32       | 4096 |                              nan    |                             4.31 |
| gpu-tf32       | 8192 |                              nan    |                            33.60 |

![comparación](figuras/comparacion_matmul.png)

## Punto 5 · tokens/s de generación (mediana)

| modelo      | modo   |   NVIDIA GeForce GTX 1650 Ti (WSL2) |   NVIDIA GeForce RTX 5070 (WSL2) |
|:------------|:-------|------------------------------------:|---------------------------------:|
| gemma3:4b   | cpu    |                                 9.3 |                             14.1 |
| gemma3:4b   | gpu    |                                13.6 |                            157.1 |
| llama3.1:8b | cpu    |                               nan   |                              8.1 |
| llama3.1:8b | gpu    |                               nan   |                            111.4 |
| llama3.2:3b | cpu    |                                11.7 |                             17.4 |
| llama3.2:3b | gpu    |                                45.1 |                            211.8 |
