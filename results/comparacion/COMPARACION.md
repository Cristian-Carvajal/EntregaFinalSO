# Comparación entre equipos

## Punto 1 · Reposo

| equipo                                      | estado_P_reposo   |   W_reposo |
|:--------------------------------------------|:------------------|-----------:|
| NVIDIA GeForce RTX 4070 Laptop GPU (nativo) | P5                |       9.53 |
| NVIDIA GeForce GTX 1650 Ti (WSL2)           | P8                |       5.57 |

## Punto 4 · ms por multiplicación (mediana)

| caso           |    n |   NVIDIA GeForce GTX 1650 Ti (WSL2) |   NVIDIA GeForce RTX 4070 Laptop GPU (nativo) |
|:---------------|-----:|------------------------------------:|----------------------------------------------:|
| cpu-fp32       | 1024 |                                9.62 |                                          4.76 |
| cpu-fp32       | 2048 |                               65.80 |                                         37.91 |
| cpu-fp32       | 4096 |                              522.58 |                                        262.90 |
| cpu-fp32       | 8192 |                             4676.09 |                                       2045.64 |
| gpu-fp16       | 1024 |                                7.38 |                                          0.08 |
| gpu-fp16       | 2048 |                               41.12 |                                          0.55 |
| gpu-fp16       | 4096 |                              329.24 |                                          3.14 |
| gpu-fp16       | 8192 |                             2629.99 |                                         26.52 |
| gpu-fp32       | 1024 |                                1.44 |                                          0.22 |
| gpu-fp32       | 2048 |                                9.56 |                                          1.53 |
| gpu-fp32       | 4096 |                               77.13 |                                         12.65 |
| gpu-fp32       | 8192 |                              620.56 |                                         82.68 |
| gpu-fp32+copia | 1024 |                                3.70 |                                          1.97 |
| gpu-fp32+copia | 2048 |                               16.30 |                                          8.37 |
| gpu-fp32+copia | 4096 |                              126.07 |                                         50.44 |
| gpu-fp32+copia | 8192 |                              849.58 |                                        243.66 |
| gpu-tf32       | 1024 |                              nan    |                                          0.15 |
| gpu-tf32       | 2048 |                              nan    |                                          1.12 |
| gpu-tf32       | 4096 |                              nan    |                                          7.00 |
| gpu-tf32       | 8192 |                              nan    |                                         51.57 |

![comparación](figuras/comparacion_matmul.png)

## Punto 5 · tokens/s de generación (mediana)

| modelo           | modo   |   NVIDIA GeForce GTX 1650 Ti (WSL2) |   NVIDIA GeForce RTX 4070 Laptop GPU (nativo) |
|:-----------------|:-------|------------------------------------:|----------------------------------------------:|
| gemma3:4b        | cpu    |                                 9.3 |                                           9.1 |
| gemma3:4b        | gpu    |                                13.6 |                                          82.2 |
| llama3.2:3b      | cpu    |                                11.7 |                                          11.3 |
| llama3.2:3b      | gpu    |                                45.1 |                                         105.0 |
| qwen2.5-coder:7b | cpu    |                               nan   |                                           5.3 |
| qwen2.5-coder:7b | gpu    |                               nan   |                                          52.2 |
