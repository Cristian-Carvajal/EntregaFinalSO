# Resumen de la corrida `zephyrus_20261212-062436`

Generado por `scripts/analizar.py` a partir de los datos crudos de esta carpeta.

## Punto 1 · La GPU y sus características

| Dato                             | Valor                                                                |
|:---------------------------------|:---------------------------------------------------------------------|
| Equipo                           | zephyrus                                                             |
| SO / kernel                      | Fedora Linux 44 (KDE Plasma Desktop Edition) / 7.2.5-200.fc44.x86_64 |
| WSL2                             | False                                                                |
| CPU                              | 13th Gen Intel(R) Core(TM) i7-13620H                                 |
| GPU                              | NVIDIA GeForce RTX 4070 Laptop GPU                                   |
| Driver                           | 615.71.09                                                            |
| CUDA (driver / runtime)          | 13.4 / 13.2                                                          |
| VRAM total (MiB)                 | 8188                                                                 |
| Capacidad de cómputo             | 8.9                                                                  |
| Multiprocesadores (SM)           | 36                                                                   |
| Reloj SM máximo (MHz)            | 3105                                                                 |
| Límite de potencia (W)           | 120.0                                                                |
| PCIe actual                      | Gen4 x8                                                              |
| Reposo (10.0 s): estado P        | P5 (vistos: P0, P4, P5, P8)                                          |
| Reposo: potencia mediana (W)     | 9.53                                                                 |
| Reposo: reloj SM mediano (MHz)   | 247.5                                                                |
| Reposo: temperatura mediana (°C) | 47.0                                                                 |
| Reposo: VRAM usada (MiB)         | 402.0                                                                |

## Punto 2 · El driver

| Dato                     | Valor                                                                                                                                                                                                                                                                                                                                                   |
|:-------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| WSL2                     | WSL2: no (Linux nativo)                                                                                                                                                                                                                                                                                                                                 |
| Módulos cargados (lsmod) | nvidia_uvm           2682880  0 · nvidia_drm            180224  9 · nvidia_modeset       2002944  3 nvidia_drm · nvidia              18505728  146 nvidia_uvm,nvidia_modeset                                                                                                                                                                            |
| Versión del módulo       | 615.71.09                                                                                                                                                                                                                                                                                                                                               |
| Licencia del módulo      | Dual MIT/GPL                                                                                                                                                                                                                                                                                                                                            |
| Firma del módulo         | signer:         zephyrus_1789751222_0b8d5772 · sig_key:        35:55:A0:7E:55:4F:E7:FD:6F:57:69:BF:D5:C6:16:B2:5B:84:33 · sig_hashalgo:   sha256                                                                                                                                                                                                        |
| Secure Boot              | SecureBoot enabled                                                                                                                                                                                                                                                                                                                                      |
| Paquetes (rpm)           | akmod-nvidia-615.71.09-3.fc44.x86_64 · akmods-0.6.2-14.fc44.noarch · kmod-nvidia-7.2.5-200.fc44.x86_64-615.71.09-3.fc44.x86_64 · nvidia-gpu-firmware-20260916-1.fc44.noarch · nvidia-modprobe-615.71.09-1.fc44.x86_64 · nvidia-persistenced-615.71.09-1.fc44.x86_64                                                                                     |
| Driver de usuario        | libnvidia-ml.so.1 (libc6,x86-64) => /lib64/libnvidia-ml.so.1 · libnvidia-ml.so (libc6,x86-64) => /lib64/libnvidia-ml.so · libcuda.so.1 (libc6,x86-64) => /lib64/libcuda.so.1                                                                                                                                                                            |
| Archivos de dispositivo  | crw-rw-rw-. 1 root root 195,   0 oct 17 19:00 /dev/nvidia0 · crw-rw-rw-. 1 root root 195, 255 oct 17 19:00 /dev/nvidiactl · crw-rw-rw-. 1 root root 195, 254 oct 17 19:00 /dev/nvidia-modeset · crw-rw-rw-. 1 root root 507,   0 dic 11 09:43 /dev/nvidia-uvm · crw-rw-rw-. 1 root root 507,   1 dic 11 09:43 /dev/nvidia-uvm-tools · /dev/nvidia-caps: |

### Capas: llamadas al sistema de un programa que usa la GPU (strace)

```
== Bibliotecas del driver de usuario que carga el programa con GPU ==
/lib64/libcuda.so.1
/lib64/libnvidia-ml.so.1
== Archivos de dispositivo que abre ==
programa con GPU: /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm 
programa sin GPU: ninguno
== Llamadas ioctl a esos archivos ==
programa con GPU: 408
programa sin GPU: 0
```

## Punto 3 · Acceso a CUDA y VRAM

| Dato                                        | Valor                              |
|:--------------------------------------------|:-----------------------------------|
| GPU                                         | NVIDIA GeForce RTX 4070 Laptop GPU |
| VRAM total según CUDA (MiB)                 | 7888                               |
| VRAM libre según CUDA (MiB)                 | 7650                               |
| VRAM usada antes (MiB)                      | 404                                |
| con el contexto CUDA (MiB)                  | 537                                |
| costo del contexto CUDA (MiB)               | 133                                |
| GiB pedidos                                 | 2.0                                |
| tiempo de reservar y escribir (s)           | 0.0148                             |
| VRAM usada con la reserva (MiB)             | 2605                               |
| incremento por la reserva (MiB)             | 2068                               |
| VRAM usada tras liberar (MiB)               | 557                                |
| ¿El driver lista el proceso con la reserva? | sí (2196 MiB)                      |

![VRAM](figuras/p3_vram.png)

## Punto 4 · La misma multiplicación en CPU, GPU y Tensor Cores

CPU con 10 hilos · GPU NVIDIA GeForce RTX 4070 Laptop GPU (CC 8.9) · TF32 soportado: sí · 10 repeticiones tras 3 de calentamiento.

| caso           |    n |   t_mediana_ms |   t_q1_ms |   t_q3_ms |   gflops |   veces_vs_cpu |   veces_vs_gpu_fp32 |   sm_mhz_media |   Mciclos_sm_por_op |   gpu_w_media |   J_gpu_por_op |   gpu_temp_max |   cpu_util_media |   cpu_mhz_media |   cpu_temp_max |
|:---------------|-----:|---------------:|----------:|----------:|---------:|---------------:|--------------------:|---------------:|--------------------:|--------------:|---------------:|---------------:|-----------------:|----------------:|---------------:|
| cpu-fp32       | 1024 |           4.76 |      4.75 |      4.78 |   451.30 |           1.00 |              nan    |         nan    |              nan    |        nan    |         nan    |         nan    |           nan    |          nan    |         nan    |
| gpu-fp32       | 1024 |           0.22 |      0.22 |      0.22 |  9660.10 |          21.43 |              nan    |         810.00 |              nan    |          7.34 |         nan    |          47.00 |             8.80 |         1734.00 |          51.00 |
| gpu-fp32+copia | 1024 |           1.97 |      1.85 |      2.36 |  1093.10 |           2.42 |              nan    |         nan    |              nan    |        nan    |         nan    |         nan    |           nan    |          nan    |         nan    |
| gpu-tf32       | 1024 |           0.15 |      0.15 |      0.15 | 14237.00 |          31.51 |                1.47 |         nan    |              nan    |        nan    |         nan    |         nan    |           nan    |          nan    |         nan    |
| gpu-fp16       | 1024 |           0.08 |      0.08 |      0.08 | 26118.70 |          58.02 |                2.71 |         810.00 |              nan    |          7.34 |         nan    |          47.00 |            15.00 |         1731.30 |          51.00 |
| cpu-fp32       | 2048 |          37.91 |     37.79 |     38.14 |   453.20 |           1.00 |              nan    |        1746.00 |              nan    |         17.36 |         nan    |          48.00 |            51.38 |         4034.68 |          65.00 |
| gpu-fp32       | 2048 |           1.53 |      1.53 |      1.53 | 11221.50 |          24.76 |              nan    |         nan    |              nan    |        nan    |         nan    |         nan    |           nan    |          nan    |         nan    |
| gpu-fp32+copia | 2048 |           8.37 |      8.33 |      8.55 |  2051.90 |           4.53 |              nan    |        1980.00 |              nan    |         16.03 |         nan    |          49.00 |             9.30 |         1408.10 |          65.00 |
| gpu-tf32       | 2048 |           1.12 |      1.12 |      1.12 | 15304.70 |          33.75 |                1.36 |         nan    |              nan    |        nan    |         nan    |         nan    |           nan    |          nan    |         nan    |
| gpu-fp16       | 2048 |           0.55 |      0.55 |      0.55 | 31257.90 |          68.92 |                2.78 |         nan    |              nan    |        nan    |         nan    |         nan    |           nan    |          nan    |         nan    |
| cpu-fp32       | 4096 |         262.90 |    256.06 |    263.90 |   522.80 |           1.00 |              nan    |        2237.42 |              nan    |         20.90 |         nan    |          51.00 |            65.85 |         4289.85 |          84.00 |
| gpu-fp32       | 4096 |          12.65 |     11.75 |     13.04 | 10865.80 |          20.78 |              nan    |        1980.00 |              nan    |         19.24 |         nan    |          51.00 |             7.00 |         1211.00 |          81.00 |
| gpu-fp32+copia | 4096 |          50.44 |     50.25 |     50.54 |  2724.70 |           5.21 |              nan    |        2460.00 |              124.08 |         51.67 |           2.61 |          57.00 |             8.57 |         1487.67 |          69.00 |
| gpu-tf32       | 4096 |           7.00 |      6.94 |      7.01 | 19631.00 |          37.55 |                1.81 |        1785.00 |              nan    |         22.36 |         nan    |          64.00 |             7.60 |         1717.30 |          69.00 |
| gpu-fp16       | 4096 |           3.14 |      3.13 |      3.14 | 43791.10 |          83.75 |                4.03 |        1785.00 |              nan    |         22.36 |         nan    |          64.00 |            28.90 |         1543.00 |          69.00 |
| cpu-fp32       | 8192 |        2045.64 |   2041.88 |   2055.13 |   537.50 |           1.00 |              nan    |        1431.82 |              nan    |         14.17 |         nan    |          62.00 |            65.29 |         4275.91 |          96.00 |
| gpu-fp32       | 8192 |          82.68 |     82.34 |     83.15 | 13298.40 |          24.74 |              nan    |        1413.00 |              116.83 |         88.96 |           7.36 |          78.00 |             7.80 |         1611.68 |          93.00 |
| gpu-fp32+copia | 8192 |         243.66 |    242.38 |    246.74 |  4512.50 |           8.40 |              nan    |        2274.47 |              554.20 |         60.16 |          14.66 |          74.00 |             7.47 |         1470.52 |          79.00 |
| gpu-tf32       | 8192 |          51.57 |     51.46 |     51.63 | 21321.30 |          39.67 |                1.60 |        2410.00 |              124.28 |         60.32 |           3.11 |          76.00 |             7.40 |         1575.70 |          84.00 |
| gpu-fp16       | 8192 |          26.52 |     26.44 |     26.59 | 41457.10 |          77.13 |                3.12 |        2460.00 |              nan    |         34.80 |         nan    |          65.00 |             8.47 |         1328.58 |          79.00 |

![tiempos](figuras/p4_matmul_tiempo.png)

Error relativo máximo frente a FP64 en CPU (N=1024): gpu-fp32 3.4e-07, gpu-tf32 2.9e-04, gpu-fp16 4.9e-04

![telemetría](figuras/p4_telemetria.png)

### Por qué el driver limita el reloj de la GPU (% de muestras de cada fase)

Bits de `nvmlDeviceGetCurrentClocksEventReasons`: 0x1 GPU inactiva, 0x4 límite de potencia por software, 0x8 freno por hardware, 0x20/0x40 térmico, 0x80 freno de potencia por hardware. Fases con al menos 3 muestras.

| fase                |   muestras |   gpu_util_mediana |   sm_mhz_mediana |   gpu_w_mediana |   gpu_temp_max |   pct_inactiva |   pct_lim_potencia_sw |
|:--------------------|-----------:|-------------------:|-----------------:|----------------:|---------------:|---------------:|----------------------:|
| cpu-fp32-2048       |          5 |              29.00 |          1980.00 |           19.86 |             48 |         100.00 |                  0.00 |
| cpu-fp32-4096       |         31 |               0.00 |          2400.00 |           20.82 |             51 |         100.00 |                  0.00 |
| gpu-fp32+copia-4096 |          6 |              49.00 |          2460.00 |           43.87 |             57 |           0.00 |                  0.00 |
| cpu-fp32-8192       |        244 |               0.00 |          1980.00 |           18.11 |             62 |          93.03 |                  0.00 |
| gpu-fp32-8192       |         15 |             100.00 |          1845.00 |          118.26 |             78 |          26.67 |                 73.33 |
| gpu-tf32-8192       |          9 |             100.00 |          2385.00 |           61.59 |             76 |           0.00 |                 66.67 |
| gpu-fp16-8192       |          4 |              34.00 |          2460.00 |           34.80 |             65 |           0.00 |                  0.00 |
| gpu-fp32+copia-8192 |         38 |              30.00 |          2460.00 |           65.82 |             74 |           0.00 |                 44.74 |

### Ciclos de la CPU contados por hardware (perf stat, 3 multiplicaciones N=4096)

```
# started on Sat Dec 12 06:25:55 2026
 Performance counter stats for '/home/jhomar/expo-gpu/.venv/bin/python -c import torch; a=torch.randn(4096,4096); b=torch.randn(4096,4096); [torch.mm(a,b) for _ in range(3)]':
    15.049.366.486      cpu_atom/cycles/u                                                       (74,81%)
    30.494.662.243      cpu_core/cycles/u                                                       (96,26%)
    21.009.546.844      cpu_atom/instructions/u                                                 (74,81%)
    61.682.634.023      cpu_core/instructions/u                                                 (96,26%)
       1,786571080 seconds time elapsed
       9,628968000 seconds user
       0,348459000 seconds sys
```

## Punto 5 · Modelo de IA local con Ollama: GPU contra CPU

`pct_gpu` y `en_vram_mib` son lo que reporta `ollama ps` (parte del modelo en la VRAM).

| modelo           | modo   |   tokens_s |   tokens_s_q1 |   tokens_s_q3 |   tokens_s_prompt |   primer_token_s |   carga_s |   modelo_mib |   en_vram_mib |   pct_gpu |   sm_mhz |   gpu_w |   j_token_gpu |   gpu_temp_max |   cpu_util |   cpu_mhz |   cpu_temp_max |   n |
|:-----------------|:-------|-----------:|--------------:|--------------:|------------------:|-----------------:|----------:|-------------:|--------------:|----------:|---------:|--------:|--------------:|---------------:|-----------:|----------:|---------------:|----:|
| llama3.2:3b      | gpu    |     105.04 |        104.96 |        105.52 |           4590.53 |             0.02 |      2.16 |         2442 |          2442 |    100.00 |  2445.00 |  106.52 |          0.92 |          80.00 |      22.82 |   2909.22 |          91.00 |   9 |
| llama3.2:3b      | cpu    |      11.33 |         11.31 |         11.34 |            173.32 |             0.45 |      1.79 |         2448 |             0 |      0.00 |   210.00 |    5.25 |          0.47 |          69.00 |      39.03 |   2963.06 |          95.00 |   9 |
| gemma3:4b        | gpu    |      82.24 |         82.16 |         82.37 |           1396.57 |             0.04 |      3.73 |         2748 |          2748 |    100.00 |  2445.00 |  107.15 |          1.23 |          86.00 |      22.97 |   2691.14 |          96.00 |   9 |
| gemma3:4b        | cpu    |       9.14 |          9.11 |          9.14 |             90.16 |             0.56 |      3.33 |         2754 |             0 |      0.00 |   210.00 |    5.06 |          0.56 |          72.00 |      39.06 |   2971.92 |          99.00 |   9 |
| qwen2.5-coder:7b | gpu    |      52.22 |         52.02 |         52.43 |           2544.71 |             0.03 |      3.87 |         4535 |          4535 |    100.00 |  2423.75 |  110.53 |          2.01 |          87.00 |      22.97 |   2530.59 |          96.00 |   9 |
| qwen2.5-coder:7b | cpu    |       5.29 |          5.29 |          5.30 |             77.26 |             1.03 |      4.80 |         4835 |             0 |      0.00 |   210.00 |    5.04 |          0.97 |          74.00 |      38.91 |   2869.05 |          96.00 |   9 |

| modelo           |   veces_gpu_vs_cpu |
|:-----------------|-------------------:|
| llama3.2:3b      |               9.27 |
| gemma3:4b        |               9.00 |
| qwen2.5-coder:7b |               9.86 |

![tokens/s](figuras/p5_tokens.png)

![telemetría](figuras/p5_telemetria.png)

## Punto 6 · Modelos en un subvolumen Btrfs

```
Carpeta de modelos: /usr/share/ollama/.ollama/models
Sistema de archivos: btrfs
¿Es subvolumen?: no
--- Subvolumen (sudo btrfs subvolume show)
(requiere sudo)
--- Misma partición que la raíz (findmnt)
/dev/nvme0n1p3[/root] btrfs rw,relatime,seclabel,compress=zstd:1,ssd,discard=async,space_cache=v2,subvolid=256,subvol=/root
/dev/nvme0n1p3[/root] btrfs rw,relatime,seclabel,compress=zstd:1,ssd,discard=async,space_cache=v2,subvolid=256,subvol=/root
--- Particiones (lsblk): no cambian
NAME          SIZE FSTYPE   MOUNTPOINTS
loop0         402M squashfs /var/lib/snapd/snap/mesa-2404/1839
loop1       143,8M squashfs /var/lib/snapd/snap/spotify/99
loop2        66,8M squashfs /var/lib/snapd/snap/core24/2124
loop3           4K squashfs /var/lib/snapd/snap/bare/5
loop4        66,8M squashfs /var/lib/snapd/snap/core24/2307
loop5        91,7M squashfs /var/lib/snapd/snap/gtk-common-themes/1535
loop6       231,2M squashfs /var/lib/snapd/snap/brave/717
loop7          74M squashfs /var/lib/snapd/snap/core22/2987
loop8        50,3M squashfs /var/lib/snapd/snap/snapd/27738
loop9       230,9M squashfs /var/lib/snapd/snap/brave/711
loop10      614,5M squashfs /var/lib/snapd/snap/gnome-46-2404/164
loop11         74M squashfs /var/lib/snapd/snap/core22/3177
loop12      531,5M squashfs /var/lib/snapd/snap/gnome-42-2204/263
zram0           8G swap     [SWAP]
nvme0n1     476,9G          
├─nvme0n1p1   600M vfat     /boot/efi
├─nvme0n1p2     2G ext4     /boot
├─nvme0n1p3 448,1G btrfs    /home
│                           /
└─nvme0n1p5    26G ntfs     
nvme1n1     931,5G          
├─nvme1n1p1   300M vfat     
├─nvme1n1p2    16M          
├─nvme1n1p3 930,4G ntfs     
└─nvme1n1p4   864M ntfs     
--- Modelos que ve Ollama
NAME                ID              SIZE      MODIFIED       
qwen2.5-coder:7b    dae161e27b0e    4.7 GB    34 minutes ago    
gemma3:4b           68ceab7e468a    3.4 GB    39 minutes ago    
llama3.2:3b         a80c4f17acd5    2.0 GB    43 minutes ago
```

## Punto 7 · Recomendaciones del profesor: local contra nube por tipo de tarea

| proveedor               |   acierto_pct |   latencia_mediana_s |   tokens_salida_medianos |   usd_por_tarea |   gpu_j_por_tarea |   n |   cop_por_tarea |
|:------------------------|--------------:|---------------------:|-------------------------:|----------------:|------------------:|----:|----------------:|
| ollama:llama3.2:3b      |            60 |               0.05   |                      4   |               0 |             10.3  |  60 |        0.003042 |
| ollama:gemma3:4b        |            50 |               0.0925 |                      4.5 |               0 |             19.46 |  60 |        0.005744 |
| ollama:qwen2.5-coder:7b |            70 |               0.1275 |                      6   |               0 |             27.68 |  60 |        0.008173 |

### % de acierto por tipo de tarea

| categoria       |   ollama:llama3.2:3b |   ollama:gemma3:4b |   ollama:qwen2.5-coder:7b |
|:----------------|---------------------:|-------------------:|--------------------------:|
| aritmetica      |                    0 |                  0 |                        25 |
| clasificacion   |                  100 |                100 |                       100 |
| codigo_salida   |                   25 |                 25 |                        75 |
| conceptos_so    |                  100 |                 75 |                        75 |
| extraccion_json |                   75 |                 50 |                        75 |

![acierto](figuras/p7_acierto.png)
