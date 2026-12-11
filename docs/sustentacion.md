# Guion de la sustentación (15 minutos)

Regla: si se pasa del tiempo, el docente interrumpe y se califica lo presentado. Ensayar tres veces
con cronómetro. Todos los integrantes hablan. R1, R2 y R3 son los roles de `docs/hoja_de_ruta.md`.

## Preparación (antes de entrar)

- Portátil con cargador, perfil de energía fijo, sin actualizaciones pendientes.
- `ollama ps` vacío; modelos descargados; `scripts/run_all.sh rapido` corrido en la mañana.
- Terminal izquierda: `bash scripts/demo.sh`. Terminal derecha: `nvitop`.
- Abiertas: `results/<corrida_final>/RESUMEN.md` y las figuras. Video de respaldo en el escritorio.

## Minutos 0–3 · Problema, objetivo y fundamentación (R1)

1. Problema y pregunta (30 s): un programa no toca el hardware; ¿qué hace el SO para que use la GPU y
   cuánto cambia el rendimiento, la energía y el costo de la IA según dónde corre?
2. La pila en una figura (90 s): aplicación → CUDA/PyTorch/Ollama → driver de usuario (`libcuda`) →
   llamada al sistema `ioctl` sobre `/dev/nvidia*` → módulo del kernel `nvidia.ko` (firmado, Secure Boot)
   → GPU por PCIe (registros mapeados en memoria y DMA). En WSL2 el mismo camino pasa por `/dev/dxg`
   hacia el driver de Windows.
3. Conceptos que medimos (60 s): modo usuario/kernel y llamadas al sistema; memoria virtual, páginas
   fijadas y DMA; memoria que no cabe (descarga parcial ≈ memoria más allá de la física); hilos y colas
   de peticiones; estados de energía.

## Minutos 3–8 · Demostración en vivo (R2 opera, R1 y R3 narran)

`scripts/demo.sh`, un paso por Enter, `nvitop` visible:

| Paso | Qué se ve | Tiempo |
|---|---|---|
| 1 | GPU en reposo (P8, pocos W), módulo cargado, licencia, firma, Secure Boot, `/dev/nvidia*` | 40 s |
| 2 | `strace`: el programa abre `/dev/nvidia*` y hace cientos de `ioctl` | 40 s |
| 3 | Reserva de 2 GiB: sube la VRAM en nvitop y baja al liberar | 40 s |
| 4 | Matmul 4096: CPU contra GPU FP32 y FP16; reloj y potencia suben | 60 s |
| 5 | Modelo de lenguaje en GPU: texto en vivo y tokens/s | 50 s |
| 6 | El mismo modelo en CPU: más lento; la GPU no se mueve | 50 s |
| 7 | La GPU vuelve a reposo | 20 s |

Si algo falla: pasar al video de respaldo sin depurar en vivo.

## Minutos 8–11 · Resultados y análisis (R3, con R2 en E2/E3)

Una figura por idea, con su línea base y su número clave (de `RESUMEN.md` de la corrida final):

1. E3: punto de cruce CPU/GPU y aceleración máxima; efecto de copiar datos (H1).
2. E2: memoria fijada contra paginable (H2) y la VRAM agotada: error en Fedora, memoria del host en WSL2 (H6).
3. E4a/E4b: tokens/s GPU contra CPU y curva de descarga parcial (H3); J/token.
4. E5: rendimiento agregado y latencia contra clientes (H4).
5. E6: acierto por tipo de tarea, latencia y costo local contra nube (H5): recomendación de uso.
6. Limitaciones (20 s): un equipo por tipo, modelos cuantizados, telemetría muestreada, 20 tareas.

## Minutos 11–15 · Preguntas

Cada integrante debe poder responder sobre cualquier experimento. Preguntas probables:

| Pregunta | Respuesta corta |
|---|---|
| ¿Por qué el programa no escribe directo en la GPU? | Corre en modo usuario. Las instrucciones privilegiadas y el acceso a los registros del dispositivo los tiene el kernel. El programa pide el servicio con llamadas al sistema (ioctl sobre `/dev/nvidia*`) y el módulo del kernel programa la GPU (OSTEP caps. 6 y 36). |
| ¿Qué es `ioctl`? | Llamada al sistema para operaciones propias de un dispositivo sobre un descriptor de archivo; E7 las cuenta. |
| ¿Por qué firmar el módulo? | Con Secure Boot, el kernel solo carga módulos firmados con una clave de confianza. akmods genera la clave y se registra como MOK; sin ese paso el driver no carga (RPM Fusion). |
| ¿Por qué la memoria fijada es más rápida? | La GPU copia por DMA y necesita páginas que el kernel no mueva ni desaloje. Con memoria paginable el driver copia primero a un búfer fijado intermedio (Harris, NVIDIA, 2012). |
| ¿Por qué cae la velocidad con descarga parcial? | Cada token atraviesa todas las capas; las capas en CPU usan la RAM y los núcleos de la CPU, más lentos para este cómputo, y dominan el tiempo total. Es la misma idea de la jerarquía de memoria. |
| ¿Por qué WSL2 no dio error al pedir más VRAM de la que hay? | En Windows (WDDM) `cudaMalloc` puede exceder la VRAM usando memoria del sistema; en Linux nativo devuelve error (guía de NVIDIA). Lo medimos: hasta 10,75 GiB en una GPU de 4 GiB; cada reserva pasó de 12 ms a 495 ms de mediana. |
| ¿Qué es un estado P? | Nivel de rendimiento y consumo de la GPU, de P0 (máximo) a P12 (mínimo); el driver sube relojes y voltaje con carga y los baja en reposo. |
| ¿Cómo midieron los ciclos? | GPU: integrando la frecuencia de los SM muestreada por NVML en el tiempo (estimación). CPU: contadores de hardware con `perf stat`. |
| ¿Por qué FP16 fue más lento que FP32 en la GTX 1650 Ti? | Hecho: cuBLAS eligió el kernel `volta_fp16_s884gemm_…` y la GPU no tiene Tensor Cores; rindió 4,3 veces menos. Una issue de PyTorch (#206832) reporta lo mismo en una GTX 1660 Ti y lo atribuye a esa elección de kernel; NVIDIA no lo ha confirmado. En la RTX 4070, con Tensor Cores, se espera lo contrario. |
| Si la GPU sube el reloj, ¿trabaja más? | No necesariamente. En FP32 grande la GPU llega al límite de 50 W y el driver baja el reloj (NVML marca "límite de potencia por software"); FP16 corre a 1890 MHz y hace 6 veces menos FLOP por ciclo. La eficiencia se compara en FLOP por ciclo o por julio. |
| ¿Por qué el modo automático de Ollama no cargó todo el modelo en la GPU? | El registro del servidor lo dice: VRAM libre 3,2 GiB menos una reserva mínima de 457 MiB = 2,8 GiB disponibles, menos que los 2890 MiB del modelo; cargó 21 de 29 capas. Forzando las 29 cupo y fue 2,2 veces más rápido. |
| ¿Por qué 8 hilos fue más lento que 4? | Hecho: el i5-10300H tiene 4 núcleos físicos; con 8 hilos la CPU llegó al 100 % y generó 37 % menos. Interpretación no verificada: los hilos hermanos de SMT comparten unidades de ejecución. |
| ¿Qué hace `OLLAMA_NUM_PARALLEL`? | Cuántas peticiones procesa a la vez cada modelo; las demás esperan en una cola (FAQ de Ollama). |
| ¿Conviene la IA local o la nube? | Depende de la tarea: responder con la tabla de E6 (acierto, latencia, costo, privacidad). |
