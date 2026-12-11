# Propuesta · Linux y la GPU NVIDIA: del driver a un modelo de IA local

**Curso:** Sistemas Operativos 2026-2 · **Integrantes:** _(completar)_

**Problema.** Un programa de usuario no puede tocar el hardware: para usar la GPU debe pasar por el
kernel. Hoy esa ruta sostiene una decisión práctica: ejecutar modelos de IA en el propio PC o pagar
por tokens en la nube. Queremos mostrar con mediciones qué hace el sistema operativo en esa ruta y
qué implica cada opción en rendimiento, energía y costo.

**Pregunta.** ¿Qué mecanismos del sistema operativo permiten que un programa use la GPU, y cuánto
cambian el rendimiento, la energía y el costo al ejecutar IA en la GPU local, en la CPU local o en la nube?

**Objetivo general.** Caracterizar la pila Linux–driver–CUDA–aplicación en un portátil con GPU NVIDIA
y medir su efecto en cargas de cómputo y de IA, contra líneas base explícitas.

**Alcance.** Incluye: driver abierto de NVIDIA firmado bajo Secure Boot, interfaz de dispositivo,
memoria de la GPU, multiplicación de matrices, inferencia con Ollama, concurrencia, comparación con
Claude y Gemini, telemetría (reloj, temperatura, potencia) y almacenamiento de modelos en Btrfs.
No incluye: entrenar modelos, escribir un driver ni cambiar el código del kernel.

**Equipos.** Principal: portátil Fedora, RTX 4070 Laptop 8 GB, Linux nativo. Comparación: portátil
con WSL2 (Ubuntu 24.04), GTX 1650 Ti 4 GB, GPU paravirtualizada por Windows.

| ID | Pregunta | Línea base | Métricas | Concepto del curso (lectura) |
|---|---|---|---|---|
| E0–E1 | ¿Cómo está montada la pila y qué ofrece la GPU? | — | driver, módulo, firma, SM, VRAM, estado P | Introducción (cap. 2); dispositivos y drivers (OSTEP cap. 36) |
| E2 | ¿Qué cuesta mover datos a la GPU y qué pasa al agotar la VRAM? | memoria paginable | GB/s, ms por reserva, error de memoria | Memoria virtual y paginación (caps. 13, 18, 21); DMA (cap. 36) |
| E3 | ¿Cuándo conviene la GPU para cómputo? | CPU con todos los hilos | ms, GFLOP/s, J, ciclos estimados | Ejecución directa limitada (cap. 6) |
| E4a | ¿Cuánto acelera la GPU un modelo de lenguaje? | mismo modelo en CPU | tokens/s, tiempo al primer token, J/token | — |
| E4b | ¿Qué pasa cuando el modelo no cabe entero en VRAM? | 0 capas en GPU | tokens/s contra % de capas en GPU | Más allá de la memoria física (cap. 21) |
| E4c | ¿Escala la inferencia en CPU con los hilos? | 1 hilo | tokens/s | Planificación (caps. 7, 8); hilos (cap. 26) |
| E5 | ¿Cómo atiende el servidor peticiones simultáneas? | 1 cliente | tokens/s agregados, latencia | Concurrencia, candados, variables de condición (caps. 26–30) |
| E6 | ¿Qué tareas resuelve bien un modelo local frente a uno en la nube? | modelo en la nube | % de acierto, latencia, USD, J | — (recomendación del docente) |
| E7 | ¿Por dónde entra el programa al kernel? | programa sin GPU | llamadas al sistema (ioctl, mmap), ciclos, fallos de página | Llamadas al sistema y trap (cap. 6) |
| E8 | ¿Cómo aislar los modelos sin reparticionar? | carpeta normal | razón de compresión, tiempo de instantánea | Sistemas de archivos (Btrfs, copia en escritura) |

**Hipótesis.** (H1) La GPU supera a la CPU solo por encima de un tamaño de problema, por el costo de
copiar datos. (H2) La memoria fijada da más ancho de banda que la paginable. (H3) La velocidad del
modelo cae al bajar la fracción de capas en VRAM. (H4) El rendimiento agregado crece con los clientes
hasta `OLLAMA_NUM_PARALLEL` y luego solo crece la latencia. (H5) El modelo local iguala a la nube en
clasificación y falla más en aritmética y razonamiento sobre código. (H6) En Linux nativo, pedir más
VRAM de la que hay produce error; en WSL2 el sistema lo atiende con memoria del host, a costa de latencia.

**Método.** Calentamiento y repeticiones (10 en cómputo, 3×3 en IA), mediana e IQR, telemetría a
5–10 Hz, condiciones registradas (cargador, perfil de energía, temperatura). Todo se reproduce con
`scripts/run_all.sh` y se analiza con `scripts/analizar.py` desde los datos crudos.

**Entregables.** Repositorio con código, datos y README; informe técnico; sustentación de 15 minutos con demostración en vivo.
