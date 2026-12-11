# Condiciones de la corrida Cristian_20261211-113443

- Equipo de comparación: WSL2 (Ubuntu 24.04.5), GTX 1650 Ti 4 GB, driver Windows 592.82.
- Fecha y hora de inicio: 2026-12-11 11:34
- Perfil: completo
- Cargador conectado (detectado por /sys/class/power_supply): sí (online=1)
- Perfil de energía de Windows: no registrado (WSL2 no lo expone).
- OLLAMA_NUM_PARALLEL del servidor: 2 (Ollama 0.40.22 en espacio de usuario, ~/.local/opt/ollama).
- Programas abiertos durante la corrida: sesión de Claude Code y escritorio de Windows (la pantalla usa la misma GPU: ~1,3–2,9 GiB de VRAM ocupados por Windows al inicio).
- Observaciones: corrida lanzada por Claude Code durante la preparación del proyecto; el equipo debe repetirla en condiciones controladas antes de la entrega.
- **Factor de confusión en E2/E3:** al iniciar E2 la GPU tenía 2908 MiB ocupados; parte probablemente era un modelo de Ollama que seguía cargado de la prueba anterior (keep_alive). Por eso la reserva se volvió lenta desde ~1 GiB pedido y no desde ~2,5 GiB como en la prueba sin Ollama. run_all.sh se corrigió después de esta corrida para descargar los modelos antes de E2.
- En WSL2, /proc/cpuinfo muestra una frecuencia fija (2496 MHz): la frecuencia real de la CPU no es observable; tampoco hay RAPL, así que no hay energía de la CPU.
- **E2 y E3 se repitieron** a las 12:20–12:35, tras descargar todos los modelos de Ollama (VRAM usada al inicio: 320 MiB). Los datos contaminados quedan en `descartado_e2_e3_ollama_cargado/` solo como registro; el análisis usa los repetidos.
- E7 no se ejecutó en este equipo: WSL2 sin `strace` ni `perf` y sin sudo sin contraseña.
- La corrida automática se detuvo después de E6 porque `run_all.sh` se editó mientras corría (error de preparación, no del experimento); el análisis se ejecutó a mano con `scripts/analizar.py`.
