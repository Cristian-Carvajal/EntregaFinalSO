# Condiciones de la corrida Cristian_20261211-180432

- Fecha y hora de inicio: 2026-12-11 18:04
- Perfil: completo
- Cargador conectado (detectado): 1
- Perfil de energía (detectado): desconocido
- Temperatura de la GPU al inicio: 57 °C
- Programas abiertos durante la corrida: (completar)
- Observaciones: (completar)
- Punto 2: la traza con strace se agregó el mismo día a las 21:20.
- Puntos 5 y 7 (modelos locales): medidos de 21:24 a 21:39 con el servidor de Ollama en su configuración por
  defecto. Reemplazan una primera medición de las 18:07, hecha con OLLAMA_NUM_PARALLEL=2, que dejaba menos capas
  en la GPU (21 de 29 en llama3.2:3b, frente a 26 de 29). La primera queda en ollama_contexto_doble.csv como comparación.
- Punto 7 (nube): gemini-3.5-flash-lite (versión 3.5-flash-lite-07-2026), de 20:40 a 20:45, con las mismas tareas.
