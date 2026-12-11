# Hoja de ruta

Las fechas son relativas a la entrega (E = día de la sustentación). Ajustarlas cuando se conozca la fecha.
Estado: ✅ hecho en esta sesión · ⏳ pendiente del equipo.

## Fase 0 · Organización (E−21)

| # | Tarea | Responsable | Estado |
|---|---|---|---|
| 0.1 | Crear el repositorio en GitHub y subir esta carpeta. Cada integrante hace commits de su parte (la rúbrica evalúa el historial). | todos | ⏳ |
| 0.2 | Repartir roles (abajo). | todos | ⏳ |
| 0.3 | Confirmar la fecha de entrega y la de la sustentación. | todos | ⏳ |

Roles sugeridos para tres integrantes (ajustar al tamaño del equipo):

- **R1 · Kernel y driver**: E0, E1, E7, instalación del driver y Secure Boot, fundamentación de módulos y llamadas al sistema.
- **R2 · Memoria y cómputo**: E2, E3, E4b, fundamentación de memoria (paginación, DMA, jerarquía).
- **R3 · IA, concurrencia y costo**: E4a, E4c, E5, E6, E8, fundamentación de planificación, concurrencia y energía.

## Fase 1 · Propuesta (E−20)

| # | Tarea | Estado |
|---|---|---|
| 1.1 | Propuesta de una página con pregunta, objetivo, alcance y experimentos: `docs/propuesta.md`. | ✅ borrador |
| 1.2 | Revisar y aprobar con el docente; incorporar observaciones. | ⏳ |

## Fase 2 · Instrumentación (E−18)

| # | Tarea | Estado |
|---|---|---|
| 2.1 | Scripts E0–E8, telemetría y análisis en `scripts/`. | ✅ |
| 2.2 | Probar los scripts en un segundo equipo (WSL2, GTX 1650 Ti). | ✅ E0–E6 (E7: WSL2 sin `strace` ni `perf`; E8 no aplica: ext4) |
| 2.3 | Instalar en Fedora: driver firmado, `strace`, `perf`, Ollama como servicio (`docs/instalacion.md`). | ⏳ R1 |
| 2.4 | `scripts/setup.sh` y `scripts/run_all.sh rapido` en Fedora sin errores. | ⏳ R1 |

## Fase 3 · Experimentos (E−14 a E−10)

Condiciones de cada corrida: cargador conectado, perfil de energía fijo (anotar cuál), sin otros
programas pesados, equipo frío (5 min en reposo antes de empezar). Anotarlas en `results/<corrida>/notas.md`.

| # | Tarea | Estado |
|---|---|---|
| 3.1 | `scripts/run_all.sh completo` en Fedora (equipo principal). | ⏳ |
| 3.2 | `scripts/run_all.sh completo` en WSL2 (equipo de comparación). | ✅ primera corrida `results/Cristian_20261211-113443` · ⏳ repetir en condiciones controladas (ver su `notas.md`) |
| 3.3 | E6 con nube: credenciales de Claude (`ant auth login` o `ANTHROPIC_API_KEY`) y/o Gemini (`GEMINI_API_KEY`), `NUBE="claude:… gemini:…"`. | ⏳ R3 |
| 3.4 | E7 en Fedora con `strace` y `perf` (en WSL2 no hay `perf`). | ⏳ R1 |
| 3.5 | E8 Btrfs: `--plan`, luego `--medir`; `--aplicar` y `--snapshot` solo si hay tiempo. | ⏳ R3 |
| 3.6 | Repetir una corrida completa otro día para estimar la variación entre días. | ⏳ |

## Fase 4 · Análisis (E−9 a E−6)

| # | Tarea | Estado |
|---|---|---|
| 4.1 | `scripts/analizar.py` en cada corrida y `--comparar` entre equipos. | ✅ código · ⏳ datos finales |
| 4.2 | Interpretar cada resultado contra su hipótesis (`docs/propuesta.md`): se cumple, no se cumple, por qué (con evidencia). | ✅ WSL2 (informe §5) · ⏳ Fedora y nube |
| 4.3 | Limitaciones: un solo equipo por tipo, cuantización Q4, telemetría a 5 Hz, prompts fijos, etc. | ✅ informe §6 |
| 4.4 | Costo: USD por tarea en la nube contra energía local (kWh × tarifa). Completar tarifa y TRM en `config/precios.json`. | ⏳ |

## Fase 5 · Informe y repositorio (E−6 a E−3)

| # | Tarea | Estado |
|---|---|---|
| 5.1 | Informe técnico corto: `docs/informe.md` (fundamentación, metodología, resultados y análisis de WSL2, conclusiones provisionales; faltan las marcas **[FEDORA]** y **[NUBE]**). | ✅ borrador |
| 5.2 | README con instrucciones de reproducción. | ✅ |
| 5.3 | Exportar el informe a PDF (por ejemplo `pandoc docs/informe.md -o informe.pdf`). | ⏳ |
| 5.4 | Subir `results/` de la corrida final (CSV, figuras, RESUMEN.md). | ⏳ |

## Fase 6 · Sustentación (E−3 a E)

| # | Tarea | Estado |
|---|---|---|
| 6.1 | Guion de 15 minutos con tiempos y responsables: `docs/sustentacion.md`. | ✅ borrador |
| 6.2 | `scripts/demo.sh` probado en el equipo de la sustentación. | ✅ código · ⏳ prueba en Fedora |
| 6.3 | Grabar un video de respaldo de la demostración. | ⏳ |
| 6.4 | Tres ensayos cronometrados; cada integrante responde preguntas de los otros. | ⏳ |
| 6.5 | Día anterior: no actualizar el sistema, cargar el portátil, descargar los modelos, `run_all.sh rapido`. | ⏳ |

## Cómo responde cada entregable a la rúbrica

| Criterio (peso) | Qué lo sustenta |
|---|---|
| Fundamentación técnica (25 %) | Informe §2: cada experimento ligado a un concepto del curso (llamadas al sistema, módulos, memoria virtual, DMA, planificación, concurrencia, energía, sistemas de archivos, virtualización). Decisiones de diseño justificadas (§3). |
| Implementación o experimento (25 %) | `run_all.sh` reproduce todo; `demo.sh` para el vivo; README con pasos; funciona sin GPU para el análisis. |
| Análisis de resultados (20 %) | Líneas base (CPU, memoria paginable, 1 cliente, 0 capas en GPU, nube); mediana e IQR; energía por token; comparación entre equipos; limitaciones explícitas. |
| Sustentación oral (15 %) | Guion cronometrado, demostración de 5 min, video de respaldo, roles por integrante. |
| Documentación y repositorio (15 %) | Informe, README, código comentado, datos crudos, commits de todos los integrantes. |

## Extensiones para nivel sobresaliente

Ya incluidas en los scripts:

- Comparación nativo contra virtualizado (Fedora contra WSL2): reserva de VRAM sin error en WSL2 frente a error en Linux nativo.
- Curva de descarga parcial (E4b), análoga a la memoria virtual que excede la física.
- Energía por token y costo por tarea local contra nube.
- Traza de llamadas al sistema (E7) como evidencia de la frontera usuario/kernel.
