---
name: music-production-orchestrator
description: Orquestador de produccion musical end-to-end para proyectos REAPER (.RPP). Coordina en orden estricto la cadena completa de skills especializadas (midi-cleaner-quantizer, instrument-tempo-quantizer, session-bassist, audio-note-replacer, vocal-syllable-aligner, vocal-pitch-tuner y music-production-supervisor) ejecutando cada etapa en la secuencia correcta de estudio (primero referencia MIDI/A4, luego bajo cuantizado -> reemplazo de notas malas -> afinacion puntual, luego guitarras, luego voces alineadas/cortadas -> afinadas) con auditoria multimodal obligatoria entre etapas. Usar siempre que el usuario pida producir, editar o procesar una cancion completa en REAPER, correr el flujo completo de voces e instrumentos, o coordinar varias skills de audio en cadena.
---
# Music Production Orchestrator

Director de flujo end-to-end para editar y preparar canciones completas en REAPER (`.RPP`), encadenando cada skill especialista en el orden exacto de un estudio profesional y validando a oido y vista antes de avanzar de etapa.

## When to Use

- Cuando el usuario sube un proyecto REAPER o un paquete de stems y pide dejar lista la cancion completa (instrumentos + voces) para mezclar.
- Cuando una tarea involucra mas de una disciplina (por ejemplo: alinear y luego afinar voces, o cuantizar, reemplazar pifies y afinar un bajo).
- Cuando hace falta garantizar que ninguna etapa rompa el trabajo de la anterior (por ejemplo, nunca afinar antes de alinear/cortar, ni reemplazar notas antes de fijar el groove).

## Regla Suprema de Orquestacion

- **Usar modelos de razonamiento alto** para dirigir el pipeline, escuchar los audios y aprobar transiciones entre fases.
- **Compuerta multimodal entre fases:** al terminar cada fase, correr `music-production-supervisor` (`rpp`, `pocket`, `artifacts`, `qa_pack`), **escuchar directamente** el audio ANTES y DESPUES (`1.0x` y `0.5x Hard L/R`) y **mirar** el grafico de onda/groove antes de pasar a la fase siguiente. Si una fase falla a oido, frenar y corregirla antes de continuar.

## Cadena Obligatoria de Produccion

### Fase 0: Diagnostico, Referencia MIDI y Calibracion

1. Inspeccionar las pistas del `.RPP` y escuchar los stems crudos para detectar problemas reales a oido (trasteos, desfases, cortes abruptos, notas dudosas).
2. Limpiar y cuantizar pistas MIDI de referencia con **`midi-cleaner-quantizer`** para contar con un piano guia confiable.
3. Contrastar el mapa de acordes compas por compas contra la banda real y calibrar el `A4` real de los instrumentos antes de editar afinaciones.

### Fase 1: Bajo (Ritmo -> Notas Malas -> Afinacion Puntual)

Ejecutar estrictamente en este orden para no desplazar reemplazos ni ablandar sub-graves:

1. **Cortar y cuantizar primero (`instrument-tempo-quantizer`):** correr `bass-surgical` contra la bateria real (subdivision adaptativa `1/8` por IOI, `1/16` solo en fills `< 155 ms`, solo cirugia en golpes rojos `> 32 ms` con escudo de ataque para conservar el feel).
2. **Auditar a oido como bajista (`session-bassist`):** escuchar la pista sola para distinguir ghost notes y bajadas cromaticas intencionales de trasteos reales (fret buzz), golpes muertos y pifies de traste.
3. **Reemplazar notas malas sin pitch-shift (`audio-note-replacer` / `session-bassist`):** sustituir pifies, trasteos o golpes apagados copiando tomas limpias de otra parte de la misma pista (o desde el banco propio de bajo DI del musico si la nota no existe limpia en la pista).
4. **Afinacion fina solo si hace falta:** corregir puntualmente solo notas sostenidas desviadas `> 12-15c`, dejando intacto el resto de la pista.
5. **Compuerta QA Fase 1:** verificar `0` clics HF y escuchar `1.0x` + `0.5x Hard L/R` contra la bateria.

### Fase 2: Guitarras Ritmicas

1. Auditar cada guitarra (`L` y `R`) contra la bateria con `music-production-supervisor` (`pocket`).
2. Si una pista ya esta en `APROBADO`, no tocarla. Si esta en `AJUSTAR`, aplicar *slip-edit* limpio en cruce por cero solo en golpes rojos (evitando phase vocoder si introduce brillo artificial) con **`instrument-tempo-quantizer`**.
3. Si hay un acorde mal pisado o golpe sucio, reemplazar ese golpe copiando un acorde limpio equivalente con **`audio-note-replacer`**.
4. **Compuerta QA Fase 2:** escuchar `1.0x` y `0.5x Hard L/R` contra bateria y bajo.

### Fase 3: Voces (Alinear y Cortar -> Afinar)

Ejecutar estrictamente en este orden para que las envolventes `<PITCHENV>` se calculen sobre los tiempos finales definitivos:

1. **Alinear, cortar y limpiar fades primero (`vocal-syllable-aligner`):** sincronizar doblajes y armonias contra la voz Lead y la bateria, cerrar micro-huecos internos, proteger respiraciones y consonantes ("S", "T", "F") y suavizar finales de frase en coros.
2. **Afinar progresivamente despues (`vocal-pitch-tuner`):** procesar siempre en orden `Lead -> Dobles -> Armonias` usando Studio Lock (Zero-DC-Bleed, valles RMS por silaba, preservacion de melodias escalonadas/escaleritas originales y empalme quirurgico aislado).
3. **Regla de proteccion del Lead:** nunca modificar la voz principal si el productor solo reporto ajustes en coros o armonias.
4. **Ambiguedad melodica:** si una frase cae entre dos notas validas del acorde, no adivinar; entregar 2 clips A/B de 5 segundos (voz sola contra piano) para que el productor elija a oido.
5. **Compuerta QA Fase 3:** correr `supervisor_audit.py rpp` exigiendo `APROBADO` (`0` saltos bruscos `< 35 ms`, `0` saltos rapidos grandes `< 160 ms`, `0` fades `< 4 ms`) y escuchar en solo, contra piano y sobre banda.

### Fase 4: Entrega Final Consolidada

1. Generar una mezcla completa de preescucha integrando todas las pistas procesadas (voces + bajo + guitarras + bateria + piano guia) y escucharla entera antes de responder.
2. Entregar el paquete limpio listo para mezclar en REAPER (`.RPP` aprobado + stems WAV 24-bit si aplica + mapa de palabras/notas) junto con un resumen breve de que se toco y que se dejo intacto.

## Gotchas

- **Nunca invertir el orden de las fases:** afinar voces antes de alinearlas desajusta los cortes; reemplazar notas de bajo antes de cuantizar puede duplicar trabajo si se mueven los ataques.
- **No sobre-procesar pistas que ya suenan bien:** si una guitarra o la voz Lead ya pasan la auditoria a oido, dejarlas intactas preserva la vida de la grabacion.
- **Separar entregables finales de pruebas intermedias:** en el cierre entregar solo los archivos definitivos aprobados para no confundir al productor en REAPER.

## Delegacion a Modelos Chicos (opencode por terminal)

- **Tareas delegables (`opencode/deepseek-v4.1-flash-free`, `opencode/mimo-v2.6-flash-free`, `groq/qwen/qwen3.8-27b`):** inventario inicial (`inspect`), copias de `.RPP`/backups, correr scripts con parametros ya aprobados, empaquetar entregas y git/push.
- **Revision visual rapida de PNGs (sin audio):** `opencode/nemotron-3.5-super-vl-free`.
- **Exclusivo de modelo multimodal con audio + razonamiento alto (Gemini):** dirigir el orden entre fases, escuchar los renders entre compuertas y aprobar cada transicion. Modelos solo-texto nunca cubren la compuerta de audicion.
- **Comando:**
  ```bash
  opencode run -m opencode/deepseek-v4.1-flash-free --auto "Ejecutar inspect en proyecto.RPP, hacer backup y resumir pistas/spans"
  ```
