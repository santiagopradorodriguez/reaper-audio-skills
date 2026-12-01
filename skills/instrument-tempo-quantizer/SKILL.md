---
name: instrument-tempo-quantizer
description: Cuantiza, audita armonia y pone a tempo pistas de bajo (BASS DI) y guitarras (GTR L/R) en proyectos REAPER (.RPP) de forma musical y no destructiva, combinando auditoria multimodal obligatoria (escuchar el audio ANTES/DESPUES y ver la forma de onda sobre la grilla antes de entregar), seguimiento del groove real de la bateria (Kick/Snare) o mapa de tempo del proyecto, deteccion de pifies armonicos en bajo (roces m2 aislados vs lineas cromaticas intencionales), cortes en cruce por cero con crossfades equal-power (o Stretch Markers suaves con proteccion de ataques) y bloqueo de fase estereo (--link-stereo). Usar cuando el usuario pida poner a tempo bajo o guitarras, apretar el groove contra la bateria, auditar notas equivocadas en bajo o cuantizar instrumentos en REAPER.
---
# Instrument Tempo Quantizer v4 (Multimodal + Groove + Auditoria Armonica para REAPER)

Edicion ritmica y auditoria armonica de grado de estudio sobre proyectos `.RPP` de REAPER para bajos (`BASS DI`) y guitarras (`GTR L/R`), combinando DSP preciso con **audicion directa y revision visual de formas de onda por el agente** antes de aprobar cualquier entrega.

## Regla Suprema: Auditoria Multimodal Obligatoria (Oido + Vista)

- **PROHIBIDO dar por buena una cuantizacion solo porque el script devolvio `exit code 0` o una metrica en ms.**
- Antes de entregar cualquier audio o `.RPP`, el agente **DEBE**:
  1. **Escuchar directamente** los renders ANTES y DESPUES (contra bateria real **y** sin bateria / contra piano) usando su capacidad de audio multimodal.
  2. **Inspeccionar visualmente** el grafico de forma de onda + lineas de grilla + golpes de bateria (`.png`) usando su capacidad de vision para detectar cortes dentro de notas sostenidas, dobles ataques, silencios artificiales o ataques perdidos.
  3. **Frenar y rehacer internamente** si oye micro-tartamudeos, tropiezos contra el bombo/caja, cortes abruptos o perdida de groove — sin pasarle un render roto al productor.
- **Usar siempre modelos de razonamiento alto (High / frontier reasoning)** para elegir `--grid`, `--method`, auditar el audio/grafico y aprobar la edicion.

## Principios de Ingenieria

1. **Dos fuentes de pulso/groove:**
   - **Groove real de bateria (`--ref-drums <KICK> [SNARE ...]`):** ancla el grid del `.RPP` a los golpes reales del baterista.
   - **Grid del proyecto (`--grid 1/16 | 1/8 | 1/8T | 1/4`):** respeta `TEMPO` y `<TEMPOENVEX>` en temas con cambios de tempo.
2. **Proteccion de fraseo y ataques (`slip` vs `stretch`):**
   - Nunca cortar en medio de una nota sostenida ni jalar una corchea adelantada hacia la semicorchea equivocada.
   - Si `slip` produce tartamudeos en pasajes ligados o rapidos del bajo, cambiar a `stretch` (Stretch Markers suaves manteniendo ataques a `1.0x`) o reducir `--strength` en esa `--region`, y **verificar escuchando el audio resultante**.
3. **Auditoria armonica de bajo (notas equivocadas vs lineas de paso):**
   - Cruzar el `f0` real del bajo (`35-260 Hz`) contra el mapa de acordes compas por compas.
   - **Distinguir pifies reales** (roces de semitono `m2` aislados o trastes errados de `>= 100 ms`) de **lineas de paso / bajadas cromaticas intencionales** (`>= 3` pasos consecutivos que conectan dos acordes — no tocar).
   - En afinacion fina de bajo DI, no procesar toda la pista con PSOLA si la mediana ya esta `<= 10c`; corregir quirurgicamente solo los pifies reales o notas con cuerpo `> 12-15c` para preservar intactos los sub-graves y ataques.
4. **Edicion no destructiva:** backup `.pre-quantize.bak`, pista muteada `(Backup Pre-Quantize)`, grafico PNG de onda+grilla y previews WAV/MP3.

## Flujo de Trabajo Paso a Paso

1. **Inspeccionar pistas:** `python3 scripts/iq_quantize.py inspect "<proyecto.RPP>"`
2. **Analizar sin modificar:** correr `analyze` con `--ref-drums`, `--plot` y `--preview-wav`.
3. **Auditoria Multimodal (obligatoria):** abrir y **ver** el `.png` de forma de onda + **escuchar** el preview ANTES y DESPUES (con bateria y sin bateria). Si hay tartamudeos, ataques partidos o pifies armonicos, ajustar `--method`, `--grid`, `--strength` o `--region` y volver a escuchar.
4. **Aplicar al `.RPP`:** solo despues de que el audio pase el propio oido del agente, correr `quantize` y verificar nuevamente el resultado.

## Delegacion a Modelos Chicos (opencode por terminal)

- **Tareas delegables (`opencode/deepseek-v4.1-flash-free`, `opencode/mimo-v2.6-flash-free`, `groq/qwen/qwen3.8-27b`):** `inspect`, correr `analyze`/`quantize` con `--grid` y `--method` ya elegidos, y resumir medianas y golpes rojos.
- **Revision visual rapida de graficos de onda PNG (sin audio):** `opencode/nemotron-3.5-super-vl-free`.
- **Exclusivo de modelo multimodal con audio + razonamiento alto (Gemini):** elegir `slip` vs `stretch`, escuchar tartamudeos en graves, distinguir lineas cromaticas de pifies `m2` y validar el pocket contra Kick/Snare.
- **Comando:**
  ```bash
  opencode run -m opencode/deepseek-v4.1-flash-free --auto "Correr iq_quantize.py analyze sobre T23 y resumir median_ms_before/after"
  ```
