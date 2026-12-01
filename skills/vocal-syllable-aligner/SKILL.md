---
name: vocal-syllable-aligner
description: >-
  Alinea grupos de voces (doblajes, segundas voces y coros) contra una pista guia
  en proyectos REAPER (.RPP) con criterio de ingeniero humano y sentido ritmico:
  valida cada desplazamiento contra el pulso real de bateria (--ref-drums) o el grid
  del .RPP (rhythm-guard) para no arrastrar silabas fuera de tempo, detecta valles
  acusticos reales, evita cortes innecesarios (<15 ms), protege respiraciones y
  consonantes, poda solo sibilancias sobresalientes y aplica crossfades equal-power.
  Usar cuando el usuario pida alinear voces, sincronizar doblajes/coros o corregir
  desfases entre silabas en REAPER.
---

# Vocal Syllable Aligner v3 (Alineacion Vocal Humana con Sentido Ritmico)

Edicion vocal no destructiva de grado de estudio directamente sobre proyectos `.RPP` de REAPER, disenada para sincronizar doblajes y coros con naturalidad humana **sin arrastrar silabas fuera de tempo** cuando la pista guia se corre del pulso.

## Modelo Recomendado (Obligatorio)

- **Usar modelos de razonamiento alto (High / frontier reasoning)** siempre que se seleccionen parametros, se analicen desfases ritmicos entre voz guia/doblaje/bateria, se inspeccionen graficos o se escuchen previews de audio para aprobar la edicion.
- **NO delegar la validacion musical critica ni la aprobacion final a modelos chicos / Low / rapidos.** Los modelos chicos solo sirven para listar pistas (`inspect`), nunca para decidir si el groove vocal suena firme y humano.

## Principios de Ingenieria v3

1. **Sentido ritmico real (anti-arrastre fuera de tempo):**
   - Valida cada silaba contra la bateria real (`--ref-drums <KICK> [SNARE]`) y/o el mapa de tempo del `.RPP` (`TEMPO` / `<TEMPOENVEX>`, `--grid 1/16`).
   - Si alinear a ciegas contra la guia alejaria al doblaje del pulso musical (`--rhythm-guard-ms 24`), activa `rhythm-guard` ponderando la posicion hacia el groove (`--rhythm-weight 0.45`) y emite alertas `[RHYTHM AUDIT]` si la guia misma esta corriendo/arrastrando.
2. **Umbral de tolerancia natural (`--min-shift-ms 15` en `natural`):** Si una silaba ya esta a tiempo (`< 15 ms`), NO se corta ni se mueve.
3. **Agrupamiento inteligente de bloques y proteccion legato:** Agrupa silabas contiguas con desfases similares (`<= 14 ms`) o uniones legato en un solo bloque continuo, evitando micro-cortes artificiales.
4. **Proteccion de respiraciones y consonantes:** Detecta respiraciones previas a cada frase (`breath-ok`), resguarda `-20 ms` antes de `cons_onset` y conserva el 100% del audio original sin borrar tramos no emparejados.
5. **Crossfades equal-power curva S + poda selectiva de `S`:** Cruces por cero de baja pendiente (`+-7 ms`), crossfades `shape=2` (`14-18 ms`), poda de fricativas solo cuando sobresalen `> 25 ms` de la guia, backup `.pre-syllable-align.bak` y pista muteada de respaldo.

## Modos Disponibles (`--mode`)

- `natural` *(por defecto)*: Deadband `15 ms`, union de bloques `14 ms`, pocket humano `5 ms`, sin alterar `PLAYRATE`.
- `tight`: Deadband `8 ms`, union `10 ms`, `humanize=0 ms`, micro-ajuste suave de `PLAYRATE` (`0.94x-1.06x`) en vocales largas.
- `choir`: Deadband `18 ms`, union `18 ms`, `humanize=10 ms`, textura coral organica.

## Flujo de Trabajo Paso a Paso

### 1. Inspeccionar las pistas del proyecto
```bash
python3 ~/.gemini/config/skills/vocal-syllable-aligner/scripts/sa_align.py inspect "<ruta/al/proyecto.RPP>"
```

### 2. Analizar silabas y sentido ritmico contra guia + bateria/grid (sin modificar el .RPP)
```bash
python3 ~/.gemini/config/skills/vocal-syllable-aligner/scripts/sa_align.py analyze "<ruta/al/proyecto.RPP>" \
  --guide <N_GUIA> --dubs <N_DUB1> [N_DUB2 ...] \
  --ref-drums <N_KICK> <N_SNARE> --grid 1/16 \
  --mode natural \
  --plot /tmp/align_diag.png \
  --preview-wav /tmp/align_preview.wav \
  --json-out /tmp/align_report.json
```

### 3. Aplicar la alineacion al `.RPP` (solo tras aprobar el preview)
```bash
python3 ~/.gemini/config/skills/vocal-syllable-aligner/scripts/sa_align.py align "<ruta/al/proyecto.RPP>" \
  --guide <N_GUIA> --dubs <N_DUB1> [N_DUB2 ...] \
  --ref-drums <N_KICK> <N_SNARE> --grid 1/16 \
  --mode natural \
  --plot /tmp/align_diag.png \
  --preview-wav /tmp/align_preview.wav
```

## Verificacion Musical Obligatoria (Auditoria del Agente)

**REGLA ESTRICTA:** Que el script termine con `exit code 0` **NO** significa que la alineacion este aprobada. Antes de cerrar la tarea, el agente (con modelo High) DEBE verificar:

1. **Sentido Ritmico (obligatorio):**
   - Revisar `dub_grid_before_ms` vs `dub_grid_after_ms`, `guide_grid_median_ms` y todas las alertas `[RHYTHM AUDIT]`.
   - Confirmar que el doblaje quedo sincronizado con la guia **y en tempo con la bateria/grid**, sin haber sido arrastrado fuera de groove por una frase apurada o atrasada de la guia.
2. **Sentido Armonico y Naturalidad Vocal:**
   - Si las pistas son segundas voces o coros armonizados, comprobar que la nueva posicion temporal caiga exactamente sobre el acorde/frase que corresponde (nunca anticipando ni retrasando una armonia sobre el cambio de acorde vecino).
3. **Inspeccion Visual (`/tmp/align_diag.png`) y Audicion Critica (`/tmp/align_preview.wav`):**
   - Confirmar en el grafico que los cortes (morado) caigan en valles reales, respeten las bandas de respiracion (cian) y coincidan con las lineas punteadas del pulso ritmico.
   - Escuchar el preview WAV comprobando cero clicks, cero consonantes cortadas, respiraciones intactas, cero flams de `S` y sensacion 100% humana.
4. **Regla de Freno (Stop-the-Line):**
   - Si alguna frase suena cortada, robotica, con flams o fuera de tempo, **FRENAR de inmediato**, revertir con `.pre-syllable-align.bak` si se aplico, ajustar `--min-shift-ms`, `--rhythm-weight`, `--mode` o trabajar por `--region`, y volver a auditar hasta que suene de mezcla profesional.

## Delegacion a Modelos Chicos (opencode por terminal)

- **Tareas delegables (`opencode/deepseek-v4.1-flash-free`, `opencode/mimo-v2.6-flash-free`, `groq/qwen/qwen3.8-27b`):** `inspect`, correr `analyze`/`align` con `--mode` y parametros ya fijados, y resumir `dub_grid_before/after` y bloques movidos del JSON.
- **Revision visual rapida de graficos PNG (sin audio):** `opencode/nemotron-3.5-super-vl-free`.
- **Exclusivo de modelo multimodal con audio + razonamiento alto (Gemini):** escuchar flams de `S`, consonantes/eses cortadas al final de frase, respiraciones y naturalidad del groove vocal contra la bateria.
- **Comando:**
  ```bash
  opencode run -m opencode/deepseek-v4.1-flash-free --auto "Correr sa_align.py analyze con --mode natural y resumir dub_grid_before vs dub_grid_after"
  ```
