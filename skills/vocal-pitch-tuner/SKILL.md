---
name: vocal-pitch-tuner
description: Afinador vocal profesional V16.5 MULTIMODAL STUDIO LOCK para proyectos REAPER (.RPP) en temas con modulaciones y multiples voces. Exige auditoria auditiva y visual directa (escuchar los renders MP3/WAV y revisar graficos f0/onda antes de entregar), Praat-PSOLA (praat-parselmouth), transcripcion por palabra (faster-whisper), deteccion acustica de silabas por valles RMS y empalme quirurgico aislado sin efectos colaterales (vt_surgical_splice.py), preservacion de melodias escalonadas/diatonicas originales, Zero-DC-Bleed con verificacion post-PSOLA obligatoria (<=+-10c por silaba) y 0 saltos bruscos QA, pruebas A/B cortas contra piano ante ambiguedad armonica, calibracion A4 real (librosa.estimate_tuning), contraste armonico (basic-pitch + music21) y aprendizaje desde retoques manuales (vt_learn_diff.py). Usar cuando el usuario pida afinar voces, extraer melodias vocales, corregir pitch nota por nota o silaba por silaba, o auditar tonalidad y afinacion vocal en REAPER.
---
# Vocal Pitch Tuner V16.5 MULTIMODAL STUDIO LOCK

Afinacion vocal no destructiva en proyectos `.RPP` de REAPER con criterio de ingeniero de mezcla, preparada para canciones con modulaciones, multiples voces (Lead + doblajes + armonias) y compases acapella (`N/C`) sin depender de una escala global fija.

## Regla Suprema: Auditoria Multimodal Obligatoria (Oido + Vista)

- **PROHIBIDO confiar ciegamente en numeros de scripts o entregar sin escuchar.** Antes de mostrar un preview o aprobar un `.RPP`, el agente **DEBE usar su capacidad multimodal para escuchar directamente los archivos de audio (`.mp3`/`.wav`)** (ANTES y DESPUES, en solo, contra piano y contra banda) y **mirar los graficos de `f0`/onda (`.png`)**.
- **Regla de rechazo interno:** si al escuchar su propio render oye una silaba corrida, un corte artificial, vibrato robótico, un salto antinatural o una nota que no cuadra con la armonia, **NO se lo entrega al productor para que haga de QA** — corrige internamente y vuelve a escuchar hasta que pase su propio oido.
- **Usar siempre modelos de razonamiento alto (High / frontier reasoning)**; nunca delegar la validacion musical critica a modelos chicos.

## Reglas de Oro de Estudio (V16.5 — Obligatorias)

1. **Nunca partir silabas a ojo — detectar valles RMS reales (`scripts/vt_surgical_splice.py`):**
   - Medir la envolvente RMS cada `10-20 ms` (`detect_syllable_valleys_rms`) para ubicar consonantes reales (`s`, `k`, `p`, `t`, `r`) y alinear cada nota exactamente a su nucleo vocalico.
2. **Empalme quirurgico aislado (`splice_window_into_curve`) — cero efectos colaterales:**
   - Todo parche puntual debe empalmarse **unicamente** dentro de `[t_lo, t_hi]` sobre la curva base aprobada, dejando **bit-a-bit identico** el resto del tema.
   - **Nunca cambiar parametros globales** para arreglar 1 segundo, y **nunca tocar la voz principal (Lead)** si el productor solo reporto coros o voces acompañantes.
3. **Preservar melodias escalonadas ("escaleritas") y notas de paso reales:**
   - Cuando la toma cruda canta una secuencia diatonica consecutiva (`>= 3` escalones de 1-2 semitonos dentro de la escala local), afinar cada escalon a su nota exacta en vez de plancharlo a la triada.
4. **Zero-DC-Bleed + rango encapsulado + verificacion post-PSOLA + escucha obligatoria:**
   - En notas normales: 4 zonas Melodyne (consonante `0.00 st`, ataque `22-30 ms`, centro estable, vibrato `85%` Lead / `65%` coros), rango `±3.0 st` y limitador QA (`<= 0.19 st / 10 ms`, **0 saltos bruscos >= 75c en < 35 ms**).
   - En parches explicitos dictados por el productor: Zero-DC-Bleed (`m_new = target + 0.12 * vib_ac`), rango hasta `±4.5 st` encapsulado **solo** en la ventana parcheada (`render_praat_psola_surgical`), verificacion `verify_syllable_targets_post_psola(tol_cents=10.0)` **y escucha directa del clip resultante**.
5. **No adivinar melodias ambiguas — clips A/B de 5-6 segundos contra piano:**
   - Si la toma cruda cae entre dos notas validas del acorde, no elegir a ciegas ni forzar saltos antinaturales `>= 4 st`. Escuchar ambos candidatos internamente y presentar 2 clips A/B cortos (`5-6 s`, voz sola contra piano) para eleccion rapida.

## Scripts Incluidos

- **`scripts/vt_studio_lock.py`**: motor de 4 zonas Melodyne + Studio Lock (`Zero-DC-Bleed`, pre-rampa en consonantes, 0 saltos QA).
- **`scripts/vt_surgical_splice.py`**: valles RMS por silaba, empalme quirurgico aislado, Praat PSOLA con rango encapsulado y auditor post-PSOLA.
- **`scripts/vt_word_patch.py`**: parcheo por palabra/silaba sobre `mapa_palabras_notas.json` (`faster-whisper`).
- **`scripts/vt_v11_multivoice.py`**: extraccion `f0` y PSOLA nativo (`praat-parselmouth`), consenso multi-voz, `librosa.estimate_tuning` y contraste `basic-pitch` + `music21`.
- **`scripts/vt_learn_diff.py`**: aprende preferencias del productor comparando `.RPP` IA vs `.RPP` retocado manualmente.

## Delegacion a Modelos Chicos (opencode por terminal)

- **Tareas delegables (`opencode/deepseek-v4.1-flash-free`, `opencode/mimo-v2.6-flash-free`, `groq/qwen/qwen3.8-27b`):** `inspect`, exportar `mapa_palabras_notas.json` (`faster-whisper`), ejecutar `vt_tune.py`/`vt_word_patch.py` con targets ya definidos y resumir alertas `[AUDIT WARNING]` del JSON.
- **Revision visual rapida de graficos `f0` PNG (sin audio):** `opencode/nemotron-3.5-super-vl-free`.
- **Exclusivo de modelo multimodal con audio + razonamiento alto (Gemini):** escuchar voces solas, contra piano y sobre banda; distinguir escaleritas/adornos de desafinaciones y elegir notas ante ambiguedad (clips A/B).
- **Comando:**
  ```bash
  opencode run -m opencode/deepseek-v4.1-flash-free --auto "Correr vt_tune.py inspect sobre proyecto.RPP y listar pistas vocales"
  ```
