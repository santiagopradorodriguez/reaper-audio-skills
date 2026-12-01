---
name: midi-cleaner-quantizer
description: Limpia, cuantiza y pule pistas MIDI en proyectos REAPER (.RPP), especialmente tomas grabadas con MIDI Guitar (Jam Origin) o teclados en vivo. Elimina glitches cortos, notas fantasma y notas fuera de acorde/escala, cuantiza ataques al grid del proyecto (1/16, 1/8) con humanizacion y genera un preview WAV de piano para verificar a oido antes o despues de aplicar al .RPP.
---
# MIDI Cleaner & Quantizer (Limpieza y Cuantizacion MIDI para REAPER)

Pule pistas MIDI de teclado y guitarra-a-MIDI (`Jam Origin`) en proyectos `.RPP` de forma no destructiva.

## Flujo de Trabajo

### 1. Limpiar, cuantizar y generar preview de piano
```bash
python3 scripts/mq_clean.py clean "<proyecto.RPP>" \
  --tracks 11 14 15 22 \
  --chord-map "<chord_map.json>" \
  --grid 1/16 --strength 0.75 --min-dur-ms 45 \
  --region 546 658 \
  --preview-wav /tmp/piano_clean_preview.wav
```

### 2. Solo generar preview de piano sin modificar el .RPP
```bash
python3 scripts/mq_clean.py analyze "<proyecto.RPP>" \
  --tracks 11 --chord-map "<chord_map.json>" --region 546 658 --preview-wav /tmp/piano_preview.wav
```

## Delegacion a Modelos Chicos (opencode por terminal)

- **Tareas delegables (`opencode/deepseek-v4.1-flash-free`, `opencode/mimo-v2.6-flash-free`, `groq/qwen/qwen3.8-27b`):** extraer eventos MIDI del `.RPP`, correr `mq_clean.py` con `--chord-map` y `--grid` ya definidos, renderizar el WAV de piano y exportar `.mid`.
- **Exclusivo de modelo multimodal con audio + razonamiento alto (Gemini):** verificar a oido el piano resultante contra guitarras/bajo reales y validar el `chord_map` compas por compas.
- **Comando:**
  ```bash
  opencode run -m opencode/deepseek-v4.1-flash-free --auto "Correr mq_clean.py analyze sobre T11 con chord_map.json y generar /tmp/piano_preview.wav"
  ```
