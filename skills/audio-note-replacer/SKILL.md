---
name: audio-note-replacer
description: Detecta notas malas, pifies de traste, desafinaciones o golpes mal tocados en pistas de bajo, guitarra o voz y los reemplaza copiando una toma limpia de la nota correcta desde otra parte de la misma pista (note flying / fly-in replacement), sin usar pitch-shift artificial. Iguala dinamica (RMS), alinea el ataque (PAT), empalma en cruce por cero con crossfade equal-power y audita el resultado a oido y vista antes de entregar. Usar siempre que el usuario pida reemplazar notas malas copiando notas buenas de otra parte de la pista, arreglar pifies o notas mal tocadas sin Auto-Tune/PSOLA, hacer fly-in de notas en bajo/guitarra/voz o sustituir compases o golpes sucios en REAPER o WAV.
---
# Audio Note Replacer

Reemplaza notas equivocadas, trasteos o golpes mal tocados en una pista de audio (bajo, guitarra o voz) copiando una ejecucion limpia de la nota correcta desde otra parte de la misma pista, conservando el timbre, la pua/dedo y el tono real del instrumento sin artefactos de pitch-shift.

## When to Use

- Cuando una pista de bajo, guitarra o voz tiene pifies de traste, notas fuera de acorde, ataques sucios o notas mal tocadas que conviene sustituir por una toma buena de la misma grabacion en lugar de estirar o desafinar con PSOLA.
- Cuando el usuario pide buscar la nota correcta en otra parte del tema y pegarla encima de una nota mala (tecnica de estudio conocida como note flying o fly-in).
- Cuando el pitch-shift ablanda sub-graves en bajo o genera artefactos en guitarras con distorsion y se prefiere un reemplazo 100% organico del mismo audio.

## Core Principles

- **Misma pista, mismo timbre:** extraer siempre la nota donante de la misma pista (o de una toma hermana con igual microfoneo/DI) para que el reemplazo sea indistinguible en mezcla.
- **Respetar lineas de paso intencionales:** al escanear pifies armonicos contra acordes, distinguir errores aislados (roces `m2` de 1 traste) de bajadas cromaticas o escaleritas intencionales (`>= 3` pasos consecutivos).
- **Emparejamiento musical del donante:** elegir la nota donante que coincida en nota MIDI objetivo, tenga duracion suficiente (`>=` a la nota a reemplazar), estabilidad de afinacion (`<= 12 cents`) y nivel RMS cercano (evitando donantes demasiado lejanos en dinamica o pegados al mismo compas para no sonar repetitivo).
- **Empalme invisible:** alinear el ataque real (PAT) del donante al instante objetivo, igualar su ganancia RMS al contexto local, cortar en cruce por cero de baja pendiente y aplicar crossfade equal-power (`10-15 ms`).
- **Auditoria multimodal obligatoria:** nunca aprobar un reemplazo solo por metricas. Escuchar directamente el clip ANTES y DESPUES (`1.0x` y `0.5x`) y revisar el grafico de forma de onda (`.png`) para confirmar cero clics, cero dobles ataques y continuidad natural de timbre.

## Steps

### 1. Escanear notas malas y banco de donantes

Ejecuta `scripts/nr_replace.py scan` sobre el WAV objetivo (opcionalmente pasando la progresion de acordes para detectar pifies armonicos automaticos):

```bash
python3 scripts/nr_replace.py scan pista.wav \
  --instrument bass \
  --t0 546.0 \
  --bpm 130 --bar1 548.31 \
  --chords "F#(1) C#m(1) F(1) C(1)" \
  --json-out /tmp/scan_report.json
```

Revisa la lista de notas sospechosas (roces `m2` aislados, desvio `> 20 cents` o golpes inestables) y confirma que existen donantes limpios para cada nota objetivo en el banco de la pista.

### 2. Reemplazar notas malas por donantes limpios

Ejecuta `scripts/nr_replace.py replace` indicando los reemplazos confirmados (`t_start:t_end:NOTA_OBJETIVO`) o usando `--auto-harmonic` para corregir pifies `m2` detectados:

```bash
python3 scripts/nr_replace.py replace pista.wav salida_reemplazada.wav \
  --instrument bass \
  --t0 546.0 \
  --targets 578.80:579.05:C#2 596.32:596.64:A#2 \
  --xfade-ms 12 \
  --ab-dir /tmp/nr_qa
```

Si la nota objetivo no aparece limpia en la pista en esa octava, no la inventes ni apliques pitch-shift silencioso: informa al usuario que no hay donante disponible para esa nota y pregunta si prefiere un donante a `+-1` semitono con micro-transposicion o conservar la toma original.

### 3. Auditar a oido y vista (obligatorio)

Abre y escucha los clips generados en `--ab-dir` (`AB_ANTES.wav`, `AB_DESPUES.wav` y `AB_05x.wav`) e inspecciona el grafico `QA_REPLACE_WAVEFORM.png`:

- Verifica que el timbre, el ataque de pua/dedo y el decaimiento de la nota copiada encajen con las notas vecinas.
- Verifica cero clics, cero cortes abruptos en la cola y cero dobles ataques.
- Si un donante suena distinto en brillo o dinamica, re-ejecuta pasando `--donor-rank 2` (o un timestamp manual `--donor t0:t1`) para probar el segundo mejor donante y vuelve a escuchar.

### 4. Exportar para REAPER (opcional)

Cuando trabajes sobre un proyecto `.RPP`, usa el reporte JSON generado por `replace` (`donor_t0`, `donor_t1`, `target_t0`, `target_t1`, `gain_db`) para insertar el reemplazo como un `<ITEM>` no destructivo en REAPER o entrega el stem WAV 24-bit listo para importar en `t0`.

## Gotchas

- **Nunca reemplazar notas de paso intencionales:** antes de activar reemplazos automaticos, confirma que no sean cromatismos ni adornos del arreglo.
- **Cuidado con acordes polifonicos en guitarra:** en guitarra rasgueada, el reemplazo por copia funciona mejor por golpe de acorde completo (buscando el mismo acorde en otro compas) que por nota individual.
- **No abusar del mismo donante:** si hay que reemplazar dos golpes seguidos de la misma nota, alternar entre donantes distintos (`#1` y `#2`) evita el efecto mecanico de "metralleta".

## Delegacion a Modelos Chicos (opencode por terminal)

- **Tareas delegables (`opencode/deepseek-v4.1-flash-free`, `opencode/mimo-v2.6-flash-free`, `groq/qwen/qwen3.8-27b`):** correr `nr_replace.py scan` y `replace` cuando los timestamps/notas objetivo ya fueron decididos, generar clips A/B y exportar JSON/items.
- **Revision visual rapida de `QA_REPLACE_WAVEFORM.png` (sin audio):** `opencode/nemotron-3.5-super-vl-free`.
- **Exclusivo de modelo multimodal con audio + razonamiento alto (Gemini):** confirmar que golpes son pifies reales y elegir el mejor donante (`--donor-rank`) escuchando timbre/ataque en `1.0x` y `0.5x`.
- **Comando:**
  ```bash
  opencode run -m opencode/deepseek-v4.1-flash-free --auto "Correr nr_replace.py scan sobre T23_BASS_DI.wav y listar notas sospechosas + donantes"
  ```
