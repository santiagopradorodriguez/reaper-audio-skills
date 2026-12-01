---
name: session-bassist
description: Actua como bajista de sesion y constructor de libreria propia de bajo DI para REAPER y produccion musical. Audita tomas reales de bajo escuchando el audio directamente (pocket con el bombo, duracion de notas y silencios, ghost notes expresivos vs trasteos/fret buzz y golpes apagados, lectura armonica de fundamentales, inversiones y bajadas cromaticas), construye un banco de muestras del propio bajo DI del musico (WAVs round-robin + bank.json + instrumento .sfz para REAPER) a partir de sus grabaciones o escalas cromaticas, y renderiza lineas MIDI o notas faltantes usando el timbre exacto del bajo del usuario. Usar siempre que el usuario pida criterio de bajista de sesion, armar o ampliar su libreria/banco de muestras de bajo DI, renderizar una linea de bajo con su propio bajo muestreado, o evaluar musicalmente una toma de bajo.
---
# Session Bassist (Bajista de Sesion + Libreria Propia de Bajo DI)

Combina el criterio musical de un bajista de sesion con una libreria muestreada del propio bajo DI del musico, permitiendo auditar tomas reales a oido, construir un banco de notas limpias con round-robin y renderizar frases nuevas o notas faltantes con el timbre autentico del instrumento.

## When to Use

- Cuando el usuario quiere evaluar una toma de bajo con criterio musical de bajista (groove con el bombo, duracion de colas, articulacion, trasteos vs ghost notes y coherencia armonica).
- Cuando el usuario pide armar, ampliar o consultar su banco de muestras propio de bajo DI a partir de grabaciones existentes o de una escala cromatica grabada.
- Cuando hace falta renderizar una linea MIDI de bajo o cubrir notas faltantes en una pista usando los samples reales del propio bajo del usuario en lugar de un sintetizador generico.

## Core Principles

- **Escuchar antes de opinar (auditoria multimodal obligatoria):** nunca diagnosticar una toma de bajo solo por medianas de cents o milisegundos. Escuchar directamente el bajo solo y contra la bateria (`1.0x` y `0.5x Hard L/R`) para oir trasteo real (fret buzz), golpes muertos, sustain cortado y empuje del groove.
- **Pensar como bajista, no como robot:** distinguir un ghost note o un slide intencional de un golpe apagado por error; cuidar tanto donde termina cada nota (silencios que hacen caminar el riff) como donde empieza el ataque; respetar bajadas cromaticas y notas de paso que conectan acordes.
- **Timbre 100% propio (round-robin):** construir el banco exclusivamente con notas limpias y afinadas (`<= 12c`, sin buzz excesivo) extraidas del propio bajo DI del musico, guardando hasta 3 tomas distintas (round-robin) por nota para evitar el efecto mecanico al repetir corcheas.
- **Transparencia en notas faltantes:** si una linea MIDI pide una nota que aun no existe en el banco, usar el vecino mas cercano a `+-1` o `+-2` semitonos con micro-transposicion limpia y reportar exactamente que notas faltan grabar para completar el banco.
- **Separacion clara de roles:** usar `audio-note-replacer` para fly-in directo dentro de la misma pista, `instrument-tempo-quantizer` para cirugia puntual de rojos en el groove, y `session-bassist` para el criterio musical global, el banco de muestras propio y el renderizado de nuevas lineas.

## Steps

### 1. Construir o ampliar el banco propio de bajo DI

Ejecuta `scripts/sb_sampler.py build-bank` pasando uno o mas archivos WAV DI limpios del bajo del usuario (puede ejecutarse de forma incremental sobre el mismo `--bank-dir` para ir sumando grabaciones de distintos temas o una escala cromatica):

```bash
python3 scripts/sb_sampler.py build-bank \
  --wavs T23_BASS_DI.wav escala_bajo_di.wav \
  --bank-dir mi_bajo_di_bank \
  --max-rr 3
```

El comando extrae las mejores notas limpias, genera `samples/<NOTA>_rr<1..3>.wav`, actualiza `bank.json`, exporta `mi_bajo_di.sfz` (listo para cargar en Sforzando o sfizz dentro de REAPER) y lista que notas del rango `E1-G3` ya estan cubiertas y cuales faltan.

### 2. Auditar una toma de bajo como bajista de sesion

Escucha el bajo solo y contra la bateria, y apoya el diagnostico con:

```bash
python3 scripts/sb_sampler.py audit-take bajo_di.wav --t0 546.0 --json-out /tmp/bass_audit.json
```

Reporta por timestamp donde hay fret buzz fuerte, golpes apagados o sustain cortado antes de tiempo, y decide junto al usuario que conviene dejar vivo, que arreglar por fly-in con `audio-note-replacer`, que renderizar desde el banco propio o que compas conviene regrabar.

### 3. Renderizar una linea MIDI o frase con el propio bajo muestreado

Para probar un arreglo nuevo o reemplazar un compas entero con el timbre real del bajo DI del usuario:

```bash
python3 scripts/sb_sampler.py render-midi linea_bajo.mid \
  --bank-dir mi_bajo_di_bank \
  --out-wav bajo_render_propio.wav \
  --humanize-ms 4
```

Escucha el WAV renderizado contra la bateria antes de entregarlo, verificando que los ataques, la duracion de las colas y las transiciones entre notas suenen naturales y sin efecto de metralleta.

## Gotchas

- **Grabar la escala cromatica una sola vez rinde para todos los temas:** recomendar al musico grabar 1 minuto tocando cada traste desde `E1` hasta `G3` con su bajo DI (3 golpes por nota, bien limpios y dejando sonar 1.5 s) para tener un banco completo sin depender de transposicion.
- **No mezclar cadenas de ampli distintas en el mismo banco:** mantener el banco en DI puro (sin ampli ni distorsion) para poder pasarlo luego por el mismo simulador de ampli de cada mezcla en REAPER.
- **Cuidar el release al cambiar de nota:** el sampler aplica corte monofonico con fade de `18 ms` al entrar la siguiente nota para imitar el muteo natural de mano izquierda en un bajo real y evitar barro en sub-graves.

## Delegacion a Modelos Chicos (opencode por terminal)

- **Tareas delegables (`opencode/deepseek-v4.1-flash-free`, `opencode/mimo-v2.6-flash-free`, `groq/qwen/qwen3.8-27b`):** construir o ampliar el banco (`sb_sampler.py build-bank`), exportar `.sfz`, correr `audit-take` y `render-midi` cuando el MIDI ya esta aprobado.
- **Exclusivo de modelo multimodal con audio + razonamiento alto (Gemini):** auditar la toma con oido de bajista (fret buzz real vs ghost notes/slides, sustain y silencios del riff) y aprobar el render contra la bateria.
- **Comando:**
  ```bash
  opencode run -m opencode/deepseek-v4.1-flash-free --auto "Ejecutar sb_sampler.py build-bank con T23_BASS_DI.wav y listar notas cubiertas/faltantes"
  ```
