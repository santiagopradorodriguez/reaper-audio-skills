# Rebeldia Cosmica — REAPER Production Skills

Suite de 7 skills modulares de ingenieria y produccion musical para **REAPER (`.RPP`)** enfocadas en automatizar el trabajo tecnico repetitivo (edicion vocal, afinacion, cuantizacion musical, reemplazo por fly-in, banco propio de bajo DI y QA multimodal) manteniendo criterio humano de mezcla.

## Skills Incluidas

| Skill | Rol en el Pipeline | Scripts Principales |
| :--- | :--- | :--- |
| **`music-production-supervisor`** | Ingeniero jefe QA multimodal (auditoria `.RPP`, `pocket`, `artifacts` HF y `qa_pack` `1.0x` / `0.5x Hard L/R`) | `scripts/supervisor_audit.py` |
| **`vocal-pitch-tuner`** | Afinador vocal V16.5 Studio Lock (`praat-parselmouth`, `faster-whisper`, Zero-DC-Bleed, valles RMS y empalme quirurgico) | `vt_studio_lock.py`, `vt_surgical_splice.py`, `vt_word_patch.py`, `vt_learn_diff.py`, `vt_v11_multivoice.py` |
| **`vocal-syllable-aligner`** | Alineacion de doblajes y coros contra Lead/bateria con proteccion de respiraciones y auditoria de envolvente | `sa_align.py`, `sa_audio.py`, `sa_rpp.py` |
| **`instrument-tempo-quantizer`** | Cuantizacion musical de bajo y guitarras (`bass-surgical`, subdivision adaptativa `1/8` por IOI, escudo de ataques y auditoria armonica) | `iq_quantize.py`, `iq_groove_harm.py`, `iq_dsp.py`, `iq_rpp.py` |
| **`audio-note-replacer`** | Note flying / fly-in replacement: detecta notas malas y las reemplaza copiando tomas limpias de la misma pista sin pitch-shift | `scripts/nr_replace.py` |
| **`session-bassist`** | Criterio de bajista de sesion + constructor de libreria propia de bajo DI (WAVs round-robin + `.sfz` para Sforzando/sfizz + sampler MIDI) | `scripts/sb_sampler.py` |
| **`midi-cleaner-quantizer`** | Limpieza de glitches/notas fantasma MIDI y cuantizacion musical para teclado / MIDI Guitar | `scripts/mq_clean.py` |

## Requisitos

```bash
pip install -r requirements.txt
```

(Requiere `ffmpeg` en el `PATH` para conversiones MP3/WAV cuando corresponda.)

## Inicializar el Repositorio en GitHub

```bash
unzip rebeldia-cosmica-reaper-skills.zip -d rebeldia-cosmica-reaper-skills
cd rebeldia-cosmica-reaper-skills
git init
git add .
git commit -m "Initial commit: 7 REAPER music production skills"
```
