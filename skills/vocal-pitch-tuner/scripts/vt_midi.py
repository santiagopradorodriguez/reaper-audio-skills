"""Extraccion, limpieza armonica y re-escritura de pistas MIDI en proyectos REAPER (.RPP).

Resuelve los problemas reales de pistas audio-to-MIDI (ej. Jam Origin MIDI Guitar) y synths:
- Parsea correctamente items multi-take con TAKE NULL / TAKE SEL, SOFFS en negras (campo 2),
  HASDATA 1 960 QN y LOOP 1.
- Limpia glitches cortos (<65 ms), notas fantasma de baja velocidad (vel < 28) y notas fuera
  de acorde (ajustandolas al tono del acorde mas cercano si estan a <=1 semitono o eliminando
  espurios debiles).
- Genera un nuevo POOLEDEVTS GUID al re-escribir un bloque <SOURCE MIDI> para no alterar
  nunca otros items del proyecto fuera del tramo editado.
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SIBLING_ALIGNER = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "vocal-syllable-aligner", "scripts"))
HOME_ALIGNER = os.path.expanduser("~/.gemini/config/skills/vocal-syllable-aligner/scripts")
for d in (SCRIPT_DIR, SIBLING_ALIGNER, HOME_ALIGNER):
    if os.path.isdir(d) and d not in sys.path:
        sys.path.insert(0, d)

import sa_rpp as rpp_mod

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

CHORD_TEMPLATES = {
    "C": [0, 4, 7], "Cm": [0, 3, 7], "Cmaj7": [0, 4, 7, 11], "C7": [0, 4, 7, 10],
    "C#": [1, 5, 8], "C#m": [1, 4, 8], "Db": [1, 5, 8],
    "D": [2, 6, 9], "Dm": [2, 5, 9], "Dm7": [2, 5, 9, 0], "D7": [2, 6, 9, 0],
    "D#": [3, 7, 10], "D#m": [3, 6, 10], "Eb": [3, 7, 10],
    "E": [4, 8, 11], "Em": [4, 7, 11], "Em7": [4, 7, 11, 2], "E7": [4, 8, 11, 2], "Esus4": [4, 9, 11],
    "F": [5, 9, 0], "Fm": [5, 8, 0], "Fmaj7": [5, 9, 0, 4],
    "F#": [6, 10, 1], "F#m": [6, 9, 1], "Gb": [6, 10, 1],
    "G": [7, 11, 2], "Gm": [7, 10, 2], "G7": [7, 11, 2, 5],
    "G#": [8, 0, 3], "G#m": [8, 11, 3], "Ab": [8, 0, 3],
    "A": [9, 1, 4], "Am": [9, 0, 4], "Am7": [9, 0, 4, 7],
    "A#": [10, 2, 5], "A#m": [10, 1, 5], "Bb": [10, 2, 5],
    "B": [11, 3, 6], "Bm": [11, 2, 6], "B7": [11, 3, 6, 9],
}


def midi_to_name(m: int) -> str:
    return f"{NOTE_NAMES[int(m) % 12]}{int(m) // 12 - 1}"


def chord_pcs_from_label(label: str) -> list[int]:
    if label in CHORD_TEMPLATES:
        return list(CHORD_TEMPLATES[label])
    # Parse simple root + m/7 fallback
    s = label.strip()
    if not s:
        return []
    root_s = s[:2] if len(s) >= 2 and s[1] in ("#", "b") else s[:1]
    flat_map = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
    root_s = flat_map.get(root_s, root_s)
    if root_s not in NOTE_NAMES:
        return []
    r = NOTE_NAMES.index(root_s)
    rest = s[len(root_s):]
    if rest.startswith("m") and not rest.startswith("maj"):
        ivs = [0, 3, 7]
    elif rest.startswith("dim"):
        ivs = [0, 3, 6]
    elif rest.startswith("sus4"):
        ivs = [0, 5, 7]
    elif rest.startswith("sus2"):
        ivs = [0, 2, 7]
    else:
        ivs = [0, 4, 7]
    if "maj7" in rest:
        ivs.append(11)
    elif "7" in rest:
        ivs.append(10)
    return [(r + iv) % 12 for iv in ivs]


def _item_midi_meta(proj: rpp_mod.Project, item: rpp_mod.Item):
    """Localiza <SOURCE MIDI>, SOFFS en QN y flag LOOP del take activo."""
    L = proj.lines
    sec_per_qn = 60.0 / max(proj.bpm, 20.0)
    src_a, src_b = None, None
    soffs_qn = None
    loop_flag = False
    for c, d in item.header_segs:
        s = L[c].strip()
        if s.startswith("LOOP "):
            loop_flag = (s.split()[1] == "1")
    for c, d in item.take_segs:
        s = L[c].strip()
        tok = rpp_mod.first_token(s)
        if tok == "SOFFS":
            vals = s.split()[1:]
            if len(vals) >= 2:
                soffs_qn = float(vals[1])
            elif len(vals) == 1:
                soffs_qn = float(vals[0]) / sec_per_qn
        elif tok == "<SOURCE" and "MIDI" in s.upper():
            src_a, src_b = c, d
    if soffs_qn is None:
        soffs_qn = item.soffs / sec_per_qn
    return src_a, src_b, soffs_qn, loop_flag


def extract_item_midi_notes(
    proj: rpp_mod.Project,
    item: rpp_mod.Item,
    t_min: float = 0.0,
    t_max: float = 1e9,
) -> list[dict]:
    """Extrae notas MIDI (t0, t1, pitch, vel, ch) en segundos absolutos del proyecto."""
    if item.mute or item.end_time < t_min or item.position > t_max:
        return []
    src_a, src_b, soffs_qn, loop_flag = _item_midi_meta(proj, item)
    if src_a is None:
        return []

    L = proj.lines
    sec_per_qn = 60.0 / max(proj.bpm, 20.0)
    ppq = 960.0
    tick = 0
    max_tick = 0
    active = {}
    raw_notes = []

    for k in range(src_a + 1, src_b - 1):
        parts = L[k].strip().split()
        if not parts:
            continue
        cmd = parts[0]
        if cmd == "HASDATA" and len(parts) >= 3:
            ppq = float(parts[2])
        elif cmd in ("E", "e", "Em", "em") and len(parts) >= 5:
            tick += int(parts[1])
            max_tick = max(max_tick, tick)
            try:
                status = int(parts[2], 16)
                d1 = int(parts[3], 16)
                d2 = int(parts[4], 16)
            except ValueError:
                continue
            mtype, ch = status & 0xF0, status & 0x0F
            if mtype == 0x90 and d2 > 0:
                if (ch, d1) in active:
                    st0, v0 = active.pop((ch, d1))
                    if tick > st0:
                        raw_notes.append((st0, tick, d1, v0, ch))
                active[(ch, d1)] = (tick, d2)
            elif mtype == 0x80 or (mtype == 0x90 and d2 == 0):
                if (ch, d1) in active:
                    st0, v0 = active.pop((ch, d1))
                    if tick > st0:
                        raw_notes.append((st0, tick, d1, v0, ch))

    for (ch, d1), (st0, v0) in active.items():
        if max_tick > st0:
            raw_notes.append((st0, max_tick, d1, v0, ch))

    loop_len_qn = max_tick / ppq if max_tick > 0 else 0.0
    item_len_qn = item.length * item.rate / sec_per_qn
    n_reps = (int(math.ceil((soffs_qn + item_len_qn) / loop_len_qn)) + 1) if (loop_flag and loop_len_qn > 0.25) else 1

    out = []
    for rep in range(n_reps):
        roff = rep * loop_len_qn
        for st0, en0, pitch, vel, ch in raw_notes:
            q0 = st0 / ppq + roff - soffs_qn
            q1 = en0 / ppq + roff - soffs_qn
            if q1 <= 0.0 or q0 >= item_len_qn:
                continue
            q0c = max(0.0, q0)
            q1c = min(item_len_qn, q1)
            t0 = item.position + (q0c * sec_per_qn) / item.rate
            t1 = item.position + (q1c * sec_per_qn) / item.rate
            if t1 >= t_min and t0 <= t_max and (t1 - t0) > 0.002:
                out.append({
                    "t0": round(t0, 4),
                    "t1": round(t1, 4),
                    "dur": round(t1 - t0, 4),
                    "pitch": int(pitch),
                    "note": midi_to_name(pitch),
                    "vel": int(vel),
                    "ch": int(ch),
                })
    out.sort(key=lambda n: (n["t0"], n["pitch"]))
    return out


def extract_track_midi_notes(
    proj: rpp_mod.Project,
    tr: rpp_mod.Track,
    t_min: float = 0.0,
    t_max: float = 1e9,
) -> list[dict]:
    notes = []
    for it in tr.items:
        notes.extend(extract_item_midi_notes(proj, it, t_min=t_min, t_max=t_max))
    notes.sort(key=lambda n: (n["t0"], n["pitch"]))
    return notes


def chord_at_time(t: float, chord_map: list[dict]) -> dict | None:
    for ch in chord_map:
        if ch["t_start"] <= t <= ch["t_end"]:
            return ch
    if chord_map:
        return min(chord_map, key=lambda c: abs(0.5 * (c["t_start"] + c["t_end"]) - t))
    return None


def clean_midi_notes_with_chords(
    notes: list[dict],
    chord_map: list[dict],
    min_dur_s: float = 0.065,
    min_vel: int = 28,
    pitch_min: int = 40,
    pitch_max: int = 84,
) -> tuple[list[dict], dict]:
    """Limpia glitches audio-to-MIDI y corrige notas disonantes segun el mapa de acordes."""
    cleaned = []
    stats = {"raw": len(notes), "dropped_glitch": 0, "dropped_range": 0, "dropped_clash": 0, "snapped_chord": 0, "kept": 0}

    for n in notes:
        dur = float(n["t1"] - n["t0"])
        vel = int(n["vel"])
        pitch = int(n["pitch"])

        # 1. Eliminar glitches de tracking (notas micro-cortas o fantasmas muy debiles)
        if vel < min_vel or (dur < min_dur_s and vel < 65) or dur < 0.035:
            stats["dropped_glitch"] += 1
            continue

        # 2. Plegar o descartar saltos de octava absurdos de audio-to-MIDI
        if pitch < pitch_min or pitch > pitch_max:
            if pitch > pitch_max and (pitch - 12) <= pitch_max and vel >= 50:
                pitch -= 12
            elif pitch < pitch_min and (pitch + 12) >= pitch_min and vel >= 50:
                pitch += 12
            else:
                stats["dropped_range"] += 1
                continue

        # 3. Validar contra el acorde real del compas
        t_mid = 0.5 * (n["t0"] + n["t1"])
        ch = chord_at_time(t_mid, chord_map)
        if ch is not None:
            pcs = set(ch.get("pcs") or chord_pcs_from_label(ch.get("label", "")))
            allowed = set(ch.get("allowed_pcs", pcs)) | pcs
            pc = pitch % 12
            if pc not in allowed:
                # Si es un glitch debil fuera del acorde/escala -> eliminar
                if vel < 58 or dur < 0.14:
                    stats["dropped_clash"] += 1
                    continue
                # Si es una nota real mal rastreada por 1 semitono -> corregir al tono del acorde mas cercano
                best_p = None
                for delta in (-1, 1):
                    if ((pitch + delta) % 12) in pcs:
                        best_p = pitch + delta
                        break
                if best_p is not None:
                    pitch = best_p
                    stats["snapped_chord"] += 1
                else:
                    stats["dropped_clash"] += 1
                    continue

        cleaned.append({
            "t0": round(float(n["t0"]), 4),
            "t1": round(float(n["t1"]), 4),
            "dur": round(float(n["t1"] - n["t0"]), 4),
            "pitch": int(pitch),
            "note": midi_to_name(pitch),
            "vel": int(vel),
            "ch": int(n.get("ch", 0)),
        })

    # Deduplicar notas identicas superpuestas (tipico de Jam Origin cuando dos cuerdas disparan la misma nota)
    cleaned.sort(key=lambda x: (x["pitch"], x["t0"]))
    dedup = []
    for n in cleaned:
        if dedup and dedup[-1]["pitch"] == n["pitch"] and n["t0"] <= dedup[-1]["t1"] + 0.025:
            dedup[-1]["t1"] = max(dedup[-1]["t1"], n["t1"])
            dedup[-1]["dur"] = round(dedup[-1]["t1"] - dedup[-1]["t0"], 4)
            dedup[-1]["vel"] = max(dedup[-1]["vel"], n["vel"])
        else:
            dedup.append(n)
    dedup.sort(key=lambda x: (x["t0"], x["pitch"]))
    stats["kept"] = len(dedup)
    return dedup, stats


def build_clean_midi_item_block(
    proj: rpp_mod.Project,
    item: rpp_mod.Item,
    clean_notes: list[dict],
    ppq: int = 960,
) -> list[str]:
    """Re-escribe el bloque <ITEM> con un <SOURCE MIDI> limpio, sin loop y con SOFFS 0."""
    L = proj.lines
    src_a, src_b, _, _ = _item_midi_meta(proj, item)
    if src_a is None:
        return list(L[item.start:item.end])

    sec_per_qn = 60.0 / max(proj.bpm, 20.0)
    # Construir eventos absolutos en ticks relativos a item.position
    evts = []  # (tick, priority, status_hex, d1_hex, d2_hex)
    for n in clean_notes:
        if n["t1"] <= item.position or n["t0"] >= item.end_time:
            continue
        t0 = max(item.position, n["t0"])
        t1 = min(item.end_time, n["t1"])
        if t1 - t0 < 0.015:
            continue
        tk0 = max(0, int(round(((t0 - item.position) * item.rate / sec_per_qn) * ppq)))
        tk1 = max(tk0 + 20, int(round(((t1 - item.position) * item.rate / sec_per_qn) * ppq)))
        ch = int(n.get("ch", 0)) & 0x0F
        p_hex = f"{int(n['pitch']) & 0x7F:02x}"
        v_hex = f"{max(1, min(127, int(n['vel']))):02x}"
        evts.append((tk0, 1, f"{0x90 | ch:02x}", p_hex, v_hex))
        evts.append((tk1, 0, f"{0x80 | ch:02x}", p_hex, "00"))

    item_end_tick = max(1, int(round((item.length * item.rate / sec_per_qn) * ppq)))
    evts.sort(key=lambda e: (e[0], e[1]))

    ind_src = rpp_mod.indent_of(L[src_a])
    ind_ev = ind_src + "  "
    midi_lines = [
        f"{ind_src}<SOURCE MIDI",
        f"{ind_ev}HASDATA 1 {ppq} QN",
        f"{ind_ev}CCINTERP 32",
        f"{ind_ev}POOLEDEVTS {rpp_mod.new_guid()}",
    ]
    prev_tk = 0
    for tk, _, st_h, d1_h, d2_h in evts:
        dt = max(0, tk - prev_tk)
        midi_lines.append(f"{ind_ev}E {dt} {st_h} {d1_h} {d2_h}")
        prev_tk = tk
    # Evento final All-Notes-Off / End-of-item marker (b0 7b 00) como usa REAPER
    end_dt = max(0, item_end_tick - prev_tk)
    midi_lines.append(f"{ind_ev}E {end_dt} b0 7b 00")
    midi_lines.append(f"{ind_ev}GUIDDATA {rpp_mod.new_guid()}")
    midi_lines.append(f"{ind_src}>")

    # Reemplazar LOOP 1 -> LOOP 0, SOFFS -> 0 0 en el take activo, y <SOURCE MIDI>
    tk_start = item.take_segs[0][0] if item.take_segs else item.start
    tk_end = item.take_segs[-1][1] if item.take_segs else item.end
    out = []
    k = item.start
    while k < item.end:
        if k == src_a:
            out.extend(midi_lines)
            k = src_b
            continue
        line = L[k]
        s = line.strip()
        tok = rpp_mod.first_token(s)
        if k < tk_start and tok == "LOOP":
            out.append(rpp_mod.indent_of(line) + "LOOP 0")
        elif tk_start <= k < tk_end and tok == "SOFFS":
            out.append(rpp_mod.indent_of(line) + "SOFFS 0 0")
        else:
            out.append(line)
        k += 1
    return out


def load_chord_map_json(path: str) -> list[dict]:
    """Carga un mapa de acordes limpio desde JSON (compatible con vt_pitch y vt_tune)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    chords = data["chords"] if isinstance(data, dict) and "chords" in data else data
    out = []
    for ch in chords:
        lbl = str(ch["label"])
        pcs = [int(p) % 12 for p in (ch.get("pcs") or chord_pcs_from_label(lbl))]
        root = int(ch["root"]) % 12 if "root" in ch else (pcs[0] if pcs else 0)
        allowed = [int(p) % 12 for p in ch.get("allowed_pcs", pcs)]
        out.append({
            "bar": ch.get("bar"),
            "t_start": float(ch["t_start"]),
            "t_end": float(ch["t_end"]),
            "label": lbl,
            "root": root,
            "pcs": sorted(set(pcs)),
            "allowed_pcs": sorted(set(allowed) | set(pcs)),
            "key": ch.get("key", ""),
        })
    out.sort(key=lambda c: c["t_start"])
    return out
