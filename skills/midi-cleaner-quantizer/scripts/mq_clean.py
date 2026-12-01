#!/usr/bin/env python3
"""Limpieza, cuantizacion y sintesis de preview de piano para pistas MIDI en REAPER (.RPP)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import wave
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ALIGNER_DIR = os.path.expanduser("~/.gemini/config/skills/vocal-syllable-aligner/scripts")
if os.path.isdir(ALIGNER_DIR) and ALIGNER_DIR not in sys.path:
    sys.path.insert(0, ALIGNER_DIR)

import sa_rpp as rpp_mod

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
GRID_SUBDIVS = {"1/4": 1.0, "1/8": 2.0, "1/16": 4.0, "1/8T": 3.0}


def load_chord_map(path: str | None) -> list[dict]:
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("chords", [])


def active_chord_pcs(t: float, chords: list[dict]) -> set[int] | None:
    for ch in chords:
        t0 = ch.get("t_start", ch.get("t0", 0.0))
        t1 = ch.get("t_end", ch.get("t1", 0.0))
        if t0 <= t <= t1:
            pcs = ch.get("pcs")
            if pcs is not None:
                return set(int(p) % 12 for p in pcs)
    return None


def extract_midi_notes_from_track(proj: rpp_mod.Project, tr: rpp_mod.Track, region=None) -> list[dict]:
    ppq = 960.0
    bps = proj.bpm / 60.0
    notes = []
    i = tr.start
    while i < tr.end:
        if proj.lines[i].strip().startswith("<ITEM"):
            ie = rpp_mod.block_end(proj.lines, i)
            pos, ln, has_midi = 0.0, 0.0, False
            active = {}
            cur_tick = 0
            for j in range(i, ie):
                s = proj.lines[j].strip()
                if s.startswith("POSITION "): pos = float(s.split()[1])
                elif s.startswith("LENGTH "): ln = float(s.split()[1])
                elif s.startswith("HASDATA "):
                    p = s.split()
                    if len(p) >= 3: ppq = float(p[2])
                elif s.startswith("SOURCE MIDI"): has_midi = True
                elif s.startswith("E "):
                    p = s.split()
                    cur_tick += int(p[1])
                    st, d1 = int(p[2], 16), int(p[3], 16)
                    d2 = int(p[4], 16) if len(p) > 4 else 0
                    cmd = st & 0xF0
                    t_abs = pos + (cur_tick / ppq) / bps
                    if cmd == 0x90 and d2 > 0:
                        active[d1] = (t_abs, d2)
                    elif cmd == 0x80 or (cmd == 0x90 and d2 == 0):
                        if d1 in active:
                            ton, vel = active.pop(d1)
                            if region is None or (t_abs >= region[0] and ton <= region[1]):
                                notes.append({"t0": ton, "t1": t_abs, "pitch": d1, "vel": vel})
            i = ie
        else:
            i += 1
    notes.sort(key=lambda n: n["t0"])
    return notes


def clean_and_quantize_notes(
    notes: list[dict],
    grid_times: np.ndarray,
    chords: list[dict],
    min_dur_ms: float = 45.0,
    min_vel: int = 18,
    strength: float = 0.75,
) -> tuple[list[dict], dict]:
    min_dur_s = min_dur_ms / 1000.0
    out = []
    stats = {"total": len(notes), "glitches_removed": 0, "wrong_notes_fixed": 0, "quantized": 0}
    for n in notes:
        dur = n["t1"] - n["t0"]
        if dur < min_dur_s or n["vel"] < min_vel:
            stats["glitches_removed"] += 1
            continue
        t0, t1 = n["t0"], n["t1"]
        if len(grid_times) > 0 and strength > 0.0:
            gi = int(np.argmin(np.abs(grid_times - t0)))
            dt = float(grid_times[gi] - t0)
            if abs(dt) <= 0.120:
                shift = dt * strength
                t0 += shift
                t1 = max(t0 + min_dur_s, t1 + shift)
                stats["quantized"] += 1
        pitch = n["pitch"]
        pcs = active_chord_pcs(0.5 * (t0 + t1), chords)
        if pcs and (pitch % 12) not in pcs:
            # Buscar semitono vecino dentro del acorde
            for cand in (pitch - 1, pitch + 1):
                if (cand % 12) in pcs:
                    pitch = cand
                    stats["wrong_notes_fixed"] += 1
                    break
        out.append({"t0": t0, "t1": t1, "pitch": pitch, "vel": n["vel"]})
    return out, stats


def render_piano_wav(notes: list[dict], out_wav: str, t0: float, t1: float, sr: int = 22050):
    n_samp = max(1, int((t1 - t0) * sr))
    audio = np.zeros(n_samp, dtype=np.float64)
    for n in notes:
        ts, te = n["t0"], n["t1"]
        if te <= t0 or ts >= t1:
            continue
        i0 = max(0, int((ts - t0) * sr))
        i1 = min(n_samp, int((te - t0) * sr))
        if i1 <= i0 + 10:
            continue
        t = np.arange(i1 - i0) / sr
        freq = 440.0 * (2.0 ** ((n["pitch"] - 69) / 12.0))
        vel = n.get("vel", 80) / 127.0
        env = np.minimum(1.0, t / 0.012) * np.exp(-t * 2.2)
        rel_len = min(int(0.03 * sr), len(t))
        if rel_len > 0:
            env[-rel_len:] *= np.linspace(1.0, 0.0, rel_len)
        tone = (
            1.0 * np.sin(2 * np.pi * freq * t)
            + 0.45 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-t * 3.5)
            + 0.20 * np.sin(2 * np.pi * 3 * freq * t) * np.exp(-t * 5.0)
        )
        audio[i0:i1] += vel * 0.25 * env * tone
    audio = audio / (np.max(np.abs(audio)) + 1e-9) * 0.85
    pcm = (np.clip(audio, -0.99, 0.99) * 32767.0).astype(np.int16)
    with wave.open(out_wav, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser(description="Limpieza y cuantizacion MIDI para REAPER (.RPP)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("analyze", "clean"):
        p = sub.add_parser(name)
        p.add_argument("rpp")
        p.add_argument("--tracks", required=True, nargs="+")
        p.add_argument("--chord-map", default=None)
        p.add_argument("--grid", choices=list(GRID_SUBDIVS.keys()), default="1/16")
        p.add_argument("--strength", type=float, default=0.75)
        p.add_argument("--min-dur-ms", type=float, default=45.0)
        p.add_argument("--region", nargs=2, type=float, default=None)
        p.add_argument("--preview-wav", default=None)
    args = ap.parse_args()

    proj = rpp_mod.Project(args.rpp)
    chords = load_chord_map(args.chord_map)
    t0, t1 = (args.region[0], args.region[1]) if args.region else (0.0, 1200.0)
    grid_times = proj.beat_times(t0, t1, subdiv=GRID_SUBDIVS[args.grid])

    all_notes = []
    for tid in args.tracks:
        tr = proj.find_track(tid)
        notes = extract_midi_notes_from_track(proj, tr, region=args.region)
        cleaned, st = clean_and_quantize_notes(
            notes, grid_times, chords, min_dur_ms=args.min_dur_ms, strength=args.strength
        )
        print(f"T{tr.index:02d} ({tr.name}): total={st['total']} -> limpias={len(cleaned)} "
              f"(glitches={st['glitches_removed']}, notas_corregidas={st['wrong_notes_fixed']}, cuantizadas={st['quantized']})")
        all_notes.extend(cleaned)

    if args.preview_wav and all_notes:
        render_piano_wav(all_notes, args.preview_wav, t0, t1)
        print(f"Preview piano guardado en: {args.preview_wav}")


if __name__ == "__main__":
    main()
