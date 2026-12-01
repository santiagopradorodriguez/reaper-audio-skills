#!/usr/bin/env python3
"""Motor CLI de afinacion vocal profesional V6 PRO para REAPER (.RPP).

Mejoras V6 PRO:
1. Referencia armonica exacta por compas/palabra desde --chord-map JSON o pistas --midi-harmony
   (con parser REAPER multi-take/SOFFS/LOOP en vt_midi.py), sin depender de guitarras distorsionadas.
2. Nuevo selector --voice-role (auto | lead | double | harmony) con Viterbi de conduccion de voces
   (voice-leading): corrige notas estables fuera del acorde real y elimina choques de 2da menor/tritono
   contra Lead respetando el registro propio de cada voz secundaria (T07, T08, T09).
3. Curva <PITCHENV> continua a nivel de pista recortada sin caidas a 0.0 entre cortes de items.
4. Preview auditivo real con sintesis vocal TD-PSOLA (sincrona al pulso glotal, sin subarmonicos falsos).
5. Subcomando `clean-midi` para limpiar pistas audio-to-MIDI (Jam Origin) y synths directo en el .RPP.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import wave

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SIBLING_ALIGNER = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "vocal-syllable-aligner", "scripts"))
HOME_ALIGNER = os.path.expanduser("~/.gemini/config/skills/vocal-syllable-aligner/scripts")
for d in (SCRIPT_DIR, SIBLING_ALIGNER, HOME_ALIGNER):
    if os.path.isdir(d) and d not in sys.path:
        sys.path.insert(0, d)

import sa_audio as aud
import sa_rpp as rpp_mod
import vt_midi as vtm
import vt_pitch as vtp


def track_to_clips(tr: rpp_mod.Track) -> list[aud.Clip]:
    return [
        aud.Clip(
            position=it.position,
            length=it.length,
            file=it.file,
            soffs=it.soffs,
            rate=it.rate,
            fadein=it.fadein,
            fadeout=it.fadeout,
        )
        for it in tr.items
        if it.playable
    ]


def span_of_tracks(tracks: list[rpp_mod.Track], region=None) -> tuple[float, float]:
    if region is not None:
        return max(0.0, float(region[0])), float(region[1])
    starts, ends = [], []
    for tr in tracks:
        for it in tr.items:
            if it.playable:
                starts.append(it.position)
                ends.append(it.end_time)
    if not starts:
        return 0.0, 1.0
    return max(0.0, min(starts) - 0.1), max(ends) + 0.25


def build_pitchenv_lines(pts: list[tuple[float, float, int]], indent: str = "      ") -> list[str]:
    out = [
        f"{indent}<PITCHENV",
        f"{indent}  EGUID {rpp_mod.new_guid()}",
        f"{indent}  ACT 1 -1",
        f"{indent}  VIS 1 1 1",
        f"{indent}  LANEHEIGHT 0 0",
        f"{indent}  ARM 0",
        f"{indent}  DEFSHAPE 2 -1 -1",
    ]
    for pt in pts:
        t_rel, st = pt[0], pt[1]
        shape = pt[2] if len(pt) >= 3 else 2
        out.append(f"{indent}  PT {t_rel:.6f} {st:.5f} {int(shape)}")
    out.append(f"{indent}>")
    return out


def inject_pitchenv_in_item(lines: list[str], item: rpp_mod.Item, pts: list[tuple[float, float, int]]) -> list[str]:
    ind = rpp_mod.indent_of(lines[item.start]) + "  "
    env_lines = build_pitchenv_lines(pts, indent=ind) if pts else []

    if not item.take_segs:
        blk = list(lines[item.start:item.end])
        return blk[:-1] + env_lines + [blk[-1]]

    tk_start = item.take_segs[0][0]
    tk_end = item.take_segs[-1][1]
    out = list(lines[item.start:tk_start])
    i = tk_start
    while i < tk_end:
        if lines[i].strip().startswith("<PITCHENV"):
            i = rpp_mod.block_end(lines, i)
            continue
        out.append(lines[i])
        i += 1
    out.extend(env_lines)
    out.extend(lines[tk_end:item.end])
    return out


def write_wav16(path: str, data: np.ndarray, sr: int):
    x = np.clip(data, -0.999, 0.999)
    pcm = (x * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1 if pcm.ndim == 1 else pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def infer_voice_role(tr_name: str, has_lead: bool) -> str:
    nm = (tr_name or "").lower()
    if "lead" in nm or not has_lead:
        return "lead"
    if "armon" in nm or "harm" in nm or "coro" in nm or "choir" in nm or "doble" in nm:
        return "harmony"
    return "harmony"


def chords_from_midi_tracks(proj: rpp_mod.Project, midi_tracks: list[rpp_mod.Track], t0: float, t1: float) -> list[dict]:
    """Construye una secuencia de acordes por compas directamente desde pistas MIDI limpias."""
    all_notes = []
    for tr in midi_tracks:
        all_notes.extend(vtm.extract_track_midi_notes(proj, tr, t_min=t0, t_max=t1))
    if not all_notes:
        return []
    bar_s = (60.0 / max(proj.bpm, 20.0)) * float(proj.ts_num)
    b0 = int(np.floor(t0 / bar_s))
    b1 = int(np.ceil(t1 / bar_s))
    chords = []
    for bi in range(b0, b1):
        ta, tb = bi * bar_s, (bi + 1) * bar_s
        w = np.zeros(12, dtype=np.float64)
        for n in all_notes:
            ov = min(tb, n["t1"]) - max(ta, n["t0"])
            if ov > 0 and n["vel"] >= 28 and n["dur"] >= 0.055:
                w[n["pitch"] % 12] += ov * (n["vel"] / 127.0)
        if w.sum() < 1e-4:
            continue
        # Mejor plantilla de acorde
        best_lbl, best_pcs, best_sc = "N/C", [], -1.0
        wn = w / (np.linalg.norm(w) + 1e-9)
        for lbl, pcs in vtm.CHORD_TEMPLATES.items():
            vec = np.zeros(12, dtype=np.float64)
            for pc in pcs:
                vec[pc] = 1.0
            vec /= np.linalg.norm(vec)
            sc = float(np.dot(wn, vec))
            if sc > best_sc:
                best_sc, best_lbl, best_pcs = sc, lbl, pcs
        chords.append({
            "bar": bi,
            "t_start": round(ta, 4),
            "t_end": round(tb, 4),
            "label": best_lbl,
            "root": best_pcs[0] if best_pcs else 0,
            "pcs": sorted(set(best_pcs)),
            "allowed_pcs": sorted(set(best_pcs)),
        })
    return chords


def cmd_inspect(args):
    proj = rpp_mod.Project(args.rpp)
    print(f"Proyecto: {proj.path} ({len(proj.tracks)} pistas | {proj.bpm:.2f} BPM {proj.ts_num}/{proj.ts_den})")
    for tr in proj.tracks:
        play = [it for it in tr.items if it.playable]
        m_its = [it for it in tr.items if "MIDI" in it.source_type.upper()]
        span = f"{min(i.position for i in tr.items):.2f}s .. {max(i.end_time for i in tr.items):.2f}s" if tr.items else "vacia"
        print(f"  T{tr.index:02d} | {tr.name!r:28} | audio={len(play):3d} midi={len(m_its):2d} | {tr.mutesolo:15} | ({span})")


def cmd_clean_midi(args):
    proj = rpp_mod.Project(args.rpp)
    chord_map = vtm.load_chord_map_json(args.chord_map)
    t0, t1 = (float(args.region[0]), float(args.region[1])) if args.region else (0.0, 1e9)
    tracks = [proj.find_track(t) for t in args.tracks]

    rpp_edits = []
    backup_blocks = []
    exported = {}

    for tr in tracks:
        raw_notes = vtm.extract_track_midi_notes(proj, tr, t_min=t0, t_max=t1)
        clean_notes, stats = vtm.clean_midi_notes_with_chords(raw_notes, chord_map)
        exported[f"T{tr.index:02d}_{tr.name}"] = clean_notes
        print(
            f"MIDI T{tr.index:02d} ({tr.name}): raw={stats['raw']} -> clean={stats['kept']} "
            f"(glitches={stats['dropped_glitch']}, clash={stats['dropped_clash']}, "
            f"range={stats['dropped_range']}, snapped={stats['snapped_chord']})"
        )
        if not args.dry_run:
            if not args.no_backup_track:
                backup_blocks.extend(proj.backup_track_lines(tr, f"{tr.name} (Backup Pre-MIDI-Clean)"))
            for it in tr.items:
                if it.mute or it.end_time < t0 or it.position > t1 or "MIDI" not in it.source_type.upper():
                    continue
                new_blk = vtm.build_clean_midi_item_block(proj, it, clean_notes)
                rpp_edits.append((it.start, it.end, new_blk))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(exported, f, indent=2, ensure_ascii=False)
        print(f"JSON MIDI limpio guardado en: {args.json_out}")

    if not args.dry_run and rpp_edits:
        if backup_blocks:
            last_close = len(proj.lines) - 1
            while last_close >= 0 and proj.lines[last_close].strip() != ">":
                last_close -= 1
            rpp_edits.append((last_close, last_close, backup_blocks))
        out_rpp = args.out or proj.path
        if out_rpp == proj.path:
            bak = proj.path + ".pre-midi-clean.bak"
            if not os.path.exists(bak):
                proj.save(bak, proj.lines)
        proj.save(out_rpp, proj.apply(rpp_edits))
        print(f"Proyecto con MIDI limpio guardado en: {out_rpp}")


def run_tuner(args, apply_changes: bool):
    proj = rpp_mod.Project(args.rpp)
    v_tracks = [proj.find_track(v) for v in args.vocals]
    h_tracks = [proj.find_track(h) for h in args.harmony] if args.harmony else v_tracks
    m_tracks = [proj.find_track(m) for m in args.midi_harmony] if args.midi_harmony else []

    t0, t1 = span_of_tracks(v_tracks, region=args.region)
    sr = 24000

    # 1. Analisis armonico: prioridad 1 = --chord-map, 2 = --midi-harmony, 3 = audio --harmony
    h_clips = []
    for tr in h_tracks:
        h_clips.extend(track_to_clips(tr))
    h_x = aud.render(h_clips, sr, t0, t1) if h_clips else np.zeros(max(1, int((t1 - t0) * sr)), dtype=np.float32)
    chroma, bass_chroma, chroma_times = vtp.chroma_from_audio(h_x, sr, hop_s=0.10, win_s=0.35)
    chroma_times = chroma_times + t0

    if args.key:
        g_root, g_mode = vtp.parse_key_string(args.key)
        g_corr = 1.0
        key_segs = [{"t_start": t0, "t_end": t1, "root": g_root, "mode": g_mode, "label": f"{vtp.NOTE_NAMES[g_root]} {g_mode}"}]
    else:
        g_root, g_mode, g_corr = vtp.detect_global_key(chroma, bass_chroma=bass_chroma)
        key_segs = vtp.detect_local_key_segments(chroma, bass_chroma, chroma_times, window_s=5.0, step_s=1.5)

    has_auth_chords = False
    if args.chord_map:
        chords = vtm.load_chord_map_json(args.chord_map)
        has_auth_chords = True
        print(f"Referencia armonica autoritativa (--chord-map): {len(chords)} acordes cargados desde {args.chord_map}")
    elif m_tracks:
        chords = chords_from_midi_tracks(proj, m_tracks, t0, t1)
        has_auth_chords = bool(chords)
        print(f"Referencia armonica MIDI (--midi-harmony): {len(chords)} acordes extraidos")
    else:
        bar_grid = proj.beat_times(t0, t1, subdiv=0.5)
        chords = vtp.detect_chord_sequence(
            chroma, chroma_times, key_segs, g_root, g_mode, bass_chroma=bass_chroma, bar_times=bar_grid
        )

    # 2. Pista Lead de referencia para conduccion armonica de voces secundarias
    lead_midi_ref = None
    if args.lead:
        l_tr = proj.find_track(args.lead)
        l_x = aud.render(track_to_clips(l_tr), sr, t0, t1)
        lt, lf0, lv = vtp.extract_f0(l_x, sr, hop_ms=10.0, fmin=args.fmin, fmax=args.fmax)
        lead_midi_ref = np.where((lv >= 0.40) & (lf0 > 0.0), vtp.hz_to_midi(np.maximum(lf0, 1.0)), np.nan)
        print(f"Pista Lead de referencia: T{l_tr.index} ({l_tr.name})")

    rpp_edits = []
    backup_blocks = []
    summary = {"chords_source": "chord_map" if args.chord_map else ("midi" if m_tracks else "audio"), "tracks": []}

    for v_tr in v_tracks:
        v_x = aud.render(track_to_clips(v_tr), sr, t0, t1)
        times, f0, voicing = vtp.extract_f0(v_x, sr, hop_ms=10.0, fmin=args.fmin, fmax=args.fmax)
        times = times + t0

        v_role = args.voice_role if args.voice_role != "auto" else infer_voice_role(v_tr.name, has_lead=bool(args.lead))
        l_ref = lead_midi_ref if (lead_midi_ref is not None and v_role != "lead" and len(lead_midi_ref) == len(times)) else None

        notes, t_tr, m_raw = vtp.solve_track_notes_v6(
            times, f0, voicing, t0, t1,
            chroma, bass_chroma, chroma_times, chords, key_segs,
            g_root, g_mode, voice_role=v_role,
            harmony_mode=args.harmony_mode,
            has_authoritative_chords=has_auth_chords,
            strength=args.strength,
            deadzone_cents=args.deadzone_cents,
            max_correction_cents=args.max_correction_cents,
            lead_midi=l_ref,
        )
        track_curve = vtp.build_continuous_pitch_curve(
            notes, t_tr, m_raw,
            strength=args.strength,
            vibrato_preserve=args.vibrato_preserve,
            deadzone_cents=args.deadzone_cents,
            transition_ms=args.transition_ms,
        )

        items_modified = 0
        for it in v_tr.items:
            if not it.playable or it.end_time < t0 or it.position > t1:
                continue
            item_pts = vtp.slice_curve_to_item(track_curve, it.position, it.length)
            if apply_changes and item_pts:
                rpp_edits.append((it.start, it.end, inject_pitchenv_in_item(proj.lines, it, item_pts)))
                items_modified += 1

        cents = [abs(nl["shift_cents"]) for nl in notes]
        med_c = float(np.median(cents)) if cents else 0.0
        max_c = float(np.max(cents)) if cents else 0.0
        h_fixes = sum(1 for nl in notes if nl["role"] in ("chord_voice_fix", "harmony_clash_fix", "double_lock"))
        warns = [nl for nl in notes if nl.get("warning")]
        print(
            f"\nVoz T{v_tr.index} ({v_tr.name} | role={v_role}): "
            f"{len(notes)} notas | harmony_fixes={h_fixes} | alertas={len(warns)} | "
            f"corr med={med_c:.1f}c max={max_c:.1f}c"
        )

        if args.preview_wav:
            tuned_v = vtp.render_pitch_preview(v_x, sr, t0, track_curve, f0_times=times, f0_hz=f0, voicing=voicing)
            wav_out = args.preview_wav if len(v_tracks) == 1 else args.preview_wav.replace(".wav", f"_T{v_tr.index}.wav")
            write_wav16(wav_out, tuned_v, sr)
            print(f"  Preview TD-PSOLA: {wav_out}")

        if apply_changes and items_modified > 0 and not args.no_backup_track:
            backup_blocks.extend(proj.backup_track_lines(v_tr, f"{v_tr.name or f'Track {v_tr.index}'} (Backup Pre-Tune V6)"))

        summary["tracks"].append({
            "track": v_tr.index,
            "name": v_tr.name,
            "voice_role": v_role,
            "notes": len(notes),
            "harmony_fixes": h_fixes,
            "audit_warnings": len(warns),
            "median_cents": round(med_c, 1),
            "max_cents": round(max_c, 1),
            "items_tuned": items_modified,
        })

    if apply_changes and rpp_edits:
        if backup_blocks:
            last_close = len(proj.lines) - 1
            while last_close >= 0 and proj.lines[last_close].strip() != ">":
                last_close -= 1
            rpp_edits.append((last_close, last_close, backup_blocks))
        out_rpp = args.out or proj.path
        if out_rpp == proj.path:
            bak_file = proj.path + ".pre-tune-v6.bak"
            if not os.path.exists(bak_file):
                proj.save(bak_file, proj.lines)
        proj.save(out_rpp, proj.apply(rpp_edits))
        print(f"\nProyecto afinado V6 PRO guardado en: {out_rpp}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(description="Afinador vocal V6 PRO (Voice-Leading Viterbi + MIDI/ChordMap + TD-PSOLA)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Listar pistas, tempo e items (audio/MIDI) del proyecto .RPP")
    p_ins.add_argument("rpp")

    p_cm = sub.add_parser("clean-midi", help="Limpiar pistas MIDI (glitches audio-to-MIDI) segun un chord-map JSON")
    p_cm.add_argument("rpp")
    p_cm.add_argument("--tracks", required=True, nargs="+", help="Indices o nombres de pistas MIDI (ej. 11 14 15 22)")
    p_cm.add_argument("--chord-map", required=True, help="JSON con mapa de acordes reales por compas")
    p_cm.add_argument("--region", nargs=2, type=float, default=None, help="Rango opcional: T_START T_END (s)")
    p_cm.add_argument("--out", default=None, help="Ruta de salida .RPP")
    p_cm.add_argument("--json-out", default=None, help="Exportar eventos MIDI limpios a JSON")
    p_cm.add_argument("--no-backup-track", action="store_true")
    p_cm.add_argument("--dry-run", action="store_true")

    for name, help_txt in [
        ("analyze", "Analizar armonia, voice-leading y f0 sin modificar el .RPP"),
        ("tune", "Afinar con voice-leading armonico y escribir <PITCHENV> continuo en el .RPP"),
    ]:
        p = sub.add_parser(name, help=help_txt)
        p.add_argument("rpp")
        p.add_argument("--vocals", required=True, nargs="+")
        p.add_argument("--voice-role", choices=["auto", "lead", "double", "harmony"], default="auto")
        p.add_argument("--lead", default=None, help="Pista Lead de referencia para armonias/doblajes")
        p.add_argument("--chord-map", default=None, help="JSON con acordes reales compas a compas (prioridad maxima)")
        p.add_argument("--midi-harmony", nargs="+", default=None, help="Pistas MIDI limpias del .RPP para extraer acordes")
        p.add_argument("--harmony", nargs="+", default=None, help="Pistas de audio de referencia armonica")
        p.add_argument("--harmony-mode", choices=["local", "chromatic", "global"], default="local")
        p.add_argument("--key", default=None)
        p.add_argument("--region", nargs=2, type=float, default=None)
        p.add_argument("--strength", type=float, default=0.84)
        p.add_argument("--vibrato-preserve", type=float, default=0.92)
        p.add_argument("--deadzone-cents", type=float, default=12.0)
        p.add_argument("--max-correction-cents", type=float, default=None)
        p.add_argument("--transition-ms", type=float, default=55.0)
        p.add_argument("--fmin", type=float, default=75.0)
        p.add_argument("--fmax", type=float, default=650.0)
        p.add_argument("--no-backup-track", action="store_true")
        p.add_argument("--out", default=None)
        p.add_argument("--preview-wav", default=None)
        p.add_argument("--json-out", default=None)

    args = ap.parse_args()
    if args.cmd == "inspect":
        cmd_inspect(args)
    elif args.cmd == "clean-midi":
        cmd_clean_midi(args)
    else:
        run_tuner(args, apply_changes=(args.cmd == "tune"))


if __name__ == "__main__":
    main()
