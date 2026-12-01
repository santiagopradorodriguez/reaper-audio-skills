#!/usr/bin/env python3
"""Recorreccion quirurgica por palabra aislada (vt_word_patch.py) para vocal-pitch-tuner V15.
Permite corregir notas puntuales indicando pista + palabra (o ventana de segundos) + nota objetivo,
sin alterar el resto de la cancion, manteniendo Rescue-Lock y 0 saltos bruscos QA.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
import numpy as np

sys.path.insert(0, os.path.abspath("work/voces/scripts/vocal-syllable-aligner/scripts"))
sys.path.insert(0, os.path.abspath("skills/user/vocal-pitch-tuner/scripts"))
sys.path.insert(0, os.path.abspath("work"))

import sa_rpp as rpp_mod
import vt_pitch as vtp
import vt_tune as vtt
import extract_melody_t06 as em
import tuner_v11_praat as v11
import smooth_backing_cuts_v15 as v15
import build_v15_1_rescue_lock as v151
import run_tuner_auditor_loop as qa


def note_name_to_midi(name: str) -> int:
    s = name.strip()
    pc_s, oct_s = s[:-1], s[-1]
    return em.NOTE_NAMES.index(pc_s) + (int(oct_s) + 1) * 12


def apply_word_patches(word_map: dict, patches: list[dict]) -> list[str]:
    """Aplica parches {'track': 'T08', 't_start': ..., 't_end': ..., 'target': 'B3', 'word': 'nunca'}."""
    affected_tracks = set()
    for p in patches:
        vid = p["track"]
        t0, t1 = float(p["t_start"]), float(p["t_end"])
        tgt_name = p["target"]
        tgt_m = note_name_to_midi(tgt_name)
        hits = 0
        for n in word_map["tracks"][vid]:
            if n["t1"] >= t0 and n["t0"] <= t1:
                orig_m = note_name_to_midi(n["orig"])
                n["target"] = tgt_name
                n["shift_c"] = round((tgt_m - orig_m) * 100.0, 1)
                hits += 1
        affected_tracks.add(vid)
        print(f"  [PATCH] {vid} ({p.get('label', '')} {t0:.2f}-{t1:.2f}s) -> {tgt_name} ({hits} segmentos parcheados)")
    return sorted(affected_tracks)


def main():
    os.makedirs("work/v15_2", exist_ok=True)
    out_dir = "artifacts/file_generation/ttl=63d/output"
    sr = 24000
    t_wav_start = 546.0

    with open("work/v14_studio/mapa_palabras_notas_V14.json", "r", encoding="utf-8") as f:
        wm = json.load(f)

    # Parches quirurgicos exactos para las 3 frases reportadas por el productor:
    patches = [
        {"track": "T08", "t_start": 579.70, "t_end": 580.15, "target": "E4",  "label": "no conseguirás [C#m]"},
        {"track": "T08", "t_start": 588.60, "t_end": 589.55, "target": "B3",  "label": "será porque nunca [Bm->Em]"},
        {"track": "T08", "t_start": 599.00, "t_end": 599.80, "target": "F#4", "label": "un corazón [G#m]"},
        {"track": "T08", "t_start": 600.00, "t_end": 600.42, "target": "D4",  "label": "corazón [D]"},
    ]

    print("=== APLICANDO PARCHES QUIRURGICOS POR PALABRA AISLADA ===")
    affected = apply_word_patches(wm, patches)

    # Guardar mapa actualizado
    wm_out = "work/v15_2/mapa_palabras_notas_V15_2.json"
    with open(wm_out, "w", encoding="utf-8") as f:
        json.dump(wm, f, indent=2, ensure_ascii=False)

    # Reconstruir SOLO la pista parcheada (T08) en V15_1_RESCUE_LOCK.rpp -> V15_2_WORD_PATCH.rpp
    proj = rpp_mod.Project("work/v15_1/yo_no_puedo_elegir_V15_1_RESCUE_LOCK.rpp")
    rpp_edits = []

    specs = {
        "T06": ("6", "work/voces/wav_post_alineacion_sin_tune/T06_VOZ_Lead_Centro_POST_ALIGN.wav", 120.0, 460.0, False, 0.88, 0.85),
        "T07": ("7", "work/voces/wav_post_alineacion_sin_tune/T07_VOZ_Doble_R_POST_ALIGN.wav",     120.0, 460.0, True,  0.96, 0.65),
        "T08": ("8", "work/voces/wav_post_alineacion_sin_tune/T08_VOZ_Doble_L_POST_ALIGN.wav",     135.0, 560.0, True,  0.96, 0.65),
        "T09": ("9", "work/voces/wav_post_alineacion_sin_tune/T09_VOZ_Armonia_Centro_POST_ALIGN.wav", 90.0, 400.0, True,  0.96, 0.65),
    }

    tuned = {}
    for vid, (tidx, wpath, fmin, fmax, do_soft, b_str, b_vib) in specs.items():
        x, _ = em.load_wav_mono(wpath)
        if do_soft:
            x, _, _ = v15.soften_abrupt_audio_cuts(x, sr, fadeout_ms=90.0, fadein_ms=26.0)
        tw, f0, v, _, _ = v11.extract_f0_praat(x, sr, hop_s=0.010, fmin=fmin, fmax=fmax)
        ta = tw + t_wav_start
        pts = v151.build_rescue_lock_curve(wm["tracks"][vid], ta, f0, v, base_strength=b_str, base_vib=b_vib)
        if vid in affected:
            tr = proj.find_track(tidx)
            for it in tr.items:
                if it.end_time < 546.0 or it.position > 658.0:
                    continue
                item_pts = vtp.slice_curve_to_item(pts, it.position, it.length)
                rpp_edits.append((it.start, it.end, vtt.inject_pitchenv_in_item(proj.lines, it, item_pts)))
        tuned[vid] = v11.render_praat_psola(x, sr, t_wav_start, pts, fmin=fmin, fmax=fmax)

    out_rpp = "work/v15_2/yo_no_puedo_elegir_V15_2_WORD_PATCH.rpp"
    proj.save(out_rpp, proj.apply(rpp_edits))
    rep = qa.audit_rpp_dict(out_rpp)
    print(f"QA V15.2: verdict={rep['verdict']} | balanced={rep['balanced']} | abrupt_jumps={rep['total_abrupt_jumps']}")
    assert rep["verdict"] == "APROBADO"

    zip_path = os.path.join(out_dir, "paquete_V15_2_WORD_PATCH_rpp_midi_palabras.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(out_rpp, arcname="yo_no_puedo_elegir_V15_2_WORD_PATCH.rpp")
        zf.write("work/v11/teclado_midi_limpio_V11.mid", arcname="teclado_midi_limpio_V11.mid")
        zf.write(wm_out, arcname="mapa_palabras_notas_V15_2.json")

    # Preview focalizado de 24s (578.0..601.5s) cubriendo las 3 palabras parcheadas:
    # 'no conseguirás' (579s) + 'será porque nunca' (587-589s) + 'ni siquiera / un corazón' (596-600.5s)!
    piano_st = em.decode_audio_stereo("downloads/preview_piano_midi_limpio_V11.mp3", sr=sr)
    n_len = len(tuned["T06"])
    piano_aligned = np.zeros((n_len, 2), dtype=np.float32)
    off_s = int(round((548.31 - 0.500 - t_wav_start) * sr))
    copy_len = min(len(piano_st), n_len - off_s)
    piano_aligned[off_s:off_s + copy_len] = piano_st[:copy_len]
    s0, s1 = max(0, off_s), n_len

    def norm(a, lvl=0.72):
        pk = float(np.max(np.abs(a)))
        return a * (lvl / max(pk, 1e-6))

    n6 = norm(tuned["T06"][s0:s1], 0.68)
    n7 = norm(tuned["T07"][s0:s1], 0.60)
    n8 = norm(tuned["T08"][s0:s1], 0.64)
    n9 = norm(tuned["T09"][s0:s1], 0.64)

    m0 = int(round((578.0 - t_wav_start) * sr)) - s0
    m1 = int(round((601.5 - t_wav_start) * sr)) - s0
    clip = np.zeros((m1 - m0, 2), dtype=np.float32)
    clip[:, 0] = 0.34 * piano_aligned[s0+m0:s0+m1, 0] + 0.56 * n6[m0:m1] + 0.22 * n7[m0:m1] + 0.70 * n8[m0:m1] + 0.44 * n9[m0:m1]
    clip[:, 1] = 0.34 * piano_aligned[s0+m0:s0+m1, 1] + 0.56 * n6[m0:m1] + 0.66 * n7[m0:m1] + 0.22 * n8[m0:m1] + 0.44 * n9[m0:m1]
    if float(np.max(np.abs(clip))) > 0.95: clip *= (0.94 / float(np.max(np.abs(clip))))
    em.write_wav_stereo("work/v15_2/clip_3palabras.wav", clip, sr)
    p_clip = os.path.join(out_dir, "preview_3_PALABRAS_PARCHEADAS_V15_2_vs_piano.mp3")
    em.wav_to_mp3("work/v15_2/clip_3palabras.wav", p_clip)

    print(f"\nGenerados V15.2:\n  {zip_path}\n  {p_clip}")


if __name__ == "__main__":
    main()
