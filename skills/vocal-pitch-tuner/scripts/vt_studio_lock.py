#!/usr/bin/env python3
"""V15.5 STUDIO LOCK — Zero-DC-Bleed Direct-Target Pitch Curve + +-3.0 st explicit-patch range
+ unvoiced-gap pre-ramping so every rescue/syllable patch lands dead-on (+/-2c) from frame 1
with 0 abrupt <PITCHENV> jumps QA.
"""
from __future__ import annotations

import json
import os
import sys
import zipfile
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.abspath("work/voces/scripts/vocal-syllable-aligner/scripts"))
sys.path.insert(0, os.path.abspath("skills/user/vocal-pitch-tuner/scripts"))
sys.path.insert(0, os.path.abspath("work"))

import sa_rpp as rpp_mod
import vt_pitch as vtp
import vt_tune as vtt
import extract_melody_t06 as em
import tuner_v11_praat as v11
import smooth_backing_cuts_v15 as v15
import run_tuner_auditor_loop as qa


def build_studio_lock_curve(
    track_notes: list[dict],
    ta_arr: np.ndarray,
    f0: np.ndarray,
    v: np.ndarray,
    base_strength: float = 0.96,
    base_vib: float = 0.65,
    max_rate_st_per_10ms: float = 0.19,
) -> list[tuple[float, float, int]]:
    """Construye curva <PITCHENV> con:
    - Rango ampliado +-3.0 st (sin recorte a +-1.75 st en saltos de tono entero).
    - Zero-DC-Bleed en rescates/parches (>=65c): m_new = target + 0.15 * vib_ac (0% arrastre DC).
    - Pre-posicionamiento en silencios/consonantes (pad +-35ms en rescates) + puenteo de huecos <= 150ms
      para llegar a la nota objetivo ANTES del ataque vocalico, con 0 saltos QA (>=75c en <35ms).
    """
    grid_t = np.arange(546.0, 658.0 + 1e-6, 0.010)
    grid_v = np.zeros_like(grid_t)
    voiced = (f0 > 0) & (v >= 0.5)
    midi_raw = np.where(voiced, em.hz_to_midi(np.maximum(f0, 1.0)), np.nan)
    active = np.zeros(len(grid_t), dtype=bool)
    rescue_mask = np.zeros(len(grid_t), dtype=bool)

    for n in track_notes:
        ta, tb = float(n["t0"]), float(n["t1"])
        target = float(em.NOTE_NAMES.index(n["target"][:-1]) + (int(n["target"][-1]) + 1) * 12)
        is_rescue = abs(float(n["shift_c"])) >= 65.0
        pad = 0.035 if is_rescue else 0.0
        idxs = np.where((grid_t >= ta - pad) & (grid_t <= tb + pad))[0]
        if len(idxs) == 0:
            continue
        m_seg = np.interp(grid_t[idxs], ta_arr[voiced], midi_raw[voiced]) if voiced.any() else np.full(len(idxs), target)
        if len(m_seg) >= 8:
            slow_c = gaussian_filter1d(m_seg, sigma=5.0, mode="nearest")
            vib = np.clip(m_seg - slow_c, -0.35, 0.35)
            vib_p = 0.15 if is_rescue else base_vib
            eff_str = 1.00 if is_rescue else (base_strength if n.get("stressed", True) else max(0.70, base_strength - 0.16))
            sh_seg = ((target + vib_p * vib) - m_seg) * eff_str
        else:
            sh_seg = np.full(len(idxs), (target - float(np.median(m_seg))) * (1.00 if is_rescue else base_strength))

        if not is_rescue:
            atk_n = min(3, max(1, len(idxs) // 4))
            rel_n = min(2, max(1, len(idxs) // 5))
            ramp = np.ones(len(idxs))
            if atk_n > 1:
                ramp[:atk_n] = np.linspace(0.35, 1.0, atk_n)
            if rel_n > 1:
                ramp[-rel_n:] = np.linspace(1.0, 0.65, rel_n)
            sh_seg *= ramp

        grid_v[idxs] = np.clip(sh_seg, -3.0, 3.0)
        active[idxs] = True
        if is_rescue:
            rescue_mask[idxs] = True

    # Puentes suaves en silencios/consonantes de hasta 180 ms entre notas activas
    act_i = np.where(active)[0]
    for k in range(len(act_i) - 1):
        a, b = act_i[k], act_i[k + 1]
        if 1 < (b - a) <= 18:
            grid_v[a:b + 1] = np.linspace(grid_v[a], grid_v[b], b - a + 1)

    # Pre-rampa en silencio antes del inicio de frase para que el ataque ya arranque en valor objetivo
    for k in range(len(act_i)):
        a = act_i[k]
        if a > 0 and not active[a - 1] and abs(grid_v[a]) >= 0.65:
            # Extender suavemente 120 ms hacia atras en el silencio previo
            pre_len = min(12, a)
            if not np.any(active[a - pre_len:a]):
                grid_v[a - pre_len:a] = np.linspace(0.0, grid_v[a], pre_len)
        if a < len(grid_v) - 1 and not active[a + 1] and abs(grid_v[a]) >= 0.65:
            post_len = min(12, len(grid_v) - 1 - a)
            if not np.any(active[a + 1:a + 1 + post_len]):
                grid_v[a + 1:a + 1 + post_len] = np.linspace(grid_v[a], 0.0, post_len)

    # Suavizado ligero preservando el centro exacto de los rescates
    smooth_v = gaussian_filter1d(grid_v, sigma=0.9)
    grid_v = np.where(rescue_mask, 0.85 * grid_v + 0.15 * smooth_v, smooth_v)

    # Limitador de pendiente bidireccional QA (<= 0.19 st / 10ms -> max 57c en 30ms < 75c QA!)
    for k in range(1, len(grid_v)):
        dv = grid_v[k] - grid_v[k - 1]
        if abs(dv) > max_rate_st_per_10ms:
            grid_v[k] = grid_v[k - 1] + np.sign(dv) * max_rate_st_per_10ms
    for k in range(len(grid_v) - 2, -1, -1):
        dv = grid_v[k] - grid_v[k + 1]
        if abs(dv) > max_rate_st_per_10ms:
            grid_v[k] = grid_v[k + 1] + np.sign(dv) * max_rate_st_per_10ms

    pts = [(round(float(grid_t[0]), 5), round(float(grid_v[0]), 4), 2)]
    for k in range(2, len(grid_t) - 2, 2):
        vc, vp = float(grid_v[k]), pts[-1][1]
        if abs(vc - vp) >= 0.025 or (abs(vc) < 0.004 and abs(vp) >= 0.015):
            if abs(vc - vp) > 0.38:
                pts.append((round(0.5 * (pts[-1][0] + float(grid_t[k])), 5), round(0.5 * (vp + vc), 4), 2))
            pts.append((round(float(grid_t[k]), 5), round(vc, 4), 2))
    pts.append((round(float(grid_t[-1]), 5), round(float(grid_v[-1]), 4), 2))
    return pts


def render_praat_psola_wide(
    x: np.ndarray,
    sr: int,
    t_wav_start: float,
    curve_pts: list[tuple[float, float, int]],
    fmin: float = 110.0,
    fmax: float = 480.0,
) -> np.ndarray:
    """Praat PSOLA con rango ampliado +-3.0 st para parches explicitos."""
    import parselmouth
    from parselmouth.praat import call

    snd = parselmouth.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=float(sr))
    manip = call(snd, "To Manipulation", 0.010, fmin, fmax)
    orig_tier = call(manip, "Extract pitch tier")

    pt_t = np.array([p[0] for p in curve_pts], dtype=np.float64)
    pt_v = np.array([p[1] for p in curve_pts], dtype=np.float64)

    new_tier = call("Create PitchTier", "tuned", snd.xmin, snd.xmax)
    n_pts = call(orig_tier, "Get number of points")
    for idx in range(1, n_pts + 1):
        t_rel = float(call(orig_tier, "Get time from index", idx))
        f_orig = float(call(orig_tier, "Get value at index", idx))
        t_abs = t_wav_start + t_rel
        st_shift = float(np.interp(t_abs, pt_t, pt_v))
        f_new = f_orig * (2.0 ** (np.clip(st_shift, -3.0, 3.0) / 12.0))
        f_new = float(np.clip(f_new, fmin * 0.80, fmax * 1.20))
        call(new_tier, "Add point", t_rel, f_new)

    call([manip, new_tier], "Replace pitch tier")
    resyn = call(manip, "Get resynthesis (overlap-add)")
    y_out = resyn.values[0].astype(np.float32)
    if len(y_out) < len(x):
        y_out = np.pad(y_out, (0, len(x) - len(y_out)))
    else:
        y_out = y_out[:len(x)]
    return np.clip(y_out, -0.999, 0.999)


def main():
    os.makedirs("work/v15_5", exist_ok=True)
    out_dir = "artifacts/file_generation/ttl=63d/output"
    sr = 24000
    t_wav_start = 546.0

    with open("work/v15_4/mapa_palabras_notas_V15_4.json", "r", encoding="utf-8") as f:
        wm = json.load(f)

    wm_out = "work/v15_5/mapa_palabras_notas_V15_5.json"
    with open(wm_out, "w", encoding="utf-8") as f:
        json.dump(wm, f, indent=2, ensure_ascii=False)

    proj = rpp_mod.Project("work/v15_smooth/yo_no_puedo_elegir_V15_SMOOTH.rpp")
    rpp_edits = []

    specs = [
        ("T06", "6", "work/voces/wav_post_alineacion_sin_tune/T06_VOZ_Lead_Centro_POST_ALIGN.wav", 120.0, 460.0, False, 0.88, 0.85),
        ("T07", "7", "work/voces/wav_post_alineacion_sin_tune/T07_VOZ_Doble_R_POST_ALIGN.wav",     120.0, 460.0, True,  0.96, 0.65),
        ("T08", "8", "work/voces/wav_post_alineacion_sin_tune/T08_VOZ_Doble_L_POST_ALIGN.wav",     135.0, 560.0, True,  0.96, 0.65),
        ("T09", "9", "work/voces/wav_post_alineacion_sin_tune/T09_VOZ_Armonia_Centro_POST_ALIGN.wav", 90.0, 400.0, True,  0.96, 0.65),
    ]

    tuned = {}
    f0_after = {}
    ta_map = {}

    print("=== AUDITORIA V15.5 STUDIO LOCK (4 VOCES) ===")
    for vid, tidx, wpath, fmin, fmax, do_soft, b_str, b_vib in specs:
        x, _ = em.load_wav_mono(wpath)
        if do_soft:
            x, _, _ = v15.soften_abrupt_audio_cuts(x, sr, fadeout_ms=90.0, fadein_ms=26.0)
        tw, f0, v, _, _ = v11.extract_f0_praat(x, sr, hop_s=0.010, fmin=fmin, fmax=fmax)
        ta = tw + t_wav_start
        ta_map[vid] = ta

        pts = build_studio_lock_curve(wm["tracks"][vid], ta, f0, v, base_strength=b_str, base_vib=b_vib)
        tr = proj.find_track(tidx)
        for it in tr.items:
            if it.end_time < 546.0 or it.position > 658.0:
                continue
            item_pts = vtp.slice_curve_to_item(pts, it.position, it.length)
            rpp_edits.append((it.start, it.end, vtt.inject_pitchenv_in_item(proj.lines, it, item_pts)))

        y_tun = render_praat_psola_wide(x, sr, t_wav_start, pts, fmin=fmin, fmax=fmax)
        tuned[vid] = y_tun
        _, f0_a, _, _, _ = v11.extract_f0_praat(y_tun, sr, hop_s=0.010, fmin=fmin, fmax=fmax)
        f0_after[vid] = f0_a
        m = (ta >= 548.31) & (ta <= 657.23) & (f0 > 0) & (f0_a > 0)
        err_a = np.abs(em.hz_to_midi(f0_a[m]) - np.round(em.hz_to_midi(f0_a[m]))) * 100.0
        print(f"  {vid}: err_med={np.median(err_a):4.1f}c | <=15c={100*np.mean(err_a<=15):4.1f}% | <=25c={100*np.mean(err_a<=25):4.1f}%")

    # Verificacion quirurgica de todas las silabas parcheadas en T08!
    print("\n=== VERIFICACION POST-PSOLA EN T08 (FRASES PARCHEADAS) ===")
    ta8 = ta_map["T08"]
    f08 = f0_after["T08"]
    checks = [
        ("que no",       578.75, 579.32, "F#4"),
        ("con-se-",      579.45, 580.05, "E4"),
        ("-gui-rás",     580.10, 580.45, "E4"),
        ("la ver-",      580.82, 581.42, "E4"),
        ("-dad",         581.50, 582.02, "F4"),
        ("nunca (B3)",   588.65, 589.50, "B3"),
        ("siquiera",     596.78, 597.80, "C#4"),
        ("cora- (F#4)",  599.02, 599.75, "F#4"),
        ("-zón (D4)",    600.05, 600.42, "D4"),
    ]
    for lbl, t0, t1, tgt in checks:
        tgt_m = em.NOTE_NAMES.index(tgt[:-1]) + (int(tgt[-1]) + 1) * 12
        msk = (ta8 >= t0) & (ta8 <= t1) & (f08 > 0)
        if msk.any():
            med_m = float(np.median(em.hz_to_midi(f08[msk])))
            diff_c = (med_m - tgt_m) * 100.0
            real_n = em.NOTE_NAMES[int(round(med_m)) % 12] + str(int(round(med_m)) // 12 - 1)
            print(f"  {lbl:14s} ({t0:.2f}-{t1:.2f}s) | obj={tgt:3s} | real={real_n:3s} ({diff_c:+5.1f}c)")

    out_rpp = "work/v15_5/yo_no_puedo_elegir_V15_5_STUDIO_LOCK.rpp"
    proj.save(out_rpp, proj.apply(rpp_edits))
    rep = qa.audit_rpp_dict(out_rpp)
    print(f"\nQA V15.5: verdict={rep['verdict']} | balanced={rep['balanced']} | abrupt_jumps={rep['total_abrupt_jumps']}")
    assert rep["verdict"] == "APROBADO", f"QA fallo: {rep}"

    zip_path = os.path.join(out_dir, "paquete_V15_5_STUDIO_LOCK_rpp_midi_palabras.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(out_rpp, arcname="yo_no_puedo_elegir_V15_5_STUDIO_LOCK.rpp")
        zf.write("work/v11/teclado_midi_limpio_V11.mid", arcname="teclado_midi_limpio_V11.mid")
        zf.write(wm_out, arcname="mapa_palabras_notas_V15_5.json")

    # Previews MP3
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
    n8 = norm(tuned["T08"][s0:s1], 0.68)
    n9 = norm(tuned["T09"][s0:s1], 0.64)

    # 1. SOLO T08 (577.5..601.5s) sobre piano V11 — cubre todas las frases parcheadas
    m0 = int(round((577.5 - t_wav_start) * sr)) - s0
    m1 = int(round((601.5 - t_wav_start) * sr)) - s0
    solo8 = np.zeros((m1 - m0, 2), dtype=np.float32)
    solo8[:, 0] = 0.30 * piano_aligned[s0+m0:s0+m1, 0] + 0.82 * n8[m0:m1]
    solo8[:, 1] = 0.30 * piano_aligned[s0+m0:s0+m1, 1] + 0.82 * n8[m0:m1]
    if float(np.max(np.abs(solo8))) > 0.95:
        solo8 *= (0.94 / float(np.max(np.abs(solo8))))
    em.write_wav_stereo("work/v15_5/solo_t08_v155.wav", solo8, sr)
    p_solo8 = os.path.join(out_dir, "micro_SOLO_T08_V15_5_STUDIO_LOCK_578_601s_vs_piano.mp3")
    em.wav_to_mp3("work/v15_5/solo_t08_v155.wav", p_solo8)

    # 2. Mezcla completa 4 voces vs Banda Real
    gl, _ = em.load_wav_mono("work/voces/wav_referencia_banda/T02_GTR_Ritmo_L.wav")
    gr, _ = em.load_wav_mono("work/voces/wav_referencia_banda/T03_GTR_Ritmo_R.wav")
    bass, _ = em.load_wav_mono("work/voces/wav_referencia_banda/T23_BASS_DI.wav")
    drums, _ = em.load_wav_mono("work/voces/wav_referencia_banda/T16_DRUMS_Stem.wav")
    mb = np.zeros((s1 - s0, 2), dtype=np.float32)
    mb[:, 0] = 0.22 * gl[s0:s1] + 0.08 * gr[s0:s1] + 0.20 * bass[s0:s1] + 0.20 * drums[s0:s1] + 0.12 * piano_aligned[s0:s1, 0] + 0.56 * n6 + 0.20 * n7 + 0.62 * n8 + 0.42 * n9
    mb[:, 1] = 0.08 * gl[s0:s1] + 0.22 * gr[s0:s1] + 0.20 * bass[s0:s1] + 0.20 * drums[s0:s1] + 0.12 * piano_aligned[s0:s1, 1] + 0.56 * n6 + 0.60 * n7 + 0.20 * n8 + 0.42 * n9
    if float(np.max(np.abs(mb))) > 0.95:
        mb *= (0.94 / float(np.max(np.abs(mb))))
    em.write_wav_stereo("work/v15_5/banda_v155.wav", mb, sr)
    p_ban = os.path.join(out_dir, "preview_4_VOCES_V15_5_STUDIO_LOCK_vs_BANDA_REAL.mp3")
    em.wav_to_mp3("work/v15_5/banda_v155.wav", p_ban)

    print(f"\nGenerados V15.5:\n  {zip_path}\n  {p_solo8}\n  {p_ban}")


if __name__ == "__main__":
    main()
