"""Analisis armonico local (apto para rock progresivo/modulaciones), f0 YIN+Viterbi y afinacion natural.

Arquitectura v3 (criterio de ingeniero de mezcla profesional):
1. Tracker de f0 YIN (CMNDF) + interpolacion parabolica + Viterbi sin sesgo de octava hacia arriba
   en voces de pecho masculinas/femeninas, eliminando saltos de octava y subarmonicos.
2. Armonia 100% local para canciones progresivas con multiples cambios de tono:
   - Tonalidad local deslizante por frase (~5 s), nunca un candado rigido global.
   - Acordes locales a nivel de compas/frase/palabra (~1-2 s) combinando cromagrama + banda
     de fundamental grave (55-240 Hz) + prior de tonalidad local.
   - Verificacion de consonancia armonica directa contra el instrumental sonando en la ventana
     exacta de cada palabra (~1-2 s).
3. Proteccion explicita de notas de paso, tensiones (9na/11na/13na/sus/b7) y modulaciones:
   - Nunca fuerza una nota cantada limpia/intencional a otro semitono por un falso tono global.
   - Tope de seguridad configurable (--max-correction-cents, default 85 cents) y alertas
     [AUDIT WARNING] si una nota presenta choque armonico o correccion elevada.
4. Envolvente <PITCHENV> ultra suave en REAPER (curva S shape=2, sin jitter ni caidas a 0
   en portamentos/legato, preservando vibrato natural).
"""
from __future__ import annotations

import math
import re
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_FLAT_MAP = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#"}

PROF_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
PROF_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)

SCALE_INTERVALS = {
    "major":          [0, 2, 4, 5, 7, 9, 11],
    "minor":          [0, 2, 3, 5, 7, 8, 10],
    "dorian":         [0, 2, 3, 5, 7, 9, 10],
    "phrygian":       [0, 1, 3, 5, 7, 8, 10],
    "lydian":         [0, 2, 4, 6, 7, 9, 11],
    "mixolydian":     [0, 2, 4, 5, 7, 9, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
}

# Plantillas de acordes ampliadas para rock progresivo / pop / jazz-rock
CHORD_QUALITIES = {
    "":     ([0, 4, 7],       [1.00, 0.85, 0.90]),
    "m":    ([0, 3, 7],       [1.00, 0.85, 0.90]),
    "5":    ([0, 7],          [1.00, 0.92]),
    "7":    ([0, 4, 7, 10],   [1.00, 0.80, 0.85, 0.72]),
    "m7":   ([0, 3, 7, 10],   [1.00, 0.80, 0.85, 0.72]),
    "maj7": ([0, 4, 7, 11],   [1.00, 0.80, 0.85, 0.72]),
    "sus2": ([0, 2, 7],       [1.00, 0.78, 0.86]),
    "sus4": ([0, 5, 7],       [1.00, 0.78, 0.86]),
    "dim":  ([0, 3, 6],       [1.00, 0.82, 0.82]),
    "m7b5": ([0, 3, 6, 10],   [1.00, 0.78, 0.80, 0.70]),
    "aug":  ([0, 4, 8],       [1.00, 0.82, 0.82]),
}

# Tensiones melodicas habituales sobre una raiz de acorde (9na, 11na, 13na, b7, maj7)
VALID_TENSION_INTERVALS = {2, 5, 9, 10, 11}


def hz_to_midi(hz: np.ndarray | float) -> np.ndarray | float:
    return 69.0 + 12.0 * np.log2(np.maximum(hz, 1e-6) / 440.0)


def midi_to_hz(midi: np.ndarray | float) -> np.ndarray | float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def parse_key_string(key_str: str) -> tuple[int, str]:
    s = key_str.strip()
    m = re.match(r"^([A-Ga-g][#b]?)\s*(.*)$", s)
    if not m:
        raise ValueError(f"Tonalidad invalida: {key_str!r}")
    root_s = _FLAT_MAP.get(m.group(1).upper(), m.group(1).upper())
    if root_s not in NOTE_NAMES:
        raise ValueError(f"Nota raiz invalida: {root_s!r}")
    root = NOTE_NAMES.index(root_s)
    rest = m.group(2).strip().lower()
    if rest in ("", "maj", "major", "mayor"):
        mode = "major"
    elif rest in ("m", "min", "minor", "menor"):
        mode = "minor"
    elif rest in SCALE_INTERVALS:
        mode = rest
    else:
        raise ValueError(f"Modo desconocido: {rest!r}. Validos: {list(SCALE_INTERVALS.keys())}")
    return root, mode


# ----------------------------------------- cromagrama, modulaciones y acordes
def chroma_from_audio(
    x: np.ndarray,
    sr: int,
    hop_s: float = 0.10,
    win_s: float = 0.35,
    a4_hz: float = 440.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cromagrama de alta resolucion (100 ms) + cromagrama de banda grave (55-240 Hz)."""
    hop = max(1, int(round(sr * hop_s)))
    win = max(128, int(round(sr * win_s)))
    n_fft = 1 << int(np.ceil(np.log2(win)))
    nfr = max(1, len(x) // hop)
    xp = np.pad(np.asarray(x, np.float32), (win // 2, win // 2 + hop))
    fr = sliding_window_view(xp, win)[::hop][:nfr]
    w = np.hanning(win).astype(np.float32)

    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    valid = (freqs >= 55.0) & (freqs <= min(2800.0, 0.45 * sr))
    f_val = freqs[valid]
    midi_bins = 69.0 + 12.0 * np.log2(np.maximum(f_val, 1e-6) / a4_hz)

    oct_weight = np.exp(-0.5 * ((midi_bins - 57.0) / 18.0) ** 2) + 0.25
    bass_mask = (f_val >= 55.0) & (f_val <= 240.0)

    proj = np.zeros((12, len(f_val)), dtype=np.float64)
    proj_bass = np.zeros((12, len(f_val)), dtype=np.float64)
    sigma = 0.26
    for c in range(12):
        diff = ((midi_bins - c + 6.0) % 12.0) - 6.0
        g = np.exp(-0.5 * (diff / sigma) ** 2)
        proj[c] = g * oct_weight
        proj_bass[c] = g * bass_mask.astype(np.float64)

    chroma = np.zeros((nfr, 12), dtype=np.float64)
    bass_chroma = np.zeros((nfr, 12), dtype=np.float64)
    for a in range(0, nfr, 512):
        mag = np.abs(np.fft.rfft(fr[a:a + 512] * w, n_fft, axis=1))[:, valid]
        mag_log = np.log1p(12.0 * mag)
        chroma[a:a + len(mag)] = mag_log @ proj.T
        bass_chroma[a:a + len(mag)] = mag_log @ proj_bass.T

    norms = np.linalg.norm(chroma, axis=1, keepdims=True)
    chroma = np.where(norms > 1e-9, chroma / np.maximum(norms, 1e-9), 0.0)
    bnorms = np.linalg.norm(bass_chroma, axis=1, keepdims=True)
    bass_chroma = np.where(bnorms > 1e-9, bass_chroma / np.maximum(bnorms, 1e-9), 0.0)

    times = np.arange(nfr) * (hop / sr)
    return chroma, bass_chroma, times


def _best_key_for_vector(vec12: np.ndarray) -> tuple[int, str, float]:
    if np.all(vec12 < 1e-9):
        return 0, "major", 0.0
    best_r, best_root, best_mode = -2.0, 0, "major"
    for r in range(12):
        for mode, prof in [("major", PROF_MAJOR), ("minor", PROF_MINOR)]:
            corr = float(np.corrcoef(vec12, np.roll(prof, r))[0, 1])
            if corr > best_r:
                best_r, best_root, best_mode = corr, r, mode
    return best_root, best_mode, best_r


def detect_global_key(chroma: np.ndarray, bass_chroma: np.ndarray | None = None) -> tuple[int, str, float]:
    avg = chroma.mean(axis=0)
    if bass_chroma is not None and len(bass_chroma) == len(chroma):
        avg = 0.78 * avg + 0.22 * bass_chroma.mean(axis=0)
    return _best_key_for_vector(avg)


def detect_local_key_segments(
    chroma: np.ndarray,
    bass_chroma: np.ndarray,
    chroma_times: np.ndarray,
    window_s: float = 5.0,
    step_s: float = 1.5,
    switch_penalty: float = 0.22,
) -> list[dict]:
    """Detecta tonalidad local deslizante (~5 s) con Viterbi para seguir modulaciones progresivas."""
    nfr = len(chroma)
    if nfr == 0:
        return []
    t_start = float(chroma_times[0])
    t_end = float(chroma_times[-1]) + 0.1
    centers = np.arange(t_start, max(t_start + 0.1, t_end), step_s)
    if len(centers) == 0:
        centers = np.array([t_start])

    # 24 estados: 12 mayores + 12 menores
    profiles = []
    meta = []
    for r in range(12):
        for mode, prof in [("major", PROF_MAJOR), ("minor", PROF_MINOR)]:
            p = np.roll(prof, r)
            p = (p - p.mean()) / (p.std() + 1e-9)
            profiles.append(p)
            meta.append((r, mode))
    P = np.asarray(profiles, dtype=np.float64)  # (24, 12)

    n_w = len(centers)
    scores = np.zeros((n_w, 24), dtype=np.float64)
    half_w = window_s * 0.5
    for wi, tc in enumerate(centers):
        m = (chroma_times >= tc - half_w) & (chroma_times <= tc + half_w)
        if not m.any():
            continue
        vec = 0.78 * chroma[m].mean(axis=0) + 0.22 * bass_chroma[m].mean(axis=0)
        vn = vec.std()
        if vn > 1e-8:
            z = (vec - vec.mean()) / vn
            scores[wi] = (P @ z) / 12.0

    dp = np.zeros((n_w, 24), dtype=np.float64)
    ptr = np.zeros((n_w, 24), dtype=np.int32)
    dp[0] = scores[0]
    for wi in range(1, n_w):
        prev = dp[wi - 1]
        best_p = int(np.argmax(prev))
        best_v = prev[best_p]
        for s in range(24):
            stay = prev[s]
            sw = best_v - switch_penalty
            if stay >= sw:
                dp[wi, s] = stay + scores[wi, s]
                ptr[wi, s] = s
            else:
                dp[wi, s] = sw + scores[wi, s]
                ptr[wi, s] = best_p

    path = [0] * n_w
    path[-1] = int(np.argmax(dp[-1]))
    for wi in range(n_w - 2, -1, -1):
        path[wi] = int(ptr[wi + 1, path[wi + 1]])

    segs = []
    for wi, st in enumerate(path):
        r, mode = meta[st]
        ta = max(t_start, float(centers[wi] - step_s * 0.5))
        tb = min(t_end, float(centers[wi] + step_s * 0.5))
        if segs and segs[-1]["root"] == r and segs[-1]["mode"] == mode:
            segs[-1]["t_end"] = tb
        else:
            segs.append({
                "t_start": round(ta, 3),
                "t_end": round(tb, 3),
                "root": r,
                "mode": mode,
                "label": f"{NOTE_NAMES[r]} {mode}",
            })
    return segs


def _local_key_at(t_mid: float, key_segs: list[dict], fallback_root: int, fallback_mode: str) -> tuple[int, str]:
    for ks in key_segs:
        if ks["t_start"] <= t_mid <= ks["t_end"]:
            return ks["root"], ks["mode"]
    if key_segs:
        best = min(key_segs, key=lambda k: abs(0.5 * (k["t_start"] + k["t_end"]) - t_mid))
        return best["root"], best["mode"]
    return fallback_root, fallback_mode


def detect_chord_sequence(
    chroma: np.ndarray,
    chroma_times: np.ndarray,
    key_segs: list[dict],
    fallback_root: int,
    fallback_mode: str,
    bass_chroma: np.ndarray | None = None,
    bar_times: list[float] | None = None,
    switch_penalty: float = 0.13,
) -> list[dict]:
    """Detecta acordes locales (~1-2 s por compas/frase/palabra) siguiendo modulaciones reales."""
    nfr = len(chroma)
    if nfr == 0:
        return []
    if bass_chroma is None or len(bass_chroma) != nfr:
        bass_chroma = np.zeros_like(chroma)

    # Construir ventanas de ~1.0-2.0 s alineadas a compases/medios-compases del .RPP
    t_start_c = float(chroma_times[0])
    t_end_c = float(chroma_times[-1]) + 0.10
    windows = []
    if bar_times and len(bar_times) >= 2:
        grid = [t for t in bar_times if t_start_c - 0.5 <= t <= t_end_c + 0.5]
        # Asegurar que cada ventana caiga en rango musical [0.75 s, 2.1 s]
        refined_grid = []
        for g in grid:
            if not refined_grid:
                refined_grid.append(g)
            else:
                dt = g - refined_grid[-1]
                if dt < 0.70:
                    continue
                if dt > 2.2:
                    n_sub = int(round(dt / 1.25))
                    for s_i in range(1, n_sub):
                        refined_grid.append(refined_grid[-1] + dt / n_sub)
                refined_grid.append(g)
        if len(refined_grid) >= 2:
            for a_t, b_t in zip(refined_grid[:-1], refined_grid[1:]):
                m = (chroma_times >= a_t) & (chroma_times < b_t)
                if m.any():
                    windows.append((float(a_t), float(b_t), chroma[m].mean(axis=0), bass_chroma[m].mean(axis=0)))

    if not windows:
        hop_c = float(chroma_times[1] - chroma_times[0]) if nfr > 1 else 0.10
        step = max(1, int(round(1.2 / max(hop_c, 0.05))))
        for a in range(0, nfr, step):
            b = min(nfr, a + step)
            ta = float(chroma_times[a])
            tb = float(chroma_times[b - 1]) + hop_c
            windows.append((ta, tb, chroma[a:b].mean(axis=0), bass_chroma[a:b].mean(axis=0)))

    templates = []
    roots = []
    labels = []
    chord_pcs_list = []
    simp_bonuses = []
    for r in range(12):
        for qual, (ivs, wts) in CHORD_QUALITIES.items():
            vec = np.zeros(12, dtype=np.float64)
            pcs = []
            for iv, wt in zip(ivs, wts):
                pc = (r + iv) % 12
                vec[pc] = wt
                pcs.append(pc)
            vec /= (np.linalg.norm(vec) + 1e-9)
            templates.append(vec)
            roots.append(r)
            labels.append(f"{NOTE_NAMES[r]}{qual}")
            chord_pcs_list.append(sorted(set(pcs)))
            simp_bonuses.append(0.05 if qual in ("", "m") else (0.02 if qual == "5" else 0.0))

    T = np.asarray(templates, dtype=np.float64)
    R_idx = np.asarray(roots, dtype=np.int32)
    S_bon = np.asarray(simp_bonuses, dtype=np.float64)
    n_chords = len(labels)
    n_win = len(windows)

    # Prior diatonico LOCAL (se adapta a cada modulacion en vez de fijar 1 tono global!)
    scores = np.zeros((n_win, n_chords), dtype=np.float64)
    for wi, (ta, tb, cvec, bvec) in enumerate(windows):
        loc_r, loc_m = _local_key_at(0.5 * (ta + tb), key_segs, fallback_root, fallback_mode)
        loc_pcs = set((loc_r + iv) % 12 for iv in SCALE_INTERVALS[loc_m])
        loc_prior = np.array(
            [0.08 * (sum(1 for pc in pcs if pc in loc_pcs) / float(len(pcs))) for pcs in chord_pcs_list],
            dtype=np.float64,
        )
        cn = np.linalg.norm(cvec)
        bn = np.linalg.norm(bvec)
        if cn < 1e-7:
            scores[wi] = loc_prior + S_bon
        else:
            s_full = T @ (cvec / cn)
            s_bass = (0.30 * (bvec[R_idx] / bn)) if bn > 1e-7 else 0.0
            scores[wi] = s_full + s_bass + loc_prior + S_bon

    dp = np.zeros((n_win, n_chords), dtype=np.float64)
    ptr = np.zeros((n_win, n_chords), dtype=np.int32)
    dp[0] = scores[0]
    for wi in range(1, n_win):
        prev = dp[wi - 1]
        best_p = int(np.argmax(prev))
        best_v = prev[best_p]
        for c in range(n_chords):
            stay = prev[c]
            sw = best_v - switch_penalty
            if stay >= sw:
                dp[wi, c] = stay + scores[wi, c]
                ptr[wi, c] = c
            else:
                dp[wi, c] = sw + scores[wi, c]
                ptr[wi, c] = best_p

    path = [0] * n_win
    path[-1] = int(np.argmax(dp[-1]))
    for wi in range(n_win - 2, -1, -1):
        path[wi] = int(ptr[wi + 1, path[wi + 1]])

    chords_out = []
    for wi, cid in enumerate(path):
        ta, tb, _, _ = windows[wi]
        lbl = labels[cid]
        pcs = chord_pcs_list[cid]
        root_c = int(roots[cid])
        if chords_out and chords_out[-1]["label"] == lbl:
            chords_out[-1]["t_end"] = tb
        else:
            chords_out.append({
                "t_start": round(ta, 3),
                "t_end": round(tb, 3),
                "label": lbl,
                "root": root_c,
                "pcs": pcs,
            })
    return chords_out


def _active_chord_at(t_mid: float, chords: list[dict]) -> dict | None:
    for ch in chords:
        if ch["t_start"] <= t_mid <= ch["t_end"]:
            return ch
    if chords:
        return min(chords, key=lambda c: abs(0.5 * (c["t_start"] + c["t_end"]) - t_mid))
    return None


def _local_chroma_window(chroma: np.ndarray, bass_chroma: np.ndarray, chroma_times: np.ndarray, ta: float, tb: float) -> tuple[np.ndarray, np.ndarray]:
    """Promedio del cromagrama instrumental justo alrededor de una nota/palabra (~1-2 s)."""
    pad = max(0.35, 0.5 * max(0.0, 1.2 - (tb - ta)))
    m = (chroma_times >= ta - pad) & (chroma_times <= tb + pad)
    if not m.any():
        idx = int(np.argmin(np.abs(chroma_times - 0.5 * (ta + tb))))
        return chroma[idx].copy(), bass_chroma[idx].copy()
    c_avg = chroma[m].mean(axis=0)
    b_avg = bass_chroma[m].mean(axis=0)
    c_max = float(np.max(c_avg))
    b_max = float(np.max(b_avg))
    if c_max > 1e-9:
        c_avg = c_avg / c_max
    if b_max > 1e-9:
        b_avg = b_avg / b_max
    return c_avg, b_avg


def harmonic_consonance(
    pc: int,
    local_c: np.ndarray,
    local_b: np.ndarray,
    chord_pcs: list[int],
    chord_root: int | None,
    local_scale_pcs: set[int],
) -> tuple[float, str]:
    """Evalua el sentido armonico real (0..1) de una clase de altura contra el instrumental local."""
    pc = int(pc) % 12
    inst_e = float(local_c[pc]) if len(local_c) == 12 else 0.0
    bass_e = float(local_b[pc]) if len(local_b) == 12 else 0.0

    score = 0.0
    role = "outside"

    if pc in chord_pcs:
        score += 0.58
        if chord_root is not None and pc == chord_root:
            score += 0.12
        role = "chord_tone"
    elif pc in local_scale_pcs:
        score += 0.34
        role = "local_scale"

    # Soporte acustico directo en el instrumental sonando justo en esa palabra/compas (~1-2s)
    score += 0.34 * inst_e + 0.12 * bass_e
    if role == "outside" and inst_e >= 0.48:
        role = "tension_in_inst"

    # Tensiones validas sobre la raiz del acorde local (9na, 11na, 13na, 7ma)
    if chord_root is not None:
        iv = (pc - chord_root) % 12
        if iv in VALID_TENSION_INTERVALS and (pc in local_scale_pcs or inst_e >= 0.32):
            score += 0.16
            if role == "outside":
                role = "tension_ok"
        # Choque fuerte de 2da menor sobre la raiz sin respaldo instrumental
        if iv == 1 and inst_e < 0.35 and pc not in local_scale_pcs:
            score -= 0.28

    return float(np.clip(score, 0.0, 1.0)), role


# ----------------------------------------------------- YIN + Viterbi f0
def extract_f0(
    x: np.ndarray,
    sr: int,
    hop_ms: float = 10.0,
    fmin: float = 75.0,
    fmax: float = 600.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extraccion de f0 con YIN (CMNDF) + interpolacion parabolica + Viterbi sin sesgo de octava."""
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    win = max(64, int(round(sr * 0.042)))
    tau_min = max(2, int(math.floor(sr / max(fmax, 40.0))))
    tau_max = min(win - 2, int(math.ceil(sr / max(fmin, 30.0))))
    if tau_max <= tau_min + 2:
        tau_max = min(win - 2, tau_min + 4)

    x64 = np.asarray(x, dtype=np.float64)
    if len(x64) > 32:
        sos = signal.butter(4, [max(45.0, fmin * 0.8), min(1800.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
        xf = signal.sosfiltfilt(sos, x64)
    else:
        xf = x64

    nfr = len(xf) // hop + 1
    need_len = win + tau_max + 2
    xp = np.pad(xf, (win // 2, need_len + hop), mode="constant")
    frames_big = sliding_window_view(xp, win + tau_max)[::hop][:nfr]

    rms = np.sqrt(np.mean(frames_big[:, :win] ** 2, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms + 1e-12)
    valid_rms = rms_db > -85.0
    floor_db = float(np.percentile(rms_db[valid_rms], 15)) if valid_rms.any() else -85.0
    top_db = float(np.percentile(rms_db[valid_rms], 98)) if valid_rms.any() else -20.0
    energy_gate_db = max(-68.0, min(floor_db + 7.0, top_db - 30.0))

    n_fft = 1 << int(np.ceil(np.log2(win + tau_max + win)))
    max_cands = 6
    cand_midi = np.full((nfr, max_cands + 1), np.nan, dtype=np.float64)
    cand_cost = np.full((nfr, max_cands + 1), 1e6, dtype=np.float64)
    cand_cmndf = np.ones((nfr, max_cands + 1), dtype=np.float64)

    taus = np.arange(1, tau_max + 1, dtype=np.float64)
    # Desempate muy sutil (0.018): evita T0*2 si d'(T0)==d'(2*T0), sin empujar voces graves una octava arriba
    subharm_bias = 0.018 * np.log2(np.maximum(taus / float(tau_min), 1.0))

    for a in range(0, nfr, 512):
        blk = frames_big[a:a + 512]
        m_blk = len(blk)
        x0 = blk[:, :win]
        sq = blk * blk
        csum = np.concatenate([np.zeros((m_blk, 1), dtype=np.float64), np.cumsum(sq, axis=1)], axis=1)
        e0 = csum[:, win:win + 1]
        e_tau = csum[:, win + 1:win + tau_max + 1] - csum[:, 1:tau_max + 1]

        F_blk = np.fft.rfft(blk, n_fft, axis=1)
        F_x0 = np.fft.rfft(x0, n_fft, axis=1)
        r_full = np.fft.irfft(F_blk * np.conj(F_x0), n_fft, axis=1)
        r_tau = r_full[:, 1:tau_max + 1]

        d = np.maximum(0.0, e0 + e_tau - 2.0 * r_tau)
        cum_d = np.cumsum(d, axis=1)
        cmndf = d * taus[None, :] / np.maximum(cum_d, 1e-12)

        for bi in range(m_blk):
            fi = a + bi
            cm = cmndf[bi]
            sl = cm[tau_min - 1:tau_max]
            if len(sl) < 3:
                cand_cost[fi, max_cands] = 0.0
                continue

            mins = np.where((sl[1:-1] <= sl[:-2]) & (sl[1:-1] <= sl[2:]))[0] + 1
            if len(mins) == 0:
                mins = np.array([int(np.argmin(sl))])

            scores = sl[mins] + subharm_bias[tau_min - 1 + mins]
            order = np.argsort(scores)[:max_cands]
            best_cm = float(np.min(sl[mins]))

            is_quiet = rms_db[fi] < energy_gate_db
            for ci, oi in enumerate(order):
                k = int(mins[oi])
                val = float(sl[k])
                if 0 < k < len(sl) - 1:
                    y0, y1, y2 = float(sl[k - 1]), float(sl[k]), float(sl[k + 1])
                    denom = (y0 - 2.0 * y1 + y2)
                    delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                    delta = float(np.clip(delta, -0.5, 0.5))
                else:
                    delta = 0.0
                tau_ref = float(tau_min + k) + delta
                hz_ref = sr / max(tau_ref, 1.0)
                if fmin <= hz_ref <= fmax:
                    cand_midi[fi, ci] = float(hz_to_midi(hz_ref))
                    cand_cmndf[fi, ci] = val
                    q_pen = 4.5 if is_quiet else 0.0
                    cand_cost[fi, ci] = val * 7.5 + float(subharm_bias[tau_min - 1 + k]) + q_pen

            if is_quiet:
                cand_cost[fi, max_cands] = 0.35
            else:
                cand_cost[fi, max_cands] = float(np.clip(2.65 - best_cm * 3.8, 0.40, 2.80))

    n_states = max_cands + 1
    unv = max_cands
    dp = np.full((nfr, n_states), 1e9, dtype=np.float64)
    ptr = np.zeros((nfr, n_states), dtype=np.int32)
    dp[0] = cand_cost[0]

    for i in range(1, nfr):
        prev_dp = dp[i - 1]
        prev_m = cand_midi[i - 1]
        cur_m = cand_midi[i]
        cont_energy = (rms_db[i] > energy_gate_db + 4.0) and (rms_db[i - 1] > energy_gate_db + 4.0)
        for s in range(n_states):
            em = cand_cost[i, s]
            if em >= 1e5:
                continue
            if s == unv:
                trans = np.full(n_states, 1.15, dtype=np.float64)
                trans[unv] = 0.0
            else:
                ms = cur_m[s]
                trans = np.full(n_states, 1.35, dtype=np.float64)
                for p in range(max_cands):
                    mp = prev_m[p]
                    if np.isnan(mp):
                        trans[p] = 1e6
                        continue
                    dm = abs(ms - mp)
                    c_jump = min(16.0, 0.24 * dm * dm)
                    if cont_energy and (10.5 <= dm <= 13.5 or 18.0 <= dm <= 25.0):
                        c_jump += 5.0
                    trans[p] = c_jump
            tot = prev_dp + trans
            best_p = int(np.argmin(tot))
            dp[i, s] = tot[best_p] + em
            ptr[i, s] = best_p

    states = np.zeros(nfr, dtype=np.int32)
    states[-1] = int(np.argmin(dp[-1]))
    for i in range(nfr - 2, -1, -1):
        states[i] = ptr[i + 1, states[i + 1]]

    f0 = np.zeros(nfr, dtype=np.float64)
    voicing = np.zeros(nfr, dtype=np.float64)
    for i in range(nfr):
        st = int(states[i])
        if st != unv and not np.isnan(cand_midi[i, st]):
            cm_v = float(cand_cmndf[i, st])
            v_score = float(np.clip(1.0 - cm_v * 1.45, 0.0, 1.0))
            if v_score >= 0.30 and rms_db[i] >= energy_gate_db - 2.0:
                f0[i] = float(midi_to_hz(cand_midi[i, st]))
                voicing[i] = v_score

    voiced_m = voicing >= 0.35
    for i in range(1, nfr - 1):
        if voiced_m[i] and not voiced_m[i - 1] and not voiced_m[i + 1]:
            f0[i] = 0.0
            voicing[i] = 0.0
        elif voiced_m[i] and voiced_m[i - 1] and voiced_m[i + 1]:
            m_cur = hz_to_midi(f0[i])
            m_nb = 0.5 * (hz_to_midi(f0[i - 1]) + hz_to_midi(f0[i + 1]))
            if abs(m_cur - m_nb) > 4.5 and abs(hz_to_midi(f0[i - 1]) - hz_to_midi(f0[i + 1])) < 1.5:
                f0[i] = float(midi_to_hz(m_nb))

    times = np.arange(nfr) * (hop / sr)
    return times, f0, voicing


# --------------------------- segmentacion y <PITCHENV> con verificacion armonica
def _segment_notes(t_it: np.ndarray, midi_raw: np.ndarray, voiced: np.ndarray) -> list[tuple[int, int]]:
    notes = []
    n = len(t_it)
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i + 1
        div_streak = 0
        while j < n and voiced[j]:
            w_start = max(i, j - 18)
            med_cur = float(np.nanmedian(midi_raw[w_start:j]))
            if abs(midi_raw[j] - med_cur) > 0.85:
                div_streak += 1
                if div_streak >= 3:
                    j -= (div_streak - 1)
                    break
            else:
                div_streak = 0
            j += 1
        if j > i and (t_it[j - 1] - t_it[i]) >= 0.050:
            notes.append((i, j))
        i = max(i + 1, j)
    return notes


def _extract_smooth_vibrato(seg_m: np.ndarray, hop_s: float) -> np.ndarray:
    """Aisla solo el vibrato vocal real (3.5-7.5 Hz) filtrando jitter de frame de f0."""
    n = len(seg_m)
    if n < 15:
        return np.zeros(n, dtype=np.float64)
    fs = 1.0 / max(hop_s, 1e-4)
    if fs <= 18.0:
        return np.zeros(n, dtype=np.float64)
    try:
        sos = signal.butter(2, [3.5, min(7.5, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
        return signal.sosfiltfilt(sos, seg_m - float(np.median(seg_m)))
    except Exception:
        return np.zeros(n, dtype=np.float64)


# ------------------------------------------------------------------
# V6 PRO: Harmonic Voice-Leading Viterbi + Continuous Track Curve + True TD-PSOLA
# ------------------------------------------------------------------
def _score_harmony_candidate(
    cand_midi: int,
    core_midi: float,
    role_mode: str,
    chord_pcs: list[int],
    chord_root: int | None,
    allowed_pcs: set[int],
    local_c: np.ndarray,
    local_b: np.ndarray,
    lead_int: int | None,
    has_authoritative_chords: bool,
) -> tuple[float, float, str]:
    """Puntua un candidato MIDI (mayor = mejor) combinando armonia real + relacion con Lead."""
    pc = cand_midi % 12
    dist = abs(cand_midi - core_midi)

    in_chord = pc in chord_pcs
    in_scale = pc in allowed_pcs
    cons, base_role = harmonic_consonance(cand_midi, local_c, local_b, chord_pcs, chord_root, allowed_pcs)

    if has_authoritative_chords and chord_pcs:
        if in_chord:
            cons = max(cons, 0.90 if (chord_root is not None and pc == chord_root) else 0.84)
            base_role = "chord_tone"
        elif in_scale:
            cons = max(cons, 0.52)
            base_role = "scale_tension"
        else:
            cons = min(cons, 0.16)
            base_role = "outside_chord"

    # Base harmonic score
    score = 0.0
    if in_chord:
        score += 2.20
    elif in_scale:
        score += 0.95
    else:
        score -= 2.40

    # Closeness to what the singer actually sang (strong preference for nearest valid pitch)
    score -= 1.35 * (dist ** 1.15)

    # Interval relationship vs tuned Lead voice
    if lead_int is not None:
        raw_iv = abs(cand_midi - lead_int)
        iv_mod = raw_iv % 12
        singer_iv = abs(core_midi - lead_int)

        if role_mode == "double":
            # Unisono u octava exacta
            if iv_mod == 0:
                score += 1.60
                base_role = "double_lock"
            elif iv_mod in (1, 11, 6):
                score -= 3.20
        elif role_mode == "harmony":
            if iv_mod in (1, 11):
                # Choque de 2da menor (semitono) contra Lead -> fuertemente prohibido!
                score -= 3.40
            elif iv_mod == 6:
                # Tritono contra Lead (salvo si es nota explicita de un acorde disminuido/7)
                if not in_chord:
                    score -= 2.60
                else:
                    score -= 0.40
            elif iv_mod in (3, 4, 8, 9):
                # 3ras y 6tas paralelas/armonicas: oro puro en voces secundarias!
                score += 0.85
            elif iv_mod in (5, 7):
                # 4tas y 5tas limpias
                score += 0.65
            elif iv_mod == 0:
                # Permitir unisono/octava si el cantante realmente estaba cantando cerca del unisono/octava
                if singer_iv < 1.35 or abs(singer_iv - 12.0) < 1.35:
                    score += 0.70
                else:
                    # Evitar aplastar una armonia (ej. 3ra/5ta) sobre el unisono del Lead
                    score -= 0.35

    return float(score), float(cons), base_role


def solve_track_notes_v6(
    times: np.ndarray,
    f0: np.ndarray,
    voicing: np.ndarray,
    t0: float,
    t1: float,
    chroma: np.ndarray,
    bass_chroma: np.ndarray,
    chroma_times: np.ndarray,
    chords: list[dict],
    key_segs: list[dict],
    global_root: int,
    global_mode: str,
    voice_role: str = "lead",
    harmony_mode: str = "local",
    has_authoritative_chords: bool = False,
    strength: float = 0.82,
    deadzone_cents: float = 12.0,
    max_correction_cents: float | None = None,
    lead_midi: np.ndarray | None = None,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Resuelve todas las notas del tramo [t0, t1] de forma continua con Viterbi de voice-leading."""
    mask = (times >= t0) & (times <= t1)
    t_tr = times[mask]
    f0_tr = f0[mask]
    v_tr = voicing[mask]
    lead_tr = lead_midi[mask] if (lead_midi is not None and len(lead_midi) == len(times)) else None

    if len(t_tr) < 6:
        return [], t_tr, np.full(len(t_tr), np.nan, dtype=np.float64)

    voiced = (v_tr >= 0.40) & (f0_tr > 0.0)
    midi_raw = np.where(voiced, hz_to_midi(np.maximum(f0_tr, 1.0)), np.nan)
    notes = _segment_notes(t_tr, midi_raw, voiced)
    if not notes:
        return [], t_tr, midi_raw

    if max_correction_cents is None:
        if voice_role == "lead":
            max_correction_cents = 65.0
        elif voice_role == "double":
            max_correction_cents = 115.0
        else:
            max_correction_cents = 125.0
    max_corr_st = max(0.35, float(max_correction_cents) / 100.0)

    # 1. Calcular nucleo estable de cada nota
    raw_cores = []
    for a, b in notes:
        dur = float(t_tr[b - 1] - t_tr[a])
        if dur >= 0.14 and (b - a) >= 10:
            ca = a + min(3, (b - a) // 4)
            cb = b - min(2, (b - a) // 5)
            core = float(np.nanmedian(midi_raw[ca:cb]))
        else:
            core = float(np.nanmedian(midi_raw[a:b]))
        raw_cores.append((a, b, dur, core))

    # 2. Construir candidatos por nota + Viterbi de voice-leading para armonia/doblaje
    cand_lists = []
    meta_notes = []

    for idx_n, (a, b, dur, core_midi) in enumerate(raw_cores):
        ta_abs, tb_abs = float(t_tr[a]), float(t_tr[b - 1])
        t_mid = 0.5 * (ta_abs + tb_abs)
        loc_c, loc_b = _local_chroma_window(chroma, bass_chroma, chroma_times, ta_abs, tb_abs)
        act_ch = _active_chord_at(t_mid, chords)
        chord_pcs = list(act_ch["pcs"]) if act_ch else []
        chord_root = int(act_ch["root"]) if (act_ch and "root" in act_ch) else (chord_pcs[0] if chord_pcs else None)
        chord_lbl = act_ch["label"] if act_ch else "N/C"

        if harmony_mode == "global":
            loc_r, loc_m = global_root, global_mode
        else:
            loc_r, loc_m = _local_key_at(t_mid, key_segs, global_root, global_mode)
        local_key_lbl = (act_ch.get("key") if act_ch and act_ch.get("key") else f"{NOTE_NAMES[loc_r]} {loc_m}")
        allowed_pcs = set(act_ch.get("allowed_pcs", [])) if act_ch else set()
        allowed_pcs |= set((loc_r + iv) % 12 for iv in SCALE_INTERVALS[loc_m]) | set(chord_pcs)

        lead_int = None
        if lead_tr is not None:
            l_seg = lead_tr[a:b]
            l_val = l_seg[~np.isnan(l_seg)]
            if len(l_val) >= max(3, (b - a) // 3):
                lead_int = int(round(float(np.median(l_val))))

        is_passing = dur < 0.145
        if not is_passing and dur < 0.21 and 0 < idx_n < len(raw_cores) - 1:
            pm = raw_cores[idx_n - 1][3]
            nm = raw_cores[idx_n + 1][3]
            if (min(pm, nm) - 0.3 <= core_midi <= max(pm, nm) + 0.3) and abs(nm - pm) <= 3.5:
                is_passing = True

        m_chrom = int(round(core_midi))
        c_chrom, _ = harmonic_consonance(m_chrom, loc_c, loc_b, chord_pcs, chord_root, allowed_pcs)
        if has_authoritative_chords and chord_pcs:
            c_chrom = 0.88 if (m_chrom % 12) in chord_pcs else (0.50 if (m_chrom % 12) in allowed_pcs else 0.15)

        meta_notes.append({
            "a": a, "b": b, "ta": ta_abs, "tb": tb_abs, "dur": dur,
            "core_midi": core_midi, "m_chrom": m_chrom, "c_chrom": c_chrom,
            "chord": chord_lbl, "chord_pcs": chord_pcs, "local_key": local_key_lbl,
            "lead_int": lead_int, "is_passing": is_passing,
        })

        # Generar candidatos permitidos segun voice_role
        if harmony_mode == "chromatic" or (is_passing and voice_role == "lead"):
            cand_lists.append([(m_chrom, 0.0, c_chrom, "passing_tone" if is_passing else "chromatic")])
            continue

        if voice_role == "lead":
            # Lead: transparente! Solo corrige a m_chrom salvo que este claramente entre notas (>35c) y fuera del acorde
            if (m_chrom % 12) in chord_pcs or c_chrom >= 0.40 or abs(m_chrom - core_midi) < 0.34:
                role_l = "chord_tone" if (m_chrom % 12) in chord_pcs else ("local_scale" if (m_chrom % 12) in allowed_pcs else "lead_keep")
                cand_lists.append([(m_chrom, 0.0, c_chrom, role_l)])
            else:
                cands = []
                for cm in range(m_chrom - 1, m_chrom + 2):
                    if abs(cm - core_midi) <= max_corr_st + 0.05:
                        sc, cc, rl = _score_harmony_candidate(
                            cm, core_midi, "lead", chord_pcs, chord_root, allowed_pcs,
                            loc_c, loc_b, None, has_authoritative_chords,
                        )
                        cands.append((cm, sc, cc, rl))
                cand_lists.append(cands or [(m_chrom, 0.0, c_chrom, "lead_keep")])
        else:
            # Harmony / Double: permitir correccion a tono de acorde real dentro de +-max_corr_st
            # (ampliar levemente hasta 1.55 st si hay choque m2/tritono o nota fuera de acorde!)
            in_ch_raw = (m_chrom % 12) in chord_pcs
            clash_raw = (lead_int is not None) and ((abs(m_chrom - lead_int) % 12) in (1, 11, 6))
            search_st = max(max_corr_st, 1.55) if (not in_ch_raw or clash_raw) else max_corr_st
            cands = []
            for cm in range(m_chrom - 2, m_chrom + 3):
                if abs(cm - core_midi) <= search_st + 0.05:
                    sc, cc, rl = _score_harmony_candidate(
                        cm, core_midi, voice_role, chord_pcs, chord_root, allowed_pcs,
                        loc_c, loc_b, lead_int, has_authoritative_chords,
                    )
                    if cm != m_chrom and (cm % 12) in chord_pcs:
                        rl = "chord_voice_fix" if not clash_raw else "harmony_clash_fix"
                    cands.append((cm, sc, cc, rl))
            cand_lists.append(cands or [(m_chrom, 0.0, c_chrom, "keep")])

    # 3. Decodificacion Viterbi de voice-leading sobre toda la pista
    n_notes = len(meta_notes)
    dp = [np.full(len(cand_lists[i]), -1e9, dtype=np.float64) for i in range(n_notes)]
    ptr = [np.zeros(len(cand_lists[i]), dtype=np.int32) for i in range(n_notes)]

    for ci, (_, sc, _, _) in enumerate(cand_lists[0]):
        dp[0][ci] = sc

    for i in range(1, n_notes):
        gap = meta_notes[i]["ta"] - meta_notes[i - 1]["tb"]
        same_phrase = gap < 0.85
        raw_jump = meta_notes[i]["core_midi"] - meta_notes[i - 1]["core_midi"]
        for ci, (cm, sc, _, _) in enumerate(cand_lists[i]):
            best_v = -1e18
            best_p = 0
            for pi, (pm, _, _, _) in enumerate(cand_lists[i - 1]):
                trans = 0.0
                if same_phrase:
                    new_jump = cm - pm
                    # Premiar conduccion de voces suave y preservar direccion melodica del cantante
                    jump_diff = abs(new_jump - raw_jump)
                    trans -= 0.16 * jump_diff
                    # Evitar saltos artificiales > 5 semitonos si el cantante no salto
                    if abs(new_jump) > 5 and abs(raw_jump) < 3.5:
                        trans -= 0.70
                val = dp[i - 1][pi] + trans + sc
                if val > best_v:
                    best_v = val
                    best_p = pi
            dp[i][ci] = best_v
            ptr[i][ci] = best_p

    chosen = [0] * n_notes
    chosen[-1] = int(np.argmax(dp[-1]))
    for i in range(n_notes - 2, -1, -1):
        chosen[i] = int(ptr[i + 1][chosen[i + 1]])

    # 4. Ensamblar note_info con desplazamientos finales y alertas
    resolved = []
    for i, mn in enumerate(meta_notes):
        target_midi, _, final_cons, role = cand_lists[i][chosen[i]]
        err_st = target_midi - mn["core_midi"]
        is_harm_fix = role in ("chord_voice_fix", "harmony_clash_fix", "double_lock")

        # Para armonias corregidas por acorde/choque usamos fuerza alta (>=0.92) para que no quede a medio camino!
        eff_strength = max(strength, 0.94) if is_harm_fix else (strength * 0.55 if role == "passing_tone" else strength)
        eff_cap = max(max_corr_st, 1.55) if is_harm_fix else max_corr_st

        if abs(err_st) * 100.0 <= deadzone_cents and not is_harm_fix:
            base_shift = 0.0
        else:
            base_shift = float(np.clip(err_st * eff_strength, -eff_cap, eff_cap))

        warn = ""
        if (target_midi % 12) not in mn["chord_pcs"] and mn["chord_pcs"] and role not in ("passing_tone", "scale_tension", "local_scale"):
            warn = f"Nota {NOTE_NAMES[target_midi % 12]} fuera de acorde {mn['chord']}"
        elif abs(base_shift) * 100.0 > 115.0:
            warn = f"Correccion amplia ({base_shift*100.0:+.0f}c) hacia {NOTE_NAMES[target_midi % 12]} en {mn['chord']}"

        resolved.append({
            "a": mn["a"], "b": mn["b"], "t_start": round(mn["ta"], 3), "t_end": round(mn["tb"], 3),
            "dur": mn["dur"], "core_midi": mn["core_midi"], "detected_midi": round(mn["core_midi"], 2),
            "target_midi": int(target_midi),
            "target_note": f"{NOTE_NAMES[int(target_midi) % 12]}{int(target_midi) // 12 - 1}",
            "base_shift": base_shift,
            "shift_cents": round(base_shift * 100.0, 1),
            "chord": mn["chord"], "local_key": mn["local_key"],
            "role": role,
            "cons_before": round(mn["c_chrom"], 2),
            "cons_after": round(final_cons, 2),
            "warning": warn,
        })

    return resolved, t_tr, midi_raw


def build_continuous_pitch_curve(
    resolved_notes: list[dict],
    t_tr: np.ndarray,
    midi_raw: np.ndarray,
    strength: float = 0.82,
    vibrato_preserve: float = 0.92,
    deadzone_cents: float = 12.0,
    transition_ms: float = 55.0,
) -> list[tuple[float, float, int]]:
    """Genera curva <PITCHENV> continua en tiempo absoluto de pista (evita caidas a 0 en cortes de item!)."""
    if not resolved_notes or len(t_tr) == 0:
        return []

    trans_s = max(0.020, float(transition_ms) / 1000.0)
    legato_gap_s = 0.145
    t_min_tr, t_max_tr = float(t_tr[0]), float(t_tr[-1])
    pts: list[tuple[float, float, int]] = [(t_min_tr, 0.0, 2)]

    def _add(t_abs: float, val: float, shape: int = 2):
        tc = round(float(np.clip(t_abs, t_min_tr, t_max_tr)), 5)
        vc = round(float(np.clip(val, -2.5, 2.5)), 4)
        if pts and tc <= pts[-1][0] + 0.003:
            if abs(tc - pts[-1][0]) <= 0.003:
                pts[-1] = (tc, vc, shape)
            return
        pts.append((tc, vc, shape))

    for idx_n, ni in enumerate(resolved_notes):
        a, b = ni["a"], ni["b"]
        ta, tb = float(t_tr[a]), float(t_tr[b - 1])
        base_shift = float(ni["base_shift"])
        is_harm_fix = ni["role"] in ("chord_voice_fix", "harmony_clash_fix", "double_lock")

        prev_gap = (ta - float(t_tr[resolved_notes[idx_n - 1]["b"] - 1])) if idx_n > 0 else 999.0
        next_gap = (float(t_tr[resolved_notes[idx_n + 1]["a"]]) - tb) if idx_n + 1 < len(resolved_notes) else 999.0

        if prev_gap >= legato_gap_s and (ta - t_min_tr) > 0.03:
            _add(ta - min(0.040, trans_s * 0.75), 0.0, 2)

        ramp_in = min(trans_s, ni["dur"] * 0.32)
        if ni["dur"] >= 0.55 and (b - a) >= 35:
            # Seguir suavemente drift lento en notas largas sin perder vibrato
            n_sub = max(2, int(round(ni["dur"] / 0.34)))
            edges = np.linspace(a, b, n_sub + 1, dtype=int)
            sub_pts = []
            for si in range(n_sub):
                sa, sb = int(edges[si]), int(edges[si + 1])
                if sb <= sa:
                    continue
                seg_med = float(np.nanmedian(midi_raw[sa:sb]))
                if np.isnan(seg_med):
                    seg_med = ni["core_midi"]
                sub_err = ni["target_midi"] - seg_med
                eff_s = max(strength, 0.94) if is_harm_fix else strength
                sub_sh = float(np.clip(sub_err * eff_s, -1.60, 1.60))
                if abs(sub_err) * 100.0 <= deadzone_cents and not is_harm_fix:
                    sub_sh = 0.0
                sub_pts.append((float(t_tr[(sa + sb - 1) // 2]), sub_sh))
            if sub_pts:
                if prev_gap >= legato_gap_s and ramp_in > 0.015:
                    _add(ta, sub_pts[0][1] * 0.45, 2)
                    _add(min(tb, ta + ramp_in), sub_pts[0][1], 2)
                else:
                    _add(ta, sub_pts[0][1], 2)
                for ts, ss in sub_pts:
                    if ts > ta + ramp_in * 0.5 and ts < tb - 0.03:
                        _add(ts, ss, 2)
                _add(max(ta + 0.005, tb - 0.012), sub_pts[-1][1], 2)
        else:
            if prev_gap >= legato_gap_s and ramp_in > 0.015:
                _add(ta, base_shift * 0.45, 2)
                _add(min(tb, ta + ramp_in), base_shift, 2)
            else:
                _add(ta, base_shift, 2)
            _add(max(ta + 0.005, tb - 0.010), base_shift, 2)

        if next_gap >= legato_gap_s and (tb + 0.040) < t_max_tr:
            _add(tb + min(0.045, trans_s * 0.85), 0.0, 2)

    if pts[-1][0] < t_max_tr:
        _add(t_max_tr, 0.0, 2)
    return pts


def slice_curve_to_item(
    track_pts: list[tuple[float, float, int]],
    item_pos: float,
    item_len: float,
) -> list[tuple[float, float, int]]:
    """Recorta la curva continua de pista al rango [item_pos, item_pos + item_len] sin caidas a 0."""
    if not track_pts or item_len <= 0.005:
        return []
    ts = np.array([p[0] for p in track_pts], dtype=np.float64)
    vs = np.array([p[1] for p in track_pts], dtype=np.float64)
    t_end = item_pos + item_len

    v_start = float(np.interp(item_pos, ts, vs))
    v_end = float(np.interp(t_end, ts, vs))
    out: list[tuple[float, float, int]] = [(0.0, round(v_start, 4), 2)]

    for t_p, v_p, sh in track_pts:
        if item_pos + 0.003 < t_p < t_end - 0.003:
            out.append((round(t_p - item_pos, 5), round(v_p, 4), sh))

    out.append((round(item_len, 5), round(v_end, 4), 2))
    # Si toda la envolvente del item es practicamente cero (< 1 cent), omitir
    if max(abs(p[1]) for p in out) < 0.01:
        return []
    return out


# Compatibilidad con firmas antiguas de compute_pitch_points_for_item
def compute_pitch_points_for_item(
    times: np.ndarray,
    f0: np.ndarray,
    voicing: np.ndarray,
    item_pos: float,
    item_len: float,
    chroma: np.ndarray,
    bass_chroma: np.ndarray,
    chroma_times: np.ndarray,
    chords: list[dict],
    key_segs: list[dict],
    global_root: int,
    global_mode: str,
    harmony_mode: str = "local",
    strength: float = 0.80,
    vibrato_preserve: float = 0.90,
    deadzone_cents: float = 12.0,
    max_correction_cents: float = 85.0,
    transition_ms: float = 55.0,
    lead_midi: np.ndarray | None = None,
    voice_role: str = "lead",
    has_authoritative_chords: bool = False,
):
    notes, t_tr, m_raw = solve_track_notes_v6(
        times, f0, voicing, item_pos, item_pos + item_len,
        chroma, bass_chroma, chroma_times, chords, key_segs,
        global_root, global_mode, voice_role=voice_role,
        harmony_mode=harmony_mode, has_authoritative_chords=has_authoritative_chords,
        strength=strength, deadzone_cents=deadzone_cents,
        max_correction_cents=max_correction_cents, lead_midi=lead_midi,
    )
    curve = build_continuous_pitch_curve(
        notes, t_tr, m_raw, strength=strength, vibrato_preserve=vibrato_preserve,
        deadzone_cents=deadzone_cents, transition_ms=transition_ms,
    )
    return slice_curve_to_item(curve, item_pos, item_len), notes


# ------------------------------------------------------------------
# MOTOR REAL TD-PSOLA (Pitch-Synchronous Overlap-Add) PARA PREVIEWS FIELES
# ------------------------------------------------------------------
def render_pitch_preview(
    x: np.ndarray,
    sr: int,
    t0: float,
    track_pts: list[tuple[float, float, int]],
    f0_times: np.ndarray | None = None,
    f0_hz: np.ndarray | None = None,
    voicing: np.ndarray | None = None,
) -> np.ndarray:
    """Sintesis vocal TD-PSOLA sincrona al pitch real.

    A diferencia del overlap-add granular de ventana fija (que casi no movia el pitch y
    generaba subarmonicos falsos), TD-PSOLA coloca marcas en cada pulso glotal real T0 = sr/f0
    y re-espacia los pulsos a T_syn = T0 / 2^(st/12), preservando formantes y consonantes sordas.
    """
    y = np.asarray(x, dtype=np.float64)
    n = len(y)
    if not track_pts or n < 512:
        return y.astype(np.float32)

    if f0_times is None or f0_hz is None or voicing is None:
        ft, fh, fv = extract_f0(y.astype(np.float32), sr, hop_ms=10.0, fmin=75.0, fmax=650.0)
        f0_times = ft + t0
        f0_hz = fh
        voicing = fv

    # Evaluar curva de shift (semitonos) y f0 en cada frame de 10 ms
    pt_t = np.array([p[0] for p in track_pts], dtype=np.float64)
    pt_v = np.array([p[1] for p in track_pts], dtype=np.float64)
    fr_shift = np.interp(f0_times, pt_t, pt_v)

    voiced_mask = (voicing >= 0.38) & (f0_hz >= 65.0) & (f0_hz <= 750.0) & (np.abs(fr_shift) >= 0.025)
    if not voiced_mask.any():
        return y.astype(np.float32)

    # Identificar regiones vocalizadas contiguas donde hay shift real
    out = y.copy()
    hop_s = float(f0_times[1] - f0_times[0]) if len(f0_times) > 1 else 0.010

    # Expandir 1 frame a los lados para suavizar bordes
    vm = voiced_mask.copy()
    padded = np.concatenate([[False], vm, [False]])
    starts = np.where(np.diff(padded.astype(np.int8)) == 1)[0]
    ends = np.where(np.diff(padded.astype(np.int8)) == -1)[0]

    # Pre-suavizar y ligeramente solo para localizar picos glotales consistentes (80..900 Hz)
    sos_pm = signal.butter(2, [70.0, min(950.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    y_lp = signal.sosfiltfilt(sos_pm, y)

    for fa, fb in zip(starts, ends):
        s_start = max(0, int(round((f0_times[fa] - t0 - hop_s) * sr)))
        s_end = min(n, int(round((f0_times[fb - 1] - t0 + hop_s) * sr)))
        seg_len = s_end - s_start
        if seg_len < 128:
            continue

        # Funciones rapidas de consulta f0(samp) y ratio(samp)
        def _f0_at(idx_abs: int) -> float:
            k = int(round((idx_abs / sr) / hop_s))
            k = max(fa, min(fb - 1, k))
            fval = float(f0_hz[k])
            return fval if fval >= 65.0 else float(np.median(f0_hz[fa:fb][f0_hz[fa:fb] >= 65.0]))

        def _ratio_at(idx_abs: int) -> float:
            t_cur = t0 + idx_abs / sr
            st = float(np.interp(t_cur, pt_t, pt_v))
            return float(2.0 ** (np.clip(st, -2.5, 2.5) / 12.0))

        # 1. Marcas de analisis (glottal peaks) espaciadas por T0(pos)
        T0_init = int(round(sr / max(_f0_at(s_start), 65.0)))
        search_end = min(s_end, s_start + T0_init)
        p0 = s_start + int(np.argmax(y_lp[s_start:search_end]))
        a_marks = [p0]
        a_periods = [T0_init]

        pos = p0
        while True:
            T0 = max(24, int(round(sr / max(_f0_at(pos), 65.0))))
            nxt_est = pos + T0
            if nxt_est >= s_end - 8:
                break
            rad = max(4, int(round(0.24 * T0)))
            lo = max(pos + max(16, T0 // 2), nxt_est - rad)
            hi = min(s_end - 1, nxt_est + rad)
            if hi <= lo:
                break
            best_p = lo + int(np.argmax(y_lp[lo:hi + 1]))
            a_marks.append(best_p)
            a_periods.append(T0)
            pos = best_p

        if len(a_marks) < 3:
            continue

        a_arr = np.asarray(a_marks, dtype=np.float64)
        p_arr = np.asarray(a_periods, dtype=np.float64)

        # 2. Marcas de sintesis avanzando por T_syn = T0 / ratio
        syn_buf = np.zeros(seg_len, dtype=np.float64)
        w_buf = np.zeros(seg_len, dtype=np.float64)

        s_pos = float(a_marks[0])
        while s_pos < s_end - 8:
            # Indice de marca de analisis mas cercana
            m_idx = int(np.argmin(np.abs(a_arr - s_pos)))
            am = int(a_marks[m_idx])
            T0 = int(round(p_arr[m_idx]))
            ratio = _ratio_at(int(round(s_pos)))
            T_syn = max(18.0, T0 / max(ratio, 0.5))

            # Extraer grano de longitud 2*T0 centrado en am (ventana Hanning)
            half_w = max(16, T0)
            g_a0 = am - half_w
            g_a1 = am + half_w
            s_c = int(round(s_pos)) - s_start
            g_s0 = s_c - half_w
            g_s1 = s_c + half_w

            # Recortar seguro a limites de y y syn_buf
            left_clip = max(0, -g_a0, -g_s0)
            right_clip = max(0, g_a1 - n, g_s1 - seg_len)
            full_len = 2 * half_w
            if left_clip + right_clip < full_len - 4:
                win_g = np.hanning(full_len)
                sl_w = win_g[left_clip:full_len - right_clip]
                sl_y = y[g_a0 + left_clip:g_a1 - right_clip]
                syn_buf[g_s0 + left_clip:g_s1 - right_clip] += sl_y * sl_w
                w_buf[g_s0 + left_clip:g_s1 - right_clip] += sl_w

            s_pos += T_syn

        # Normalizar y fundir con crossfade suave de 8 ms en bordes de la region vocalizada
        valid_w = w_buf > 1e-4
        seg_out = y[s_start:s_end].copy()
        seg_out[valid_w] = syn_buf[valid_w] / w_buf[valid_w]

        xf = min(int(round(0.008 * sr)), seg_len // 4)
        blend = np.ones(seg_len, dtype=np.float64)
        if xf > 1:
            blend[:xf] = np.linspace(0.0, 1.0, xf)
            blend[-xf:] = np.linspace(1.0, 0.0, xf)
        out[s_start:s_end] = y[s_start:s_end] * (1.0 - blend) + seg_out * blend

    return np.clip(out, -0.999, 0.999).astype(np.float32)
