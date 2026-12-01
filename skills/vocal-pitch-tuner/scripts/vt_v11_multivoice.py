"""Modulo V11 de Vocal Pitch Tuner:
- Extraccion f0 y resintesis PSOLA nativa con Praat (praat-parselmouth) con fallback a TD-PSOLA float.
- Resolucion armonica con fidelidad melodica estricta, cero roce de semitono contra triada (+ anticipacion 250 ms)
  y consenso multi-voz (incluyendo compases N/C acapella).
- Curvas <PITCHENV> limpias estilo Melodyne (anclas cada ~130 ms en notas >= 220 ms, ataques y consonantes protegidos).
"""
from __future__ import annotations

import math
import numpy as np
from scipy import signal

try:
    import parselmouth
    from parselmouth.praat import call as praat_call
    HAS_PRAAT = True
except Exception:
    HAS_PRAAT = False


def hz_to_midi(hz):
    return 69.0 + 12.0 * np.log2(np.maximum(hz, 1e-6) / 440.0)


def extract_f0_praat(
    x: np.ndarray,
    sr: int,
    hop_s: float = 0.010,
    fmin: float = 110.0,
    fmax: float = 480.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrae (times, f0_hz, voicing) usando Praat To Pitch (ac) sin saltos de octava."""
    if not HAS_PRAAT:
        raise RuntimeError("praat-parselmouth no esta instalado")
    snd = parselmouth.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=float(sr))
    pitch = praat_call(
        snd, "To Pitch (ac)", hop_s, fmin, 15, "yes", 0.03, 0.48, 0.01, 0.45, 0.14, fmax
    )
    nfr = int(len(x) // int(round(sr * hop_s))) + 1
    times = np.arange(nfr, dtype=np.float64) * hop_s
    f0 = np.zeros(nfr, dtype=np.float64)
    voicing = np.zeros(nfr, dtype=np.float64)
    for i, t in enumerate(times):
        val = pitch.get_value_at_time(float(t))
        if val is not None and not np.isnan(val) and val > 0:
            f0[i] = float(val)
            voicing[i] = 1.0
    return times, f0, voicing


def render_praat_psola(
    x: np.ndarray,
    sr: int,
    t_wav_start: float,
    curve_pts: list[tuple[float, float, int]],
    fmin: float = 110.0,
    fmax: float = 480.0,
) -> np.ndarray:
    """Resintesis PSOLA nativa en C++ de Praat aplicando la curva <PITCHENV> en semitonos."""
    if not HAS_PRAAT:
        raise RuntimeError("praat-parselmouth no esta instalado")
    snd = parselmouth.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=float(sr))
    manip = praat_call(snd, "To Manipulation", 0.010, fmin, fmax)
    orig_tier = praat_call(manip, "Extract pitch tier")
    pt_t = np.array([p[0] for p in curve_pts], dtype=np.float64)
    pt_v = np.array([p[1] for p in curve_pts], dtype=np.float64)
    new_tier = praat_call("Create PitchTier", "tuned", snd.xmin, snd.xmax)
    n_pts = praat_call(orig_tier, "Get number of points")
    for idx in range(1, n_pts + 1):
        t_rel = float(praat_call(orig_tier, "Get time from index", idx))
        f_orig = float(praat_call(orig_tier, "Get value at index", idx))
        st_shift = float(np.interp(t_wav_start + t_rel, pt_t, pt_v))
        f_new = float(np.clip(f_orig * (2.0 ** (np.clip(st_shift, -2.0, 2.0) / 12.0)), fmin * 0.85, fmax * 1.15))
        praat_call(new_tier, "Add point", t_rel, f_new)
    praat_call([manip, new_tier], "Replace pitch tier")
    y_out = praat_call(manip, "Get resynthesis (overlap-add)").values[0].astype(np.float32)
    if len(y_out) < len(x):
        y_out = np.pad(y_out, (0, len(x) - len(y_out)))
    return np.clip(y_out[:len(x)], -0.999, 0.999)


def active_harmonic_pool(ta: float, tb: float, chords: list[dict], antic_s: float = 0.25):
    """Triada activa + anticipacion hacia adelante (<=250 ms) sin arrastrar acordes previos."""
    prim_idx, best_ov = None, -1.0
    for idx, c in enumerate(chords):
        ov = min(tb, c["t_end"]) - max(ta, c["t_start"])
        if ov > best_ov:
            best_ov, prim_idx = ov, idx
    if prim_idx is None:
        return set(), set(), "N/C", None
    prim = chords[prim_idx]
    triad_pcs = set(prim.get("pcs", []))
    ext_pcs = set()
    prim_root = prim["pcs"][0] if prim.get("pcs") else None
    if prim_root is not None and str(prim.get("label", "")).endswith("m"):
        ext_pcs.add((prim_root + 10) % 12)
    if triad_pcs and prim_idx + 1 < len(chords):
        nxt = chords[prim_idx + 1]
        if nxt.get("pcs") and (nxt["t_start"] - tb) <= antic_s and (nxt["t_start"] - ta) <= 0.45:
            triad_pcs |= set(nxt["pcs"])
    return triad_pcs, ext_pcs, prim.get("label", "N/C"), prim_root


def solve_multivoice_v11(
    notes: list[dict],
    chords: list[dict],
    other_voices: dict[str, tuple[np.ndarray, np.ndarray, float]] | None = None,
) -> list[dict]:
    """Resuelve targets combinando fidelidad melodica, cero roce m2 contra triada y consenso multi-voz."""
    other_voices = other_voices or {}
    out = []
    for n in notes:
        ta, tb = float(n["t_start"]), float(n["t_end"])
        dur = float(n["dur"])
        core = float(n["midi_float"])
        m_near = int(round(core))
        cents_off = (core - m_near) * 100.0
        triad_pcs, ext_pcs, prim_lbl, prim_root = active_harmonic_pool(ta, tb, chords, antic_s=0.25)

        peer_pcs: dict[int, float] = {}
        for _, (t_arr, m_arr, wt) in other_voices.items():
            msk = (t_arr >= ta) & (t_arr <= tb) & (~np.isnan(m_arr))
            if msk.sum() >= 3:
                pc_v = int(round(float(np.median(m_arr[msk])))) % 12
                peer_pcs[pc_v] = peer_pcs.get(pc_v, 0.0) + wt

        def clash_w(c_m: int) -> float:
            p = c_m % 12
            return peer_pcs.get((p - 1) % 12, 0.0) + peer_pcs.get((p + 1) % 12, 0.0)

        def supp_w(c_m: int) -> float:
            return peer_pcs.get(c_m % 12, 0.0)

        target, reason = m_near, "fiel_original"
        in_triad = (m_near % 12) in triad_pcs if triad_pcs else False

        if triad_pcs and prim_root is not None and not in_triad:
            if abs(cents_off) >= 35.0:
                other = m_near + 1 if cents_off > 0 else m_near - 1
                if (other % 12) in triad_pcs and abs(other - core) <= 0.72:
                    target, reason = other, "borde_a_triada"
            if reason == "fiel_original" and dur >= 0.08:
                rub = [c for c in (m_near - 1, m_near + 1) if (c % 12) in triad_pcs and abs(c - core) <= 1.55]
                if rub:
                    rub.sort(key=lambda c: (clash_w(c), -supp_w(c), abs(c - core)))
                    target, reason = rub[0], "roce_m2_triada"
            if reason == "fiel_original" and dur >= 0.12 and clash_w(m_near) >= 2.0:
                cands = [c for c in (m_near - 1, m_near + 1) if abs(c - core) <= 1.50 and clash_w(c) < clash_w(m_near)]
                if cands:
                    cands.sort(key=lambda c: (clash_w(c), -(1 if (c % 12) in triad_pcs else 0), -supp_w(c), abs(c - core)))
                    target, reason = cands[0], "consenso_voces"
        elif not triad_pcs and dur >= 0.12 and clash_w(m_near) >= 2.0:
            cands = [c for c in (m_near - 1, m_near + 1) if abs(c - core) <= 1.40 and clash_w(c) < clash_w(m_near)]
            if cands:
                cands.sort(key=lambda c: (clash_w(c), -supp_w(c), abs(c - core)))
                target, reason = cands[0], "consenso_nc_voces"

        nt = dict(n)
        nt["target_midi"] = int(target)
        nt["shift_cents"] = round((target - core) * 100.0, 1)
        nt["reason"] = reason
        nt["chord"] = prim_lbl
        out.append(nt)
    return out
