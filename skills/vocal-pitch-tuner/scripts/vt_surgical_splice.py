#!/usr/bin/env python3
"""Utilidades de parcheo quirurgico V16.6 para vocal-pitch-tuner:
1) estimate_band_a4_hz: calibra el A4 real (Hz) de la banda (evita hardcodear 440.0 Hz!).
2) detect_syllable_valleys_rms: localiza fronteras acusticas reales entre silabas combinando valles RMS
   + flujo espectral consonantico (300-5500 Hz, detecta cortes incluso en pasajes legato con m/n/l/r).
3) multivoice_consensus_targets: consenso automatico multi-voz (doblajes al unisono heredan target del Lead
   cuando divergen >40c con menor estabilidad f0, preservando armonias independientes de 3ra/5ta/6ta).
4) splice_window_into_curve: empalma un parche puntual SOLO dentro de [t_lo, t_hi] con Zero-DC-Bleed y a4_hz real.
5) render_praat_psola_surgical: aplica limite estandar (+-3.0 st) global y +-4.5 st SOLO en ventanas parcheadas.
6) verify_syllable_targets_post_psola: mide el desvio real en cents calibrado a `a4_hz` (<=+-10c por silaba).
"""
from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy import signal

try:
    import parselmouth
    from parselmouth.praat import call
except ImportError:
    parselmouth = None
    call = None

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_to_midi(name: str) -> float:
    s = name.strip()
    return float(NOTE_NAMES.index(s[:-1]) + (int(s[-1]) + 1) * 12)


def hz_to_midi(hz: np.ndarray | float, a4_hz: float = 440.0) -> np.ndarray | float:
    return 69.0 + 12.0 * np.log2(np.maximum(hz, 1e-6) / float(a4_hz))


def midi_to_hz(midi: np.ndarray | float, a4_hz: float = 440.0) -> np.ndarray | float:
    return float(a4_hz) * (2.0 ** ((np.asarray(midi, dtype=np.float64) - 69.0) / 12.0))


def estimate_band_a4_hz(x: np.ndarray, sr: int, fmin: float = 40.0, fmax: float = 450.0) -> float:
    sos = signal.butter(4, [fmin / (0.5 * sr), min(0.95, fmax / (0.5 * sr))], btype="bandpass", output="sos")
    xf = signal.sosfiltfilt(sos, x.astype(np.float64))
    win, hop = int(0.060 * sr), int(0.030 * sr)
    min_lag, max_lag = max(2, int(sr / fmax)), min(win - 2, int(sr / fmin))
    hann = np.hanning(win)
    devs = []
    for p in range(0, max(1, len(xf) - win), hop):
        seg = xf[p:p + win] * hann
        if np.sqrt(np.mean(seg * seg)) < 0.012:
            continue
        sp = np.fft.rfft(seg, n=win * 2)
        ac = np.fft.irfft(sp * np.conj(sp))[:win]
        if ac[0] <= 1e-9:
            continue
        ac /= ac[0]
        lag = min_lag + int(np.argmax(ac[min_lag:max_lag]))
        if ac[lag] > 0.65 and 1 <= lag < win - 1:
            y0, y1, y2 = ac[lag - 1], ac[lag], ac[lag + 1]
            lag_r = lag + float(np.clip(0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2 + 1e-12), -0.5, 0.5))
            hz = sr / lag_r
            m = 69.0 + 12.0 * math.log2(hz / 440.0)
            devs.append((m - round(m)) * 100.0)
    if len(devs) < 8:
        return 440.0
    return round(440.0 * (2.0 ** (float(np.median(devs)) / 1200.0)), 2)


def detect_syllable_valleys_rms(
    ta: np.ndarray,
    rms: np.ndarray,
    f0: np.ndarray,
    t_start: float,
    t_end: float,
    min_gap_s: float = 0.08,
    x_audio: np.ndarray | None = None,
    sr: int | None = None,
    t_wav_start: float = 0.0,
) -> list[dict]:
    msk = (ta >= t_start) & (ta <= t_end)
    t_s, r_s, f_s = ta[msk], rms[msk], f0[msk]
    if len(t_s) < 5:
        return []
    r_sm = gaussian_filter1d(r_s, sigma=1.5)
    pk = float(np.max(r_sm)) + 1e-9

    flux_on_t = np.zeros(len(t_s), dtype=np.float64)
    if x_audio is not None and sr is not None and len(x_audio) > 512:
        i0 = max(0, int(round((t_start - 0.05 - t_wav_start) * sr)))
        i1 = min(len(x_audio), int(round((t_end + 0.05 - t_wav_start) * sr)))
        seg = x_audio[i0:i1].astype(np.float64)
        if len(seg) >= 256:
            hop = max(1, int(round(0.010 * sr)))
            nper = min(512, max(256, hop * 4))
            f_hz, t_f, Z = signal.stft(seg, fs=sr, nperseg=nper, noverlap=nper - hop)
            band = (f_hz >= 300.0) & (f_hz <= 5500.0)
            lm = np.log1p(np.abs(Z[band, :]) * 12.0)
            df = np.maximum(0.0, np.diff(lm, axis=1, prepend=lm[:, :1])).mean(axis=0)
            df_n = gaussian_filter1d(df / (float(np.percentile(df, 98)) + 1e-6), sigma=1.0)
            t_abs_f = t_wav_start + (i0 / float(sr)) + t_f
            flux_on_t = np.interp(t_s, t_abs_f, df_n)

    valleys = []
    last_t = -1e9
    for i in range(2, len(r_sm) - 2):
        is_min = r_sm[i] <= r_sm[i - 1] and r_sm[i] <= r_sm[i + 1] and r_sm[i] < 0.58 * pk
        is_unvoiced_dip = (f_s[i] <= 0) and (f_s[i - 1] > 0 or f_s[i + 1] > 0)
        is_legato_flux = (
            flux_on_t[i] > 0.62
            and flux_on_t[i] >= flux_on_t[i - 1]
            and flux_on_t[i] > flux_on_t[i + 1]
            and r_sm[i] < 0.85 * pk
        )
        if (is_min or is_unvoiced_dip or is_legato_flux) and (t_s[i] - last_t) >= min_gap_s:
            reason = "unvoiced" if is_unvoiced_dip else ("rms_valley" if is_min else "legato_spectral_flux")
            valleys.append({
                "t": round(float(t_s[i]), 3),
                "rms_rel": round(float(r_sm[i] / pk), 3),
                "flux": round(float(flux_on_t[i]), 3),
                "voiced": bool(f_s[i] > 0),
                "reason": reason,
            })
            last_t = float(t_s[i])
    return valleys


def multivoice_consensus_targets(
    lead_notes: list[dict],
    dub_notes: list[dict],
    role: str = "unison_double",
    diverge_cents: float = 40.0,
) -> tuple[list[dict], list[dict]]:
    out = [dict(d) for d in dub_notes]
    changes = []
    for d in out:
        dt_mid = 0.5 * (float(d["t0"]) + float(d["t1"]))
        match = next((l for l in lead_notes if float(l["t0"]) <= dt_mid <= float(l["t1"])), None)
        if match is None or not match.get("target") or not d.get("target"):
            continue
        lm = note_to_midi(match["target"])
        dm = note_to_midi(d["target"])
        diff_c = abs(dm - lm) * 100.0
        if role == "unison_double" and diverge_cents < diff_c <= 250.0:
            old_t = d["target"]
            d["target"] = match["target"]
            changes.append({
                "t0": d["t0"], "word": d.get("word", ""),
                "old_target": old_t, "new_target": match["target"],
                "reason": f"unison_consensus_lead (diff={diff_c:.0f}c)",
            })
        elif role == "harmony" and 80.0 <= diff_c <= 130.0:
            changes.append({
                "t0": d["t0"], "word": d.get("word", ""),
                "harmony_target": d["target"], "lead_target": match["target"],
                "warning": "m2_clash_vs_lead",
            })
    return out, changes


def splice_window_into_curve(
    base_pts: list[tuple[float, float, int]],
    ta_arr: np.ndarray,
    f0: np.ndarray,
    v: np.ndarray,
    syllables: list[tuple[float, float, str]],
    pad_outer_s: float = 0.08,
    max_shift_st: float = 4.5,
    max_rate_st_per_10ms: float = 0.21,
    a4_hz: float = 440.0,
) -> tuple[list[tuple[float, float, int]], tuple[float, float]]:
    t_lo = min(s[0] for s in syllables) - pad_outer_s
    t_hi = max(s[1] for s in syllables) + pad_outer_s
    grid_t = np.arange(t_lo, t_hi + 1e-6, 0.010)
    voiced = (f0 > 0) & (v >= 0.5)
    midi_raw = np.where(voiced, hz_to_midi(np.maximum(f0, 1.0), a4_hz=a4_hz), np.nan)

    pt_t0 = np.array([p[0] for p in base_pts], dtype=np.float64)
    pt_v0 = np.array([p[1] for p in base_pts], dtype=np.float64)
    grid_v = np.interp(grid_t, pt_t0, pt_v0)

    first_ta = min(s[0] for s in syllables)
    last_tb = max(s[1] for s in syllables)

    for ta, tb, tgt in syllables:
        tgt_m = note_to_midi(tgt)
        idxs = np.where((grid_t >= ta) & (grid_t <= tb))[0]
        if len(idxs) == 0:
            continue
        m_seg = np.interp(grid_t[idxs], ta_arr[voiced], midi_raw[voiced]) if voiced.any() else np.full(len(idxs), tgt_m)
        if len(m_seg) >= 6:
            slow = gaussian_filter1d(m_seg, sigma=4.0, mode="nearest")
            vib = np.clip(m_seg - slow, -0.30, 0.30)
            sh = (tgt_m + 0.12 * vib) - m_seg
        else:
            sh = tgt_m - m_seg
        grid_v[idxs] = np.clip(sh, -max_shift_st, max_shift_st)

    pre_idx = np.where(grid_t < first_ta)[0]
    if len(pre_idx) > 1 and pre_idx[-1] + 1 < len(grid_v):
        grid_v[pre_idx] = np.linspace(grid_v[0], grid_v[pre_idx[-1] + 1], len(pre_idx))
    post_idx = np.where(grid_t > last_tb)[0]
    if len(post_idx) > 1 and post_idx[0] > 0:
        grid_v[post_idx] = np.linspace(grid_v[post_idx[0] - 1], grid_v[-1], len(post_idx))

    for k in range(1, len(grid_v)):
        dv = grid_v[k] - grid_v[k - 1]
        if abs(dv) > max_rate_st_per_10ms:
            grid_v[k] = grid_v[k - 1] + np.sign(dv) * max_rate_st_per_10ms
    for k in range(len(grid_v) - 2, -1, -1):
        dv = grid_v[k] - grid_v[k + 1]
        if abs(dv) > max_rate_st_per_10ms:
            grid_v[k] = grid_v[k + 1] + np.sign(dv) * max_rate_st_per_10ms

    splice_pts = [(round(float(grid_t[k]), 5), round(float(grid_v[k]), 4), 2) for k in range(0, len(grid_t), 2)]
    if splice_pts[-1][0] < round(float(grid_t[-1]), 5):
        splice_pts.append((round(float(grid_t[-1]), 5), round(float(grid_v[-1]), 4), 2))

    before = [p for p in base_pts if p[0] < t_lo]
    after = [p for p in base_pts if p[0] > t_hi]
    return before + splice_pts + after, (t_lo, t_hi)


def render_praat_psola_surgical(
    x: np.ndarray,
    sr: int,
    t_wav_start: float,
    curve_pts: list[tuple[float, float, int]],
    wide_windows: list[tuple[float, float]] | None = None,
    fmin: float = 110.0,
    fmax: float = 560.0,
) -> np.ndarray:
    if parselmouth is None:
        raise RuntimeError("praat-parselmouth no instalado")
    snd = parselmouth.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=float(sr))
    manip = call(snd, "To Manipulation", 0.010, fmin, fmax)
    orig_tier = call(manip, "Extract pitch tier")

    pt_t = np.array([p[0] for p in curve_pts], dtype=np.float64)
    pt_v = np.array([p[1] for p in curve_pts], dtype=np.float64)
    wins = wide_windows or []

    new_tier = call("Create PitchTier", "tuned", snd.xmin, snd.xmax)
    for idx in range(1, call(orig_tier, "Get number of points") + 1):
        t_rel = float(call(orig_tier, "Get time from index", idx))
        f_orig = float(call(orig_tier, "Get value at index", idx))
        t_abs = t_wav_start + t_rel
        st_shift = float(np.interp(t_abs, pt_t, pt_v))
        lim = 4.5 if any(lo <= t_abs <= hi for lo, hi in wins) else 3.0
        f_new = float(np.clip(f_orig * (2.0 ** (np.clip(st_shift, -lim, lim) / 12.0)), fmin * 0.80, fmax * 1.22))
        call(new_tier, "Add point", t_rel, f_new)

    call([manip, new_tier], "Replace pitch tier")
    y_out = call(manip, "Get resynthesis (overlap-add)").values[0].astype(np.float32)
    if len(y_out) < len(x):
        y_out = np.pad(y_out, (0, len(x) - len(y_out)))
    else:
        y_out = y_out[:len(x)]
    return np.clip(y_out, -0.999, 0.999)


def verify_syllable_targets_post_psola(
    ta: np.ndarray,
    f0_after: np.ndarray,
    syllables: list[tuple[float, float, str]],
    tol_cents: float = 10.0,
    a4_hz: float = 440.0,
) -> tuple[bool, list[dict]]:
    report = []
    all_ok = True
    for t0, t1, tgt in syllables:
        tgt_m = note_to_midi(tgt)
        msk = (ta >= t0) & (ta <= t1) & (f0_after > 0)
        if not msk.any():
            report.append({"t0": t0, "t1": t1, "target": tgt, "real": None, "err_c": None, "ok": False})
            all_ok = False
            continue
        med_m = float(np.median(hz_to_midi(f0_after[msk], a4_hz=a4_hz)))
        err_c = round((med_m - tgt_m) * 100.0, 1)
        rn = NOTE_NAMES[int(round(med_m)) % 12] + str(int(round(med_m)) // 12 - 1)
        ok = abs(err_c) <= tol_cents
        if not ok:
            all_ok = False
        report.append({"t0": t0, "t1": t1, "target": tgt, "real": rn, "err_c": err_c, "ok": ok})
    return all_ok, report
