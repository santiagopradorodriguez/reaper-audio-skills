"""Motor DSP para cuantizacion musical de bajo (BASS DI) y guitarras (GTR L/R) en REAPER.

Incluye:
- Decodificacion via ffmpeg con fallback nativo WAV + render seco equal-power y Stretch Markers.
- Extraccion de pulso/groove desde pistas de bateria (Kick/Snare) y/o mapa de tempo del .RPP.
- Detectores de transientes especializados:
  * Bass DI: subida sub/grave (40-260 Hz) + click de pua/dedo (500-3800 Hz) + flujo de cambio
    de nota (45-420 Hz) con gate relativo al techo dinamico (funciona incluso en bajos comprimidos
    y continuos sin silencios entre corcheas).
  * Guitarra (L/R): SuperFlux (180-8000 Hz) con agrupacion de rasgueos (>=65 ms) para nunca
    partir un rasgueo al medio.
- Retroceso fino (backtracking a 1 ms) hasta la rodilla previa al ataque + cruce por cero seguro.
"""
from __future__ import annotations

import math
import shutil
import subprocess
import wave
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage, signal
from scipy.io import wavfile

EPS = 1e-10
_CACHE: dict = {}


def _decode_wav_native(path: str, sr: int) -> np.ndarray:
    try:
        file_sr, data = wavfile.read(path)
        if data.dtype == np.uint8:
            x = (data.astype(np.float32) - 128.0) / 128.0
        elif data.dtype == np.int16:
            x = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            x = data.astype(np.float32) / 2147483648.0
        else:
            x = data.astype(np.float32)
    except Exception:
        with wave.open(path, "rb") as w:
            file_sr = w.getframerate()
            nch = w.getnchannels()
            sw = w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if sw == 3:
            a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            vals = (a[:, 0].astype(np.int32) | (a[:, 1].astype(np.int32) << 8) | (a[:, 2].astype(np.int32) << 16))
            vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
            x = (vals.astype(np.float32) / 8388608.0).reshape(-1, nch)
        elif sw == 2:
            x = (np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0).reshape(-1, nch)
        else:
            raise RuntimeError(f"Formato WAV no soportado sin ffmpeg: sampwidth={sw}")

    if x.ndim == 2:
        x = x.mean(axis=1, dtype=np.float32)
    if file_sr != sr and len(x) > 1:
        g = math.gcd(int(file_sr), int(sr))
        x = signal.resample_poly(x.astype(np.float64), int(sr) // g, int(file_sr) // g).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def decode(path: str, sr: int) -> np.ndarray:
    key = (path, int(sr))
    if key not in _CACHE:
        if shutil.which("ffmpeg") is not None:
            cmd = [
                "ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", "1",
                "-ar", str(int(sr)), "-f", "f32le", "-",
            ]
            res = subprocess.run(cmd, capture_output=True)
            if res.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg no pudo decodificar {path}: "
                    f"{res.stderr.decode(errors='ignore')[:400]}"
                )
            _CACHE[key] = np.frombuffer(res.stdout, dtype=np.float32).copy()
        else:
            _CACHE[key] = _decode_wav_native(path, int(sr))
    return _CACHE[key]


@dataclass
class Clip:
    position: float
    length: float
    file: str
    soffs: float
    rate: float = 1.0
    fadein: float = 0.0
    fadeout: float = 0.0
    stretch_markers: list[tuple[float, float]] | None = None


def render(clips: list[Clip], sr: int, t0: float, t1: float) -> np.ndarray:
    n = max(1, int(round((t1 - t0) * sr)))
    out = np.zeros(n, np.float32)
    for c in clips:
        if not c.file or c.length <= 0:
            continue
        x = decode(c.file, sr)
        m = int(round(c.length * sr))
        if m < 2:
            continue

        if c.stretch_markers and len(c.stretch_markers) >= 2:
            sm_pos = np.array([p[0] for p in c.stretch_markers], dtype=np.float64)
            sm_src = np.array([p[1] for p in c.stretch_markers], dtype=np.float64)
            t_local = np.arange(m, dtype=np.float64) / sr
            t_src = np.interp(t_local, sm_pos, sm_src)
            idx_src = (c.soffs + t_src) * sr
            valid = (idx_src >= 0.0) & (idx_src < len(x) - 1.0)
            seg = np.zeros(m, dtype=np.float32)
            if valid.any():
                seg[valid] = np.interp(idx_src[valid], np.arange(len(x)), x).astype(np.float32)
        else:
            src_n = max(2, int(round(c.length * c.rate * sr)))
            a = int(round(c.soffs * sr))
            seg = np.zeros(src_n, np.float32)
            lo, hi = max(a, 0), min(a + src_n, len(x))
            if hi > lo:
                seg[lo - a:hi - a] = x[lo:hi]
            if src_n != m:
                seg = np.interp(np.linspace(0.0, src_n - 1, m), np.arange(src_n), seg).astype(np.float32)

        fi = min(int(round(c.fadein * sr)), m)
        fo = min(int(round(c.fadeout * sr)), m)
        if fi > 1:
            seg[:fi] *= np.sin(np.linspace(0.0, 0.5 * np.pi, fi, dtype=np.float32))
        if fo > 1:
            seg[m - fo:] *= np.cos(np.linspace(0.0, 0.5 * np.pi, fo, dtype=np.float32))

        p = int(round((c.position - t0) * sr))
        s0, s1 = max(p, 0), min(p + m, n)
        if s1 > s0:
            out[s0:s1] += seg[s0 - p:s1 - p]
    return out


def snap_zero_crossing_safe(
    path: str,
    src_t: float,
    sr: int,
    search_s: float = 0.006,
    prefer_rising: bool = True,
) -> float:
    x = decode(path, sr)
    i = int(round(src_t * sr))
    r = max(1, int(round(search_s * sr)))
    a, b = max(2, i - r), min(len(x) - 2, i + r)
    if b <= a:
        return src_t
    seg = x[a - 1:b + 1]
    if prefer_rising:
        zc = np.where((seg[:-1] <= 0.0) & (seg[1:] > 0.0))[0] + (a - 1)
        if len(zc) == 0:
            zc = np.where(np.signbit(seg[:-1]) != np.signbit(seg[1:]))[0] + (a - 1)
    else:
        zc = np.where(np.signbit(seg[:-1]) != np.signbit(seg[1:]))[0] + (a - 1)
    if len(zc) == 0:
        return (a + int(np.argmin(np.abs(x[a:b])))) / sr
    dist_n = np.abs(zc - i) / float(max(r, 1))
    slope = np.abs(x[zc + 1] - x[zc])
    slope_n = slope / (float(np.max(slope)) + 1e-9)
    idx = int(zc[int(np.argmin(0.55 * dist_n + 0.45 * slope_n))])
    return idx / sr


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if n <= 1 or len(x) < 2:
        return x.copy()
    w = np.hanning(n + 2)[1:-1]
    w /= w.sum()
    return np.convolve(np.pad(x, (n, n), mode="edge"), w, mode="same")[n:-n]


def _band_rms_db(x: np.ndarray, sr: int, f_lo: float, f_hi: float, hop_ms: float = 5.0, win_ms: float = 16.0) -> tuple[np.ndarray, float]:
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    win = max(8, int(round(sr * win_ms / 1000.0)))
    x64 = np.asarray(x, dtype=np.float64)
    nyq = 0.48 * sr
    f_lo_c = max(20.0, min(f_lo, nyq * 0.9))
    f_hi_c = max(f_lo_c + 10.0, min(f_hi, nyq))
    if len(x64) > 32:
        sos = signal.butter(4, [f_lo_c, f_hi_c], btype="bandpass", fs=sr, output="sos")
        xf = signal.sosfiltfilt(sos, x64)
    else:
        xf = x64
    c = np.concatenate([[0.0], np.cumsum(xf * xf)])
    nfr = len(xf) // hop + 1
    centers = np.arange(nfr) * hop
    a = np.clip(centers - win // 2, 0, len(xf))
    b = np.clip(centers + win // 2, 0, len(xf))
    e = (c[b] - c[a]) / np.maximum(b - a, 1)
    return 10.0 * np.log10(e + EPS), hop / sr


def _superflux(
    x: np.ndarray,
    sr: int,
    f_lo: float,
    f_hi: float,
    hop_ms: float = 5.0,
    win_ms: float = 24.0,
    max_filter_bins: int = 3,
) -> tuple[np.ndarray, float]:
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    win = max(64, int(round(sr * win_ms / 1000.0)))
    n_fft = 1 << int(np.ceil(np.log2(win)))
    nfr = len(x) // hop + 1
    xp = np.pad(np.asarray(x, np.float32), (win // 2, win // 2 + hop))
    fr = sliding_window_view(xp, win)[::hop][:nfr]
    w = np.hanning(win).astype(np.float32)

    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mask = (freqs >= f_lo) & (freqs <= min(f_hi, 0.48 * sr))
    n_bins = int(mask.sum())
    if n_bins < 2:
        return np.zeros(nfr, dtype=np.float64), hop / sr

    S = np.empty((nfr, n_bins), dtype=np.float32)
    for a in range(0, nfr, 2048):
        mag = np.abs(np.fft.rfft(fr[a:a + 2048] * w, n_fft, axis=1))[:, mask]
        S[a:a + len(mag)] = np.log1p(25.0 * mag)

    S_ref = ndimage.maximum_filter1d(S, size=max_filter_bins, axis=1)
    diff = np.maximum(0.0, S[1:] - S_ref[:-1])
    flux = np.concatenate([[0.0], diff.mean(axis=1).astype(np.float64)])
    return flux, hop / sr


def _adaptive_peaks(odf: np.ndarray, step_s: float, min_dist_ms: float, thresh_mult: float = 1.5, floor_q: float = 35.0) -> np.ndarray:
    s = _smooth(odf, max(1, int(round(0.010 / step_s))))
    if len(s) < 5 or float(np.max(s)) < 1e-8:
        return np.array([], dtype=np.int32)
    med_w = max(5, int(round(0.32 / step_s)))
    if med_w % 2 == 0:
        med_w += 1
    loc_med = ndimage.median_filter(s, size=med_w)
    glob_std = float(np.std(s)) + 1e-9
    glob_floor = float(np.percentile(s, floor_q))
    norm_odf = np.maximum(0.0, s - loc_med)
    min_h = max(glob_std * 0.42 * thresh_mult, glob_floor * 0.45)
    prom = max(glob_std * 0.32 * thresh_mult, 1e-5)
    dist = max(1, int(round((min_dist_ms / 1000.0) / step_s)))
    peaks, _ = signal.find_peaks(norm_odf, height=min_h, prominence=prom, distance=dist)
    return peaks.astype(np.int32)


def _backtrack_attack_knee(x: np.ndarray, sr: int, t0: float, peak_t: float, max_back_ms: float = 26.0) -> float:
    hop = max(1, int(round(sr * 0.001)))
    win = max(4, int(round(sr * 0.004)))
    idx_p = int(round((peak_t - t0) * sr))
    back_samps = int(round((max_back_ms / 1000.0) * sr))
    a = max(0, idx_p - back_samps)
    b = min(len(x), idx_p + win)
    if b - a < win + 2:
        return peak_t
    seg = x[a:b].astype(np.float64)
    c = np.concatenate([[0.0], np.cumsum(seg * seg)])
    nfr = (len(seg) - win) // hop + 1
    if nfr < 4:
        return peak_t
    starts = np.arange(nfr) * hop
    env = 10.0 * np.log10((c[starts + win] - c[starts]) / float(win) + EPS)
    env = _smooth(env, 3)
    p_rel = len(env) - 1
    min_idx = int(np.argmin(env[:max(2, p_rel)]))
    rise_thr = float(env[min_idx]) + min(5.5, 0.35 * max(0.0, float(env[p_rel] - env[min_idx])))
    hits = np.where(env[min_idx:p_rel + 1] >= rise_thr)[0]
    knee = min_idx + int(hits[0]) if len(hits) else min_idx
    return t0 + (a + knee * hop) / sr


def infer_instrument_type(track_name: str, x: np.ndarray, sr: int) -> str:
    nm = (track_name or "").lower()
    if any(k in nm for k in ("bass", "bajo", "sub", "di")):
        if not any(k in nm for k in ("gtr", "guit", "acoust")):
            return "bass"
    if any(k in nm for k in ("gtr", "guit", "rhythm", "ritm", "lead", "acoust", "clean", "dist", "crunch")):
        return "guitar"
    if len(x) > 512:
        freqs = np.fft.rfftfreq(min(len(x), 65536), 1.0 / sr)
        P = np.abs(np.fft.rfft(x[:min(len(x), 65536)])) ** 2
        e_low = float(P[(freqs >= 40) & (freqs <= 260)].sum())
        e_hi = float(P[(freqs >= 600) & (freqs <= 5000)].sum())
        if e_low > e_hi * 1.4:
            return "bass"
    return "guitar"


def detect_drum_transients(x: np.ndarray, sr: int, t0: float) -> list[dict]:
    e_kick, step_s = _band_rms_db(x, sr, 35.0, 165.0, hop_ms=4.0, win_ms=14.0)
    dk = np.maximum(0.0, np.diff(e_kick, prepend=e_kick[0]))
    f_snare, _ = _superflux(x, sr, 180.0, 6000.0, hop_ms=4.0, win_ms=20.0, max_filter_bins=3)

    n = min(len(dk), len(f_snare))
    dk_n = dk[:n] / (float(np.std(dk[:n])) + 1e-9)
    fs_n = f_snare[:n] / (float(np.std(f_snare[:n])) + 1e-9)
    odf = 0.55 * dk_n + 0.45 * fs_n

    peaks = _adaptive_peaks(odf, step_s, min_dist_ms=70.0, thresh_mult=1.55)
    hits = []
    for p in peaks:
        tp = t0 + p * step_s
        tk = _backtrack_attack_knee(x, sr, t0, tp, max_back_ms=16.0)
        kind = "kick" if dk_n[p] >= fs_n[p] else "snare"
        hits.append({"time": float(tk), "peak_time": float(tp), "strength": float(odf[p]), "kind": kind})
    return hits


def detect_bass_onsets(x: np.ndarray, sr: int, t0: float, min_dist_ms: float = 85.0) -> list[dict]:
    """Detector especializado para BAJO (BASS DI) robusto incluso en bajos continuos/comprimidos."""
    e_low, step_s = _band_rms_db(x, sr, 40.0, 260.0, hop_ms=5.0, win_ms=18.0)
    e_tot, _ = _band_rms_db(x, sr, 40.0, 4000.0, hop_ms=5.0, win_ms=18.0)
    d_low = np.maximum(0.0, np.diff(e_low, prepend=e_low[0]))
    f_pick, _ = _superflux(x, sr, 500.0, 3800.0, hop_ms=5.0, win_ms=22.0, max_filter_bins=3)
    f_note, _ = _superflux(x, sr, 45.0, 420.0, hop_ms=5.0, win_ms=32.0, max_filter_bins=3)

    n = min(len(d_low), len(f_pick), len(f_note), len(e_tot))
    valid_e = e_tot[:n] > -85.0
    if valid_e.sum() < 10:
        return []
    floor_db = float(np.percentile(e_tot[:n][valid_e], 15))
    top_db = float(np.percentile(e_tot[:n][valid_e], 98))
    # Gate relativo al techo dinamico: no descarta notas en bajos continuos sin pausas de silencio
    gate_db = max(-80.0, min(floor_db + 8.0, top_db - 28.0))

    dl_n = d_low[:n] / (float(np.std(d_low[:n])) + 1e-9)
    fp_n = f_pick[:n] / (float(np.std(f_pick[:n])) + 1e-9)
    fn_n = f_note[:n] / (float(np.std(f_note[:n])) + 1e-9)
    odf = 0.45 * dl_n + 0.32 * fp_n + 0.23 * fn_n
    odf = np.where(e_tot[:n] > gate_db, odf, 0.0)

    peaks = _adaptive_peaks(odf, step_s, min_dist_ms=min_dist_ms, thresh_mult=1.28)
    onsets = []
    for p in peaks:
        tp = t0 + p * step_s
        tk = _backtrack_attack_knee(x, sr, t0, tp, max_back_ms=28.0)
        if onsets and (tk - onsets[-1]["time"]) < (min_dist_ms / 1000.0) * 0.85:
            continue
        onsets.append({
            "time": float(tk),
            "peak_time": float(tp),
            "strength": float(odf[p]),
            "level_db": float(e_tot[p]),
        })
    return onsets


def detect_guitar_onsets(x: np.ndarray, sr: int, t0: float, min_dist_ms: float = 75.0) -> list[dict]:
    """Detector especializado para GUITARRAS (GTR L/R): SuperFlux + proteccion de rasgueos."""
    e_tot, step_s = _band_rms_db(x, sr, 90.0, 7500.0, hop_ms=5.0, win_ms=14.0)
    d_rms = np.maximum(0.0, np.diff(e_tot, prepend=e_tot[0]))
    f_gtr, _ = _superflux(x, sr, 180.0, 8000.0, hop_ms=5.0, win_ms=22.0, max_filter_bins=3)

    n = min(len(d_rms), len(f_gtr), len(e_tot))
    valid_e = e_tot[:n] > -85.0
    if valid_e.sum() < 10:
        return []
    floor_db = float(np.percentile(e_tot[:n][valid_e], 15))
    top_db = float(np.percentile(e_tot[:n][valid_e], 98))
    gate_db = max(-80.0, min(floor_db + 8.0, top_db - 28.0))

    dr_n = d_rms[:n] / (float(np.std(d_rms[:n])) + 1e-9)
    fg_n = f_gtr[:n] / (float(np.std(f_gtr[:n])) + 1e-9)
    odf = 0.65 * fg_n + 0.35 * dr_n
    odf = np.where(e_tot[:n] > gate_db, odf, 0.0)

    peaks = _adaptive_peaks(odf, step_s, min_dist_ms=max(65.0, min_dist_ms), thresh_mult=1.35)
    onsets = []
    for p in peaks:
        tp = t0 + p * step_s
        tk = _backtrack_attack_knee(x, sr, t0, tp, max_back_ms=24.0)
        if onsets and (tk - onsets[-1]["time"]) < (max(65.0, min_dist_ms) / 1000.0) * 0.85:
            continue
        onsets.append({
            "time": float(tk),
            "peak_time": float(tp),
            "strength": float(odf[p]),
            "level_db": float(e_tot[p]),
        })
    return onsets


GRID_SUBDIVS = {
    "1/4": 1.0,
    "1/8": 2.0,
    "1/8T": 3.0,
    "1/16": 4.0,
}


def build_groove_grid(
    rpp_grid: list[float],
    drum_hits: list[dict] | None = None,
    swing: float = 0.0,
    snap_window_ms: float = 45.0,
) -> tuple[np.ndarray, dict]:
    base = np.asarray(sorted(rpp_grid), dtype=np.float64)
    if len(base) == 0:
        if drum_hits:
            return np.asarray(sorted(h["time"] for h in drum_hits), dtype=np.float64), {"mode": "drums_only", "anchors": len(drum_hits)}
        return np.array([], dtype=np.float64), {"mode": "empty", "anchors": 0}

    if abs(swing) > 1e-4 and len(base) >= 3:
        step = float(np.median(np.diff(base)))
        sw_shift = float(np.clip(swing, -0.25, 0.33)) * step
        base = base.copy()
        base[1::2] += sw_shift

    if not drum_hits:
        return base, {"mode": "rpp_grid", "anchors": 0}

    snap_s = snap_window_ms / 1000.0
    drum_t = np.asarray([h["time"] for h in drum_hits], dtype=np.float64)
    drum_w = np.asarray([h["strength"] for h in drum_hits], dtype=np.float64)

    anchor_idx = []
    anchor_off = []
    for gi, gt in enumerate(base):
        d = np.abs(drum_t - gt)
        cand = np.where(d <= snap_s)[0]
        if len(cand) > 0:
            best = cand[int(np.argmin(d[cand] - 0.003 * np.log1p(drum_w[cand])))]
            anchor_idx.append(gi)
            anchor_off.append(float(drum_t[best] - gt))

    if len(anchor_idx) >= 2:
        all_idx = np.arange(len(base), dtype=np.float64)
        interp_off = np.interp(all_idx, np.asarray(anchor_idx, dtype=np.float64), np.asarray(anchor_off, dtype=np.float64))
        groove = base + interp_off
        return groove, {"mode": "drums_groove_hybrid", "anchors": len(anchor_idx)}

    return base, {"mode": "rpp_grid_fallback", "anchors": len(anchor_idx)}
