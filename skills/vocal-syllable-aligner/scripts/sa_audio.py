"""Analisis acustico de precision para alineacion vocal humana silaba a silaba.

Mejoras clave v2:
- Decodificacion via ffmpeg con fallback nativo PCM WAV (16/24/32-bit) + remuestreo polifasico.
- Render seco con crossfades de potencia constante (equal-power sin/cos) fieles a REAPER.
- Deteccion real de valles acusticos (energia total + vocalica + aguda + voicing),
  proteccion robusta de respiraciones humanas (incluso en tomas limpias con silencios digitales)
  y deteccion de uniones legato para evitar cortes artificiales.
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
SILENCE_DB = -95.0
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


def render(clips, sr, t0, t1, equal_power: bool = True) -> np.ndarray:
    """Suma seca de clips en [t0, t1) con fades equal-power (sin/cos) fieles a REAPER."""
    n = max(1, int(round((t1 - t0) * sr)))
    out = np.zeros(n, np.float32)
    for c in clips:
        if not c.file or c.length <= 0:
            continue
        x = decode(c.file, sr)
        m = int(round(c.length * sr))
        if m < 2:
            continue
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
            if equal_power:
                seg[:fi] *= np.sin(np.linspace(0.0, 0.5 * np.pi, fi, dtype=np.float32))
            else:
                seg[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
        if fo > 1:
            if equal_power:
                seg[m - fo:] *= np.cos(np.linspace(0.0, 0.5 * np.pi, fo, dtype=np.float32))
            else:
                seg[m - fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
        p = int(round((c.position - t0) * sr))
        s0, s1 = max(p, 0), min(p + m, n)
        if s1 > s0:
            out[s0:s1] += seg[s0 - p:s1 - p]
    return out


def snap_zero_crossing(path: str, src_t: float, sr: int, search_s: float) -> float:
    """Lleva un tiempo de fuente al cruce por cero de menor energia/pendiente dentro de +-search_s."""
    x = decode(path, sr)
    i = int(round(src_t * sr))
    r = max(1, int(round(search_s * sr)))
    a, b = max(2, i - r), min(len(x) - 2, i + r)
    if b <= a:
        return src_t
    seg = x[a - 1:b + 1]
    zc = np.where(np.signbit(seg[:-1]) != np.signbit(seg[1:]))[0] + (a - 1)
    if len(zc) == 0:
        idx = a + int(np.argmin(np.abs(x[a:b])))
        return idx / sr
    dist_norm = np.abs(zc - i) / float(max(r, 1))
    slope = np.abs(x[zc + 1] - x[zc])
    slope_norm = slope / (float(np.max(slope)) + 1e-9)
    score = 0.55 * dist_norm + 0.45 * slope_norm
    idx = int(zc[int(np.argmin(score))])
    return idx / sr


def frames(ms, step_s):
    return max(1, int(round(ms / 1000.0 / step_s)))


def smooth(x, n):
    x = np.asarray(x, dtype=np.float64)
    n = int(round(n))
    if n <= 1 or len(x) < 2:
        return x.copy()
    w = np.hanning(n + 2)[1:-1]
    w /= w.sum()
    xp = np.pad(x, (n, n), mode="edge")
    return np.convolve(xp, w, mode="same")[n:-n]


def runs(mask):
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def mel_filterbank(sr, n_fft, n_mels, fmin, fmax):
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    hz = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)), np.float32)
    for m in range(n_mels):
        lo, c, hi = hz[m], hz[m + 1], hz[m + 2]
        up = (bins - lo) / max(c - lo, 1e-9)
        down = (hi - bins) / max(hi - c, 1e-9)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


def voicing_track(x, sr, hop, nfr, fmin=70.0, fmax=500.0, win_s=0.04):
    win = int(round(sr * win_s))
    n_fft = 1 << int(np.ceil(np.log2(2 * win)))
    xp = np.pad(np.asarray(x, np.float32), (win // 2, win // 2 + hop))
    fr = sliding_window_view(xp, win)[::hop][:nfr]
    w = np.hanning(win)
    wac = np.fft.irfft(np.abs(np.fft.rfft(w, n_fft)) ** 2, n_fft)[:win]
    lo = max(1, int(sr / fmax))
    hi = min(int(sr / fmin), win - 2)
    out = np.zeros(nfr, np.float32)
    for a in range(0, nfr, 1024):
        f = fr[a:a + 1024].astype(np.float64)
        f = (f - f.mean(1, keepdims=True)) * w
        ac = np.fft.irfft(np.abs(np.fft.rfft(f, n_fft, axis=1)) ** 2, n_fft, axis=1)[:, :win]
        ac = ac / np.maximum(wac[None, :], 1e-9)
        r = ac[:, lo:hi] / (ac[:, :1] + 1e-12)
        out[a:a + len(f)] = np.clip(r.max(1), 0.0, 1.0)
    return out


def log_energy(x, hop, win):
    x = np.asarray(x, dtype=np.float64)
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    n = len(x) // hop + 1
    centers = np.arange(n) * hop
    a = np.clip(centers - win // 2, 0, len(x))
    b = np.clip(centers + win // 2, 0, len(x))
    e = (c[b] - c[a]) / np.maximum(b - a, 1)
    return 10.0 * np.log10(e + EPS)


class Analysis:
    """Rasgos por frame (hop_ms) de una senal ubicada en el tiempo absoluto t0."""

    def __init__(self, x, sr, t0, cfg):
        self.sr, self.t0 = sr, t0
        self.hop = max(1, int(round(sr * cfg["hop_ms"] / 1000.0)))
        self.hop_s = self.hop / sr
        win = int(round(sr * cfg["win_ms"] / 1000.0))
        n_fft = 1 << int(np.ceil(np.log2(win)))
        nfr = len(x) // self.hop + 1
        xp = np.pad(np.asarray(x, np.float32), (win // 2, win // 2 + self.hop))
        fr = sliding_window_view(xp, win)[::self.hop][:nfr]
        w = np.hanning(win).astype(np.float32)
        P = np.empty((nfr, n_fft // 2 + 1), np.float32)
        for a in range(0, nfr, 2048):
            P[a:a + 2048] = np.abs(np.fft.rfft(fr[a:a + 2048] * w, n_fft, axis=1)) ** 2
        f = np.fft.rfftfreq(n_fft, 1.0 / sr)
        fb = mel_filterbank(sr, n_fft, cfg["n_mels"], cfg["fmin_hz"], min(cfg["fmax_hz"], 0.49 * sr))
        self.logmel = 10.0 * np.log10(P @ fb.T + EPS)
        self.e_tot = 10.0 * np.log10(P[:, f >= 60.0].sum(1) + EPS)
        self.e_voc = 10.0 * np.log10(P[:, (f >= 300.0) & (f <= 3000.0)].sum(1) + EPS)
        self.e_hf = 10.0 * np.log10(P[:, f >= cfg["hf_cut_hz"]].sum(1) + EPS)
        self.e_breath = 10.0 * np.log10(P[:, (f >= 800.0) & (f <= 5000.0)].sum(1) + EPS)
        self.voicing = voicing_track(x, sr, self.hop, nfr, cfg["voicing_fmin_hz"], cfg["voicing_fmax_hz"])
        self.n = nfr
        self.times = t0 + np.arange(nfr) * self.hop_s

    def t(self, k):
        return self.t0 + k * self.hop_s


class FineEnv:
    """Envolventes de energia a 1 ms (banda completa, vocalica y aguda) para refinar ataques."""

    def __init__(self, x, sr, t0, cfg):
        hop = max(1, int(round(sr * cfg["fine_step_ms"] / 1000.0)))
        win = max(2, int(round(sr * cfg["fine_win_ms"] / 1000.0)))
        self.step = hop / sr
        self.t0 = t0
        x64 = np.asarray(x, np.float64)
        sos_hf = signal.butter(4, min(cfg["hf_cut_hz"], 0.45 * sr), btype="highpass", fs=sr, output="sos")
        sos_voc = signal.butter(4, [250.0, min(3200.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
        self.full = smooth(log_energy(x64, hop, win), 3)
        self.voc = smooth(log_energy(signal.sosfiltfilt(sos_voc, x64), hop, win), 3)
        self.hf = smooth(log_energy(signal.sosfiltfilt(sos_hf, x64), hop, win), 3)
        valid = self.full > SILENCE_DB
        self.floor_db = float(np.percentile(self.full[valid], 10)) if valid.any() else -100.0

    def idx(self, t):
        return int(round((t - self.t0) / self.step))

    def window(self, name, ta, tb):
        arr = getattr(self, name)
        a, b = max(0, self.idx(ta)), min(len(arr), self.idx(tb))
        return arr[a:b] if b > a else arr[0:0]

    def find_lowest_valley(self, ta: float, tb: float) -> float:
        a = max(0, self.idx(ta))
        b = min(len(self.full), self.idx(tb))
        if b - a < 3:
            return 0.5 * (ta + tb)
        cost = 0.70 * self.full[a:b] + 0.30 * self.hf[a:b]
        k = int(np.argmin(smooth(cost, 5)))
        return self.t0 + (a + k) * self.step


def _detect_breaths(A: Analysis, e: np.ndarray, vz: np.ndarray, floor: float, top: float, thr: float, cfg: dict):
    """Identifica respiraciones humanas (no vocalizadas, banda 800-5000 Hz, 60-550 ms)."""
    hs = A.hop_s
    eb = smooth(A.e_breath, frames(25.0, hs))
    # Robusto tanto en grabaciones con piso de ruido de sala como en pistas editadas con silencio digital
    b_lo = max(SILENCE_DB + 8.0, min(floor + cfg.get("breath_floor_db", 5.5), top - 44.0))
    b_hi = min(thr + cfg.get("breath_ceiling_margin_db", 6.0), top - 11.0)
    if b_hi <= b_lo + 2.0:
        b_lo = top - 46.0
        b_hi = top - 10.0
    mask = (e > b_lo) & (e < b_hi) & (vz < cfg.get("breath_max_voicing", 0.32)) & (eb > b_lo - 6.0)
    mask = ndimage.binary_closing(mask, structure=np.ones(frames(35.0, hs), bool))
    mask = ndimage.binary_opening(mask, structure=np.ones(frames(45.0, hs), bool))
    breaths = []
    min_f = frames(cfg.get("breath_min_ms", 60.0), hs)
    max_f = frames(cfg.get("breath_max_ms", 550.0), hs)
    for a, b in runs(mask):
        if min_f <= (b - a) <= max_f:
            breaths.append((A.t(a), A.t(b)))
    return breaths


def detect_syllables(A: Analysis, cfg):
    """Devuelve (silabas, info) con valles acusticos reales, marcas legato y respiraciones protegidas."""
    hs = A.hop_s

    def F(ms):
        return frames(ms, hs)

    e = smooth(A.e_tot, F(cfg["smooth_ms"]))
    hf = smooth(A.e_hf, F(cfg["smooth_ms"]))
    valid = e > SILENCE_DB
    empty = dict(thr=0.0, floor=-100.0, vthr=0.0, phrases=[], breaths=[], v=e, e=e, vz=A.voicing)
    if valid.sum() < 10:
        return [], empty

    floor = float(np.percentile(e[valid], cfg["floor_percentile"]))
    top = float(np.percentile(e[valid], 99.5))
    thr = min(top - 12.0, max(floor + cfg["floor_margin_db"], top - cfg["dyn_range_db"]))
    act = e > thr
    act = ndimage.binary_closing(act, structure=np.ones(F(cfg["close_ms"]), bool))
    act = ndimage.binary_opening(act, structure=np.ones(F(cfg["open_ms"]), bool))
    phrases = []
    for a, b in runs(act):
        if phrases and a - phrases[-1][1] < F(cfg["phrase_gap_ms"]):
            phrases[-1][1] = b
        else:
            phrases.append([int(a), int(b)])

    v = smooth(A.e_voc, F(cfg["voc_smooth_ms"]))
    vz = smooth(A.voicing, F(cfg["voicing_smooth_ms"]))
    breaths = _detect_breaths(A, e, vz, floor, top, thr, cfg)

    vvalid = v > SILENCE_DB
    vfloor = float(np.percentile(v[vvalid], cfg["floor_percentile"]))
    vtop = float(np.percentile(v[vvalid], 99.5))
    vthr = min(vtop - 12.0, max(vfloor + cfg["floor_margin_db"], vtop - cfg["dyn_range_db"]))
    peaks, _ = signal.find_peaks(v, prominence=cfg["dip_db"], distance=F(cfg["min_syl_ms"]))

    valley_cost = 0.55 * e + 0.30 * v + 0.15 * hf + 7.5 * vz

    syls, phr_out = [], []
    legato_dip = cfg.get("legato_dip_db", 5.5)
    legato_vz = cfg.get("legato_voicing_min", 0.52)
    cons_lead_f = F(cfg.get("max_cons_lead_ms", 90.0))

    for pa, pb in phrases:
        pk = [
            int(p) for p in peaks
            if pa <= p < pb and vz[p] >= cfg["voicing_min"] and v[p] >= vthr + cfg["nucleus_margin_db"]
        ]
        if not pk:
            continue
        ph = len(phr_out)
        phr_out.append((A.t(pa), A.t(pb)))

        bnd = [pa]
        join_legato = [False]
        join_depth = [99.0]
        for p, q in zip(pk[:-1], pk[1:]):
            lo_v = min(q - 1, p + F(20.0))
            hi_v = max(lo_v + 1, q - F(20.0))
            val_idx = lo_v + int(np.argmin(valley_cost[lo_v:hi_v + 1]))
            dip_v = float(min(v[p], v[q]) - v[val_idx])
            dip_e = float(min(e[p], e[q]) - e[val_idx])
            eff_dip = max(dip_v, dip_e)
            is_leg = (eff_dip < legato_dip) and (float(vz[val_idx]) >= legato_vz)
            bnd.append(val_idx)
            join_legato.append(is_leg)
            join_depth.append(eff_dip)
        bnd.append(pb)

        for k, p in enumerate(pk):
            s, en = bnd[k], max(bnd[k + 1], p + 1)
            vp = v[p]
            vo = s + int(np.argmax(v[s:p + 1] >= vp - cfg["vowel_onset_db"]))
            tail = np.where(v[p:en] >= vp - cfg["vowel_end_db"])[0]
            ve = p + int(tail[-1]) if len(tail) else p

            c_lo = max(s, vo - cons_lead_f)
            es = e[c_lo:vo + 1]
            co_rel = int(np.argmax(es >= max(thr, float(es.min()) + cfg["onset_rise_db"])))
            co = c_lo + co_rel

            breath_start = None
            if k == 0:
                t_s = A.t(s)
                for ba, bb in breaths:
                    if bb <= t_s + 0.08 and (t_s - bb) <= cfg.get("breath_attach_ms", 260.0) / 1000.0:
                        breath_start = ba
                        break

            fo = None
            if en - ve >= F(cfg["fric_min_ms"]):
                ratio = smooth(A.e_hf[ve:en] - A.e_voc[ve:en], 3)
                hit = np.where((ratio > cfg["fric_hf_ratio_db"]) & (e[ve:en] > thr))[0]
                if len(hit):
                    fo = A.t(ve + int(hit[0]))

            f1 = max(vo + 1, min(vo + F(cfg["feat_ms"]), ve + 1))
            syls.append(dict(
                id=len(syls),
                phrase=ph,
                start=A.t(s),
                end=A.t(en),
                nucleus=A.t(p),
                vowel_onset=A.t(vo),
                vowel_end=A.t(ve),
                cons_onset=A.t(co),
                fric_onset=fo,
                breath_start=breath_start,
                peak_db=float(vp),
                voicing=float(vz[p]),
                is_first=(k == 0),
                is_last=(k == len(pk) - 1),
                legato_left=bool(join_legato[k]),
                valley_depth_db=float(join_depth[k]),
                feat=A.logmel[vo:f1].mean(0),
            ))

    info = dict(thr=thr, floor=floor, vthr=vthr, phrases=phr_out, breaths=breaths, v=v, e=e, vz=vz)
    return syls, info


_STRONG = set("aeoáéóíú")
_WEAK = set("iuü")


def count_syllables_es(text: str) -> int:
    import re
    total = 0
    for w in re.findall(r"[a-záéíóúüñ]+", text.lower()):
        w = w.replace("que", "qe").replace("qui", "qi").replace("gue", "ge").replace("gui", "gi")
        if w == "y":
            total += 1
            continue
        if w.endswith("y"):
            w = w[:-1] + "i"
        n, prev = 0, None
        for ch in w:
            if ch in _STRONG or ch in _WEAK:
                cls = "S" if ch in _STRONG else "W"
                if prev is None or (prev == "S" and cls == "S"):
                    n += 1
                prev = cls
            elif ch != "h":
                prev = None
        total += max(n, 1)
    return total
# ---------------------------------------------- pulso ritmico (bateria / grid)
GRID_SUBDIVS = {
    "1/4": 1.0,
    "1/8": 2.0,
    "1/8T": 3.0,
    "1/16": 4.0,
}


def detect_drum_pulse(x: np.ndarray, sr: int, t0: float) -> list[dict]:
    """Detecta golpes de bateria (Kick 35-165 Hz + Snare/Perc 180-6000 Hz) para validar groove vocal."""
    if len(x) < 256:
        return []
    hop = max(1, int(round(sr * 0.005)))
    win = max(16, int(round(sr * 0.016)))
    step_s = hop / sr
    x64 = np.asarray(x, dtype=np.float64)

    sos_k = signal.butter(4, [35.0, min(165.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    sos_s = signal.butter(4, [180.0, min(6000.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    ek = log_energy(signal.sosfiltfilt(sos_k, x64), hop, win)
    es = log_energy(signal.sosfiltfilt(sos_s, x64), hop, win)
    dk = np.maximum(0.0, np.diff(ek, prepend=ek[0]))
    ds = np.maximum(0.0, np.diff(es, prepend=es[0]))

    dk_n = dk / (float(np.std(dk)) + 1e-9)
    ds_n = ds / (float(np.std(ds)) + 1e-9)
    odf = smooth(0.55 * dk_n + 0.45 * ds_n, 2)
    if float(np.max(odf)) < 1e-6:
        return []

    med_w = max(5, int(round(0.30 / step_s)))
    if med_w % 2 == 0:
        med_w += 1
    loc_med = ndimage.median_filter(odf, size=med_w)
    norm_odf = np.maximum(0.0, odf - loc_med)
    std_v = float(np.std(odf)) + 1e-9
    dist = max(1, int(round(0.075 / step_s)))
    peaks, _ = signal.find_peaks(norm_odf, height=std_v * 0.65, prominence=std_v * 0.45, distance=dist)
    hits = []
    for p in peaks:
        hits.append({"time": float(t0 + p * step_s), "strength": float(odf[p])})
    return hits


def build_rhythm_grid(
    rpp_grid: list[float],
    drum_hits: list[dict] | None = None,
    snap_window_ms: float = 45.0,
) -> tuple[np.ndarray, dict]:
    """Combina el mapa de tempo del .RPP con los golpes reales de bateria si se proveyeron."""
    base_g = np.asarray(sorted(rpp_grid), dtype=np.float64)
    if len(base_g) == 0:
        if drum_hits:
            return np.asarray(sorted(h["time"] for h in drum_hits), dtype=np.float64), {"mode": "drums_only", "anchors": len(drum_hits)}
        return np.array([], dtype=np.float64), {"mode": "none", "anchors": 0}
    if not drum_hits:
        return base_g, {"mode": "rpp_grid", "anchors": 0}

    snap_s = snap_window_ms / 1000.0
    drum_t = np.asarray([h["time"] for h in drum_hits], dtype=np.float64)
    drum_w = np.asarray([h["strength"] for h in drum_hits], dtype=np.float64)
    anchor_idx, anchor_off = [], []
    for gi, gt in enumerate(base_g):
        d = np.abs(drum_t - gt)
        cand = np.where(d <= snap_s)[0]
        if len(cand) > 0:
            best = cand[int(np.argmin(d[cand] - 0.003 * np.log1p(drum_w[cand])))]
            anchor_idx.append(gi)
            anchor_off.append(float(drum_t[best] - gt))

    if len(anchor_idx) >= 2:
        all_idx = np.arange(len(base_g), dtype=np.float64)
        interp_off = np.interp(all_idx, np.asarray(anchor_idx, dtype=np.float64), np.asarray(anchor_off, dtype=np.float64))
        return base_g + interp_off, {"mode": "drums_groove_hybrid", "anchors": len(anchor_idx)}
    return base_g, {"mode": "rpp_grid_fallback", "anchors": len(anchor_idx)}
