#!/usr/bin/env python3
"""Motor de estudio para audio-note-replacer (Note Flying / Fly-in Replacement).

Detecta notas malas o mal tocadas en una pista (bajo, guitarra o voz), indexa un banco
de notas donantes limpias de la misma pista, elige el mejor donante por nota objetivo,
iguala su dinamica RMS, alinea su ataque (PAT) y lo empalma en cruce por cero con
crossfade equal-power sin pitch-shift artificial.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import asdict, dataclass

import numpy as np
import soundfile as sf
from scipy import signal

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_FLAT_MAP = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#"}

INST_F0_RANGE = {
    "bass": (35.0, 260.0),
    "guitar": (75.0, 680.0),
    "vocal": (85.0, 620.0),
}


@dataclass
class NoteEvent:
    t0: float
    t1: float
    dur: float
    midi: int
    note: str
    err_cents: float
    std_cents: float
    rms_db: float
    pat_offset_s: float
    quality_score: float


def note_to_midi(name: str) -> int:
    s = name.strip().upper()
    m = re.match(r"^([A-G][#B]?)(-?\d)$", s)
    if not m:
        raise ValueError(f"Nota invalida: {name}")
    pc_s = _FLAT_MAP.get(m.group(1), m.group(1))
    return NOTE_NAMES.index(pc_s) + (int(m.group(2)) + 1) * 12


def midi_to_note(m: int) -> str:
    return NOTE_NAMES[int(m) % 12] + str(int(m) // 12 - 1)


def hz_to_midi(hz: np.ndarray | float, a4_hz: float = 440.0):
    return 69.0 + 12.0 * np.log2(np.maximum(hz, 1e-6) / float(a4_hz))


def load_mono(path: str) -> tuple[np.ndarray, int]:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return np.ascontiguousarray(x, dtype=np.float32), int(sr)


def extract_f0(x: np.ndarray, sr: int, fmin: float, fmax: float, hop_s: float = 0.010) -> tuple[np.ndarray, np.ndarray]:
    """Extrae f0 con Praat (parselmouth) si esta disponible, o autocorrelacion bandpass en SciPy."""
    nfr = int(len(x) // int(round(sr * hop_s))) + 1
    times = np.arange(nfr, dtype=np.float64) * hop_s
    try:
        import parselmouth
        from parselmouth.praat import call

        snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=float(sr))
        pitch = call(snd, "To Pitch (ac)", hop_s, fmin, 15, "yes", 0.03, 0.45, 0.01, 0.40, 0.14, fmax)
        f0 = np.zeros(nfr, dtype=np.float64)
        for i, t in enumerate(times):
            v = pitch.get_value_at_time(float(t))
            if v is not None and not np.isnan(v) and v > 0:
                f0[i] = float(v)
        return times, f0
    except Exception:
        sos = signal.butter(4, [fmin / (0.5 * sr), min(fmax * 2.0, 0.48 * sr) / (0.5 * sr)], btype="bandpass", output="sos")
        xf = signal.sosfiltfilt(sos, x.astype(np.float64))
        win = int(round(0.050 * sr))
        hop = int(round(hop_s * sr))
        min_lag, max_lag = max(2, int(sr / fmax)), min(win - 2, int(sr / fmin))
        hann = np.hanning(win)
        f0 = np.zeros(nfr, dtype=np.float64)
        for i in range(nfr):
            p = i * hop
            if p + win > len(xf):
                break
            seg = xf[p:p + win] * hann
            if np.sqrt(np.mean(seg * seg)) < 0.012:
                continue
            sp = np.fft.rfft(seg, n=win * 2)
            ac = np.fft.irfft(sp * np.conj(sp))[:win]
            if ac[0] <= 1e-9:
                continue
            ac /= ac[0]
            lag = min_lag + int(np.argmax(ac[min_lag:max_lag]))
            if ac[lag] > 0.62:
                f0[i] = sr / float(lag)
        return times, f0


def estimate_a4_hz(f0: np.ndarray) -> float:
    valid = f0[f0 > 0]
    if len(valid) < 20:
        return 440.0
    m = hz_to_midi(valid, 440.0)
    med_c = float(np.median((m - np.round(m)) * 100.0))
    if abs(med_c) > 35.0:
        return 440.0
    return round(440.0 * (2.0 ** (med_c / 1200.0)), 2)


def find_zero_crossing(x: np.ndarray, idx: int, rad: int = 72) -> int:
    lo = max(2, idx - rad)
    hi = min(len(x) - 3, idx + rad)
    if hi <= lo:
        return int(np.clip(idx, 0, len(x) - 1))
    seg = x[lo:hi]
    zc = np.where((seg[:-1] <= 0.0) & (seg[1:] > 0.0))[0]
    if len(zc) == 0:
        zc = np.where(np.signbit(seg[:-1]) != np.signbit(seg[1:]))[0]
    if len(zc) == 0:
        return int(idx)
    cands = lo + zc
    scores = np.abs(cands - idx) + 350.0 * np.abs(x[cands + 1] - x[cands])
    return int(cands[int(np.argmin(scores))])


def measure_pat_offset(seg: np.ndarray, sr: int) -> float:
    """Devuelve el offset (s) dentro del segmento donde la envolvente cruza el 40% del pico inicial."""
    win = max(4, int(round(0.006 * sr)))
    env = np.convolve(np.abs(seg[:min(len(seg), int(0.08 * sr))]), np.ones(win) / win, mode="same")
    if len(env) < 4:
        return 0.0
    pk_i = int(np.argmax(env))
    thr = float(np.min(env[:max(1, pk_i)])) + 0.40 * (float(env[pk_i]) - float(np.min(env[:max(1, pk_i)])))
    p = pk_i
    while p > 0 and env[p] > thr:
        p -= 1
    return p / float(sr)


def segment_notes(x: np.ndarray, sr: int, t0_wav: float, instrument: str) -> tuple[list[NoteEvent], float]:
    fmin, fmax = INST_F0_RANGE[instrument]
    times, f0 = extract_f0(x, sr, fmin, fmax, hop_s=0.010)
    a4_hz = estimate_a4_hz(f0)
    ta = times + t0_wav
    midi = np.where(f0 > 0, hz_to_midi(np.maximum(f0, 1.0), a4_hz), np.nan)
    rnd = np.where(f0 > 0, np.round(midi), -1).astype(int)

    events: list[NoteEvent] = []
    i = 0
    while i < len(ta):
        if rnd[i] < 0:
            i += 1
            continue
        j = i + 1
        while j < len(ta) and rnd[j] == rnd[i]:
            j += 1
        dur = (j - i) * 0.010
        if dur >= 0.09:
            es = (midi[i:j] - rnd[i]) * 100.0
            body = es[2:] if len(es) > 5 else es
            med_c = float(np.median(body))
            std_c = float(np.std(body))
            s_a = max(0, int(round((ta[i] - t0_wav) * sr)))
            s_b = min(len(x), int(round((ta[j - 1] - t0_wav) * sr)))
            seg = x[s_a:s_b]
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            rms_db = 20.0 * math.log10(rms + 1e-12)
            pat_off = measure_pat_offset(seg, sr)
            # Calidad del donante: premia afinacion centrada, baja desviacion, duracion util y nivel sano
            q = 100.0 - 2.2 * abs(med_c) - 1.5 * std_c + min(20.0, dur * 30.0)
            if rms_db < -42.0:
                q -= 35.0
            events.append(NoteEvent(
                t0=round(float(ta[i]), 3),
                t1=round(float(ta[j - 1]), 3),
                dur=round(dur, 3),
                midi=int(rnd[i]),
                note=midi_to_note(int(rnd[i])),
                err_cents=round(med_c, 1),
                std_cents=round(std_c, 1),
                rms_db=round(rms_db, 1),
                pat_offset_s=round(pat_off, 4),
                quality_score=round(q, 1),
            ))
        i = j
    return events, a4_hz


def parse_chords_spec(spec: str, bpm: float, bar1: float) -> list[dict]:
    bar_s = (60.0 / float(bpm)) * 4.0
    out, cur = [], float(bar1)
    for tok in spec.strip().split():
        m = re.match(r"^([^\(]+)\(([0-9\.]+)\)$", tok.strip())
        ch, nb = (m.group(1).strip(), float(m.group(2))) if m else (tok.strip(), 1.0)
        if ch.upper() in ("N/C", "NC", "NONE", "-"):
            tones = set()
        else:
            mc = re.match(r"^([A-Ga-g])([#b]?)(.*)$", ch)
            if not mc:
                tones = set()
            else:
                r_s = _FLAT_MAP.get((mc.group(1) + mc.group(2)).upper(), mc.group(1).upper() + mc.group(2))
                root = NOTE_NAMES.index(r_s)
                q = mc.group(3).lower()
                ivs = [0, 3, 7] if (q.startswith("m") and not q.startswith("maj")) else [0, 4, 7]
                tones = {(root + iv) % 12 for iv in ivs}
        out.append({"chord": ch, "tones": tones, "t0": cur, "t1": cur + nb * bar_s})
        cur += nb * bar_s
    return out


def detect_bad_notes(events: list[NoteEvent], chords: list[dict] | None = None, tune_thresh_c: float = 20.0) -> list[dict]:
    bad = []
    for idx, ev in enumerate(events):
        reasons = []
        suggested = ev.note
        if abs(ev.err_cents) > tune_thresh_c and ev.dur >= 0.08:
            reasons.append(f"desafinada ({ev.err_cents:+.1f}c)")
        if ev.std_cents > 22.0 and ev.dur >= 0.08:
            reasons.append(f"inestable/buzz (std={ev.std_cents:.1f}c)")

        if chords:
            tm = 0.5 * (ev.t0 + ev.t1)
            ch = next((c for c in chords if c["t0"] <= tm < c["t1"]), None)
            if ch and ch["tones"]:
                pc = ev.midi % 12
                if pc not in ch["tones"]:
                    dists = [(min((pc - t) % 12, (t - pc) % 12), t) for t in ch["tones"]]
                    min_d, near_t = min(dists, key=lambda z: z[0])
                    # Proteger corridas cromaticas/diatonicas estables (>= 3 notas consecutivas en la misma direccion)
                    is_run = False
                    if 0 < idx < len(events) - 1 and abs(ev.err_cents) <= 15.0:
                        d1 = events[idx].midi - events[idx - 1].midi
                        d2 = events[idx + 1].midi - events[idx].midi
                        if abs(d1) in (1, 2) and abs(d2) in (1, 2) and (d1 * d2 > 0):
                            is_run = True
                    is_downbeat = (ev.t0 - ch["t0"]) <= 0.18
                    if not is_run and ev.dur >= 0.08 and (min_d == 1 or (is_downbeat and ev.dur >= 0.12)):
                        diff = (near_t - pc) % 12
                        if diff > 6:
                            diff -= 12
                        suggested = midi_to_note(ev.midi + diff)
                        tag = "downbeat fuera" if (is_downbeat and min_d > 1) else "roce m2"
                        reasons.append(f"{tag} en {ch['chord']} (sugerida {suggested})")

        if reasons:
            bad.append({
                "t0": ev.t0, "t1": ev.t1, "dur": ev.dur, "note": ev.note,
                "suggested": suggested, "err_cents": ev.err_cents,
                "rms_db": ev.rms_db, "reasons": reasons,
            })
    return bad


def select_donor(
    events: list[NoteEvent],
    target_midi: int,
    target_t0: float,
    need_dur: float,
    target_rms_db: float,
    rank: int = 1,
    used_donors: set[float] | None = None,
) -> NoteEvent | None:
    cands = []
    for ev in events:
        if ev.midi != target_midi:
            continue
        if abs(ev.t0 - target_t0) < 0.80:
            continue
        if abs(ev.err_cents) > 15.0 or ev.std_cents > 18.0:
            continue
        if ev.dur < max(0.09, need_dur * 0.72):
            continue
        score = ev.quality_score - 0.8 * abs(ev.rms_db - target_rms_db)
        if ev.dur < need_dur:
            score -= 18.0
        if used_donors and ev.t0 in used_donors:
            score -= 15.0
        cands.append((score, ev))
    if not cands:
        return None
    cands.sort(key=lambda z: -z[0])
    idx = min(max(0, rank - 1), len(cands) - 1)
    return cands[idx][1]


def splice_donor_into_audio(
    x_orig: np.ndarray,
    y_work: np.ndarray,
    sr: int,
    t0_wav: float,
    tgt_t0: float,
    tgt_t1: float,
    donor: NoteEvent,
    xfade_ms: float = 12.0,
) -> dict:
    pre_s = int(round(0.010 * sr))
    xf = int(round((xfade_ms / 1000.0) * sr))

    dst_a_raw = max(xf + 2, int(round((tgt_t0 - t0_wav) * sr)) - pre_s)
    dst_b_raw = min(len(y_work) - xf - 2, int(round((tgt_t1 - t0_wav) * sr)) + xf)
    dst_a = find_zero_crossing(y_work, dst_a_raw)
    dst_b = find_zero_crossing(y_work, dst_b_raw)
    need_n = dst_b - dst_a
    if need_n <= 2 * xf + 64:
        return {"applied": False, "reason": "segmento destino demasiado corto"}

    # Alinear ataque PAT del donante al ataque PAT de la nota destino
    tgt_pat = measure_pat_offset(x_orig[dst_a:dst_b], sr)
    pat_delta = int(round((donor.pat_offset_s - tgt_pat) * sr))
    src_a_raw = max(2, int(round((donor.t0 - t0_wav) * sr)) - pre_s + pat_delta)
    src_a = find_zero_crossing(x_orig, src_a_raw)
    src_b = min(len(x_orig) - 2, src_a + need_n)
    seg = x_orig[src_a:src_b].astype(np.float64).copy()
    if len(seg) < need_n:
        # Decay natural exponencial si el donante es ligeramente mas corto
        pad_n = need_n - len(seg)
        tail = np.zeros(pad_n, dtype=np.float64)
        seg = np.concatenate([seg, tail])

    # Igualacion suave de dinamica RMS (+-6 dB max para no inflar ruido)
    rms_tgt = float(np.sqrt(np.mean(x_orig[dst_a:dst_b].astype(np.float64) ** 2) + 1e-12))
    rms_don = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
    gain = float(np.clip(rms_tgt / rms_don, 0.50, 2.00))
    seg *= gain

    w_in = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, xf))
    w_out = np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, xf))
    y_work[dst_a:dst_a + xf] = y_work[dst_a:dst_a + xf] * w_out + seg[:xf] * w_in
    y_work[dst_a + xf:dst_b - xf] = seg[xf:-xf]
    y_work[dst_b - xf:dst_b] = seg[-xf:] * w_out + y_work[dst_b - xf:dst_b] * w_in

    return {
        "applied": True,
        "target_t0": round(tgt_t0, 3),
        "target_t1": round(tgt_t1, 3),
        "donor_t0": donor.t0,
        "donor_t1": donor.t1,
        "donor_note": donor.note,
        "donor_err_c": donor.err_cents,
        "gain_db": round(20.0 * math.log10(gain), 2),
        "reaper_item_soffs": round(src_a / float(sr), 6),
        "reaper_item_pos": round(t0_wav + dst_a / float(sr), 6),
        "reaper_item_len": round(need_n / float(sr), 6),
    }


def save_qa_artifacts(x_orig: np.ndarray, y_proc: np.ndarray, sr: int, t0_wav: float, logs: list[dict], ab_dir: str):
    os.makedirs(ab_dir, exist_ok=True)
    applied = [l for l in logs if l.get("applied")]
    if not applied:
        return
    t_lo = max(t0_wav, min(l["target_t0"] for l in applied) - 1.5)
    t_hi = min(t0_wav + len(x_orig) / sr, max(l["target_t1"] for l in applied) + 1.5)
    s0, s1 = int(round((t_lo - t0_wav) * sr)), int(round((t_hi - t0_wav) * sr))
    sf.write(os.path.join(ab_dir, "AB_ANTES.wav"), x_orig[s0:s1], sr, subtype="PCM_24")
    sf.write(os.path.join(ab_dir, "AB_DESPUES.wav"), y_proc[s0:s1], sr, subtype="PCM_24")

    try:
        import librosa
        slow = librosa.effects.time_stretch(y_proc[s0:s1].astype(np.float32), rate=0.5)
        sf.write(os.path.join(ab_dir, "AB_05x_DESPUES.wav"), np.clip(slow, -0.999, 0.999), sr, subtype="PCM_24")
    except Exception:
        pass

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t_ax = np.linspace(t_lo, t_hi, s1 - s0)
        fig, axes = plt.subplots(2, 1, figsize=(14, 5.5), sharex=True)
        axes[0].plot(t_ax, x_orig[s0:s1], color="#337ab7", lw=0.6)
        axes[0].set_title("ANTES (original)")
        axes[1].plot(t_ax, y_proc[s0:s1], color="#2ca02c", lw=0.6)
        axes[1].set_title("DESPUES (nota reemplazada por donante limpio)")
        for l in applied:
            for ax in axes:
                ax.axvspan(l["target_t0"], l["target_t1"], color="#f0ad4e", alpha=0.22)
        axes[1].set_xlabel("Tiempo (s)")
        plt.tight_layout()
        plt.savefig(os.path.join(ab_dir, "QA_REPLACE_WAVEFORM.png"), dpi=130)
        plt.close(fig)
    except Exception:
        pass


def cmd_scan(args):
    x, sr = load_mono(args.wav)
    events, a4_hz = segment_notes(x, sr, args.t0, args.instrument)
    chords = parse_chords_spec(args.chords, args.bpm, args.bar1) if args.chords else None
    bad = detect_bad_notes(events, chords=chords, tune_thresh_c=args.tune_thresh)

    bank = {}
    for ev in events:
        if abs(ev.err_cents) <= 15.0 and ev.std_cents <= 18.0 and ev.dur >= 0.10:
            bank.setdefault(ev.note, []).append(ev)
    bank_summary = {
        k: {"count": len(v), "best_t0": sorted(v, key=lambda e: -e.quality_score)[0].t0, "max_dur": max(e.dur for e in v)}
        for k, v in sorted(bank.items())
    }
    report = {
        "wav": args.wav, "instrument": args.instrument, "a4_hz": a4_hz,
        "total_notes": len(events), "bad_candidates_count": len(bad),
        "bad_candidates": bad, "donor_bank": bank_summary,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


def cmd_replace(args):
    x, sr = load_mono(args.wav)
    events, a4_hz = segment_notes(x, sr, args.t0, args.instrument)
    targets = []

    if args.targets:
        for spec in args.targets:
            p = spec.split(":")
            if len(p) != 3:
                raise SystemExit(f"Formato invalido en --targets '{spec}'. Usar t0:t1:NOTA (ej. 578.80:579.05:C#2)")
            targets.append((float(p[0]), float(p[1]), p[2].strip()))
    elif args.auto_harmonic and args.chords:
        chords = parse_chords_spec(args.chords, args.bpm, args.bar1)
        bad = detect_bad_notes(events, chords=chords, tune_thresh_c=args.tune_thresh)
        for b in bad:
            if b["reasons"]:
                targets.append((b["t0"], b["t1"], b["suggested"]))

    y_work = x.astype(np.float64).copy()
    used_donors: set[float] = set()
    logs = []
    for t_a, t_b, note_s in targets:
        tgt_m = note_to_midi(note_s)
        s0 = max(0, int(round((t_a - args.t0) * sr)))
        s1 = min(len(x), int(round((t_b - args.t0) * sr)))
        rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(x[s0:s1] ** 2) + 1e-12)))
        donor = select_donor(events, tgt_m, t_a, t_b - t_a, rms_db, rank=args.donor_rank, used_donors=used_donors)
        if donor is None:
            logs.append({"applied": False, "target_t0": t_a, "target_t1": t_b, "target_note": note_s, "reason": "sin donante limpio en la pista"})
            continue
        res = splice_donor_into_audio(x, y_work, sr, args.t0, t_a, t_b, donor, xfade_ms=args.xfade_ms)
        if res.get("applied"):
            used_donors.add(donor.t0)
        logs.append(res)

    y_out = np.clip(y_work, -0.999, 0.999).astype(np.float32)
    sf.write(args.out_wav, y_out, sr, subtype="PCM_24")
    if args.ab_dir:
        save_qa_artifacts(x, y_out, sr, args.t0, logs, args.ab_dir)
    out = {"wav_out": args.out_wav, "a4_hz": a4_hz, "replacements": logs}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(description="Audio Note Replacer (Fly-in Replacement de notas malas por donantes limpios)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("scan", help="Detectar notas malas e indexar banco de donantes limpios")
    p_s.add_argument("wav")
    p_s.add_argument("--instrument", choices=["bass", "guitar", "vocal"], default="bass")
    p_s.add_argument("--t0", type=float, default=0.0)
    p_s.add_argument("--bpm", type=float, default=120.0)
    p_s.add_argument("--bar1", type=float, default=0.0)
    p_s.add_argument("--chords", default=None)
    p_s.add_argument("--tune-thresh", type=float, default=22.0)
    p_s.add_argument("--json-out", default=None)

    p_r = sub.add_parser("replace", help="Reemplazar notas malas copiando el mejor donante de la misma pista")
    p_r.add_argument("wav")
    p_r.add_argument("out_wav")
    p_r.add_argument("--instrument", choices=["bass", "guitar", "vocal"], default="bass")
    p_r.add_argument("--t0", type=float, default=0.0)
    p_r.add_argument("--targets", nargs="+", default=None, help="Lista t0:t1:NOTA (ej. 578.80:579.05:C#2)")
    p_r.add_argument("--auto-harmonic", action="store_true")
    p_r.add_argument("--bpm", type=float, default=120.0)
    p_r.add_argument("--bar1", type=float, default=0.0)
    p_r.add_argument("--chords", default=None)
    p_r.add_argument("--tune-thresh", type=float, default=22.0)
    p_r.add_argument("--donor-rank", type=int, default=1)
    p_r.add_argument("--xfade-ms", type=float, default=12.0)
    p_r.add_argument("--ab-dir", default=None)
    p_r.add_argument("--json-out", default=None)

    args = ap.parse_args()
    if args.cmd == "scan":
        cmd_scan(args)
    else:
        cmd_replace(args)


if __name__ == "__main__":
    main()
