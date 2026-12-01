#!/usr/bin/env python3
"""Motor de libreria propia y auditoria para session-bassist.

Comandos:
  - build-bank: extrae notas limpias de uno o mas WAVs de bajo DI, guarda hasta N round-robins
    por nota MIDI, genera bank.json y exporta mi_bajo_di.sfz para REAPER (Sforzando / sfizz).
  - audit-take: audita una toma de bajo DI buscando fret buzz (energia HF anomala en cuerpo),
    golpes apagados/sustain corto e inconsistencias de nivel.
  - render-midi: renderiza un archivo MIDI (.mid) a WAV 24-bit usando los samples reales del
    propio bajo del musico con round-robin, corte monofonico natural y reporte de cobertura.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from dataclasses import asdict, dataclass

import numpy as np
import soundfile as sf
from scipy import signal

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_to_note(m: int) -> str:
    return NOTE_NAMES[int(m) % 12] + str(int(m) // 12 - 1)


def midi_to_safe_name(m: int) -> str:
    return midi_to_note(m).replace("#", "s")


def hz_to_midi(hz: np.ndarray | float, a4_hz: float = 440.0):
    return 69.0 + 12.0 * np.log2(np.maximum(hz, 1e-6) / float(a4_hz))


def load_mono(path: str) -> tuple[np.ndarray, int]:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return np.ascontiguousarray(x, dtype=np.float32), int(sr)


def extract_bass_f0(x: np.ndarray, sr: int, hop_s: float = 0.010) -> tuple[np.ndarray, np.ndarray]:
    nfr = int(len(x) // int(round(sr * hop_s))) + 1
    times = np.arange(nfr, dtype=np.float64) * hop_s
    try:
        import parselmouth
        from parselmouth.praat import call

        snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=float(sr))
        pitch = call(snd, "To Pitch (ac)", hop_s, 35.0, 15, "yes", 0.03, 0.45, 0.01, 0.40, 0.14, 260.0)
        f0 = np.zeros(nfr, dtype=np.float64)
        for i, t in enumerate(times):
            v = pitch.get_value_at_time(float(t))
            if v is not None and not np.isnan(v) and v > 0:
                f0[i] = float(v)
        return times, f0
    except Exception:
        sos = signal.butter(4, [38.0 / (0.5 * sr), 260.0 / (0.5 * sr)], btype="bandpass", output="sos")
        xf = signal.sosfiltfilt(sos, x.astype(np.float64))
        win = int(round(0.055 * sr))
        hop = int(round(hop_s * sr))
        min_lag, max_lag = max(2, int(sr / 260.0)), min(win - 2, int(sr / 38.0))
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
            if ac[lag] > 0.65:
                f0[i] = sr / float(lag)
        return times, f0


def estimate_a4_hz(f0: np.ndarray) -> float:
    valid = f0[f0 > 0]
    if len(valid) < 20:
        return 440.0
    m = hz_to_midi(valid, 440.0)
    med_c = float(np.median((m - np.round(m)) * 100.0))
    return round(440.0 * (2.0 ** (med_c / 1200.0)), 2) if abs(med_c) <= 35.0 else 440.0


def measure_buzz_ratio(seg: np.ndarray, sr: int) -> float:
    """Mide relacion de energia HF (1.8-6 kHz) vs fundamental/cuerpo (40-400 Hz) en el cuerpo de la nota (sin ataque)."""
    start = min(len(seg) // 4, int(0.045 * sr))
    body = seg[start:]
    if len(body) < 256:
        return 0.0
    freqs = np.fft.rfftfreq(len(body), 1.0 / sr)
    mag2 = np.abs(np.fft.rfft(body * np.hanning(len(body)))) ** 2
    e_low = float(np.sum(mag2[(freqs >= 40.0) & (freqs <= 450.0)])) + 1e-12
    e_hi = float(np.sum(mag2[(freqs >= 1800.0) & (freqs <= min(6500.0, 0.48 * sr))]))
    return round(e_hi / e_low, 4)


def find_zc(x: np.ndarray, idx: int, rad: int = 64) -> int:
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
    return int(cands[int(np.argmin(np.abs(cands - idx)))])


@dataclass
class BankSample:
    midi: int
    note: str
    rr: int
    rel_path: str
    source_wav: str
    src_t0: float
    dur_s: float
    err_cents: float
    std_cents: float
    buzz_ratio: float
    rms_db: float
    score: float


def extract_clean_candidates(wav_path: str) -> tuple[list[dict], int, float]:
    x, sr = load_mono(wav_path)
    times, f0 = extract_bass_f0(x, sr)
    a4_hz = estimate_a4_hz(f0)
    midi = np.where(f0 > 0, hz_to_midi(np.maximum(f0, 1.0), a4_hz), np.nan)
    rnd = np.where(f0 > 0, np.round(midi), -1).astype(int)

    cands = []
    i = 0
    while i < len(times):
        if rnd[i] < 28 or rnd[i] > 60:  # Rango util de bajo E1 (28) .. C4 (60)
            i += 1
            continue
        j = i + 1
        while j < len(times) and rnd[j] == rnd[i]:
            j += 1
        dur = (j - i) * 0.010
        if dur >= 0.16:
            es = (midi[i:j] - rnd[i]) * 100.0
            body = es[3:] if len(es) > 6 else es
            med_c = float(np.median(body))
            std_c = float(np.std(body))
            s_a = find_zc(x, max(2, int(round((times[i] - 0.012) * sr))))
            s_b = find_zc(x, min(len(x) - 2, int(round((times[j - 1] + 0.020) * sr))))
            seg = x[s_a:s_b]
            rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(seg * seg) + 1e-12)))
            buzz = measure_buzz_ratio(seg, sr)
            if abs(med_c) <= 15.0 and std_c <= 16.0 and rms_db >= -34.0:
                # Score favorece afinacion exacta, bajo buzz, estabilidad y buen sustain
                score = 100.0 - 2.5 * abs(med_c) - 1.6 * std_c - 120.0 * buzz + min(30.0, dur * 35.0)
                cands.append({
                    "midi": int(rnd[i]),
                    "note": midi_to_note(int(rnd[i])),
                    "source_wav": os.path.basename(wav_path),
                    "src_t0": round(float(times[i]), 3),
                    "dur_s": round((s_b - s_a) / float(sr), 3),
                    "err_cents": round(med_c, 1),
                    "std_cents": round(std_c, 1),
                    "buzz_ratio": buzz,
                    "rms_db": round(rms_db, 1),
                    "score": round(score, 1),
                    "audio": seg.copy(),
                })
        i = j
    return cands, sr, a4_hz


def write_sfz(bank_dir: str, entries: list[BankSample], min_midi: int = 28, max_midi: int = 55):
    """Exporta un archivo .sfz compatible con Sforzando/sfizz en REAPER con round-robin y polyphony=1."""
    by_midi: dict[int, list[BankSample]] = {}
    for e in entries:
        by_midi.setdefault(e.midi, []).append(e)
    avail = sorted(by_midi.keys())
    if not avail:
        return

    lines = [
        "// Mi Bajo DI — Banco propio generado por session-bassist",
        "<global>",
        "ampeg_attack=0.002",
        "ampeg_release=0.045",
        "polyphony=1",
        "group=1",
        "off_by=1",
        "off_mode=normal",
        "",
    ]
    for m in range(min_midi, max_midi + 1):
        nearest = min(avail, key=lambda k: abs(k - m))
        if abs(nearest - m) > 2:
            continue
        rrs = sorted(by_midi[nearest], key=lambda e: e.rr)
        n_rr = len(rrs)
        for idx, s in enumerate(rrs, 1):
            lines.append("<region>")
            lines.append(f"sample={s.rel_path}")
            lines.append(f"pitch_keycenter={s.midi}")
            lines.append(f"lokey={m} hikey={m}")
            if n_rr > 1:
                lines.append(f"seq_length={n_rr} seq_position={idx}")
            lines.append("")

    with open(os.path.join(bank_dir, "mi_bajo_di.sfz"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def cmd_build_bank(args):
    bank_dir = args.bank_dir
    samp_dir = os.path.join(bank_dir, "samples")
    os.makedirs(samp_dir, exist_ok=True)

    all_cands = []
    sr_ref = None
    a4s = []
    for w in args.wavs:
        cands, sr, a4 = extract_clean_candidates(w)
        sr_ref = sr_ref or sr
        a4s.append(a4)
        all_cands.extend(cands)

    by_midi: dict[int, list[dict]] = {}
    for c in all_cands:
        by_midi.setdefault(c["midi"], []).append(c)

    entries: list[BankSample] = []
    for m in sorted(by_midi.keys()):
        chosen = sorted(by_midi[m], key=lambda c: -c["score"])[:args.max_rr]
        for rr_idx, c in enumerate(chosen, 1):
            seg = c["audio"].astype(np.float32)
            # Normalizar suavemente a -14 dBFS RMS para respuesta uniforme en sampler
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            target_rms = 10.0 ** (-14.0 / 20.0)
            gain = float(np.clip(target_rms / rms, 0.25, 4.0))
            seg = np.clip(seg * gain, -0.98, 0.98)
            # Micro-fade de 3ms en inicio y 15ms en final para evitar cualquier clic
            fi = min(len(seg) // 6, int(0.003 * sr_ref))
            fo = min(len(seg) // 4, int(0.015 * sr_ref))
            if fi > 1:
                seg[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
            if fo > 1:
                seg[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

            fn = f"{m:02d}_{midi_to_safe_name(m)}_rr{rr_idx}.wav"
            rel = os.path.join("samples", fn)
            sf.write(os.path.join(samp_dir, fn), seg, sr_ref, subtype="PCM_24")
            entries.append(BankSample(
                midi=m, note=c["note"], rr=rr_idx, rel_path=rel,
                source_wav=c["source_wav"], src_t0=c["src_t0"], dur_s=c["dur_s"],
                err_cents=c["err_cents"], std_cents=c["std_cents"],
                buzz_ratio=c["buzz_ratio"], rms_db=c["rms_db"], score=c["score"],
            ))

    covered = sorted(by_midi.keys())
    full_range = list(range(28, 56))  # E1 (28) .. G3 (55)
    missing = [midi_to_note(m) for m in full_range if m not in by_midi]

    bank_meta = {
        "sr": sr_ref,
        "a4_hz_est": round(float(np.median(a4s)), 2) if a4s else 440.0,
        "notes_covered_count": len(covered),
        "samples_total": len(entries),
        "covered_notes": [midi_to_note(m) for m in covered],
        "missing_in_E1_G3": missing,
        "samples": [asdict(e) for e in entries],
    }
    with open(os.path.join(bank_dir, "bank.json"), "w", encoding="utf-8") as f:
        json.dump(bank_meta, f, indent=2, ensure_ascii=False)

    write_sfz(bank_dir, entries)
    print(json.dumps({
        "bank_dir": bank_dir,
        "sfz_path": os.path.join(bank_dir, "mi_bajo_di.sfz"),
        "notes_covered_count": len(covered),
        "samples_total": len(entries),
        "covered_notes": bank_meta["covered_notes"],
        "missing_in_E1_G3": missing,
    }, indent=2, ensure_ascii=False))


def cmd_audit_take(args):
    x, sr = load_mono(args.wav)
    times, f0 = extract_bass_f0(x, sr)
    a4_hz = estimate_a4_hz(f0)
    midi = np.where(f0 > 0, hz_to_midi(np.maximum(f0, 1.0), a4_hz), np.nan)
    rnd = np.where(f0 > 0, np.round(midi), -1).astype(int)

    notes, issues = [], []
    i = 0
    while i < len(times):
        if rnd[i] < 24:
            i += 1
            continue
        j = i + 1
        while j < len(times) and rnd[j] == rnd[i]:
            j += 1
        dur = (j - i) * 0.010
        if dur >= 0.08:
            t0 = args.t0 + times[i]
            s_a, s_b = int(round(times[i] * sr)), min(len(x), int(round(times[j - 1] * sr)))
            seg = x[s_a:s_b]
            rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(seg * seg) + 1e-12)))
            buzz = measure_buzz_ratio(seg, sr)
            es = (midi[i:j] - rnd[i]) * 100.0
            med_c = float(np.median(es[2:] if len(es) > 5 else es))
            notes.append((t0, dur, midi_to_note(int(rnd[i])), med_c, buzz, rms_db))
        i = j

    med_rms = float(np.median([n[5] for n in notes])) if notes else -20.0
    buzz_p85 = float(np.percentile([n[4] for n in notes], 85)) if notes else 0.1
    for t0, dur, nn, med_c, buzz, rms_db in notes:
        flags = []
        if buzz > max(0.08, buzz_p85 * 1.6):
            flags.append(f"fret_buzz_alto (ratio={buzz:.3f})")
        if rms_db < med_rms - 9.0:
            flags.append(f"golpe_debil ({rms_db:.1f} dB vs med {med_rms:.1f})")
        if abs(med_c) > 20.0:
            flags.append(f"desafinada ({med_c:+.1f}c)")
        if flags:
            issues.append({"t0": round(t0, 2), "dur": round(dur, 2), "note": nn, "flags": flags})

    out = {"wav": args.wav, "a4_hz": a4_hz, "total_notes": len(notes), "median_rms_db": round(med_rms, 1), "issues_count": len(issues), "issues": issues[:40]}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)


def cmd_render_midi(args):
    import pretty_midi

    with open(os.path.join(args.bank_dir, "bank.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    sr = int(meta["sr"])
    by_midi: dict[int, list[np.ndarray]] = {}
    for s in meta["samples"]:
        arr, s_sr = load_mono(os.path.join(args.bank_dir, s["rel_path"]))
        by_midi.setdefault(int(s["midi"]), []).append(arr)
    avail = sorted(by_midi.keys())
    if not avail:
        raise SystemExit("Banco vacio: correr build-bank primero.")

    pm = pretty_midi.PrettyMIDI(args.midi)
    midi_notes = sorted([n for inst in pm.instruments for n in inst.notes], key=lambda n: n.start)
    if not midi_notes:
        raise SystemExit("El MIDI no contiene notas.")

    total_s = max(n.end for n in midi_notes) + 1.0
    out = np.zeros(int(round(total_s * sr)), dtype=np.float64)
    rng = np.random.default_rng(42)
    rr_counter: dict[int, int] = {}
    extrapolated = set()
    rel_samps = int(round(0.018 * sr))

    for idx, mn in enumerate(midi_notes):
        m = int(mn.pitch)
        nearest = min(avail, key=lambda k: abs(k - m))
        semi_diff = m - nearest
        if semi_diff != 0:
            extrapolated.add(f"{midi_to_note(m)} (desde {midi_to_note(nearest)}, {semi_diff:+d}st)")
        rr_i = rr_counter.get(nearest, 0) % len(by_midi[nearest])
        rr_counter[nearest] = rr_i + 1
        samp = by_midi[nearest][rr_i].astype(np.float64)

        if semi_diff != 0:
            # Resampling simple controlado (+-2 st max) preservando ataque limpio
            ratio = 2.0 ** (semi_diff / 12.0)
            new_len = max(64, int(round(len(samp) / ratio)))
            samp = np.interp(np.linspace(0.0, len(samp) - 1, new_len), np.arange(len(samp)), samp)

        hum_s = (rng.uniform(-args.humanize_ms, args.humanize_ms) / 1000.0) if args.humanize_ms > 0 else 0.0
        t_start = max(0.0, mn.start + hum_s)
        next_start = midi_notes[idx + 1].start if idx + 1 < len(midi_notes) else mn.end
        dur_s = max(0.05, min(mn.end - mn.start, next_start - mn.start + 0.012))
        n_use = min(len(samp), int(round(dur_s * sr)))
        seg = samp[:n_use].copy() * (0.35 + 0.65 * (mn.velocity / 127.0))
        if n_use > rel_samps:
            seg[-rel_samps:] *= np.linspace(1.0, 0.0, rel_samps)

        p0 = int(round(t_start * sr))
        p1 = min(len(out), p0 + len(seg))
        if p1 > p0:
            # Corte monofonico suave si habia cola previa sonando
            fade_m = min(rel_samps, p1 - p0)
            out[p0:p0 + fade_m] *= np.linspace(1.0, 0.0, fade_m)
            out[p0 + fade_m:p1] = 0.0
            out[p0:p1] += seg[:p1 - p0]

    pk = float(np.max(np.abs(out)))
    if pk > 0.94:
        out *= 0.94 / pk
    sf.write(args.out_wav, out.astype(np.float32), sr, subtype="PCM_24")
    print(json.dumps({
        "out_wav": args.out_wav,
        "notes_rendered": len(midi_notes),
        "extrapolated_notes": sorted(extrapolated),
    }, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="Session Bassist — Banco propio de bajo DI + Auditoria + Sampler")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build-bank", help="Construir banco de samples DI + SFZ desde WAVs reales")
    p_b.add_argument("--wavs", nargs="+", required=True)
    p_b.add_argument("--bank-dir", required=True)
    p_b.add_argument("--max-rr", type=int, default=3)

    p_a = sub.add_parser("audit-take", help="Auditar fret buzz, golpes apagados y afinacion en una toma de bajo")
    p_a.add_argument("wav")
    p_a.add_argument("--t0", type=float, default=0.0)
    p_a.add_argument("--json-out", default=None)

    p_r = sub.add_parser("render-midi", help="Renderizar un MIDI usando el banco propio de bajo DI")
    p_r.add_argument("midi")
    p_r.add_argument("--bank-dir", required=True)
    p_r.add_argument("--out-wav", required=True)
    p_r.add_argument("--humanize-ms", type=float, default=3.0)

    args = ap.parse_args()
    if args.cmd == "build-bank":
        cmd_build_bank(args)
    elif args.cmd == "audit-take":
        cmd_audit_take(args)
    else:
        cmd_render_midi(args)


if __name__ == "__main__":
    main()
