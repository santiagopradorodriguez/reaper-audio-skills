#!/usr/bin/env python3
"""Auditor QA determinista v2 para music-production-supervisor.
Comandos:
  - rpp: verifica balance sintactico < / >, saltos bruscos (<35ms >=75c), saltos rapidos grandes (<160ms >=100c) en <PITCHENV>, y fades cortos (<4ms).
  - pocket: mide el desfase ritmico real (ms) entre bajo/guitarra y bateria (decodificacion nativa 16/24/32-bit/float + ventana RMS 18ms anti-50Hz).
  - artifacts: compara WAV original vs procesado para detectar clics HF (>4kHz), saltos |dx/dt|, DC offset, clips y deriva de duracion.
  - qa_pack: genera automaticamente mezcla 1.0x, auditoria 0.5x Hard L/R (bateria L / instrumento R) y PNG forense de groove+clics.
"""
from __future__ import annotations

import argparse
import json
import os
import wave
import numpy as np
from scipy import signal
from scipy.io import wavfile


def load_wav_mono(path: str) -> tuple[np.ndarray, int]:
    """Decodifica WAV mono/estereo en 8/16/24/32-bit PCM o float sin corromper nunca archivos de 24-bit."""
    try:
        import soundfile as sf
        x, sr = sf.read(path, dtype="float64", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        return np.ascontiguousarray(x, dtype=np.float32), int(sr)
    except Exception:
        pass

    try:
        with wave.open(path, "rb") as w:
            sr = w.getframerate()
            ch = w.getnchannels()
            sw = w.getsampwidth()
            nf = w.getnframes()
            raw = w.readframes(nf)
        if sw == 2:
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
        elif sw == 3:
            a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            vals = (
                a[:, 0].astype(np.int32)
                | (a[:, 1].astype(np.int32) << 8)
                | (a[:, 2].astype(np.int32) << 16)
            )
            vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
            x = vals.astype(np.float64) / 8388608.0
        elif sw == 4:
            x = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
        elif sw == 1:
            x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported sampwidth={sw}")
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
        return np.ascontiguousarray(x, dtype=np.float32), int(sr)
    except Exception:
        sr, data = wavfile.read(path)
        if np.issubdtype(data.dtype, np.integer):
            x = data.astype(np.float64) / float(np.iinfo(data.dtype).max)
        else:
            x = data.astype(np.float64)
        if x.ndim > 1:
            x = x.mean(axis=1)
        return np.ascontiguousarray(x, dtype=np.float32), int(sr)


def write_wav16_stereo(path: str, stereo: np.ndarray, sr: int) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    y = np.clip(stereo, -0.999, 0.999)
    pcm = (y * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())


def cmd_rpp(args):
    with open(args.rpp, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    opens = sum(1 for l in lines if l.lstrip().startswith("<"))
    closes = sum(1 for l in lines if l.strip() == ">")
    balanced = (opens == closes)

    target_tracks = set(int(t) for t in args.tracks) if args.tracks else None
    t_lo, t_hi = (float(args.region[0]), float(args.region[1])) if args.region else (0.0, 1e9)

    track_idx = 0
    stack: list[str] = []
    item_pos, item_len = 0.0, 0.0
    fade_in, fade_out = 0.0, 0.0
    cur_pts: list[tuple[float, float]] = []

    report = {
        "rpp": args.rpp,
        "balanced": balanced,
        "opens": opens,
        "closes": closes,
        "tracks": {},
    }

    def _tr_entry(tr_i: int) -> dict:
        return report["tracks"].setdefault(tr_i, {
            "items_in_region": 0,
            "items_with_penv": 0,
            "total_pts": 0,
            "abrupt_jumps_ge_75c_lt_35ms": 0,
            "rapid_large_leaps_ge_100c_lt_160ms": 0,
            "short_fades_lt_4ms": 0,
            "max_jump_c": 0.0,
            "flagged_leaps": [],
        })

    for line in lines:
        s = line.strip()
        if s.startswith("<"):
            tag = s.split()[0]
            stack.append(tag)
            if tag == "<TRACK":
                track_idx += 1
            elif tag == "<ITEM":
                item_pos, item_len = 0.0, 0.0
                fade_in, fade_out = 0.0, 0.0
            elif tag == "<PITCHENV":
                cur_pts = []
        elif s == ">":
            closed = stack.pop() if stack else ""
            if closed == "<PITCHENV" and cur_pts:
                if (target_tracks is None or track_idx in target_tracks) and (item_pos + item_len >= t_lo and item_pos <= t_hi):
                    st = _tr_entry(track_idx)
                    st["items_with_penv"] += 1
                    st["total_pts"] += len(cur_pts)
                    for k in range(1, len(cur_pts)):
                        dt = cur_pts[k][0] - cur_pts[k - 1][0]
                        dv_c = abs(cur_pts[k][1] - cur_pts[k - 1][1]) * 100.0
                        if dv_c > st["max_jump_c"]:
                            st["max_jump_c"] = round(dv_c, 1)
                        if dv_c >= 75.0 and dt < 0.035:
                            st["abrupt_jumps_ge_75c_lt_35ms"] += 1
                            st["flagged_leaps"].append({
                                "t_abs": round(item_pos + cur_pts[k][0], 3),
                                "dt_ms": round(dt * 1000.0, 1),
                                "jump_c": round(dv_c, 1),
                                "type": "abrupt_lt_35ms",
                            })
                        elif dv_c >= 100.0 and dt < 0.160:
                            st["rapid_large_leaps_ge_100c_lt_160ms"] += 1
                            st["flagged_leaps"].append({
                                "t_abs": round(item_pos + cur_pts[k][0], 3),
                                "dt_ms": round(dt * 1000.0, 1),
                                "jump_c": round(dv_c, 1),
                                "type": "rapid_large_leap_lt_160ms",
                            })
                cur_pts = []
            elif closed == "<ITEM":
                if (target_tracks is None or track_idx in target_tracks) and (item_pos + item_len >= t_lo and item_pos <= t_hi):
                    st = _tr_entry(track_idx)
                    st["items_in_region"] += 1
                    if (0.0 < fade_in < 0.004) or (0.0 < fade_out < 0.004):
                        st["short_fades_lt_4ms"] += 1
        else:
            if stack and stack[-1] == "<ITEM":
                if s.startswith("POSITION "):
                    item_pos = float(s.split()[1])
                elif s.startswith("LENGTH "):
                    item_len = float(s.split()[1])
                elif s.startswith("FADEIN "):
                    parts = s.split()
                    if len(parts) >= 3:
                        fade_in = float(parts[2])
                elif s.startswith("FADEOUT "):
                    parts = s.split()
                    if len(parts) >= 3:
                        fade_out = float(parts[2])
            elif stack and stack[-1] == "<PITCHENV" and s.startswith("PT "):
                parts = s.split()
                if len(parts) >= 3:
                    cur_pts.append((float(parts[1]), float(parts[2])))

    status = "APROBADO"
    if not balanced:
        status = "BLOQUEANTE"
    elif any(v["abrupt_jumps_ge_75c_lt_35ms"] > 0 for v in report["tracks"].values()):
        status = "AJUSTAR"
    elif any(v["rapid_large_leaps_ge_100c_lt_160ms"] > 0 for v in report["tracks"].values()):
        status = "REVISAR_A_OIDO"
    report["verdict"] = status
    print(json.dumps(report, indent=2, ensure_ascii=False))


def _onset_peaks_rms(x: np.ndarray, sr: int, lo_hz: float, hi_hz: float, min_gap_s: float = 0.10, thr_pct: float = 82.0) -> np.ndarray:
    """Detector de ataques robusto a bajas frecuencias: ventana RMS >= 18ms (evita ciclos de 50Hz como ataques falsos)."""
    sos = signal.butter(4, [lo_hz / (0.5 * sr), min(0.95, hi_hz / (0.5 * sr))], btype="bandpass", output="sos")
    xf = signal.sosfiltfilt(sos, x.astype(np.float64))
    hop = max(1, int(round(sr * 0.005)))
    win = max(hop * 3, int(round(sr * 0.018)))
    sq = xf * xf
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    nfr = max(1, (len(xf) - win) // hop)
    starts = np.arange(nfr) * hop
    rms = np.sqrt(np.maximum(0.0, (cs[starts + win] - cs[starts]) / float(win)))
    log_r = np.log1p(rms * 40.0)
    diff = np.maximum(0.0, np.diff(log_r, prepend=log_r[0]))
    noise_gate = float(np.percentile(rms, 35))
    thr = max(float(np.percentile(diff, thr_pct)), float(np.max(diff)) * 0.14)
    min_fr = max(1, int(round(min_gap_s / 0.005)))
    pks, _ = signal.find_peaks(diff, height=thr, distance=min_fr)
    valid = [p for p in pks if rms[min(nfr - 1, p + 2)] > noise_gate]
    return np.asarray(valid, dtype=np.int32)


def _compute_pocket_metrics(inst: np.ndarray, drums: np.ndarray, sr: int, t0: float = 0.0, region=None) -> tuple[dict, np.ndarray, np.ndarray]:
    n = min(len(inst), len(drums))
    offset_s = float(t0)
    if region:
        a = max(0, int(round((float(region[0]) - t0) * sr)))
        b = min(n, int(round((float(region[1]) - t0) * sr)))
        inst_seg, drums_seg = inst[a:b], drums[a:b]
        offset_s = float(t0) + a / float(sr)
    else:
        inst_seg, drums_seg = inst[:n], drums[:n]

    d_pks = _onset_peaks_rms(drums_seg, sr, 45.0, 2200.0, min_gap_s=0.09, thr_pct=82.0)
    i_pks = _onset_peaks_rms(inst_seg, sr, 50.0, 900.0, min_gap_s=0.10, thr_pct=80.0)

    times, diffs = [], []
    for ip in i_pks:
        if len(d_pks) == 0:
            break
        near = d_pks[int(np.argmin(np.abs(d_pks - ip)))]
        dt_ms = (ip - near) * 5.0
        if abs(dt_ms) <= 80.0:
            times.append(offset_s + ip * 0.005)
            diffs.append(dt_ms)

    times_arr = np.asarray(times, dtype=np.float64)
    diffs_arr = np.asarray(diffs, dtype=np.float64)
    med_abs = float(np.median(np.abs(diffs_arr))) if len(diffs_arr) else 0.0
    p90_abs = float(np.percentile(np.abs(diffs_arr), 90)) if len(diffs_arr) else 0.0
    n_red = int(np.sum(np.abs(diffs_arr) > 32.0)) if len(diffs_arr) else 0
    red_pct = float(100.0 * n_red / len(diffs_arr)) if len(diffs_arr) else 0.0
    verdict = "APROBADO" if (med_abs <= 15.0 and red_pct <= 18.0) else ("AJUSTAR" if med_abs <= 25.0 else "BLOQUEANTE")
    out = {
        "matched_attacks": int(len(diffs_arr)),
        "median_abs_ms": round(med_abs, 1),
        "p90_abs_ms": round(p90_abs, 1),
        "signed_median_ms": round(float(np.median(diffs_arr)), 1) if len(diffs_arr) else 0.0,
        "signed_mean_ms": round(float(np.mean(diffs_arr)), 1) if len(diffs_arr) else 0.0,
        "within_15ms_pct": round(float(100.0 * np.mean(np.abs(diffs_arr) <= 15.0)), 1) if len(diffs_arr) else 0.0,
        "within_20ms_pct": round(float(100.0 * np.mean(np.abs(diffs_arr) <= 20.0)), 1) if len(diffs_arr) else 0.0,
        "red_gt_32ms_count": n_red,
        "red_gt_32ms_pct": round(red_pct, 1),
        "verdict": verdict,
    }
    return out, times_arr, diffs_arr


def cmd_pocket(args):
    inst, sr = load_wav_mono(args.instrument_wav)
    drums, sr_d = load_wav_mono(args.drums_wav)
    if sr != sr_d:
        raise ValueError(f"Sample rates distintos: {sr} vs {sr_d}")
    out, _, _ = _compute_pocket_metrics(inst, drums, sr, t0=float(args.t0), region=args.region)
    print(json.dumps(out, indent=2, ensure_ascii=False))


def _detect_artifacts(orig: np.ndarray, proc: np.ndarray, sr: int, t0: float = 0.0) -> dict:
    n = min(len(orig), len(proc))
    dur_diff_ms = abs(len(proc) - len(orig)) / float(sr) * 1000.0
    xo = orig[:n].astype(np.float64)
    xp = proc[:n].astype(np.float64)

    sos_hf = signal.butter(4, min(0.95, 4000.0 / (0.5 * sr)), btype="high", output="sos")
    hf_o = np.abs(signal.sosfiltfilt(sos_hf, xo))
    hf_p = np.abs(signal.sosfiltfilt(sos_hf, xp))

    d1_o = np.abs(np.diff(xo, prepend=xo[0]))
    d1_p = np.abs(np.diff(xp, prepend=xp[0]))
    click_mask = ((hf_p > 0.028) & (hf_p > hf_o * 3.0 + 0.015)) | ((d1_p > 0.12) & (d1_p > d1_o * 4.0 + 0.04))
    idxs = np.where(click_mask)[0]
    clicks = []
    for ci in idxs:
        ts = t0 + ci / float(sr)
        if not clicks or ts - clicks[-1]["t_sec"] > 0.08:
            clicks.append({
                "t_sec": round(ts, 3),
                "hf_proc": round(float(hf_p[ci]), 4),
                "hf_orig": round(float(hf_o[ci]), 4),
                "dx_proc": round(float(d1_p[ci]), 4),
                "dx_orig": round(float(d1_o[ci]), 4),
            })

    clips_proc = int(np.sum(np.abs(xp) >= 0.998))
    dc_proc = float(np.mean(xp))
    verdict = "BLOQUEANTE" if (len(clicks) > 0 or clips_proc > 0 or dur_diff_ms > 5.0) else "APROBADO"
    return {
        "duration_diff_ms": round(dur_diff_ms, 2),
        "clips_proc": clips_proc,
        "dc_offset_proc": round(dc_proc, 6),
        "max_dx_orig": round(float(np.max(d1_o)), 5),
        "max_dx_proc": round(float(np.max(d1_p)), 5),
        "anomalous_hf_clicks_count": len(clicks),
        "anomalous_hf_clicks": clicks[:20],
        "verdict": verdict,
    }


def cmd_artifacts(args):
    orig, sr_o = load_wav_mono(args.orig_wav)
    proc, sr_p = load_wav_mono(args.proc_wav)
    if sr_o != sr_p:
        raise ValueError(f"Sample rates distintos: {sr_o} vs {sr_p}")
    rep = _detect_artifacts(orig, proc, sr_o, t0=float(args.t0))
    print(json.dumps(rep, indent=2, ensure_ascii=False))


def _time_stretch_half(x: np.ndarray, sr: int) -> np.ndarray:
    """0.5x pitch-preserving time-stretch (librosa si existe, si no phase vocoder vectorizado en SciPy)."""
    try:
        import librosa
        return librosa.effects.time_stretch(x.astype(np.float32), rate=0.5)
    except Exception:
        nperseg = 1024
        hop = 256
        _, _, Z = signal.stft(x.astype(np.float64), fs=sr, nperseg=nperseg, noverlap=nperseg - hop)
        mag = np.abs(Z)
        phase = np.angle(Z)
        dphi = np.diff(phase, axis=1, prepend=phase[:, :1])
        omega = 2.0 * np.pi * np.arange(Z.shape[0])[:, None] * hop / nperseg
        inst_freq = omega + np.angle(np.exp(1j * (dphi - omega)))
        T = Z.shape[1]
        t_new = np.linspace(0, T - 1, T * 2)
        idx0 = np.floor(t_new).astype(int)
        idx1 = np.minimum(T - 1, idx0 + 1)
        frac = (t_new - idx0)[None, :]
        mag2 = mag[:, idx0] * (1.0 - frac) + mag[:, idx1] * frac
        ph2 = np.cumsum(inst_freq[:, idx0], axis=1)
        _, y_slow = signal.istft(mag2 * np.exp(1j * ph2), fs=sr, nperseg=nperseg, noverlap=nperseg - hop)
        return y_slow.astype(np.float32)


def cmd_qa_pack(args):
    orig, sr = load_wav_mono(args.orig_wav)
    proc, sr_p = load_wav_mono(args.proc_wav)
    drums, sr_d = load_wav_mono(args.drums_wav)
    if not (sr == sr_p == sr_d):
        raise ValueError(f"Sample rates distintos: {sr}, {sr_p}, {sr_d}")

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = float(args.t0)
    r0, r1 = (float(args.region[0]), float(args.region[1])) if args.region else (t0, t0 + min(len(proc), len(drums)) / float(sr))
    s0 = max(0, int(round((r0 - t0) * sr)))
    s1 = min(len(orig), len(proc), len(drums), int(round((r1 - t0) * sr)))

    p_n = proc[s0:s1] * (0.72 / max(float(np.max(np.abs(proc[s0:s1]))), 1e-6))
    d_n = drums[s0:s1] * (0.62 / max(float(np.max(np.abs(drums[s0:s1]))), 1e-6))
    mix_1x = np.stack([0.62 * d_n + 0.62 * p_n, 0.62 * d_n + 0.62 * p_n], axis=1)
    f_1x = os.path.join(args.out_dir, "QA_1_0x_MIX_PROCESADO_VS_BATERIA.wav")
    write_wav16_stereo(f_1x, mix_1x, sr)

    p_slow = _time_stretch_half(p_n, sr)
    d_slow = _time_stretch_half(d_n, sr)
    ns = min(len(p_slow), len(d_slow))
    f_05x = os.path.join(args.out_dir, "QA_0_5x_HARD_LR_BATERIA_L_INST_R.wav")
    write_wav16_stereo(f_05x, np.stack([d_slow[:ns], p_slow[:ns]], axis=1), sr)

    pk_before, tb, eb = _compute_pocket_metrics(orig, drums, sr, t0=t0, region=[r0, r1])
    pk_after, ta, ea = _compute_pocket_metrics(proc, drums, sr, t0=t0, region=[r0, r1])
    art = _detect_artifacts(orig[s0:s1], proc[s0:s1], sr, t0=r0)

    f_png = os.path.join(args.out_dir, "QA_FORENSE_GROOVE_Y_CLICS.png")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), facecolor="#0d1117", sharex=True)
        for ax, tt, ee, title in [
            (axes[0], tb, eb, f"ANTES: med={pk_before['median_abs_ms']}ms | rojos(>32ms)={pk_before['red_gt_32ms_count']}"),
            (axes[1], ta, ea, f"DESPUES: med={pk_after['median_abs_ms']}ms | rojos(>32ms)={pk_after['red_gt_32ms_count']} | clics_HF={art['anomalous_hf_clicks_count']}"),
        ]:
            ax.set_facecolor("#161b22")
            ax.axhspan(-15, 15, color="#238636", alpha=0.16)
            ax.axhspan(-32, -15, color="#d29922", alpha=0.10)
            ax.axhspan(15, 32, color="#d29922", alpha=0.10)
            ax.axhline(0, color="#8b949e", ls="--", lw=0.8)
            cols = ["#3fb950" if abs(v) <= 15 else ("#d29922" if abs(v) <= 32 else "#f85149") for v in ee]
            ax.scatter(tt, ee, c=cols, s=26, edgecolors="#0d1117", linewidths=0.5)
            ax.set_ylim(-65, 65)
            ax.set_title(title, color="#f0f6fc", fontsize=10)
            ax.tick_params(colors="#c9d1d9")
        for cl in art["anomalous_hf_clicks"][:10]:
            axes[1].axvline(cl["t_sec"], color="#ff7b72", ls=":", lw=1.2)
        axes[1].set_xlabel("Tiempo en proyecto (s)", color="#c9d1d9")
        plt.tight_layout()
        plt.savefig(f_png, dpi=140, facecolor="#0d1117")
        plt.close(fig)
    except Exception:
        f_png = None

    verdict = "BLOQUEANTE" if art["verdict"] == "BLOQUEANTE" else pk_after["verdict"]
    print(json.dumps({
        "pocket_before": pk_before,
        "pocket_after": pk_after,
        "artifacts": art,
        "outputs": {"mix_1x": f_1x, "slowmo_05x_hard_lr": f_05x, "png": f_png},
        "verdict": verdict,
    }, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="Auditor QA v2 para music-production-supervisor")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_r = sub.add_parser("rpp", help="Auditar integridad sintactica, saltos de <PITCHENV> y fades cortos en .RPP")
    p_r.add_argument("rpp")
    p_r.add_argument("--tracks", nargs="+", default=None)
    p_r.add_argument("--region", nargs=2, type=float, default=None)

    p_p = sub.add_parser("pocket", help="Auditar desfase ritmico (ms) de bajo/guitarra contra bateria (16/24/32-bit)")
    p_p.add_argument("instrument_wav")
    p_p.add_argument("drums_wav")
    p_p.add_argument("--t0", type=float, default=0.0)
    p_p.add_argument("--region", nargs=2, type=float, default=None)

    p_a = sub.add_parser("artifacts", help="Detectar clics HF (>4kHz), saltos |dx/dt|, clips y deriva entre original y procesado")
    p_a.add_argument("orig_wav")
    p_a.add_argument("proc_wav")
    p_a.add_argument("--t0", type=float, default=0.0)

    p_q = sub.add_parser("qa_pack", help="Generar pack QA completo (1.0x mix + 0.5x Hard L/R + PNG forense + JSON)")
    p_q.add_argument("orig_wav")
    p_q.add_argument("proc_wav")
    p_q.add_argument("drums_wav")
    p_q.add_argument("--out-dir", required=True)
    p_q.add_argument("--t0", type=float, default=0.0)
    p_q.add_argument("--region", nargs=2, type=float, default=None)

    args = ap.parse_args()
    if args.cmd == "rpp":
        cmd_rpp(args)
    elif args.cmd == "pocket":
        cmd_pocket(args)
    elif args.cmd == "artifacts":
        cmd_artifacts(args)
    else:
        cmd_qa_pack(args)


if __name__ == "__main__":
    main()
