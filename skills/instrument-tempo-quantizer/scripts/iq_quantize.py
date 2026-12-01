#!/usr/bin/env python3
"""Motor CLI de cuantizacion musical para bajo (BASS DI) y guitarras (GTR L/R) en REAPER (.RPP)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import wave
from dataclasses import dataclass

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import iq_dsp as dsp
import iq_rpp as rpp_mod
import iq_groove_harm as gh

PRESETS = {
    "pocket": {
        "strength": 0.78,
        "deadzone_ms": 14.0,
        "merge_diff_ms": 9.0,
        "max_shift_ms": 65.0,
        "pocket_ms": 0.0,
        "humanize_ms": 3.0,
        "xfade_ms": 12.0,
    },
    "tight": {
        "strength": 0.94,
        "deadzone_ms": 7.0,
        "merge_diff_ms": 6.0,
        "max_shift_ms": 75.0,
        "pocket_ms": 0.0,
        "humanize_ms": 0.0,
        "xfade_ms": 10.0,
    },
    "loose": {
        "strength": 0.58,
        "deadzone_ms": 18.0,
        "merge_diff_ms": 14.0,
        "max_shift_ms": 60.0,
        "pocket_ms": 4.0,
        "humanize_ms": 6.0,
        "xfade_ms": 15.0,
    },
}


@dataclass
class NoteHitPlan:
    onset_t: float
    target_t: float
    raw_err_ms: float
    shift_s: float
    moved: bool


@dataclass
class SlipSegment:
    orig_item: rpp_mod.Item
    src_start: float
    src_end: float
    new_pos: float
    new_len: float
    shift_ms: float
    fade_in: float
    fade_out: float
    is_preserved: bool = False
    n_notes: int = 0


def track_to_clips(tr: rpp_mod.Track) -> list[dsp.Clip]:
    return [
        dsp.Clip(
            position=it.position,
            length=it.length,
            file=it.file,
            soffs=it.soffs,
            rate=it.rate,
            fadein=it.fadein,
            fadeout=it.fadeout,
        )
        for it in tr.items
        if it.playable
    ]


def track_span(tracks: list[rpp_mod.Track], region=None) -> tuple[float, float]:
    if region is not None:
        return max(0.0, float(region[0])), float(region[1])
    starts, ends = [], []
    for tr in tracks:
        for it in tr.items:
            if it.playable:
                starts.append(it.position)
                ends.append(it.end_time)
    if not starts:
        return 0.0, 1.0
    return max(0.0, min(starts) - 0.1), max(ends) + 0.25


def map_onsets_to_grid(
    onsets: list[dict],
    groove_grid: np.ndarray,
    cfg: dict,
) -> list[NoteHitPlan]:
    if len(groove_grid) == 0 or not onsets:
        return []
    max_sh_s = cfg["max_shift_ms"] / 1000.0
    dead_ms = cfg["deadzone_ms"]
    strength = cfg["strength"]
    pocket_s = cfg["pocket_ms"] / 1000.0
    hum_ms = cfg["humanize_ms"]

    plans: list[NoteHitPlan] = []
    for ons in onsets:
        t_on = float(ons["time"])
        gi = int(np.argmin(np.abs(groove_grid - t_on)))
        t_grid = float(groove_grid[gi]) + pocket_s
        raw_delta = t_grid - t_on
        raw_ms = raw_delta * 1000.0

        if abs(raw_delta) > max_sh_s:
            plans.append(NoteHitPlan(t_on, t_on, raw_ms, 0.0, False))
            continue

        if abs(raw_ms) <= dead_ms:
            plans.append(NoteHitPlan(t_on, t_grid, raw_ms, 0.0, False))
            continue

        eff_mag_ms = abs(raw_ms) * strength
        if hum_ms > 0.0:
            eff_mag_ms = max(0.0, eff_mag_ms - hum_ms)
        if eff_mag_ms < 2.0:
            plans.append(NoteHitPlan(t_on, t_grid, raw_ms, 0.0, False))
            continue
        shift_s = math.copysign(eff_mag_ms / 1000.0, raw_delta)
        plans.append(NoteHitPlan(t_on, t_grid, raw_ms, shift_s, True))
    return plans


def plan_slip_edits(
    tr: rpp_mod.Track,
    plans: list[NoteHitPlan],
    inst_type: str,
    cfg: dict,
    region: tuple[float, float] | None = None,
) -> tuple[list[SlipSegment], dict]:
    pre_cut_s = (10.0 if inst_type == "bass" else 8.0) / 1000.0
    merge_diff_ms = float(cfg["merge_diff_ms"])
    xfade_s = float(cfg["xfade_ms"]) / 1000.0

    reg_plans = [p for p in plans if region is None or (region[0] <= p.onset_t <= region[1])]

    all_segs: list[SlipSegment] = []
    cuts_avoided = 0
    total_notes_moved = 0

    for it in sorted(tr.items, key=lambda x: x.position):
        if not it.playable:
            continue
        it_plans = [p for p in reg_plans if it.position + 0.005 <= p.onset_t <= it.end_time - 0.015]
        if not it_plans or not any(p.moved for p in it_plans):
            all_segs.append(SlipSegment(
                orig_item=it,
                src_start=it.position,
                src_end=it.end_time,
                new_pos=it.position,
                new_len=it.length,
                shift_ms=0.0,
                fade_in=it.fadein,
                fade_out=it.fadeout,
                is_preserved=True,
                n_notes=len(it_plans),
            ))
            continue

        groups = []
        for p in it_plans:
            if groups and abs((p.shift_s - groups[-1]["shift"]) * 1000.0) <= merge_diff_ms:
                groups[-1]["notes"].append(p)
                shs = [n.shift_s for n in groups[-1]["notes"]]
                groups[-1]["shift"] = 0.0 if all(abs(v) < 1e-6 for v in shs) else float(np.median(shs))
                cuts_avoided += 1
            else:
                groups.append({"notes": [p], "shift": p.shift_s})

        cut_starts = []
        for gi, grp in enumerate(groups):
            first_on = grp["notes"][0].onset_t
            cut_t = max(it.position, first_on - pre_cut_s)
            if gi == 0 and (cut_t - it.position) < 0.04:
                cut_t = it.position
            cut_starts.append(cut_t)

        raw_segs: list[SlipSegment] = []
        if cut_starts[0] > it.position + 0.015:
            raw_segs.append(SlipSegment(
                orig_item=it,
                src_start=it.position,
                src_end=cut_starts[0],
                new_pos=it.position,
                new_len=cut_starts[0] - it.position,
                shift_ms=0.0,
                fade_in=it.fadein,
                fade_out=xfade_s,
                is_preserved=True,
            ))

        for gi, grp in enumerate(groups):
            s0 = cut_starts[gi]
            s1 = cut_starts[gi + 1] if gi + 1 < len(groups) else it.end_time
            if s1 <= s0 + 0.015:
                continue
            sh = grp["shift"]
            moved = abs(sh) * 1000.0 >= 1.5
            if moved:
                total_notes_moved += len(grp["notes"])
            raw_segs.append(SlipSegment(
                orig_item=it,
                src_start=s0,
                src_end=s1,
                new_pos=max(0.0, s0 + sh),
                new_len=s1 - s0,
                shift_ms=sh * 1000.0,
                fade_in=it.fadein if abs(s0 - it.position) < 1e-4 else xfade_s,
                fade_out=it.fadeout if abs(s1 - it.end_time) < 1e-4 else xfade_s,
                is_preserved=(not moved),
                n_notes=len(grp["notes"]),
            ))

        merged: list[SlipSegment] = []
        for seg in raw_segs:
            if merged:
                prev = merged[-1]
                if abs(prev.shift_ms - seg.shift_ms) < 0.5 and abs(prev.src_end - seg.src_start) < 0.003:
                    prev.src_end = seg.src_end
                    prev.new_len = prev.src_end - prev.src_start
                    prev.fade_out = seg.fade_out
                    prev.is_preserved = prev.is_preserved and seg.is_preserved
                    prev.n_notes += seg.n_notes
                    continue
            merged.append(seg)

        all_segs.extend(merged)

    all_segs.sort(key=lambda s: s.new_pos)
    for k in range(len(all_segs) - 1):
        cur = all_segs[k]
        nxt = all_segs[k + 1]
        cur_end = cur.new_pos + cur.new_len
        overlap = cur_end - nxt.new_pos
        if overlap > xfade_s:
            target_end = nxt.new_pos + xfade_s
            if target_end > cur.new_pos + 0.025:
                cur.new_len = target_end - cur.new_pos
                cur.fade_out = max(cur.fade_out, xfade_s)
                nxt.fade_in = max(nxt.fade_in, xfade_s)
        elif -0.065 < overlap <= xfade_s:
            gap = max(0.0, -overlap)
            cur.new_len += gap + xfade_s
            cur.fade_out = max(cur.fade_out, xfade_s)
            nxt.fade_in = max(nxt.fade_in, xfade_s)

    stats = {
        "notes_total": len(reg_plans),
        "notes_moved": total_notes_moved,
        "cuts_avoided": cuts_avoided,
        "final_items": len(all_segs),
    }
    return all_segs, stats


def plan_stretch_markers(
    tr: rpp_mod.Track,
    plans: list[NoteHitPlan],
    cfg: dict,
    region: tuple[float, float] | None = None,
) -> tuple[list[tuple[rpp_mod.Item, list[tuple[float, float]]]], dict]:
    reg_plans = [p for p in plans if region is None or (region[0] <= p.onset_t <= region[1])]
    out = []
    moved_total = 0
    for it in sorted(tr.items, key=lambda x: x.position):
        if not it.playable:
            continue
        it_plans = [p for p in reg_plans if it.position + 0.02 <= p.onset_t <= it.end_time - 0.04 and p.moved]
        if not it_plans:
            out.append((it, []))
            continue
        markers: list[tuple[float, float]] = [(0.0, 0.0)]
        for p in it_plans:
            src_rel = (p.onset_t - it.position) * it.rate
            pre_src = max(0.005, src_rel - 0.012 * it.rate)
            post_src = min(it.length * it.rate - 0.005, src_rel + 0.032 * it.rate)
            pre_pos = pre_src / it.rate + p.shift_s
            post_pos = post_src / it.rate + p.shift_s

            prev_pos, prev_src = markers[-1]
            d_src = pre_src - prev_src
            d_pos = pre_pos - prev_pos
            if d_src <= 0.025 or d_pos <= 0.020:
                continue
            local_rate = d_src / (d_pos * it.rate)
            if not (0.88 <= local_rate <= 1.12):
                clamped_d_pos = d_src / (np.clip(local_rate, 0.90, 1.10) * it.rate)
                adj_shift = (prev_pos + clamped_d_pos) - (pre_src / it.rate)
                pre_pos = pre_src / it.rate + adj_shift
                post_pos = post_src / it.rate + adj_shift
            if post_pos >= it.length - 0.015:
                continue
            markers.append((pre_pos, pre_src))
            markers.append((post_pos, post_src))
            moved_total += 1
        markers.append((it.length, it.length * it.rate))
        out.append((it, markers if len(markers) > 2 else []))
    return out, {"notes_total": len(reg_plans), "notes_moved": moved_total, "final_items": len(out)}


def slip_segments_to_clips(segs: list[SlipSegment], sr: int, inst_type: str) -> list[tuple[SlipSegment, dsp.Clip]]:
    res = []
    prefer_rising = (inst_type == "bass")
    for seg in segs:
        it = seg.orig_item
        if not it.file:
            continue
        rel_start = max(0.0, seg.src_start - it.position)
        src_soffs = it.soffs + rel_start * it.rate
        is_orig_edge = abs(seg.src_start - it.position) < 1e-4
        if is_orig_edge:
            snapped = src_soffs
        else:
            snapped = dsp.snap_zero_crossing_safe(it.file, src_soffs, sr, search_s=0.006, prefer_rising=prefer_rising)
        delta = (snapped - src_soffs) / it.rate
        pos = max(0.0, seg.new_pos + delta)
        length = max(0.020, seg.new_len - delta)
        clip = dsp.Clip(
            position=pos,
            length=length,
            file=it.file,
            soffs=max(0.0, snapped),
            rate=it.rate,
            fadein=min(seg.fade_in, length * 0.45),
            fadeout=min(seg.fade_out, length * 0.45),
        )
        res.append((seg, clip))
    return res


def render_click_track(grid: np.ndarray, sr: int, t0: float, t1: float) -> np.ndarray:
    n = max(1, int(round((t1 - t0) * sr)))
    out = np.zeros(n, dtype=np.float32)
    c_len = int(round(sr * 0.012))
    t_c = np.arange(c_len) / sr
    tick = (np.sin(2.0 * np.pi * 1200.0 * t_c) * np.exp(-t_c * 240.0) * 0.35).astype(np.float32)
    for gt in grid:
        idx = int(round((gt - t0) * sr))
        if 0 <= idx < n - c_len:
            out[idx:idx + c_len] += tick
    return out


def write_wav16(path: str, data: np.ndarray, sr: int):
    x = np.clip(data, -0.999, 0.999)
    pcm = (x * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1 if pcm.ndim == 1 else pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def save_quantize_plot(
    out_png: str,
    t0: float,
    ref_x: np.ndarray,
    inst_before: np.ndarray,
    inst_after: np.ndarray,
    sr: int,
    groove_grid: np.ndarray,
    plans: list[NoteHitPlan],
    title: str,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_all = t0 + np.arange(len(inst_before)) / sr
    p_t0 = plans[0].onset_t - 0.4 if plans else t0
    p_t1 = min(t_all[-1] if len(t_all) else t0 + 10.0, p_t0 + 16.0)
    m = (t_all >= p_t0) & (t_all <= p_t1)
    t = t_all[m]

    fig, axes = plt.subplots(3, 1, figsize=(14, 7.2), sharex=True, dpi=130)

    axes[0].plot(t, ref_x[m], color="#1f77b4", lw=0.6, alpha=0.85, label="Referencia ritmica / Click")
    for gt in groove_grid:
        if p_t0 <= gt <= p_t1:
            axes[0].axvline(gt, color="#d62728", ls="--", lw=0.55, alpha=0.45)
    axes[0].set_title(f"{title} - Pulso de referencia (rojo=grilla/groove)")
    axes[0].legend(loc="upper right")

    axes[1].plot(t, inst_before[m], color="#ff7f0e", lw=0.6, alpha=0.85, label="Instrumento ANTES")
    for pl in plans:
        if p_t0 <= pl.onset_t <= p_t1:
            axes[1].axvline(pl.onset_t, color="#2ca02c", ls=":", lw=0.85, alpha=0.8)
            if pl.moved:
                axes[1].axvline(pl.target_t, color="#d62728", ls="--", lw=0.6, alpha=0.5)
    axes[1].set_title("ANTES (verde=ataque detectado, rojo=objetivo groove)")
    axes[1].legend(loc="upper right")

    axes[2].plot(t, inst_after[m], color="#2ca02c", lw=0.65, alpha=0.9, label="Instrumento DESPUES")
    for gt in groove_grid:
        if p_t0 <= gt <= p_t1:
            axes[2].axvline(gt, color="#d62728", ls="--", lw=0.45, alpha=0.35)
    axes[2].set_title("DESPUES (cuantizado sin artefactos)")
    axes[2].set_xlabel("Tiempo en proyecto (s)")
    axes[2].legend(loc="upper right")

    for ax in axes:
        ax.set_ylim(-1.0, 1.0)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def cmd_inspect(args):
    proj = rpp_mod.Project(args.rpp)
    print(f"Proyecto: {proj.path} ({len(proj.tracks)} pistas | {proj.bpm:.2f} BPM {proj.ts_num}/{proj.ts_den} | tempo_pts={len(proj.tempo_points)})")
    for tr in proj.tracks:
        play = [it for it in tr.items if it.playable]
        span = f"{min(i.position for i in play):.2f}s .. {max(i.end_time for i in play):.2f}s" if play else "vacia"
        print(f"  T{tr.index:02d} | {tr.name!r:24} | {tr.isbus:8} | {tr.mutesolo:15} | items={len(play):2d} ({span})")


def run_quantizer(args, apply_changes: bool):
    proj = rpp_mod.Project(args.rpp)
    target_tracks = [proj.find_track(t) for t in args.tracks]
    drum_tracks = [proj.find_track(d) for d in args.ref_drums] if args.ref_drums else []

    for tr in target_tracks + drum_tracks:
        probs = proj.check_sources(tr)
        if probs:
            print(f"ADVERTENCIA en T{tr.index} ({tr.name}): " + "; ".join(probs), file=sys.stderr)

    cfg = dict(PRESETS[args.mode])
    if args.strength is not None:
        cfg["strength"] = float(np.clip(args.strength, 0.0, 1.0))
    if args.deadzone_ms is not None:
        cfg["deadzone_ms"] = float(args.deadzone_ms)
    if args.max_shift_ms is not None:
        cfg["max_shift_ms"] = float(args.max_shift_ms)
    if args.pocket_ms is not None:
        cfg["pocket_ms"] = float(args.pocket_ms)
    if args.humanize_ms is not None:
        cfg["humanize_ms"] = float(args.humanize_ms)
    if args.xfade_ms is not None:
        cfg["xfade_ms"] = float(args.xfade_ms)

    sr = 24000
    t0, t1 = track_span(target_tracks + drum_tracks, region=args.region)

    subdiv = dsp.GRID_SUBDIVS[args.grid]
    rpp_grid = proj.beat_times(t0, t1, subdiv=subdiv)

    drum_hits = None
    ref_x = None
    if drum_tracks:
        d_clips = []
        for dt_tr in drum_tracks:
            d_clips.extend(track_to_clips(dt_tr))
        ref_x = dsp.render(d_clips, sr, t0, t1)
        drum_hits = dsp.detect_drum_transients(ref_x, sr, t0)
        print(f"Referencia bateria ({', '.join(f'T{d.index}' for d in drum_tracks)}): {len(drum_hits)} golpes detectados")

    groove_grid, grid_info = dsp.build_groove_grid(
        rpp_grid, drum_hits=drum_hits, swing=args.swing, snap_window_ms=45.0,
    )
    if ref_x is None:
        ref_x = render_click_track(groove_grid, sr, t0, t1)
    print(
        f"Grilla ritmica: modo={grid_info['mode']} | subdiv={args.grid} ({proj.bpm:.2f} BPM) | "
        f"puntos={len(groove_grid)} | anclas bateria={grid_info['anchors']}"
    )

    shared_plans = None
    shared_inst = None
    if args.link_stereo and len(target_tracks) >= 2:
        sum_x = np.zeros(max(1, int(round((t1 - t0) * sr))), dtype=np.float32)
        for tr in target_tracks:
            sum_x += dsp.render(track_to_clips(tr), sr, t0, t1)
        sum_x /= float(len(target_tracks))
        shared_inst = args.instrument if args.instrument != "auto" else dsp.infer_instrument_type(target_tracks[0].name, sum_x, sr)
        raw_ons = dsp.detect_bass_onsets(sum_x, sr, t0) if shared_inst == "bass" else dsp.detect_guitar_onsets(sum_x, sr, t0)
        shared_plans = map_onsets_to_grid(raw_ons, groove_grid, cfg)
        print(f"Modo estereo enlazado (--link-stereo, tipo={shared_inst}): {len(raw_ons)} transientes compartidos")

    rpp_edits = []
    backup_blocks = []
    summary = {"bpm": proj.bpm, "grid": args.grid, "grid_mode": grid_info["mode"], "method": args.method, "tracks": []}

    for tr in target_tracks:
        tr_x = dsp.render(track_to_clips(tr), sr, t0, t1)
        if shared_plans is not None:
            inst_type = shared_inst
            plans = shared_plans
        else:
            inst_type = args.instrument if args.instrument != "auto" else dsp.infer_instrument_type(tr.name, tr_x, sr)
            raw_ons = dsp.detect_bass_onsets(tr_x, sr, t0) if inst_type == "bass" else dsp.detect_guitar_onsets(tr_x, sr, t0)
            plans = map_onsets_to_grid(raw_ons, groove_grid, cfg)

        errs_before = [abs(p.raw_err_ms) for p in plans if abs(p.raw_err_ms) <= cfg["max_shift_ms"]]
        med_before = float(np.median(errs_before)) if errs_before else 0.0
        max_before = float(np.max(errs_before)) if errs_before else 0.0

        if args.method == "slip":
            segs, stats = plan_slip_edits(tr, plans, inst_type, cfg, region=args.region)
            clip_pairs = slip_segments_to_clips(segs, sr, inst_type)
            after_clips = [c for _, c in clip_pairs]
            new_item_lines = []
            for seg, clip in clip_pairs:
                new_item_lines.extend(
                    proj.item_lines(
                        seg.orig_item,
                        position=clip.position,
                        length=clip.length,
                        soffs=clip.soffs,
                        rate=clip.rate,
                        fadein=clip.fadein,
                        fadeout=clip.fadeout,
                        fade_shape=2,
                    )
                )
        else:
            sm_items, stats = plan_stretch_markers(tr, plans, cfg, region=args.region)
            after_clips = []
            new_item_lines = []
            for it, sms in sm_items:
                after_clips.append(dsp.Clip(
                    position=it.position, length=it.length, file=it.file,
                    soffs=it.soffs, rate=it.rate, fadein=it.fadein, fadeout=it.fadeout,
                    stretch_markers=sms if sms else None,
                ))
                new_item_lines.extend(
                    proj.item_lines(
                        it, position=it.position, length=it.length, soffs=it.soffs,
                        rate=it.rate, fadein=it.fadein, fadeout=it.fadeout,
                        fade_shape=2, stretch_markers=sms if sms else None,
                    )
                )

        tr_after = dsp.render(after_clips, sr, t0, t1)
        ons_after = dsp.detect_bass_onsets(tr_after, sr, t0) if inst_type == "bass" else dsp.detect_guitar_onsets(tr_after, sr, t0)
        errs_after = []
        for oa in ons_after:
            if len(groove_grid):
                d_ms = float(np.min(np.abs(groove_grid + cfg["pocket_ms"] / 1000.0 - oa["time"]))) * 1000.0
                if d_ms <= cfg["max_shift_ms"]:
                    errs_after.append(d_ms)
        med_after = float(np.median(errs_after)) if errs_after else 0.0
        max_after = float(np.max(errs_after)) if errs_after else 0.0

        print(
            f"\nPista T{tr.index} ({tr.name or 'sin nombre'} | tipo={inst_type} | metodo={args.method}): "
            f"{stats['notes_total']} ataques -> {stats['notes_moved']} ajustados | items finales={stats['final_items']}"
        )
        print(f"  Error ANTES:   mediana={med_before:5.1f} ms, max={max_before:5.1f} ms")
        print(f"  Error DESPUES: mediana={med_after:5.1f} ms, max={max_after:5.1f} ms (deadzone={cfg['deadzone_ms']:.0f}ms, strength={cfg['strength']:.2f})")
        audit_warnings = []
        if med_before > 0.0 and med_after > med_before + 2.0:
            audit_warnings.append(f"El error mediano empeoro ({med_before:.1f}ms -> {med_after:.1f}ms); revisar --grid o --ref-drums")
        if stats["notes_total"] > 0 and (stats["notes_moved"] / float(stats["notes_total"])) > 0.92 and args.mode == "pocket":
            audit_warnings.append("Mas del 92% de ataques fueron movidos en modo pocket; verificar que no se pierda el groove humano")
        if audit_warnings:
            for aw in audit_warnings:
                print(f"  [RHYTHM AUDIT WARNING] {aw}")
        for idx_p, pl in enumerate([p for p in plans if p.moved][:15]):
            print(
                f"  #{idx_p+1:02d} onset={pl.onset_t:7.3f}s -> target={pl.target_t:7.3f}s | "
                f"err={pl.raw_err_ms:+6.1f}ms -> shift={pl.shift_s*1000.0:+6.1f}ms"
            )

        if args.plot:
            p_out = args.plot if len(target_tracks) == 1 else args.plot.replace(".png", f"_T{tr.index}.png")
            save_quantize_plot(p_out, t0, ref_x, tr_x, tr_after, sr, groove_grid, plans, f"T{tr.index} {tr.name} ({inst_type})")
            print(f"  Grafico diagnostico: {p_out}")

        if args.preview_wav:
            r_norm = ref_x / (np.max(np.abs(ref_x)) + 1e-9) * 0.55
            i_norm = tr_after / (np.max(np.abs(tr_after)) + 1e-9) * 0.72
            L = 0.65 * r_norm + 0.45 * i_norm
            R = 0.45 * r_norm + 0.65 * i_norm
            stereo = np.stack([L, R], axis=1)
            w_out = args.preview_wav if len(target_tracks) == 1 else args.preview_wav.replace(".wav", f"_T{tr.index}.wav")
            write_wav16(w_out, stereo, sr)
            print(f"  Preview seco (ref+instrumento): {w_out}")

        summary["tracks"].append({
            "track": tr.index,
            "name": tr.name,
            "instrument": inst_type,
            "notes_total": stats["notes_total"],
            "notes_moved": stats["notes_moved"],
            "final_items": stats["final_items"],
            "median_ms_before": round(med_before, 2),
            "median_ms_after": round(med_after, 2),
            "audit_warnings": audit_warnings,
        })

        if apply_changes and stats["notes_moved"] > 0:
            if not args.no_backup_track:
                lbl = f"{tr.name or f'Track {tr.index}'} (Backup Pre-Quantize)"
                backup_blocks.extend(proj.backup_track_lines(tr, lbl))
            playable_items = [it for it in tr.items if it.playable]
            rpp_edits.extend(proj.track_item_replacement_edits(tr, new_item_lines, only_items=playable_items))

    if apply_changes and rpp_edits:
        if backup_blocks:
            last_close = len(proj.lines) - 1
            while last_close >= 0 and proj.lines[last_close].strip() != ">":
                last_close -= 1
            rpp_edits.append((last_close, last_close, backup_blocks))

        out_rpp = args.out or proj.path
        if out_rpp == proj.path:
            bak_file = proj.path + ".pre-quantize.bak"
            if not os.path.exists(bak_file):
                proj.save(bak_file, proj.lines)
                print(f"\nBackup de archivo guardado en: {bak_file}")
        new_lines = proj.apply(rpp_edits)
        proj.save(out_rpp, new_lines)
        print(f"Proyecto cuantizado guardado en: {out_rpp}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)




def cmd_bass_surgical(args):
    """CLI directo para cuantizacion adaptativa 1/8 + solo rojos (DurationTier global con escudo de ataque)
    + auditoria/correccion armonica calibrada a A4 real protegiendo lineas cromaticas."""
    sr = 24000
    xb = dsp.decode(args.bass_wav, sr)
    xd = dsp.decode(args.drums_wav, sr) if args.drums_wav else None
    t0 = float(args.t0)

    ons_b = dsp.detect_bass_onsets(xb, sr, t0)
    pats_b = np.array([o["time"] for o in ons_b], dtype=np.float64)

    drums_s = None
    if xd is not None:
        ons_d = dsp.detect_drum_transients(xd, sr, t0)
        drums_s = np.array([o["time"] for o in ons_d], dtype=np.float64)

    anchor = float(args.anchor)
    if drums_s is not None and len(drums_s) > 4:
        sub16 = (60.0 / float(args.bpm)) / 4.0
        anchor = anchor + float(np.median(((drums_s - anchor + sub16 / 2.0) % sub16) - sub16 / 2.0))

    pocket_arg = "auto" if str(args.pocket_ms).lower() == "auto" else float(args.pocket_ms)
    plan = gh.compute_adaptive_groove_plan(
        pats_b, bpm=float(args.bpm), anchor_s=anchor, drums_s=drums_s,
        red_thresh_ms=float(args.red_thresh_ms), max_shift_ms=float(args.max_shift_ms),
        strength=float(args.strength), pocket_bias_ms=pocket_arg,
    )
    xb_q, q_info = gh.quantize_bass_global_duration_tier(xb, sr, plan, t_wav_start=t0)

    harm_rep = None
    if args.chords:
        chords = gh.expand_chord_progression(args.chords, bpm=float(args.bpm), bar1_start=float(args.anchor))
        ons_q = np.array([o["time"] for o in dsp.detect_bass_onsets(xb_q, sr, t0)], dtype=np.float64)
        harm_rep = gh.audit_bass_harmony(xb_q, sr, ons_q, chords, t_wav_start=t0)
        if args.fix_harmony and harm_rep["pifies_m2"]:
            try:
                xb_q = gh.fix_bass_pifies_praat(
                    xb_q, sr, harm_rep["pifies_m2"], t_wav_start=t0,
                    a4_hz=harm_rep["a4_calibration"]["a4_hz"],
                )
                harm_rep["harmony_patched"] = True
            except Exception as exc:
                harm_rep["harmony_patched"] = False
                harm_rep["harmony_patch_error"] = str(exc)

    if args.out_wav:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_wav)), exist_ok=True)
        pcm = (np.clip(xb_q, -0.999, 0.999) * 32767.0).astype(np.int16)
        with wave.open(args.out_wav, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(pcm.tobytes())

    print(json.dumps({
        "bpm": float(args.bpm),
        "anchor_s": round(anchor, 4),
        "pocket_bias_ms": plan["pocket_bias_ms"],
        "notes_total": len(pats_b),
        "n_1_8": plan["n_1_8"],
        "n_1_16_fills": plan["n_1_16"],
        "red_candidates": plan["n_red_candidates"],
        "quantize_backend": q_info["backend"],
        "red_moved": q_info["moved"],
        "harmony_audit": harm_rep,
        "out_wav": args.out_wav,
    }, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="Cuantizador musical de bajo y guitarras para REAPER (.RPP)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Listar pistas, mapa de tempo e items del proyecto .RPP")
    p_ins.add_argument("rpp", help="Ruta al archivo .RPP")

    for name, help_txt in [
        ("analyze", "Analizar transientes y desfases ritmicos sin modificar el .RPP"),
        ("quantize", "Poner a tempo bajo/guitarras de forma no destructiva en el .RPP"),
    ]:
        p = sub.add_parser(name, help=help_txt)
        p.add_argument("rpp", help="Ruta al archivo .RPP")
        p.add_argument("--tracks", required=True, nargs="+", help="Indices (1-based) o nombres de pistas (BASS DI, GTR L/R)")
        p.add_argument("--ref-drums", nargs="+", default=None, help="Pistas de bateria de referencia (ej. Kick Snare)")
        p.add_argument("--grid", choices=list(dsp.GRID_SUBDIVS.keys()), default="1/16", help="Subdivision del grid (default 1/16)")
        p.add_argument("--instrument", choices=["auto", "bass", "guitar"], default="auto", help="Perfil de deteccion (default auto)")
        p.add_argument("--method", choices=["slip", "stretch"], default="slip", help="slip (corte limpio sin artefactos) o stretch (REAPER SM)")
        p.add_argument("--mode", choices=list(PRESETS.keys()), default="pocket", help="pocket (organico 78%), tight (94%), loose (58%)")
        p.add_argument("--link-stereo", action="store_true", help="Aplica exactamente los mismos cortes/shifts a un par estereo L/R")
        p.add_argument("--region", nargs=2, type=float, default=None, help="Rango opcional: T_START T_END (s)")
        p.add_argument("--strength", type=float, default=None, help="Fuerza de cuantizacion 0.0-1.0")
        p.add_argument("--deadzone-ms", type=float, default=None, help="Margen natural sin editar (ms)")
        p.add_argument("--max-shift-ms", type=float, default=None, help="Desplazamiento maximo permitido (ms)")
        p.add_argument("--pocket-ms", type=float, default=None, help="Offset intencional de pocket (+ms atrasado / -ms adelantado)")
        p.add_argument("--humanize-ms", type=float, default=None, help="Micro-margen humano conservado (ms)")
        p.add_argument("--swing", type=float, default=0.0, help="Cantidad de swing 0.0-0.33 en subdivisiones pares")
        p.add_argument("--xfade-ms", type=float, default=None, help="Crossfade equal-power en modo slip (ms)")
        p.add_argument("--no-backup-track", action="store_true", help="No crear pista de respaldo muteada")
        p.add_argument("--out", default=None, help="Ruta de salida .RPP (por defecto sobreescribe con .bak)")
        p.add_argument("--plot", default=None, help="Ruta PNG para grafico diagnostico antes/despues")
        p.add_argument("--preview-wav", default=None, help="Ruta WAV estereo seco (ref+instrumento) para verificacion")
        p.add_argument("--json-out", default=None, help="Guardar resumen de metricas en JSON")

    p_bs = sub.add_parser("bass-surgical", help="Cuantizacion adaptativa 1/8 solo rojos (DurationTier global) + auditoria armonica A4")
    p_bs.add_argument("bass_wav", help="WAV de bajo DI crudo")
    p_bs.add_argument("--drums-wav", default=None, help="WAV de bateria de referencia")
    p_bs.add_argument("--bpm", type=float, required=True)
    p_bs.add_argument("--anchor", type=float, required=True, help="Inicio del compas 1 en segundos (ej. 548.31)")
    p_bs.add_argument("--t0", type=float, default=0.0, help="Timestamp de inicio del WAV en el proyecto")
    p_bs.add_argument("--red-thresh-ms", type=float, default=32.0)
    p_bs.add_argument("--max-shift-ms", type=float, default=75.0)
    p_bs.add_argument("--strength", type=float, default=0.85)
    p_bs.add_argument("--pocket-ms", default="auto", help="auto (preserva feel natural +-8ms) o numero en ms")
    p_bs.add_argument("--chords", default=None, help="Progresion ej. 'G(2) Dm(2) F#(1) N/C(1)'")
    p_bs.add_argument("--fix-harmony", action="store_true", help="Parchear pifies m2 detectados calibrados a A4 real")
    p_bs.add_argument("--out-wav", default=None, help="WAV de salida procesado")

    args = ap.parse_args()
    if args.cmd == "inspect":
        cmd_inspect(args)
    elif args.cmd == "analyze":
        run_quantizer(args, apply_changes=False)
    elif args.cmd == "quantize":
        run_quantizer(args, apply_changes=True)
    elif args.cmd == "bass-surgical":
        cmd_bass_surgical(args)


if __name__ == "__main__":
    main()
