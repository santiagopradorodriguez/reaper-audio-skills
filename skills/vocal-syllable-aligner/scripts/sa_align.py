#!/usr/bin/env python3
"""Motor CLI de alineacion vocal humana silaba a silaba para REAPER (.RPP).

Principios de ingeniero de mezcla:
1. Render seco (sin FX) de los items crudos de la pista guia y las pistas a alinear.
2. Deteccion de silabas, valles acusticos reales (energia total+vocalica+HF+voicing),
   respiraciones humanas, ataques consonanticos y colas fricativas ('s/ch/f').
3. Emparejamiento DP espectral+temporal y refinamiento a 1 ms sobre envolvente fina.
4. Edicion quirurgica y humana:
   - Umbral de tolerancia natural (deadband, default 15 ms): si ya esta a tiempo, NO corta.
   - Agrupamiento de bloques contiguos y proteccion de uniones legato.
   - Preservacion total del audio original (respiraciones, ataques consonanticos y frases
     no emparejadas nunca se borran).
   - Cortes en valles reales + cruces por cero de baja pendiente + crossfades equal-power
     suaves (14-22 ms, curva S en REAPER).
   - Poda selectiva de sibilancias finales solo cuando sobresalen respecto a la guia.
   - Backup automatico (.pre-syllable-align.bak) y pista muteada de respaldo.
"""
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

import sa_audio as aud
import sa_rpp as rpp_mod

DEFAULT_CFG = {
    "sr": 24000,
    "hop_ms": 10.0,
    "win_ms": 30.0,
    "n_mels": 24,
    "fmin_hz": 80.0,
    "fmax_hz": 7500.0,
    "hf_cut_hz": 4500.0,
    "voicing_fmin_hz": 75.0,
    "voicing_fmax_hz": 500.0,
    "fine_step_ms": 1.0,
    "fine_win_ms": 6.0,
    "smooth_ms": 25.0,
    "voc_smooth_ms": 35.0,
    "voicing_smooth_ms": 30.0,
    "floor_percentile": 15.0,
    "floor_margin_db": 14.0,
    "dyn_range_db": 34.0,
    "close_ms": 95.0,
    "open_ms": 40.0,
    "phrase_gap_ms": 280.0,
    "dip_db": 3.2,
    "min_syl_ms": 100.0,
    "voicing_min": 0.30,
    "nucleus_margin_db": 3.0,
    "vowel_onset_db": 10.0,
    "vowel_end_db": 12.0,
    "onset_rise_db": 8.0,
    "fric_min_ms": 35.0,
    "fric_hf_ratio_db": 3.2,
    "feat_ms": 80.0,
    "legato_dip_db": 5.5,
    "legato_voicing_min": 0.52,
    "legato_max_diff_ms": 28.0,
    "max_cons_lead_ms": 90.0,
    "cons_guard_ms": 20.0,
    "breath_floor_db": 5.5,
    "breath_ceiling_margin_db": 6.0,
    "breath_max_voicing": 0.32,
    "breath_min_ms": 60.0,
    "breath_max_ms": 550.0,
    "breath_attach_ms": 260.0,
    "max_shift_ms": 110.0,
    "fine_search_ms": 50.0,
    "min_shift_ms": 18.0,
    "merge_diff_ms": 16.0,
    "zero_cross_ms": 7.0,
    "fade_in_ms": 10.0,
    "fade_out_ms": 14.0,
    "xfade_ms": 16.0,
    "sibilance_fade_ms": 26.0,
    "min_rate": 0.94,
    "max_rate": 1.06,
    "use_gentle_rate": False,
    # Validacion de sentido ritmico (contra bateria o grid .RPP)
    "rhythm_guard_ms": 18.0,
    "rhythm_weight": 0.45,
    "guide_offgrid_warn_ms": 35.0,
}

PRESETS = {
    "tight": {
        "max_shift_ms": 100.0,
        "min_shift_ms": 10.0,
        "merge_diff_ms": 12.0,
        "humanize_ms": 0.0,
        "xfade_ms": 14.0,
        "trim_sibilance": True,
        "use_gentle_rate": True,
    },
    "natural": {
        "max_shift_ms": 110.0,
        "min_shift_ms": 18.0,
        "merge_diff_ms": 16.0,
        "humanize_ms": 5.0,
        "xfade_ms": 16.0,
        "trim_sibilance": True,
        "use_gentle_rate": False,
    },
    "choir": {
        "max_shift_ms": 130.0,
        "min_shift_ms": 20.0,
        "merge_diff_ms": 18.0,
        "humanize_ms": 10.0,
        "xfade_ms": 18.0,
        "trim_sibilance": True,
        "use_gentle_rate": False,
    },
}


def track_to_clips(tr: rpp_mod.Track) -> list[aud.Clip]:
    return [
        aud.Clip(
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


def cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - a.mean()
    b0 = b - b.mean()
    na = np.linalg.norm(a0) + 1e-9
    nb = np.linalg.norm(b0) + 1e-9
    return float(1.0 - np.dot(a0, b0) / (na * nb))


def match_syllables(g_syls: list[dict], d_syls: list[dict], cfg: dict) -> list[tuple[dict, dict]]:
    n, m = len(g_syls), len(d_syls)
    if n == 0 or m == 0:
        return []
    max_dt = cfg["max_shift_ms"] / 1000.0
    gap_pen = 0.85

    dp = np.full((n + 1, m + 1), 1e9, dtype=np.float64)
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        dp[i, 0] = i * gap_pen
        ptr[i, 0] = 1
    for j in range(1, m + 1):
        dp[0, j] = j * gap_pen
        ptr[0, j] = 2

    for i in range(1, n + 1):
        gs = g_syls[i - 1]
        for j in range(1, m + 1):
            ds = d_syls[j - 1]
            dt = abs(gs["vowel_onset"] - ds["vowel_onset"])
            if dt <= max_dt:
                spec_c = cosine_dist(gs["feat"], ds["feat"])
                time_c = (dt / max_dt) * 0.9
                dur_g = max(0.04, gs["vowel_end"] - gs["vowel_onset"])
                dur_d = max(0.04, ds["vowel_end"] - ds["vowel_onset"])
                dur_c = abs(np.log(dur_d / dur_g)) * 0.25
                match_c = dp[i - 1, j - 1] + spec_c * 0.65 + time_c + dur_c
            else:
                match_c = 1e9
            del_c = dp[i - 1, j] + gap_pen
            ins_c = dp[i, j - 1] + gap_pen

            if match_c <= del_c and match_c <= ins_c:
                dp[i, j] = match_c
                ptr[i, j] = 0
            elif del_c <= ins_c:
                dp[i, j] = del_c
                ptr[i, j] = 1
            else:
                dp[i, j] = ins_c
                ptr[i, j] = 2

    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        p = ptr[i, j]
        if p == 0:
            gs, ds = g_syls[i - 1], d_syls[j - 1]
            if abs(gs["vowel_onset"] - ds["vowel_onset"]) <= max_dt:
                pairs.append((gs, ds))
            i -= 1
            j -= 1
        elif p == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def refine_shift_fine(g_fine: aud.FineEnv, d_fine: aud.FineEnv, gs: dict, ds: dict, cfg: dict) -> float:
    coarse = gs["vowel_onset"] - ds["vowel_onset"]
    w_pre = 0.045
    w_post = 0.085
    search = cfg["fine_search_ms"] / 1000.0

    tg0 = gs["vowel_onset"] - w_pre
    tg1 = gs["vowel_onset"] + w_post
    td0 = ds["vowel_onset"] - w_pre - search
    td1 = ds["vowel_onset"] + w_post + search

    eg = g_fine.window("voc", tg0, tg1)
    ed = d_fine.window("voc", td0, td1)
    if len(eg) < 20 or len(ed) < len(eg) + 4:
        eg = g_fine.window("full", tg0, tg1)
        ed = d_fine.window("full", td0, td1)
    if len(eg) < 20 or len(ed) < len(eg) + 4:
        return coarse

    dg = np.maximum(0.0, np.diff(eg, prepend=eg[0]))
    dd = np.maximum(0.0, np.diff(ed, prepend=ed[0]))
    sg = 0.62 * ((dg - dg.mean()) / (dg.std() + 1e-9)) + 0.38 * ((eg - eg.mean()) / (eg.std() + 1e-9))
    sd = 0.62 * ((dd - dd.mean()) / (dd.std() + 1e-9)) + 0.38 * ((ed - ed.mean()) / (ed.std() + 1e-9))

    corr = np.correlate(sd, sg, mode="valid")
    if len(corr) == 0:
        return coarse
    best_k = int(np.argmax(corr))
    peak_val = float(corr[best_k]) / float(len(sg))
    if peak_val < 0.15:
        return coarse
    refined = tg0 - (td0 + best_k * d_fine.step)
    if abs(refined - coarse) > search:
        return coarse
    return float(refined)


@dataclass
class SegmentEdit:
    orig_item: rpp_mod.Item
    src_start: float
    src_end: float
    new_pos: float
    new_len: float
    shift_ms: float
    rate: float
    fade_in: float
    fade_out: float
    sibilance_trimmed: bool = False
    is_preserved: bool = False
    n_syllables: int = 0
    breath_protected: bool = False
    rhythm_guarded: bool = False


def map_timeline_to_item(tr: rpp_mod.Track, t_abs: float) -> rpp_mod.Item | None:
    best = None
    best_dist = 1e9
    for it in tr.items:
        if not it.playable:
            continue
        if it.position <= t_abs <= it.end_time:
            return it
        d = min(abs(t_abs - it.position), abs(t_abs - it.end_time))
        if d < best_dist:
            best_dist = d
            best = it
    return best if best_dist < 0.15 else None


def _apply_deadband_and_humanize(shift_s: float, min_shift_ms: float, humanize_ms: float) -> float:
    ms = abs(shift_s) * 1000.0
    if ms < min_shift_ms:
        return 0.0
    if humanize_ms > 0.0:
        mag_ms = max(0.0, ms - humanize_ms)
        if mag_ms < 2.0:
            return 0.0
        return math.copysign(mag_ms / 1000.0, shift_s)
    return shift_s


def _nearest_grid_delta_ms(t_val: float, rhythm_grid: np.ndarray | None) -> tuple[float, float]:
    """Devuelve (signed_delta_to_nearest_pulse_ms, nearest_pulse_time)."""
    if rhythm_grid is None or len(rhythm_grid) == 0:
        return 0.0, t_val
    gi = int(np.argmin(np.abs(rhythm_grid - t_val)))
    gt = float(rhythm_grid[gi])
    return (gt - t_val) * 1000.0, gt


def plan_human_edits(
    d_tr: rpp_mod.Track,
    g_syls: list[dict],
    d_syls: list[dict],
    pairs: list[tuple[dict, dict]],
    g_fine: aud.FineEnv,
    d_fine: aud.FineEnv,
    cfg: dict,
    preset: dict,
    region: tuple[float, float] | None = None,
    rhythm_grid: np.ndarray | None = None,
) -> tuple[list[SegmentEdit], dict]:
    min_shift_ms = float(cfg.get("min_shift_ms", preset.get("min_shift_ms", 15.0)))
    merge_diff_ms = float(cfg.get("merge_diff_ms", preset.get("merge_diff_ms", 14.0)))
    humanize_ms = float(preset.get("humanize_ms", 0.0))
    legato_max_diff_ms = float(cfg.get("legato_max_diff_ms", 28.0))
    xfade_s = float(cfg.get("xfade_ms", preset.get("xfade_ms", 16.0))) / 1000.0
    max_sh = float(cfg["max_shift_ms"]) / 1000.0

    rhythm_guard_ms = float(cfg.get("rhythm_guard_ms", 24.0))
    rhythm_weight = float(np.clip(cfg.get("rhythm_weight", 0.45), 0.0, 1.0))
    guide_warn_ms = float(cfg.get("guide_offgrid_warn_ms", 35.0))
    has_rgrid = rhythm_grid is not None and len(rhythm_grid) > 0

    syl_plans = []
    rhythm_guarded_cnt = 0
    rhythm_warnings = []
    guide_grid_errs = []
    dub_grid_errs_before = []

    for gs, ds in pairs:
        if region is not None and (ds["end"] < region[0] or ds["start"] > region[1]):
            continue
        mid = 0.5 * (ds["start"] + ds["end"])
        orig_it = map_timeline_to_item(d_tr, mid)
        if orig_it is None:
            continue

        raw_shift = float(np.clip(refine_shift_fine(g_fine, d_fine, gs, ds, cfg), -max_sh, max_sh))
        eff_shift = _apply_deadband_and_humanize(raw_shift, min_shift_ms, humanize_ms)

        rhythm_guarded = False
        if has_rgrid:
            g_pc = 0.5 * (gs["cons_onset"] + gs["vowel_onset"])
            d_pc = 0.5 * (ds["cons_onset"] + ds["vowel_onset"])
            g_err_ms, _ = _nearest_grid_delta_ms(g_pc, rhythm_grid)
            d_err_ms, d_pulse_t = _nearest_grid_delta_ms(d_pc, rhythm_grid)
            a_err_ms, a_pulse_t = _nearest_grid_delta_ms(d_pc + eff_shift, rhythm_grid)
            guide_grid_errs.append(abs(g_err_ms))
            dub_grid_errs_before.append(abs(d_err_ms))

            if abs(g_err_ms) > guide_warn_ms:
                rhythm_warnings.append(
                    f"Guia en {gs['vowel_onset']:.2f}s esta {g_err_ms:+.0f}ms fuera del pulso/grid"
                )

            # Guardia de sentido ritmico: evitar que una guia corrida arrastre un doblaje en tempo fuera del groove!
            if abs(eff_shift) >= 1e-6 and rhythm_weight > 0.01:
                guide_offgrid = abs(g_err_ms) > guide_warn_ms
                worsened = (
                    (abs(a_err_ms) > abs(d_err_ms) + rhythm_guard_ms)
                    or (guide_offgrid and abs(a_err_ms) > abs(d_err_ms) + 4.0)
                    or (abs(d_err_ms) <= 18.0 and abs(a_err_ms) > 30.0)
                )
                if worsened:
                    # Compromiso musical entre guia y pulso ritmico (sin sacar la silaba del groove)
                    target_guide = d_pc + eff_shift
                    target_pulse = d_pulse_t if abs(d_pulse_t - d_pc) <= abs(a_pulse_t - target_guide) else a_pulse_t
                    blended_target = (1.0 - rhythm_weight) * target_guide + rhythm_weight * target_pulse
                    new_sh = blended_target - d_pc
                    # Si el compromiso queda dentro del deadband natural, preservar en tempo original
                    eff_shift = 0.0 if abs(new_sh) * 1000.0 < min_shift_ms else float(new_sh)
                    rhythm_guarded = True
                    rhythm_guarded_cnt += 1

        sib_cut = None
        if preset.get("trim_sibilance", True) and ds["fric_onset"] is not None:
            shifted_end = ds["end"] + eff_shift
            protrudes = shifted_end > (gs["end"] + 0.025)
            if (ds["is_last"] and protrudes) or (gs["fric_onset"] is not None and protrudes):
                cut_t = ds["fric_onset"] + 0.020
                if cut_t < ds["end"] - 0.025 and cut_t > ds["vowel_onset"] + 0.055:
                    sib_cut = cut_t

        syl_plans.append({
            "gs": gs,
            "ds": ds,
            "item": orig_it,
            "raw_shift": raw_shift,
            "eff_shift": eff_shift,
            "sib_cut": sib_cut,
            "rhythm_guarded": rhythm_guarded,
        })

    blocks = []
    legato_merges = 0
    deadband_skips = sum(1 for sp in syl_plans if abs(sp["eff_shift"]) < 1e-6)

    for sp in syl_plans:
        ds = sp["ds"]
        can_merge = False
        if blocks:
            prev_blk = blocks[-1]
            prev_sp = prev_blk["items"][-1]
            prev_ds = prev_sp["ds"]
            same_item = (prev_blk["item"] is sp["item"])
            same_phrase = (prev_ds["phrase"] == ds["phrase"])
            close_time = (ds["start"] - prev_ds["end"]) < 0.20
            no_sib_wall = (prev_sp["sib_cut"] is None)

            if same_item and same_phrase and close_time and no_sib_wall:
                diff_ms = abs(sp["eff_shift"] - prev_blk["shift"]) * 1000.0
                if diff_ms <= merge_diff_ms:
                    can_merge = True
                elif ds.get("legato_left", False) and diff_ms <= legato_max_diff_ms:
                    can_merge = True
                    legato_merges += 1

        if can_merge:
            blk = blocks[-1]
            blk["items"].append(sp)
            sh_list = [x["eff_shift"] for x in blk["items"]]
            if all(abs(v) < 1e-6 for v in sh_list):
                blk["shift"] = 0.0
            else:
                med_sh = float(np.median(sh_list))
                blk["shift"] = 0.0 if abs(med_sh) * 1000.0 < min_shift_ms * 0.85 else med_sh
        else:
            blocks.append({
                "item": sp["item"],
                "items": [sp],
                "shift": sp["eff_shift"],
            })

    breaths_protected = 0
    for blk in blocks:
        first_sp = blk["items"][0]
        last_sp = blk["items"][-1]
        first_ds = first_sp["ds"]
        last_ds = last_sp["ds"]
        it = blk["item"]

        cons_guard = cfg["cons_guard_ms"] / 1000.0
        s_start = min(first_ds["start"], first_ds["cons_onset"] - cons_guard)
        breath_prot = False

        if first_ds.get("breath_start") is not None:
            b_t = max(it.position, first_ds["breath_start"] - 0.015)
            if b_t < s_start:
                s_start = b_t
                breath_prot = True
                breaths_protected += 1

        s_end = last_sp["sib_cut"] if last_sp["sib_cut"] is not None else last_ds["end"]
        if last_sp["sib_cut"] is None and last_ds["is_last"]:
            s_end = min(it.end_time, s_end + 0.035)

        blk["src_start"] = max(it.position, s_start)
        blk["src_end"] = min(it.end_time, max(s_end, blk["src_start"] + 0.045))
        blk["sib_trimmed"] = last_sp["sib_cut"] is not None
        blk["breath_protected"] = breath_prot
        blk["rhythm_guarded"] = any(x.get("rhythm_guarded", False) for x in blk["items"])

        rate = 1.0
        if preset.get("use_gentle_rate", False) and len(blk["items"]) <= 2:
            dur_g = sum(max(0.05, x["gs"]["vowel_end"] - x["gs"]["vowel_onset"]) for x in blk["items"])
            dur_d = sum(max(0.05, x["ds"]["vowel_end"] - x["ds"]["vowel_onset"]) for x in blk["items"])
            ratio = dur_d / max(dur_g, 0.05)
            if abs(ratio - 1.0) > 0.07:
                rate = float(np.clip(ratio, cfg["min_rate"], cfg["max_rate"]))
        blk["rate"] = rate

    for idx_b in range(len(blocks) - 1):
        b1, b2 = blocks[idx_b], blocks[idx_b + 1]
        if b1["item"] is not b2["item"] or b1["sib_trimmed"]:
            continue
        last_d1 = b1["items"][-1]["ds"]
        first_d2 = b2["items"][0]["ds"]
        lo = max(b1["src_start"] + 0.035, last_d1["vowel_end"] + 0.012)
        hi = min(b2["src_end"] - 0.035, first_d2["cons_onset"] - 0.015)
        if b2["breath_protected"] and first_d2.get("breath_start") is not None:
            hi = min(hi, first_d2["breath_start"] - 0.010)
        if hi > lo + 0.010:
            cut_t = d_fine.find_lowest_valley(lo, hi)
            b1["src_end"] = cut_t
            b2["src_start"] = cut_t
        elif b1["src_end"] > b2["src_start"]:
            mid_cut = 0.5 * (b1["src_end"] + b2["src_start"])
            b1["src_end"] = mid_cut
            b2["src_start"] = mid_cut

    by_item: dict[int, list[dict]] = {}
    for blk in blocks:
        by_item.setdefault(blk["item"].start, []).append(blk)

    final_edits: list[SegmentEdit] = []
    preserved_segments = 0

    for it in sorted(d_tr.items, key=lambda x: x.position):
        if not it.playable:
            continue
        item_blks = sorted(by_item.get(it.start, []), key=lambda b: b["src_start"])
        needs_edit = any((abs(b["shift"]) >= 1e-6 or abs(b["rate"] - 1.0) > 1e-5 or b["sib_trimmed"]) for b in item_blks)
        if not needs_edit:
            final_edits.append(SegmentEdit(
                orig_item=it,
                src_start=it.position,
                src_end=it.end_time,
                new_pos=it.position,
                new_len=it.length,
                shift_ms=0.0,
                rate=1.0,
                fade_in=it.fadein,
                fade_out=it.fadeout,
                is_preserved=True,
                n_syllables=sum(len(b["items"]) for b in item_blks),
            ))
            preserved_segments += 1
            continue

        raw_spans: list[SegmentEdit] = []
        cursor = it.position

        for blk in item_blks:
            b_start = max(cursor, blk["src_start"])
            b_end = max(b_start + 0.03, min(it.end_time, blk["src_end"]))

            if b_start - cursor >= 0.025:
                raw_spans.append(SegmentEdit(
                    orig_item=it,
                    src_start=cursor,
                    src_end=b_start,
                    new_pos=cursor,
                    new_len=b_start - cursor,
                    shift_ms=0.0,
                    rate=1.0,
                    fade_in=it.fadein if abs(cursor - it.position) < 1e-4 else cfg["fade_in_ms"] / 1000.0,
                    fade_out=cfg["fade_out_ms"] / 1000.0,
                    is_preserved=True,
                ))
                preserved_segments += 1

            shift = blk["shift"]
            rate = blk["rate"]
            fade_out = (cfg["sibilance_fade_ms"] if blk["sib_trimmed"] else cfg["fade_out_ms"]) / 1000.0
            raw_spans.append(SegmentEdit(
                orig_item=it,
                src_start=b_start,
                src_end=b_end,
                new_pos=max(0.0, b_start + shift),
                new_len=max(0.03, (b_end - b_start) / rate),
                shift_ms=shift * 1000.0,
                rate=rate,
                fade_in=it.fadein if abs(b_start - it.position) < 1e-4 else cfg["fade_in_ms"] / 1000.0,
                fade_out=fade_out,
                sibilance_trimmed=blk["sib_trimmed"],
                is_preserved=(abs(shift) < 1e-6 and abs(rate - 1.0) < 1e-5 and not blk["sib_trimmed"]),
                n_syllables=len(blk["items"]),
                breath_protected=blk["breath_protected"],
                rhythm_guarded=blk["rhythm_guarded"],
            ))
            cursor = blk["items"][-1]["ds"]["end"] if blk["sib_trimmed"] else b_end

        if it.end_time - cursor >= 0.025:
            raw_spans.append(SegmentEdit(
                orig_item=it,
                src_start=cursor,
                src_end=it.end_time,
                new_pos=cursor,
                new_len=it.end_time - cursor,
                shift_ms=0.0,
                rate=1.0,
                fade_in=cfg["fade_in_ms"] / 1000.0,
                fade_out=it.fadeout,
                is_preserved=True,
            ))
            preserved_segments += 1

        merged_spans: list[SegmentEdit] = []
        for sp in raw_spans:
            if merged_spans:
                prev = merged_spans[-1]
                both_zero = (abs(prev.shift_ms) < 1e-3 and abs(sp.shift_ms) < 1e-3)
                same_shift = abs(prev.shift_ms - sp.shift_ms) < 0.5
                unit_rates = (abs(prev.rate - 1.0) < 1e-5 and abs(sp.rate - 1.0) < 1e-5)
                contiguous = abs(prev.src_end - sp.src_start) < 0.004
                if (both_zero or same_shift) and unit_rates and contiguous and (not prev.sibilance_trimmed):
                    prev.src_end = sp.src_end
                    prev.new_len = prev.src_end - prev.src_start
                    prev.fade_out = sp.fade_out
                    prev.sibilance_trimmed = sp.sibilance_trimmed
                    prev.is_preserved = prev.is_preserved and sp.is_preserved
                    prev.n_syllables += sp.n_syllables
                    prev.breath_protected = prev.breath_protected or sp.breath_protected
                    prev.rhythm_guarded = prev.rhythm_guarded or sp.rhythm_guarded
                    continue
            merged_spans.append(sp)

        final_edits.extend(merged_spans)

    final_edits.sort(key=lambda e: e.new_pos)
    for k in range(len(final_edits) - 1):
        cur = final_edits[k]
        nxt = final_edits[k + 1]
        cur_end = cur.new_pos + cur.new_len
        overlap = cur_end - nxt.new_pos
        if overlap > xfade_s:
            target_end = nxt.new_pos + xfade_s
            if target_end > cur.new_pos + 0.030:
                cur.new_len = target_end - cur.new_pos
                cur.fade_out = max(cur.fade_out, xfade_s)
                nxt.fade_in = max(nxt.fade_in, xfade_s)
        elif -0.045 < overlap <= xfade_s:
            if not cur.sibilance_trimmed:
                gap = max(0.0, -overlap)
                cur.new_len += gap + xfade_s
                cur.fade_out = max(cur.fade_out, xfade_s)
                nxt.fade_in = max(nxt.fade_in, xfade_s)

    stats = {
        "raw_matched_syllables": len(syl_plans),
        "merged_blocks": len(blocks),
        "final_items": len(final_edits),
        "deadband_skipped": deadband_skips,
        "legato_merges": legato_merges,
        "breaths_protected": breaths_protected,
        "preserved_segments": preserved_segments,
        "cuts_avoided": max(0, len(syl_plans) - len([e for e in final_edits if not e.is_preserved])),
        "rhythm_guarded": rhythm_guarded_cnt,
        "guide_grid_median_ms": round(float(np.median(guide_grid_errs)), 2) if guide_grid_errs else 0.0,
        "dub_grid_before_ms": round(float(np.median(dub_grid_errs_before)), 2) if dub_grid_errs_before else 0.0,
        "rhythm_warnings": rhythm_warnings[:12],
    }
    return final_edits, stats


def build_clips_from_edits(edits: list[SegmentEdit], cfg: dict) -> list[tuple[SegmentEdit, aud.Clip]]:
    zc_s = cfg["zero_cross_ms"] / 1000.0
    sr = cfg["sr"]
    result = []
    for ed in edits:
        orig_it = ed.orig_item
        if not orig_it.file:
            continue
        rel_start = max(0.0, ed.src_start - orig_it.position)
        src_soffs = orig_it.soffs + rel_start * orig_it.rate
        is_orig_edge = abs(ed.src_start - orig_it.position) < 1e-4
        if is_orig_edge:
            snapped_soffs = src_soffs
        else:
            snapped_soffs = aud.snap_zero_crossing(orig_it.file, src_soffs, sr, zc_s)
        delta_snap = (snapped_soffs - src_soffs) / orig_it.rate
        pos = max(0.0, ed.new_pos + delta_snap)
        length = max(0.025, ed.new_len - delta_snap)
        eff_rate = orig_it.rate * ed.rate
        clip = aud.Clip(
            position=pos,
            length=length,
            file=orig_it.file,
            soffs=max(0.0, snapped_soffs),
            rate=eff_rate,
            fadein=min(ed.fade_in, length * 0.45),
            fadeout=min(ed.fade_out, length * 0.45),
        )
        result.append((ed, clip))
    return result


def build_track_items(proj: rpp_mod.Project, edits: list[SegmentEdit], cfg: dict) -> list[str]:
    out_lines = []
    for ed, clip in build_clips_from_edits(edits, cfg):
        out_lines.extend(
            proj.item_lines(
                ed.orig_item,
                position=clip.position,
                length=clip.length,
                soffs=clip.soffs,
                rate=clip.rate,
                fadein=clip.fadein,
                fadeout=clip.fadeout,
                fade_shape=2,
            )
        )
    return out_lines


def trim_edits_to_guide_phrases(
    edits: list[SegmentEdit],
    guide_phrases: list[tuple[float, float]],
    region: tuple[float, float] | None = None,
    pre_pad_s: float = 0.045,
    post_pad_s: float = 0.060,
    min_seg_s: float = 0.055,
) -> tuple[list[SegmentEdit], int]:
    """Recorta silencios entre frases y sincroniza los cortes finales de coros contra la guia."""
    if not guide_phrases:
        return edits, 0
    # Unir ventanas de frases de guia cercanas (< 140 ms)
    wins = []
    for pa, pb in sorted(guide_phrases):
        wa, wb = pa - pre_pad_s, pb + post_pad_s
        if wins and wa <= wins[-1][1] + 0.140:
            wins[-1] = (wins[-1][0], max(wins[-1][1], wb))
        else:
            wins.append((wa, wb))

    out: list[SegmentEdit] = []
    trimmed_cnt = 0
    for ed in edits:
        ea, eb = ed.new_pos, ed.new_pos + ed.new_len
        # No tocar fuera de region si region esta definida
        if region is not None and (eb <= region[0] or ea >= region[1]):
            out.append(ed)
            continue
        # Intersectar [ea, eb] con las ventanas activas de la guia
        inter = []
        for wa, wb in wins:
            ia = max(ea, wa)
            ib = min(eb, wb)
            if ib - ia >= min_seg_s:
                inter.append((ia, ib))
        if not inter:
            trimmed_cnt += 1
            continue
        for ia, ib in inter:
            dt_l = ia - ea
            dt_r = eb - ib
            if dt_l > 0.004 or dt_r > 0.004:
                trimmed_cnt += 1
            new_src_s = ed.src_start + dt_l * ed.rate
            new_src_e = ed.src_end - dt_r * ed.rate
            if new_src_e <= new_src_s + 0.02:
                continue
            out.append(
                SegmentEdit(
                    orig_item=ed.orig_item,
                    src_start=new_src_s,
                    src_end=new_src_e,
                    new_pos=ia,
                    new_len=ib - ia,
                    shift_ms=ed.shift_ms,
                    rate=ed.rate,
                    fade_in=max(ed.fade_in, 0.018) if dt_l > 0.004 else ed.fade_in,
                    fade_out=max(ed.fade_out, 0.032) if dt_r > 0.004 else ed.fade_out,
                    sibilance_trimmed=ed.sibilance_trimmed,
                    is_preserved=ed.is_preserved,
                    n_syllables=ed.n_syllables,
                    breath_protected=ed.breath_protected,
                    rhythm_guarded=ed.rhythm_guarded,
                )
            )
    return out, trimmed_cnt


def write_wav16(path: str, data: np.ndarray, sr: int):
    x = np.clip(data, -0.999, 0.999)
    pcm = (x * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1 if pcm.ndim == 1 else pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def save_diagnostic_plot(
    out_png: str,
    t0: float,
    g_x: np.ndarray,
    d_x_before: np.ndarray,
    d_x_after: np.ndarray,
    sr: int,
    g_syls: list[dict],
    d_syls: list[dict],
    edits: list[SegmentEdit],
    breaths: list[tuple[float, float]] | None = None,
    rhythm_grid: np.ndarray | None = None,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = t0 + np.arange(len(g_x)) / sr
    fig, axes = plt.subplots(3, 1, figsize=(14, 7.8), sharex=True, dpi=130)

    axes[0].plot(t, g_x, color="#1f77b4", lw=0.6, alpha=0.85, label="Guia (Lead)")
    for s in g_syls:
        axes[0].axvline(s["vowel_onset"], color="#d62728", ls="--", lw=0.75, alpha=0.65)
    axes[0].set_title("Voz Guia - ataques vocalicos detectados")
    axes[0].legend(loc="upper right")

    axes[1].plot(t, d_x_before, color="#ff7f0e", lw=0.6, alpha=0.85, label="Doblaje ANTES")
    for ba, bb in (breaths or []):
        axes[1].axvspan(ba, bb, color="#17becf", alpha=0.18)
    for s in g_syls:
        axes[1].axvline(s["vowel_onset"], color="#d62728", ls="--", lw=0.65, alpha=0.4)
    for s in d_syls:
        axes[1].axvline(s["vowel_onset"], color="#2ca02c", ls=":", lw=0.85, alpha=0.75)
    axes[1].set_title("Doblaje ANTES (cian=respiraciones protegidas, verde=ataque dub, rojo=guia)")
    axes[1].legend(loc="upper right")

    axes[2].plot(t, g_x, color="#1f77b4", lw=0.5, alpha=0.55, label="Guia")
    axes[2].plot(t, d_x_after, color="#2ca02c", lw=0.6, alpha=0.75, label="Doblaje DESPUES")
    for ed in edits:
        if not ed.is_preserved:
            axes[2].axvline(ed.new_pos, color="#9467bd", ls="-", lw=0.75, alpha=0.6)
    axes[2].set_title("Guia + Doblaje DESPUES (morado=cortes reales en valles con crossfade)")
    axes[2].set_xlabel("Tiempo en proyecto (s)")
    axes[2].legend(loc="upper right")

    if rhythm_grid is not None and len(rhythm_grid) > 0:
        t_min_p, t_max_p = float(t[0]), float(t[-1])
        for gt in rhythm_grid:
            if t_min_p <= gt <= t_max_p:
                axes[2].axvline(gt, color="#7f7f7f", ls=":", lw=0.45, alpha=0.35)
    for ax in axes:
        ax.set_ylim(-1.0, 1.0)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def cmd_inspect(args):
    proj = rpp_mod.Project(args.rpp)
    print(f"Proyecto: {proj.path} ({len(proj.tracks)} pistas | {proj.bpm:.2f} BPM {proj.ts_num}/{proj.ts_den})")
    for tr in proj.tracks:
        play = [it for it in tr.items if it.playable]
        span = f"{min(i.position for i in play):.2f}s .. {max(i.end_time for i in play):.2f}s" if play else "vacia"
        print(f"  T{tr.index:02d} | {tr.name!r:24} | {tr.isbus:8} | {tr.mutesolo:15} | items={len(play):2d} ({span})")



def audit_post_align_envelope_outliers(
    g_x: np.ndarray,
    d_x_after: np.ndarray,
    sr: int,
    t0: float,
    g_syls: list[dict],
    outlier_thresh_ms: float = 25.0,
    max_lag_ms: float = 150.0,
) -> dict:
    """Auditoria post-alineacion independiente por correlacion de envolvente vocal (200-4500 Hz, +-150ms)."""
    from scipy import signal as _sig

    sos = _sig.butter(4, [200.0 / (0.5 * sr), min(0.95, 4500.0 / (0.5 * sr))], btype="bandpass", output="sos")
    gf = _sig.sosfiltfilt(sos, g_x.astype(np.float64))
    df = _sig.sosfiltfilt(sos, d_x_after.astype(np.float64))
    hop = max(1, int(round(0.005 * sr)))
    nfr = min(len(gf), len(df)) // hop
    ge = np.sqrt(np.mean(gf[:nfr * hop].reshape(nfr, hop) ** 2, axis=1))
    de = np.sqrt(np.mean(df[:nfr * hop].reshape(nfr, hop) ** 2, axis=1))

    max_l = max(1, int(round(max_lag_ms / 5.0)))
    lags, outliers = [], []
    for s in g_syls:
        s0 = float(s.get("cons_onset", s.get("start", t0)))
        s1 = float(s.get("vowel_end", s.get("end", s0 + 0.15)))
        i0 = max(0, int(round((s0 - 0.08 - t0) / 0.005)))
        i1 = min(nfr, int(round((s1 + 0.08 - t0) / 0.005)))
        if i1 - i0 < 16:
            continue
        a, b = ge[i0:i1], de[i0:i1]
        if float(np.max(a)) < 0.015 or float(np.max(b)) < 0.015:
            continue
        a = a - np.mean(a)
        b = b - np.mean(b)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom < 1e-6:
            continue
        ml = min(max_l, len(a) // 2)
        best_c, best_l = -1.0, 0
        for lg in range(-ml, ml + 1):
            c = float(np.dot(a[:len(a) - lg], b[lg:]) if lg >= 0 else np.dot(a[-lg:], b[:len(b) + lg])) / denom
            if c > best_c:
                best_c, best_l = c, lg
        if best_c > 0.55:
            lms = best_l * 5.0
            lags.append(lms)
            if abs(lms) >= outlier_thresh_ms:
                outliers.append({"t_sec": round(s0, 3), "lag_ms": round(lms, 1), "corr": round(best_c, 2)})

    arr = np.asarray(lags, dtype=np.float64)
    return {
        "evaluated_syllables": int(len(arr)),
        "median_abs_ms": round(float(np.median(np.abs(arr))), 1) if len(arr) else 0.0,
        "p90_abs_ms": round(float(np.percentile(np.abs(arr), 90)), 1) if len(arr) else 0.0,
        "outliers_ge_25ms_count": len(outliers),
        "outliers_ge_25ms": outliers[:15],
    }


def run_alignment(args, apply_changes: bool):
    cfg = dict(DEFAULT_CFG)
    preset = dict(PRESETS[args.mode])
    cfg["min_shift_ms"] = preset["min_shift_ms"]
    cfg["merge_diff_ms"] = preset["merge_diff_ms"]
    cfg["xfade_ms"] = preset["xfade_ms"]
    if args.max_shift_ms is not None:
        cfg["max_shift_ms"] = args.max_shift_ms
    if getattr(args, "rescue_outliers", False):
        cfg["max_shift_ms"] = max(float(cfg["max_shift_ms"]), 155.0)
        cfg["fine_search_ms"] = max(float(cfg.get("fine_search_ms", 50.0)), 75.0)
    if args.min_shift_ms is not None:
        cfg["min_shift_ms"] = args.min_shift_ms
    if args.merge_diff_ms is not None:
        cfg["merge_diff_ms"] = args.merge_diff_ms
    if args.xfade_ms is not None:
        cfg["xfade_ms"] = args.xfade_ms
    if args.no_sibilance_trim:
        preset["trim_sibilance"] = False
    if args.rhythm_weight is not None:
        cfg["rhythm_weight"] = float(np.clip(args.rhythm_weight, 0.0, 1.0))
    if args.rhythm_guard_ms is not None:
        cfg["rhythm_guard_ms"] = float(args.rhythm_guard_ms)

    proj = rpp_mod.Project(args.rpp)
    g_tr = proj.find_track(args.guide)
    d_tracks = [proj.find_track(d) for d in args.dubs]
    drum_tracks = [proj.find_track(d) for d in args.ref_drums] if args.ref_drums else []

    for tr in [g_tr] + d_tracks + drum_tracks:
        probs = proj.check_sources(tr)
        if probs:
            print(f"ADVERTENCIA en T{tr.index} ({tr.name}): " + "; ".join(probs), file=sys.stderr)

    t0, t1 = track_span([g_tr] + d_tracks, region=args.region)
    sr = cfg["sr"]

    # Construir referencia ritmica (bateria real o mapa de tempo del .RPP)
    rhythm_grid = None
    rhythm_info = {"mode": "disabled", "anchors": 0}
    if not args.no_rhythm_guard:
        subdiv = aud.GRID_SUBDIVS[args.grid]
        rpp_grid = proj.beat_times(t0, t1, subdiv=subdiv)
        drum_hits = None
        if drum_tracks:
            dr_clips = []
            for dtr in drum_tracks:
                dr_clips.extend(track_to_clips(dtr))
            dr_x = aud.render(dr_clips, sr, t0, t1)
            drum_hits = aud.detect_drum_pulse(dr_x, sr, t0)
        rhythm_grid, rhythm_info = aud.build_rhythm_grid(rpp_grid, drum_hits=drum_hits)
        print(
            f"Referencia ritmica: modo={rhythm_info['mode']} | subdiv={args.grid} ({proj.bpm:.2f} BPM) | "
            f"puntos={len(rhythm_grid)} | anclas bateria={rhythm_info['anchors']}"
        )

    g_clips = track_to_clips(g_tr)
    g_x = aud.render(g_clips, sr, t0, t1)
    g_A = aud.Analysis(g_x, sr, t0, cfg)
    g_fine = aud.FineEnv(g_x, sr, t0, cfg)
    g_syls, g_info = aud.detect_syllables(g_A, cfg)

    print(
        f"Guia T{g_tr.index} ({g_tr.name or 'sin nombre'}): "
        f"{len(g_syls)} silabas en {len(g_info['phrases'])} frases | "
        f"respiraciones={len(g_info['breaths'])} ({t0:.2f}s..{t1:.2f}s)"
    )

    rpp_edits = []
    backup_blocks = []
    summary = {"guide_track": g_tr.index, "guide_syllables": len(g_syls), "dubs": []}

    for d_tr in d_tracks:
        d_clips = track_to_clips(d_tr)
        d_x = aud.render(d_clips, sr, t0, t1)
        d_A = aud.Analysis(d_x, sr, t0, cfg)
        d_fine = aud.FineEnv(d_x, sr, t0, cfg)
        d_syls, d_info = aud.detect_syllables(d_A, cfg)

        pairs = match_syllables(g_syls, d_syls, cfg)
        edits, stats = plan_human_edits(
            d_tr, g_syls, d_syls, pairs, g_fine, d_fine, cfg, preset, region=args.region, rhythm_grid=rhythm_grid
        )
        sil_trimmed = 0
        if getattr(args, "clean_silences", False):
            edits, sil_trimmed = trim_edits_to_guide_phrases(edits, g_info["phrases"], region=args.region)
            if sil_trimmed:
                print(f"  [CLEAN SILENCES] {sil_trimmed} silencio(s)/cola(s) limpiados y sincronizados al final de frases de la guia")

        shifts_before = [abs(gs["vowel_onset"] - ds["vowel_onset"]) * 1000.0 for gs, ds in pairs]
        med_before = float(np.median(shifts_before)) if shifts_before else 0.0
        max_before = float(np.max(shifts_before)) if shifts_before else 0.0
        n_sib = sum(1 for e in edits if e.sibilance_trimmed)
        n_moved = sum(1 for e in edits if abs(e.shift_ms) >= 0.5)

        print(
            f"\nDoblaje T{d_tr.index} ({d_tr.name or 'sin nombre'}): "
            f"{len(d_syls)} silabas -> {len(pairs)} emparejadas | "
            f"bloques movidos={n_moved} (cortes evitados={stats['cuts_avoided']}, "
            f"deadband<{cfg['min_shift_ms']:.0f}ms={stats['deadband_skipped']}, "
            f"legato={stats['legato_merges']}, respiraciones={stats['breaths_protected']})"
        )
        print(f"  Desfase antes: mediana={med_before:.1f} ms, max={max_before:.1f} ms | colas sibilantes podadas={n_sib}")
        for idx_e, ed in enumerate(edits):
            if ed.is_preserved and abs(ed.shift_ms) < 0.5:
                continue
            tags = []
            if ed.sibilance_trimmed:
                tags.append("S-trim")
            if ed.breath_protected:
                tags.append("breath-ok")
            if ed.rhythm_guarded:
                tags.append("rhythm-guard")
            if abs(ed.rate - 1.0) > 1e-4:
                tags.append(f"rate={ed.rate:.3f}")
            tag_str = (" [" + ", ".join(tags) + "]") if tags else ""
            print(
                f"  bloque #{idx_e+1:02d} ({ed.n_syllables:2d} syl) | "
                f"src={ed.src_start:6.3f}s..{ed.src_end:6.3f}s -> pos={ed.new_pos:6.3f}s "
                f"(shift={ed.shift_ms:+6.1f}ms, xfade={ed.fade_in*1000:.0f}/{ed.fade_out*1000:.0f}ms){tag_str}"
            )

        after_pairs = build_clips_from_edits(edits, cfg)
        after_clips = [c for _, c in after_pairs]
        d_x_after = aud.render(after_clips, sr, t0, t1, equal_power=True)
        d_A_after = aud.Analysis(d_x_after, sr, t0, cfg)
        d_syls_after, _ = aud.detect_syllables(d_A_after, cfg)
        pairs_after = match_syllables(g_syls, d_syls_after, cfg)
        shifts_after = [abs(gs["vowel_onset"] - ds["vowel_onset"]) * 1000.0 for gs, ds in pairs_after]
        med_after = float(np.median(shifts_after)) if shifts_after else 0.0
        max_after = float(np.max(shifts_after)) if shifts_after else 0.0
        print(f"  Desfase DESPUES vs Guia (audio seco equal-power): mediana={med_after:.1f} ms, max={max_after:.1f} ms")
        out_audit = audit_post_align_envelope_outliers(g_x, d_x_after, sr, t0, g_syls)
        if out_audit["outliers_ge_25ms_count"] > 0:
            print(f"  [ALIGN OUTLIER AUDIT] p90={out_audit['p90_abs_ms']:.1f}ms | {out_audit['outliers_ge_25ms_count']} silaba(s) >= 25ms (sugerencia: usar --rescue-outliers):")
            for oa in out_audit["outliers_ge_25ms"][:5]:
                print(f"    - t={oa['t_sec']:.3f}s lag={oa['lag_ms']:+.1f}ms (corr={oa['corr']:.2f})")
        dub_grid_after_ms = 0.0
        if rhythm_grid is not None and len(rhythm_grid) > 0 and d_syls_after:
            g_after_errs = [abs(_nearest_grid_delta_ms(0.5 * (s["cons_onset"] + s["vowel_onset"]), rhythm_grid)[0]) for s in d_syls_after]
            dub_grid_after_ms = float(np.median(g_after_errs)) if g_after_errs else 0.0
            print(
                f"  Sentido ritmico ({rhythm_info['mode']}): guia vs pulso={stats['guide_grid_median_ms']:.1f}ms | "
                f"dub vs pulso ANTES={stats['dub_grid_before_ms']:.1f}ms -> DESPUES={dub_grid_after_ms:.1f}ms | "
                f"rhythm-guard={stats['rhythm_guarded']}"
            )
            if stats["rhythm_warnings"]:
                print(f"  [RHYTHM AUDIT] {len(stats['rhythm_warnings'])} silaba(s) de la guia estan >{cfg['guide_offgrid_warn_ms']:.0f}ms del pulso:")
                for rw in stats["rhythm_warnings"][:5]:
                    print(f"    - {rw}")
            if dub_grid_after_ms > stats["dub_grid_before_ms"] + 8.0 and stats["dub_grid_before_ms"] > 0:
                print(f"  [RHYTHM AUDIT WARNING] El doblaje se alejo del pulso ritmico (+{dub_grid_after_ms - stats['dub_grid_before_ms']:.1f}ms); revisar --rhythm-weight o alinear guia primero!")

        if args.plot:
            plot_path = args.plot if len(d_tracks) == 1 else args.plot.replace(".png", f"_T{d_tr.index}.png")
            save_diagnostic_plot(
                plot_path, t0, g_x, d_x, d_x_after, sr, g_syls, d_syls, edits, breaths=d_info["breaths"], rhythm_grid=rhythm_grid
            )
            print(f"  Grafico diagnostico: {plot_path}")

        if args.preview_wav:
            g_norm = g_x / (np.max(np.abs(g_x)) + 1e-9) * 0.7
            da_norm = d_x_after / (np.max(np.abs(d_x_after)) + 1e-9) * 0.7
            L = 0.65 * g_norm + 0.35 * da_norm
            R = 0.35 * g_norm + 0.65 * da_norm
            stereo = np.stack([L, R], axis=1)
            wav_out = args.preview_wav if len(d_tracks) == 1 else args.preview_wav.replace(".wav", f"_T{d_tr.index}.wav")
            write_wav16(wav_out, stereo, sr)
            print(f"  Preview seco (guia+doblaje): {wav_out}")

        summary["dubs"].append({
            "track": d_tr.index,
            "detected": len(d_syls),
            "matched": len(pairs),
            "blocks_moved": n_moved,
            "final_items": len(edits),
            "cuts_avoided": stats["cuts_avoided"],
            "deadband_skipped": stats["deadband_skipped"],
            "legato_merges": stats["legato_merges"],
            "breaths_protected": stats["breaths_protected"],
            "median_ms_before": round(med_before, 2),
            "median_ms_after": round(med_after, 2),
            "rhythm_mode": rhythm_info["mode"],
            "guide_grid_median_ms": stats["guide_grid_median_ms"],
            "dub_grid_before_ms": stats["dub_grid_before_ms"],
            "dub_grid_after_ms": round(dub_grid_after_ms, 2),
            "rhythm_guarded": stats["rhythm_guarded"],
            "rhythm_warnings": stats["rhythm_warnings"],
            "sibilance_trimmed": n_sib,
            "post_align_outlier_audit": out_audit,
        })

        if apply_changes and edits and n_moved + n_sib > 0:
            if not args.no_backup_track:
                lbl = f"{d_tr.name or f'Track {d_tr.index}'} (Backup Pre-Align)"
                backup_blocks.extend(proj.backup_track_lines(d_tr, lbl))
            new_item_lines = build_track_items(proj, edits, cfg)
            playable_items = [it for it in d_tr.items if it.playable]
            rpp_edits.extend(proj.track_item_replacement_edits(d_tr, new_item_lines, only_items=playable_items))

    if apply_changes and rpp_edits:
        if backup_blocks:
            last_close = len(proj.lines) - 1
            while last_close >= 0 and proj.lines[last_close].strip() != ">":
                last_close -= 1
            rpp_edits.append((last_close, last_close, backup_blocks))

        out_rpp = args.out or proj.path
        if out_rpp == proj.path:
            bak_file = proj.path + ".pre-syllable-align.bak"
            if not os.path.exists(bak_file):
                proj.save(bak_file, proj.lines)
                print(f"\nBackup de archivo guardado en: {bak_file}")
        new_lines = proj.apply(rpp_edits)
        proj.save(out_rpp, new_lines)
        print(f"Proyecto guardado con alineacion silabica humana: {out_rpp}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description="Alineador vocal humano silaba a silaba para REAPER (.RPP)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Listar pistas, tempo e items del proyecto .RPP")
    p_ins.add_argument("rpp", help="Ruta al archivo .RPP")

    for name, help_txt in [
        ("analyze", "Analizar silabas, valles, respiraciones y desfases sin modificar el .RPP"),
        ("align", "Alinear silaba a silaba preservando naturalidad y guardar cambios en el .RPP"),
    ]:
        p = sub.add_parser(name, help=help_txt)
        p.add_argument("rpp", help="Ruta al archivo .RPP")
        p.add_argument("--guide", required=True, help="Indice (1-based) o nombre de la pista guia (Lead)")
        p.add_argument("--dubs", required=True, nargs="+", help="Indices o nombres de las pistas a alinear")
        p.add_argument(
            "--mode", choices=list(PRESETS.keys()), default="natural",
            help="tight (deadband 8ms), natural (deadband 15ms + pocket humano), choir (coros)",
        )
        p.add_argument("--region", nargs=2, type=float, default=None, help="Rango opcional: T_START T_END (s)")
        p.add_argument("--min-shift-ms", type=float, default=None, help="Umbral deadband minimo para cortar/mover (ms)")
        p.add_argument("--merge-diff-ms", type=float, default=None, help="Delta maximo entre silabas contiguas para unirlas en 1 bloque (ms)")
        p.add_argument("--xfade-ms", type=float, default=None, help="Duracion de crossfade equal-power entre cortes (ms)")
        p.add_argument("--max-shift-ms", type=float, default=None, help="Desplazamiento maximo permitido (ms)")
        p.add_argument("--rescue-outliers", action="store_true", help="Amplia ventana a +-155ms para rescatar silabas rezagadas (p90 > 25ms)")
        p.add_argument("--ref-drums", nargs="+", default=None, help="Pistas de bateria de referencia (ej. Kick Snare) para validar sentido ritmico")
        p.add_argument("--grid", choices=list(aud.GRID_SUBDIVS.keys()), default="1/16", help="Subdivision del grid .RPP para validacion ritmica (default 1/16)")
        p.add_argument("--rhythm-weight", type=float, default=None, help="Peso de proteccion hacia el pulso ritmico cuando la guia se corre (0.0-1.0, default 0.45)")
        p.add_argument("--rhythm-guard-ms", type=float, default=None, help="Tolerancia antes de activar rhythm-guard si alinear a guia aleja del pulso (default 24 ms)")
        p.add_argument("--no-rhythm-guard", action="store_true", help="Desactivar validacion ritmica contra bateria/grid")
        p.add_argument("--clean-silences", action="store_true", help="Limpiar silencios entre frases y sincronizar cortes finales de coros con la guia")
        p.add_argument("--no-sibilance-trim", action="store_true", help="No podar colas sibilantes finales")
        p.add_argument("--no-backup-track", action="store_true", help="No crear pista de respaldo muteada")
        p.add_argument("--out", default=None, help="Ruta de salida .RPP (por defecto sobreescribe con .bak)")
        p.add_argument("--plot", default=None, help="Ruta PNG para grafico diagnostico antes/despues")
        p.add_argument("--preview-wav", default=None, help="Ruta WAV estereo seco para verificacion auditiva")
        p.add_argument("--json-out", default=None, help="Guardar resumen de metricas en JSON")

    args = ap.parse_args()
    if args.cmd == "inspect":
        cmd_inspect(args)
    elif args.cmd == "analyze":
        run_alignment(args, apply_changes=False)
    elif args.cmd == "align":
        run_alignment(args, apply_changes=True)


if __name__ == "__main__":
    main()
