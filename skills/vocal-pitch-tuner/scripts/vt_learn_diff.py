#!/usr/bin/env python3
"""Motor de Aprendizaje desde tu Oido (Mejora 4 de vocal-pitch-tuner V14):
Compara el .RPP generado por la IA vs. el .RPP retocado a mano por el productor en REAPER,
extrae exactamente donde el productor cambio notas o fuerza de afinacion en <PITCHENV>,
y guarda un perfil persistente (`user_tuning_profile.json`) para calibrar futuras ejecuciones.
"""
from __future__ import annotations

import argparse
import json
import numpy as np


def extract_pitchenv_by_track(rpp_path: str, tracks: set[int] | None = None) -> dict[int, list[tuple[float, float]]]:
    with open(rpp_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    out: dict[int, list[tuple[float, float]]] = {}
    t_idx = 0
    in_item = in_penv = False
    item_pos = 0.0
    for line in lines:
        s = line.strip()
        if s.startswith("<TRACK"):
            t_idx += 1
        elif s.startswith("<ITEM"):
            in_item = True
            item_pos = 0.0
        elif in_item and s.startswith("POSITION "):
            item_pos = float(s.split()[1])
        elif in_item and s.startswith("<PITCHENV"):
            in_penv = True
        elif in_penv and s.startswith("PT "):
            p = s.split()
            if len(p) >= 3 and (tracks is None or t_idx in tracks):
                out.setdefault(t_idx, []).append((item_pos + float(p[1]), float(p[2])))
        elif in_penv and s == ">":
            in_penv = False
    for k in out:
        out[k].sort(key=lambda z: z[0])
    return out


def diff_rpp_tuning(ia_rpp: str, user_rpp: str, tracks: list[int], t_start: float, t_end: float) -> dict:
    tr_set = set(tracks)
    ia_env = extract_pitchenv_by_track(ia_rpp, tr_set)
    us_env = extract_pitchenv_by_track(user_rpp, tr_set)

    grid = np.arange(t_start, t_end, 0.050)
    profile = {
        "ia_rpp": ia_rpp,
        "user_rpp": user_rpp,
        "region": [t_start, t_end],
        "tracks": {},
        "learned_recommendations": {},
    }

    ratios = []
    semitone_overrides = 0
    for tid in tracks:
        p_ia = ia_env.get(tid, [])
        p_us = us_env.get(tid, [])
        if not p_ia or not p_us:
            continue
        v_ia = np.interp(grid, [p[0] for p in p_ia], [p[1] for p in p_ia])
        v_us = np.interp(grid, [p[0] for p in p_us], [p[1] for p in p_us])
        diff_c = (v_us - v_ia) * 100.0
        active = (np.abs(v_ia) > 0.05) | (np.abs(v_us) > 0.05)
        if not active.any():
            continue

        # Relacion de fuerza: >1 significa que el productor pidio mas firmeza, <1 mas soltura
        rms_ia = float(np.sqrt(np.mean(v_ia[active] ** 2)))
        rms_us = float(np.sqrt(np.mean(v_us[active] ** 2)))
        strength_ratio = round(rms_us / max(rms_ia, 1e-4), 3)
        ratios.append(strength_ratio)

        # Eventos donde el productor movio >= 70 cents (cambio de semitono intencional)
        big_idx = np.where(np.abs(diff_c) >= 70.0)[0]
        overrides = []
        if len(big_idx):
            seg_a = big_idx[0]
            for k in range(1, len(big_idx)):
                if big_idx[k] > big_idx[k - 1] + 4:
                    seg_b = big_idx[k - 1]
                    if seg_b > seg_a:
                        overrides.append({
                            "t_start": round(float(grid[seg_a]), 2),
                            "t_end": round(float(grid[seg_b]), 2),
                            "delta_cents": round(float(np.median(diff_c[seg_a:seg_b + 1])), 1),
                        })
                    seg_a = big_idx[k]
            overrides.append({
                "t_start": round(float(grid[seg_a]), 2),
                "t_end": round(float(grid[big_idx[-1]]), 2),
                "delta_cents": round(float(np.median(diff_c[seg_a:big_idx[-1] + 1])), 1),
            })
        semitone_overrides += len(overrides)
        profile["tracks"][str(tid)] = {
            "median_abs_diff_cents": round(float(np.median(np.abs(diff_c[active]))), 1),
            "strength_ratio_user_vs_ia": strength_ratio,
            "semitone_overrides": overrides[:20],
        }

    mean_ratio = float(np.mean(ratios)) if ratios else 1.0
    profile["learned_recommendations"] = {
        "suggested_strength_scale": round(float(np.clip(mean_ratio, 0.70, 1.20)), 2),
        "total_semitone_overrides": semitone_overrides,
        "summary": (
            "Tu oido prefiere afinacion mas suave/natural" if mean_ratio < 0.92
            else ("Tu oido prefiere afinacion mas firme" if mean_ratio > 1.08 else "Fuerza de afinacion alineada con tu oido")
        ),
    }
    return profile


def main():
    ap = argparse.ArgumentParser(description="Aprende preferencias de afinacion comparando .RPP IA vs .RPP editado a mano")
    ap.add_argument("ia_rpp")
    ap.add_argument("user_rpp")
    ap.add_argument("--tracks", nargs="+", type=int, default=[6, 7, 8, 9])
    ap.add_argument("--region", nargs=2, type=float, default=[546.0, 658.0])
    ap.add_argument("--out", default="user_tuning_profile.json")
    args = ap.parse_args()

    prof = diff_rpp_tuning(args.ia_rpp, args.user_rpp, args.tracks, args.region[0], args.region[1])
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(prof, f, indent=2, ensure_ascii=False)
    print(json.dumps(prof["learned_recommendations"], indent=2, ensure_ascii=False))
    print(f"Perfil guardado en: {args.out}")


if __name__ == "__main__":
    main()
