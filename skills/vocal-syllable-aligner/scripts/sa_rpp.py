"""Lectura y escritura de proyectos REAPER (.RPP) orientada a edicion no destructiva.

Solo se reemplazan bloques <ITEM> de las pistas editadas y se agregan pistas de
respaldo; el resto del archivo (envelopes, FX, routing, tempo) se conserva linea a linea.
Incluye lectura de mapa de tempo (TEMPO y <TEMPOENVEX) y soporte de fade shapes / SM.
"""
from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field

TAKE_KEYS = {
    "NAME", "TAKEVOLPAN", "SOFFS", "PLAYRATE", "CHANMODE", "TAKECOLOR",
    "GUID", "RECPASS", "TAKEFX_NCH", "<SOURCE", "<TAKEFX", "SM", "PITCH",
    "TAKE_FX_HALFTIME", "<TKRPP", "<PITCHENV",
}
HEADER_DROP = {
    "POSITION", "SNAPOFFS", "LENGTH", "LOOP", "FADEIN", "FADEOUT",
    "IGUID", "IID", "SEL",
}
TAKE_DROP = {"SM", "GUID", "RECPASS"}
UNSUPPORTED_SOURCES = {"SECTION", "MIDI", "MIDIPOOL", "RPP_PROJECT", "CLICK"}


def new_guid() -> str:
    return "{" + str(uuid.uuid4()).upper() + "}"


def first_token(s: str) -> str:
    s = s.strip()
    return s.split()[0] if s else ""


def unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'`":
        return s[1:-1]
    return s


def indent_of(line: str) -> str:
    return line[:len(line) - len(line.lstrip())]


def block_end(lines, start):
    """Indice (exclusivo) del cierre del bloque que abre en `start`."""
    depth = 0
    for i in range(start, len(lines)):
        s = lines[i].strip()
        if s.startswith("<"):
            depth += 1
        elif s == ">":
            depth -= 1
        if depth == 0:
            return i + 1
    raise ValueError(f"Bloque sin cerrar desde la linea {start + 1}")


def children(lines, start, end):
    """Itera rangos (a, b) de los hijos directos del bloque [start, end)."""
    i = start + 1
    while i < end - 1:
        s = lines[i].strip()
        if s.startswith("<"):
            j = block_end(lines, i)
            yield i, j
            i = j
        else:
            yield i, i + 1
            i += 1


def _fade_len(tokens) -> float:
    try:
        return float(tokens[1])
    except (IndexError, ValueError):
        return 0.0


def _fade_tokens(tokens, length: float, shape: int | None = None):
    t = list(tokens) if tokens else ["2", "0", "0", "1", "0", "0", "0"]
    while len(t) < 7:
        t.append("0")
    if shape is not None:
        t[0] = str(int(shape))
    t[1] = f"{max(0.0, float(length)):.6f}"
    t[2] = "0"
    return t


@dataclass
class TempoPoint:
    time: float
    bpm: float
    num: int = 4
    den: int = 4
    linear: bool = False


@dataclass
class Item:
    start: int
    end: int
    position: float = 0.0
    length: float = 0.0
    mute: bool = False
    fadein_tokens: list = field(default_factory=list)
    fadeout_tokens: list = field(default_factory=list)
    header_segs: list = field(default_factory=list)
    take_segs: list = field(default_factory=list)
    file: str | None = None
    source_type: str = ""
    soffs: float = 0.0
    playrate_tokens: list = field(default_factory=lambda: ["1", "1", "0", "-1", "0", "0.0025"])
    name: str = ""
    has_stretch_markers: bool = False

    @property
    def rate(self) -> float:
        return float(self.playrate_tokens[0])

    @property
    def end_time(self) -> float:
        return self.position + self.length

    @property
    def fadein(self) -> float:
        return _fade_len(self.fadein_tokens)

    @property
    def fadeout(self) -> float:
        return _fade_len(self.fadeout_tokens)

    @property
    def playable(self) -> bool:
        return bool(self.file) and not self.mute and self.length > 0


@dataclass
class Track:
    index: int
    start: int
    end: int
    name: str = ""
    name_seen: bool = False
    isbus: str = "0 0"
    mutesolo: str = ""
    items: list = field(default_factory=list)


class Project:
    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.dir = os.path.dirname(self.path)
        with open(self.path, "r", encoding="utf-8", errors="surrogateescape", newline="") as f:
            text = f.read()
        self.eol = "\r\n" if "\r\n" in text else "\n"
        self.lines = text.split(self.eol)
        self.tracks: list[Track] = []
        self.bpm: float = 120.0
        self.ts_num: int = 4
        self.ts_den: int = 4
        self.tempo_points: list[TempoPoint] = []
        self._parse()

    def _parse(self):
        L = self.lines
        depth = 0
        i = 0
        while i < len(L):
            s = L[i].strip()
            if depth == 1:
                tok = first_token(s)
                if tok == "TEMPO":
                    vals = s.split()[1:]
                    try:
                        self.bpm = float(vals[0])
                        if len(vals) >= 3:
                            self.ts_num = int(vals[1])
                            self.ts_den = int(vals[2])
                    except (IndexError, ValueError):
                        pass
                elif s.startswith("<TEMPOENVEX"):
                    j = block_end(L, i)
                    self._parse_tempo_env(i, j)
                    i = j
                    continue
                elif s.startswith("<TRACK"):
                    j = block_end(L, i)
                    self.tracks.append(self._parse_track(len(self.tracks) + 1, i, j))
                    i = j
                    continue
            if s.startswith("<"):
                depth += 1
            elif s == ">":
                depth -= 1
            i += 1

        if not self.tempo_points:
            self.tempo_points = [TempoPoint(0.0, self.bpm, self.ts_num, self.ts_den, False)]

    def _parse_tempo_env(self, a: int, b: int):
        pts = []
        cur_num, cur_den = self.ts_num, self.ts_den
        for k in range(a + 1, b - 1):
            s = self.lines[k].strip()
            if first_token(s) != "PT":
                continue
            vals = s.split()[1:]
            if len(vals) < 3:
                continue
            try:
                t = float(vals[0])
                bpm = float(vals[1])
                shape = int(float(vals[2]))
                if len(vals) >= 4:
                    ts_packed = int(float(vals[3]))
                    if ts_packed > 0:
                        cur_num = ts_packed & 0xFFFF
                        cur_den = (ts_packed >> 16) & 0xFFFF
                        if cur_num <= 0 or cur_den <= 0:
                            cur_num, cur_den = self.ts_num, self.ts_den
                if bpm > 10.0:
                    pts.append(TempoPoint(t, bpm, cur_num, cur_den, linear=(shape == 0)))
            except ValueError:
                continue
        if pts:
            pts.sort(key=lambda p: p.time)
            self.tempo_points = pts

    def beat_times(self, t0: float, t1: float, subdiv: float = 1.0) -> list[float]:
        """Genera tiempos de grilla musical en [t0, t1] respetando TEMPOENVEX."""
        pts = sorted(self.tempo_points, key=lambda p: p.time)
        if not pts or pts[0].time > 0.0:
            pts = [TempoPoint(0.0, self.bpm, self.ts_num, self.ts_den, False)] + pts
        grid = []
        subdiv = max(0.25, float(subdiv))
        for idx, pt in enumerate(pts):
            seg_start = pt.time
            seg_end = pts[idx + 1].time if idx + 1 < len(pts) else max(t1 + 1.0, seg_start + 1.0)
            if seg_end < t0:
                continue
            if seg_start > t1:
                break
            step = (60.0 / max(pt.bpm, 20.0)) / subdiv
            k0 = max(0, int((max(t0, seg_start) - seg_start) / step) - 1)
            t = seg_start + k0 * step
            while t < min(seg_end - 1e-6, t1 + step):
                if t0 - 1e-6 <= t <= t1 + 1e-6:
                    grid.append(float(t))
                t += step
        return grid

    def _parse_track(self, idx, a, b):
        L = self.lines
        tr = Track(idx, a, b)
        for c, d in children(L, a, b):
            s = L[c].strip()
            tok = first_token(s)
            if tok == "NAME" and not tr.name_seen:
                tr.name = unquote(s[4:])
                tr.name_seen = True
            elif tok == "ISBUS":
                tr.isbus = s[5:].strip()
            elif tok == "MUTESOLO":
                tr.mutesolo = s
            elif tok == "<ITEM":
                tr.items.append(self._parse_item(c, d))
        return tr

    def _resolve(self, path):
        if path and not os.path.isabs(path):
            return os.path.normpath(os.path.join(self.dir, path))
        return path

    def _parse_item(self, a, b):
        L = self.lines
        it = Item(a, b)
        takes = []
        in_take = False
        for c, d in children(L, a, b):
            s = L[c].strip()
            tok = first_token(s)
            vals = s.split()[1:]
            if not in_take:
                if tok == "TAKE":
                    in_take = True
                    takes.append({"head": s, "segs": []})
                    continue
                if tok in TAKE_KEYS:
                    in_take = True
                    takes.append({"head": None, "segs": [(c, d)]})
                    continue
                it.header_segs.append((c, d))
                if tok == "POSITION":
                    it.position = float(vals[0])
                elif tok == "LENGTH":
                    it.length = float(vals[0])
                elif tok == "MUTE":
                    it.mute = bool(vals) and vals[0] == "1"
                elif tok == "FADEIN":
                    it.fadein_tokens = vals
                elif tok == "FADEOUT":
                    it.fadeout_tokens = vals
            else:
                if tok == "TAKE":
                    takes.append({"head": s, "segs": []})
                else:
                    takes[-1]["segs"].append((c, d))
        if not takes:
            return it
        sel = [t for t in takes if t["head"] and "SEL" in t["head"].split()[1:]]
        act = sel[0] if sel else takes[0]
        if act["head"] and "NULL" in act["head"].split()[1:]:
            return it
        it.take_segs = act["segs"]
        for c, d in act["segs"]:
            s = L[c].strip()
            tok = first_token(s)
            vals = s.split()[1:]
            if tok == "SOFFS":
                it.soffs = float(vals[0])
            elif tok == "PLAYRATE":
                it.playrate_tokens = vals
            elif tok == "NAME":
                it.name = unquote(s[4:])
            elif tok == "SM":
                it.has_stretch_markers = True
            elif tok == "<SOURCE":
                it.source_type = vals[0] if vals else ""
                for k in range(c, d):
                    ss = L[k].strip()
                    if first_token(ss) == "FILE":
                        it.file = self._resolve(unquote(ss[4:]))
                        break
        return it

    def find_track(self, ref) -> Track:
        ref = str(ref).strip()
        if ref.isdigit():
            k = int(ref)
            if 1 <= k <= len(self.tracks):
                return self.tracks[k - 1]
            raise SystemExit(f"No existe la pista {k} (el proyecto tiene {len(self.tracks)}).")
        exact = [t for t in self.tracks if t.name.lower() == ref.lower()]
        if len(exact) == 1:
            return exact[0]
        part = [t for t in self.tracks if ref.lower() in t.name.lower()]
        if len(part) == 1:
            return part[0]
        raise SystemExit(f"Referencia de pista ambigua o inexistente: '{ref}'. Usar el indice numerico.")

    def check_sources(self, tr: Track):
        problems = []
        for it in tr.items:
            if not it.playable:
                continue
            if it.source_type.upper() in UNSUPPORTED_SOURCES:
                problems.append(f"item en {it.position:.3f}s usa fuente {it.source_type} (pegar/renderizar antes)")
            elif not os.path.exists(it.file):
                problems.append(f"item en {it.position:.3f}s: no existe {it.file}")
        return problems

    def item_lines(
        self,
        item: Item,
        position: float,
        length: float,
        soffs: float,
        rate: float,
        fadein: float,
        fadeout: float,
        fade_shape: int = 2,
        stretch_markers: list[tuple[float, float]] | None = None,
    ):
        L = self.lines
        ind0 = indent_of(L[item.start])
        ind = ind0 + "  "
        out = [
            ind0 + "<ITEM",
            f"{ind}POSITION {position:.10f}",
            f"{ind}SNAPOFFS 0",
            f"{ind}LENGTH {length:.10f}",
            f"{ind}LOOP 0",
            f"{ind}FADEIN " + " ".join(_fade_tokens(item.fadein_tokens, fadein, shape=fade_shape)),
            f"{ind}FADEOUT " + " ".join(_fade_tokens(item.fadeout_tokens, fadeout, shape=fade_shape)),
        ]
        for c, d in item.header_segs:
            if first_token(L[c]) in HEADER_DROP:
                continue
            out.extend(L[c:d])
        out.append(f"{ind}IGUID {new_guid()}")
        pr = list(item.playrate_tokens) or ["1", "1", "0", "-1", "0", "0.0025"]
        pr[0] = f"{rate:.10f}"
        if (abs(rate - 1.0) > 1e-9 or stretch_markers) and len(pr) > 1:
            pr[1] = "1"
        pending = {
            "SOFFS": f"{ind}SOFFS {soffs:.10f}",
            "PLAYRATE": f"{ind}PLAYRATE " + " ".join(pr),
            "GUID": f"{ind}GUID {new_guid()}",
        }
        sm_line = None
        if stretch_markers:
            toks = []
            for pos_it, src_p in stretch_markers:
                toks.append(f"{pos_it:.10f}")
                toks.append(f"{src_p:.10f}")
            sm_line = f"{ind}SM " + " ".join(toks)

        for c, d in item.take_segs:
            tok = first_token(L[c])
            if tok in ("SOFFS", "PLAYRATE"):
                out.append(pending.pop(tok))
                continue
            if tok in TAKE_DROP:
                continue
            if tok == "<SOURCE":
                for key in ("SOFFS", "PLAYRATE", "GUID"):
                    if key in pending:
                        out.append(pending.pop(key))
            out.extend(L[c:d])
        for key in ("SOFFS", "PLAYRATE", "GUID"):
            if key in pending:
                out.append(pending.pop(key))
        if sm_line is not None:
            out.append(sm_line)
        out.append(ind0 + ">")
        return out

    def track_item_replacement_edits(self, tr: Track, new_item_lines: list[str], only_items: list[Item] | None = None):
        targets = only_items if only_items is not None else list(tr.items)
        if not targets:
            return []
        targets = sorted(targets, key=lambda it: it.start)
        edits = [(targets[0].start, targets[0].end, new_item_lines)]
        for it in targets[1:]:
            edits.append((it.start, it.end, []))
        return edits

    def _regen_guids(self, block):
        out = []
        depth = 0
        for line in block:
            s = line.strip()
            if s.startswith("<"):
                depth += 1
            tok = first_token(s)
            if depth == 1 and tok in ("IGUID", "GUID"):
                out.append(indent_of(line) + f"{tok} {new_guid()}")
            elif tok == "EGUID":
                out.append(indent_of(line) + f"EGUID {new_guid()}")
            else:
                out.append(line)
            if s == ">":
                depth -= 1
        return out

    def backup_track_lines(self, tr: Track, label: str):
        L = self.lines
        ind0 = indent_of(L[tr.start])
        ind = ind0 + "  "
        out = [
            f"{ind0}<TRACK {new_guid()}", f'{ind}NAME "{label}"', f"{ind}PEAKCOL 16576",
            f"{ind}BEAT -1", f"{ind}AUTOMODE 0", f"{ind}VOLPAN 1 0 -1 -1 1",
            f"{ind}MUTESOLO 1 0 0", f"{ind}IPHASE 0", f"{ind}PLAYOFFS 0 1", f"{ind}ISBUS 0 0",
            f"{ind}BUSCOMP 0 0 0 0 0", f"{ind}SHOWINMIX 1 0.6667 0.5 1 0.5 0 0 0 0",
            f"{ind}SEL 0", f"{ind}REC 0 0 1 0 0 0 0 0", f"{ind}VU 2",
            f"{ind}TRACKHEIGHT 0 0 0 0 0 0 0", f"{ind}INQ 0 0 0 0.5 100 0 0 100",
            f"{ind}NCHAN 2", f"{ind}FX 1", f"{ind}TRACKID {new_guid()}", f"{ind}PERF 0",
            f"{ind}MIDIOUT -1", f"{ind}MAINSEND 1 0",
        ]
        for it in tr.items:
            out.extend(self._regen_guids(L[it.start:it.end]))
        out.append(f"{ind0}>")
        return out

    def apply(self, edits):
        new = list(self.lines)
        for a, b, repl in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
            new[a:b] = repl
        return new

    def save(self, path, lines):
        with open(path, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
            f.write(self.eol.join(lines))
