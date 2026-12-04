"""ID events: player IDs that start or end in the middle of the pitch, the likely places where an identity was lost or
swapped. Written to events.csv and flashed in the check video (futsal.viz.trackview)."""
from __future__ import annotations

import csv

import numpy as np

from futsal.analytics.tracks import TrackSet
from futsal.geometry.court import Court


def fmt_time(t: float) -> str:
    """Seconds as m:ss.s."""
    return f"{int(t // 60)}:{t % 60:04.1f}"


def find_events(ts: TrackSet, court: Court, edge_m: float = 2.5, settle_s: float = 2.0) -> list[dict]:
    """IDs that start or end in the middle of the pitch (not at the window edges, not at the touchlines where
    players really come and go). The window edges are the first and last frames anyone has a position (a stretch
    without calibration at either end is no ID change)."""
    ev = []
    fps = ts.fps
    on = [np.flatnonzero(np.all(np.isfinite(p.xy), axis=1)) for p in ts.players]
    on = [s for s in on if len(s)]
    if not on:
        return ev
    first, last = min(int(s[0]) for s in on), max(int(s[-1]) for s in on)
    for p in ts.players:
        seen = np.where(np.all(np.isfinite(p.xy), axis=1))[0]
        if len(seen) == 0:
            continue
        for kind, k in (("new", int(seen[0])), ("lost", int(seen[-1]))):
            if (kind == "new" and k < first + settle_s * fps) or (kind == "lost" and k > last - settle_s * fps):
                continue
            x, y = p.xy[k]
            if min(x, y, court.length - x, court.width - y) < edge_m:
                continue
            ev.append({"t": k / fps, "frame": k, "id": p.id, "kind": kind, "x": round(float(x), 1), "y": round(float(y), 1)})
    return sorted(ev, key=lambda e: e["t"])


def write_events_csv(events: list[dict], path: str, start: float) -> None:
    """events.csv for people (Excel opens it: UTF-8 with BOM). Times on cam1's clock."""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["시각(cam1)", "ID", "종류", "x(m)", "y(m)"])
        for e in events:
            w.writerow([fmt_time(start + e["t"]), e["id"], "새로 생김" if e["kind"] == "new" else "끊김", e["x"], e["y"]])
