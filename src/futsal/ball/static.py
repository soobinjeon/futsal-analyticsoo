"""Drop parked balls (spare balls behind the line, objects behind the goal): per WINDOW s, candidates within RADIUS px
of one spot in at least FRAC of the window's frames are removed. Used on cam2.

    python -m futsal.ball.static merged.csv merged_ns.csv
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict

WINDOW, RADIUS, FRAC, MINCONF = 60.0, 15.0, 0.5, 0.25


def _center(r):
    return (float(r["x1"]) + float(r["x2"])) / 2, (float(r["y1"]) + float(r["y2"])) / 2


def filter_static(inp: str, outp: str, log=print) -> dict:
    with open(inp, newline="") as f:
        rows = list(csv.DictReader(f))
    times = sorted({float(r["t"]) for r in rows})
    t0 = times[0]
    win_of = lambda t: int((t - t0) // WINDOW)
    frames_in = defaultdict(set)
    for t in times:
        frames_in[win_of(t)].add(t)
    by_win = defaultdict(list)
    for r in rows:
        if r["conf"] != "" and float(r["conf"]) >= MINCONF:
            by_win[win_of(float(r["t"]))].append(r)
    static = {}
    for w, rs in by_win.items():
        clusters = []   # [cu, cv, set(times)]
        for r in sorted(rs, key=lambda r: -float(r["conf"])):
            u, v = _center(r)
            for c in clusters:
                if abs(u - c[0]) <= RADIUS and abs(v - c[1]) <= RADIUS:
                    c[2].add(float(r["t"]))
                    break
            else:
                clusters.append([u, v, {float(r["t"])}])
        static[w] = [(c[0], c[1], len(c[2]) / len(frames_in[w])) for c in clusters
                     if len(c[2]) / len(frames_in[w]) >= FRAC]
        for cu, cv, fr in static[w]:
            log(f"창 {w} 고정 후보: 화면({cu:.0f},{cv:.0f})  전체 프레임의 {fr*100:.0f}%")
    if not any(static.values()):
        log("고정 후보 없음")
    kept = defaultdict(list)
    dropped = 0
    for r in rows:
        t = float(r["t"])
        if r["conf"] == "":
            kept[t]
            continue
        u, v = _center(r)
        if any(abs(u - cu) <= RADIUS and abs(v - cv) <= RADIUS for cu, cv, _ in static.get(win_of(t), [])):
            dropped += 1
            kept[t]
        else:
            kept[t].append(r)
    with open(outp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "x1", "y1", "x2", "y2", "conf"])
        for t in sorted(kept):
            if kept[t]:
                for r in kept[t]:
                    w.writerow([r["t"], r["x1"], r["y1"], r["x2"], r["y2"], r["conf"]])
            else:
                w.writerow([f"{t}", "", "", "", "", ""])
    before = sum(1 for r in rows if r["conf"] != "")
    fr_before = len({float(r["t"]) for r in rows if r["conf"] != ""})
    fr_after = len({t for t in kept if kept[t]})
    log(f"후보 {before}개 중 {dropped}개 제거 / 후보가 있는 프레임 {fr_before} → {fr_after}")
    return {"candidates": before, "dropped": dropped}


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 2:
        raise SystemExit(__doc__)
    filter_static(*a)


if __name__ == "__main__":
    main()
