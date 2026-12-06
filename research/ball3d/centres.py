"""How high the two cameras stand, from the balls on the floor.

    python research/ball3d/centres.py VIDEO1 VIDEO2 CHAIN.npz [--from S] [--to S] [--write]

CHAIN.npz is game.py's. A camera's centre is worked out from its floor homography (pose_teacher/compare.py:
centre_from_calibration, with the lens taken as free of distortion and the court's size as right). Neither holds
for 12/1 (a wide lens, a court whose size is a guess): it gave 2.5 m for phones that stood 1.8 and 1.2 m up.

The floor homography needs no centre, so players' feet are where they were. Everything above the floor does: a
ball's centre is BALL_R up, and a camera that is thought 1.8 times too high puts a ball 30 m away 1.4 m beyond
its place. That is what gave the two cameras away on 12/1: each put the other's near balls 1 - 2 m too far (1.5 m
median), where 10/8, 11/3 and 12/3 have 0.3 - 0.45 m, and the chain's balls lay at 0.19 m (median) and not 0.105.

Most of the chain's balls roll or lie: their centre is BALL_R up. On the ray of camera i that is the floor plan
point P_i = C_i + (1 - BALL_R / z_i) (p_i - C_i), p_i the floor point of the box's centre. Both cameras see the
same ball, so P_1 = P_2. The heights z_1, z_2 that bring them nearest (the median distance over the chain, a grid
of STEP m and then a finer one) are the cameras' heights; where on the floor plan the cameras stand is kept from
the homography (a metre of that moves a floor ball's place by BALL_R / z of it, 7 cm at 1.4 m: the balls cannot
tell it, and all six numbers free run to wherever they are allowed).

Printed: the distance as it is and with the best heights, the heights within 5 % of the best (how well the balls
tell them: on 10/8 and 11/3 anything from 2 to 3.5 m does as well, and the homography's height stays), and the
chain's median height with both. --write puts the measured centre into calib_cam<N>.json ("camera": centre in the
file's own court metres, how it was measured) when the distance falls below GAIN of what it was;
centre_from_calibration takes it from there, and with it every tool that asks for a camera's centre. The chain was
made with the old centres: make it again (game.py) and run this once more to see that the heights stay.
"""
import json
import sys
from pathlib import Path

import numpy as np

import agree
import calib_check
import game

STEP, FINE = 0.1, 0.02
RANGE = (0.6, 5.0)
GAIN = 0.7
MOST = 8000                      # rows looked at (evenly taken)


def places(C: np.ndarray, p: np.ndarray, z: float | None = None) -> np.ndarray:
    """Where a camera at C (its height z if given) puts balls on the floor whose boxes' floor points are p (n, 2)."""
    z = C[2] if z is None else z
    return C[:2] + (1 - agree.BALL_R / z) * (p - C[:2])


def gap(C1, p1, C2, p2, z1: float | None = None, z2: float | None = None) -> float:
    return float(np.nanmedian(np.linalg.norm(places(C1, p1, z1) - places(C2, p2, z2), axis=1)))


def heights(C1, p1, C2, p2) -> tuple:
    """(z1, z2, gap, ((z1 low, z1 high), (z2 low, z2 high)) within 5 % of it)."""
    def scan(g1, g2):
        table = np.array([[gap(C1, p1, C2, p2, a, b) for b in g2] for a in g1])
        i, j = np.unravel_index(np.argmin(table), table.shape)
        return i, j, table
    g = np.arange(RANGE[0], RANGE[1] + 1e-9, STEP)
    i, j, table = scan(g, g)
    near = table <= 1.05 * table[i, j]
    spread = ((float(g[near.any(1)].min()), float(g[near.any(1)].max())), (float(g[near.any(0)].min()), float(g[near.any(0)].max())))
    f1 = np.arange(max(g[i] - STEP, RANGE[0]), g[i] + STEP + 1e-9, FINE)
    f2 = np.arange(max(g[j] - STEP, RANGE[0]), g[j] + STEP + 1e-9, FINE)
    a, b, fine = scan(f1, f2)
    return float(f1[a]), float(f2[b]), float(fine[a, b]), spread


def main():
    a = sys.argv[1:]
    write = "--write" in a
    a = [x for x in a if x != "--write"]
    opt = {"--from": 0.0, "--to": np.inf}
    for k in list(opt):
        if k in a:
            i = a.index(k)
            opt[k], a = float(a[i + 1]), a[:i] + a[i + 2:]
    c = np.load(a[2])
    t, shift = c["t"], float(c["shift"])
    cams = {name: game.Camera(i + 1, a[i]) for i, name in enumerate(game.CAMS)}
    k = np.flatnonzero((t >= opt["--from"]) & (t < opt["--to"]))
    k = k[np.linspace(0, len(k) - 1, min(len(k), MOST)).astype(int)]
    p1 = calib_check.floor(cams["cam1"], agree.centre(c["box1"])[k], t[k] + shift)
    p2 = calib_check.floor(cams["cam2"], agree.centre(c["box2"])[k], t[k])
    C1, C2 = cams["cam1"].C, cams["cam2"].C
    now = gap(C1, p1, C2, p2)
    z1, z2, best, spread = heights(C1, p1, C2, p2)
    high = lambda Ca, Cb: float(np.nanmedian(agree.rays.meet(Ca, p1, Cb, p2)[0][:, 2]))
    N1, N2 = np.r_[C1[:2], z1], np.r_[C2[:2], z2]
    print(f"{len(k)} rows of the chain; the two cameras' places of a ball on the floor are apart by (median)")
    print(f"   as it is       cam1 {C1[2]:.2f} m up, cam2 {C2[2]:.2f} m: {now:.2f} m; the chain's balls {high(C1, C2):.3f} m up (median)")
    print(f"   best heights   cam1 {z1:.2f} m up, cam2 {z2:.2f} m: {best:.2f} m; the chain's balls {high(N1, N2):.3f} m up (a ball's radius is {agree.BALL_R})")
    print(f"   within 5 % of the best: cam1 {spread[0][0]:.1f} - {spread[0][1]:.1f} m, cam2 {spread[1][0]:.1f} - {spread[1][1]:.1f} m")
    for name, N, p in (("cam1", N1, p1), ("cam2", N2, p2)):               # the focal length the balls' sizes tell
        box = c["box1" if name == "cam1" else "box2"][k]
        P = np.c_[places(N, p), np.full(len(p), agree.BALL_R)]
        f = np.nanmedian((box[:, 2] - box[:, 0] + box[:, 3] - box[:, 1]) / 2 * np.linalg.norm(P - N, axis=1) / (2 * agree.BALL_R))
        print(f"   {name}: boxes as wide as a ball at f = {f:.0f} px (the homography's {cams[name].f:.0f})")
    if best >= GAIN * now:
        print(f"the balls do not tell the heights better than the homography (under {GAIN} of the distance wanted): nothing to write")
        return
    if not write:
        print("--write puts these heights into the calibration files")
        return
    from futsal.pipeline.match import team_calib_dir
    for i, (name, N) in enumerate((("cam1", N1), ("cam2", N2))):
        path = Path(team_calib_dir(a[i])) / f"calib_cam{i + 1}.json"
        cal = json.loads(path.read_text(encoding="utf-8"))
        centre = np.array(cams[name].cals[len(cams[name].cals) // 2].centre)
        cal["camera"] = {"centre": [round(float(N[0] - centre[0]), 3), round(float(N[1] - centre[1]), 3), round(float(N[2]), 3)],
                         "source": "height from the floor balls of both cameras (research/ball3d/centres.py), place from the homography",
                         "homography_height": round(float(cams[name].C[2]), 3), "gap_m": [round(now, 3), round(best, 3)]}
        path.write_text(json.dumps(cal, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"-> {path}")


if __name__ == "__main__":
    main()
