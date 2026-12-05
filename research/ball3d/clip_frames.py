"""Which frame of the whole video is the N-th frame of a clip cut from it (docs/ball-3d.md section 6).

    python research/ball3d/clip_frames.py CLIP1.csv CLIP2.csv VIDEO1.csv VIDEO2.csv PTS1.npy PTS2.npy CLIP_START OUT.json

The ball ground truth is on pictures of a 2-minute clip (30 a second, cut at CLIP_START seconds). The whole videos do
not have exactly 30 frames a second, so the clip's N-th frame is not the video's frame at CLIP_START + N / 30: for
cam1 of 11/03 it is the frame 0.03-0.05 s before that. Here the frame is found from what the ball model saw: a moving
candidate of the clip's frame is in the same place (EQUAL px) only in the same frame of the video. The clip is the
video's frames in order with one left out now and then, so the frame is CLIP_START's + N + a number that only grows.
Around every STEP-th clip frame the number with the most equal boxes in +-SPAN frames is taken, if it is clear (at
least CLEAR boxes and twice the next number's); a frame between two places with different numbers takes the one its
own +-NEAR frames agree with.

OUT.json: {"cam1": [the video's result number for every clip frame], "cam2": [...], "lag": {cam: [video time - clip
time of every clip frame]}};
game.py and labels.py take it in place of CLIP_START (--gt GT_DIR OUT.json).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import game  # noqa: E402

CONF, EQUAL, MOVED = 0.3, 1.5, 3.0
STEP, SPAN, CLEAR, NEAR = 15, 45, 5, 7
OFFSETS = range(-8, 20)


def moving(boxes: list, n: int) -> np.ndarray:
    """The candidates of clip frame n that are not in the same place in the next frame."""
    A = boxes[n][boxes[n][:, 4] >= CONF]
    if n + 1 >= len(boxes) or not len(A):
        return A[:0]
    B = boxes[n + 1]
    if not len(B):
        return A[:0]                                 # nothing to compare with: do not count it
    return A[np.abs(A[:, None, :4] - B[None, :, :4]).max(-1).min(1) > MOVED]


def equal(mv: list, bv: list, k0: int, off: int, lo: int, hi: int) -> int:
    """How many moving boxes of the clip frames lo..hi are in the video's results k0 + frame + off."""
    s = 0
    for m in range(max(lo, 0), min(hi, len(mv))):
        k = k0 + m + off
        if len(mv[m]) and 0 <= k < len(bv) and len(bv[k]):
            s += int((np.abs(mv[m][:, None, :4] - bv[k][None, :, :4]).max(-1).min(1) < EQUAL).sum())
    return s


def frames_of(clip_boxes: list, tv: np.ndarray, bv: list, start: float) -> tuple:
    """([clip frame] -> the video's result number, [(clip frame, frames ahead of start + N)] where it was clear)."""
    n_clip = len(clip_boxes)
    k0 = int(np.argmin(np.abs(tv - start)))
    mv = [moving(clip_boxes, n) for n in range(n_clip)]
    clear = []
    for n in range(0, n_clip, STEP):
        score = {off: equal(mv, bv, k0, off, n - SPAN, n + SPAN) for off in OFFSETS}
        best = sorted(score, key=score.get)[::-1]
        if score[best[0]] >= CLEAR and score[best[0]] >= 2 * score[best[1]]:
            clear.append((n, best[0]))
    at = np.array([n for n, _ in clear])
    frames = []
    for n in range(n_clip):
        i = int(np.searchsorted(at, n, side="right"))
        before, after = clear[max(i - 1, 0)], clear[min(i, len(clear) - 1)]
        off = before[1]
        if after[1] != before[1]:                    # the step is between the two places: this frame's own boxes say
            s0, s1 = (equal(mv, bv, k0, o, n - NEAR, n + NEAR + 1) for o in (before[1], after[1]))
            off = after[1] if s1 > s0 or (s1 == s0 and after[0] - n < n - before[0]) else before[1]
        frames.append(k0 + n + off)
    return frames, clear


def main():
    a = sys.argv[1:]
    start, out = float(a[6]), {"lag": {}}
    for i, cam in enumerate(game.CAMS):
        pts = np.load(a[4 + i])
        tv, bv = game.results([a[2 + i]], pts)
        n_clip = len({line.split(",")[0] for line in open(a[i], encoding="utf-8-sig")}) - 1      # different t, less the header
        _, bc = game.results([a[i]], np.arange(n_clip) / 30.0)
        frames, clear = frames_of(bc, tv, bv, start)
        lag = tv[frames] - (start + np.arange(n_clip) / 30.0)
        out[cam], out["lag"][cam] = frames, [round(float(v), 4) for v in lag]
        print(f"{cam}: {n_clip} clip frames, clear at {len(clear)} of {len(range(0, n_clip, STEP))} places; the clip skips "
              f"{frames[-1] - frames[0] - (n_clip - 1)} of the video's frames; video time - clip time {lag.min():+.3f}..{lag.max():+.3f} s "
              f"(median {np.median(lag):+.3f})")
    Path(a[7]).write_text(json.dumps(out))
    print("->", a[7])


if __name__ == "__main__":
    main()
