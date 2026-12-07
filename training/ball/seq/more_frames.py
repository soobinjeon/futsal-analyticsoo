"""More frames for crops that are already cut: the same crops further back and further on in time.

    python -m training.ball.seq.more_frames VIDEO CROPS_DIR CAM [--reach 4] [--step 1]

crops.py and mine.py write three frames a crop (a detection step before, the frame, a step after). For a model that
sees more of the time (train.py --offsets: five frames, or frames further apart) the same crops are cut here from
the frames 2 .. REACH steps before and after, so that models with different frames are trained on the very same
crops and labels. For every file set of the camera in CROPS_DIR (<cam>_train, <cam>_val, mine.py's <cam>m_train,
<cam>m_val; their _at.npy says the frame and the corner of every crop):

CROPS_DIR/<set>_x<offset>.npy   (n, SIZE, SIZE, 3) uint8, BGR: the crops' place in the frame OFFSET steps away
                                (offset -REACH .. -2 and +2 .. +REACH, written with its sign)

A crop at the very start or end of the video, where that frame does not exist, gets the nearest frame it has.
STEP is the video's frames per detection step (1 on recordings of about 30 a second).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from .crops import SIZE


def offsets(reach: int) -> list:
    return [d for d in range(-reach, reach + 1) if abs(d) > 1]


def main():
    a = sys.argv[1:]
    opt = {"--reach": 4, "--step": 1}
    for k in list(opt):
        if k in a:
            i = a.index(k)
            opt[k], a = int(a[i + 1]), a[:i] + a[i + 2:]
    video, root, cam = a[0], Path(a[1]), a[2]
    reach, step = opt["--reach"], opt["--step"]
    stems = [Path(str(p)[:-7]) for p in sorted(root.glob(f"{cam}*_at.npy")) if p.name[len(cam):-7] in ("_train", "_val", "m_train", "m_val")]
    assert stems, f"no crops of {cam} in {root}"
    want, files, done = {}, {}, {}
    for stem in stems:
        at = np.load(f"{stem}_at.npy")
        for d in offsets(reach):
            files[stem, d] = np.lib.format.open_memmap(f"{stem}_x{d:+d}.npy", "w+", np.uint8, (len(at), SIZE, SIZE, 3))
            done[stem, d] = np.zeros(len(at), bool)
            for i, (f, x0, y0) in enumerate(at.tolist()):
                want.setdefault(f + d * step, []).append((stem, d, i, x0, y0))
        print(f"{stem.name}: {len(at)} crops", flush=True)
    cap, idx, end = cv2.VideoCapture(video), 0, max(want) if want else -1
    while idx <= end and cap.grab():
        if idx in want:
            ok, img = cap.retrieve()
            if ok:
                for stem, d, i, x0, y0 in want[idx]:
                    files[stem, d][i] = img[y0:y0 + SIZE, x0:x0 + SIZE]
                    done[stem, d][i] = True
        idx += 1
        if idx % 20000 == 0:
            print(f"   frame {idx} of {end}", flush=True)
    for stem in stems:                                               # the video's ends: the nearest frame there is
        x, lacking = np.load(f"{stem}_x.npy", mmap_mode="r"), 0
        for sign in (-1, 1):
            for d in sorted((d for d in offsets(reach) if d * sign > 0), key=abs):
                near = files[stem, d - sign] if abs(d) > 2 else None
                for i in np.flatnonzero(~done[stem, d]):
                    files[stem, d][i] = near[i] if near is not None else x[i, 1 + sign]
                    lacking += 1
        for d in offsets(reach):
            files[stem, d].flush()
        print(f"   {stem.name}: {len(offsets(reach))} files written, {lacking} frames beyond the video's ends filled with the nearest", flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
