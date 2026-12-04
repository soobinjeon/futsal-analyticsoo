"""SAM 3 video tracking of "person" as a pre-labeller (docs/redesign.md, step 0): boxes, masks and ids inside a clip.

    python research/sam3_teacher/run.py OUT_DIR IMGSZ SOURCE [SOURCE ...]

SOURCE is one of
  CLIP_DIR                      a tracking ground-truth clip (frames.zip, e.g. FUTSAL_DATA/datasets/person_mot_1008/cam1_0900)
  CLIP_DIR+VIDEO,OFFSET,EVERY   the same clip at a higher frame rate: every EVERY-th frame of VIDEO, whose time is the
                                clip's frames.csv pts minus OFFSET seconds (name <clip>x<N>, N frames per clip frame;
                                the .txt holds the clip's own frames only, numbered as in the ground truth)
  RUN_DIR:cam                   a run of futsal.pipeline.analyze: the frames its detection file was made from
The frames are written once as OUT_DIR/clips/<name>.mp4 (x264, crf 14: the predictor only takes a video file), then
tracked with the text prompt "person". IMGSZ is the square side the frame is stretched to (a multiple of 14; the model
was trained at 1008); a letter behind it picks the tracking settings (SETTINGS below: 1008 the ones the team used
before, 1008m SAM 3's own, 1008n those without re-conditioning). Writes per source and size
  <name>_sam3_<imgsz>.txt    MOT rows: frame (1-based), id, x, y, w, h, score, 1, 1.0
  <name>_sam3_<imgsz>.npz    rows (frame, id, x1, y1, x2, y2, score), off, bits: the mask of row i inside its box is
                             np.unpackbits(bits[off[i]:off[i + 1]])[:h * w].reshape(h, w), h, w = the box's integer size
  <name>_sam3_<imgsz>.json   settings, frames per second, peak GPU memory, and for a run its stride (det frame = (frame - 1) * stride)
Needs a GPU, the SAM 3 checkpoint (FUTSAL_DATA/models/sam3/sam3.pt) and imageio-ffmpeg.
"""
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

from futsal import paths

RATE = 10
SEARCH_S = 1.0
# Tracking settings, chosen by a letter behind IMGSZ:
#   (none) TEAM  what training/eval/sam3_gt.py used, on Ultralytics' defaults (keep-alives in frames at RATE)
#   m      META  the values of SAM 3's own video model (build_sam3_video_model in facebookresearch/sam3), which
#                Ultralytics' defaults leave out: a detection joins a track at IoU 0.1 instead of 0.5 and starts a new
#                one only above 0.7, tracks that are unmatched or doubles in their first 15 frames are removed, and
#                every 16th frame the tracks are conditioned again on the detections
#   n            META without that re-conditioning, which makes the GPU memory grow with every frame
TEAM = dict(max_num_objects=40, init_trk_keep_alive=10, max_trk_keep_alive=30)
META = dict(max_num_objects=40, score_threshold_detection=0.5, assoc_iou_thresh=0.1, det_nms_thresh=0.1, new_det_thresh=0.7,
            hotstart_delay=15, hotstart_unmatch_thresh=8, hotstart_dup_thresh=8, min_trk_keep_alive=-1, max_trk_keep_alive=30,
            init_trk_keep_alive=30, suppress_overlapping_based_on_recent_occlusion_threshold=0.7, fill_hole_area=16,
            recondition_every_nth_frame=16, masklet_confirmation_enable=False, decrease_trk_keep_alive_for_empty_masklets=False)
SETTINGS = {"": TEAM, "m": META, "n": {**META, "recondition_every_nth_frame": -1}}


def denser(clip: Path, video: str, offset: float, every: int, mp4: Path) -> dict:
    """Every `every`-th frame of the video over the clip's span, starting on the clip's first frame. That frame is
    the video frame within SEARCH_S of where OFFSET puts it whose picture is closest (brightness and contrast taken
    out: the clips' jpgs are darker than what OpenCV decodes); the time from first to last frame is checked."""
    with open(clip / "frames.csv") as f:
        pts = [float(r.split(",")[3]) - offset for r in f.read().split()[1:]]
    with zipfile.ZipFile(clip / "frames.zip") as z:
        first = cv2.imdecode(np.frombuffer(z.read(min(n for n in z.namelist() if n.endswith(".jpg"))), np.uint8), cv2.IMREAD_COLOR)

    def flat(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[::2, ::2].astype(np.float32)
        return (g - g.mean()) / g.std()

    ref = flat(first)
    cap = cv2.VideoCapture(video)
    native = max(1, int(round((cap.get(cv2.CAP_PROP_FPS) or 30.0) / RATE)))
    assert native % every == 0, f"{native} video frames per clip frame is not a multiple of {every}"
    step, want = native // every, (len(pts) - 1) * (native // every) + 1
    cap.set(cv2.CAP_PROP_POS_MSEC, (pts[0] - 3.0) * 1000)
    d, k = {}, 0                                                   # pass 1: which frame after the seek is the first one
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > pts[0] + SEARCH_S:
            break
        if t >= pts[0] - SEARCH_S:
            d[k] = float(np.abs(flat(cap.retrieve()[1]) - ref).mean())
        k += 1
    k = min(d, key=d.get)
    print(f"  {clip.name}: first frame found, difference {d[k]:.3f} (the frames next to it {d.get(k - 1, np.nan):.3f}, {d.get(k + 1, np.nan):.3f})", flush=True)
    assert d[k] < min(d.get(k - 1, 9), d.get(k + 1, 9)), "the clip's first frame is at the edge of the search span"
    cap.set(cv2.CAP_PROP_POS_MSEC, (pts[0] - 3.0) * 1000)          # pass 2: the same seek, then count
    for _ in range(k):
        cap.grab()
    enc, n, i, times = encoder(mp4, first.shape[1], first.shape[0], RATE * step), 0, 0, []
    while n < want:
        ok, frame = cap.read()
        assert ok, f"the video ended after {n} of {want} frames"
        if i % every == 0:
            enc.stdin.write(frame.tobytes())
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
            n += 1
        i += 1
    cap.release()
    enc.stdin.close()
    assert enc.wait() == 0, "ffmpeg failed"
    off = max(abs((times[j * step] - times[0]) - (pts[j] - pts[0])) for j in range(len(pts)))
    assert off < 0.003, f"the video's frames run up to {off:.4f} s off the clip's"
    return {"frames": n, "gt_step": step}


def encoder(out: Path, w: int, h: int, rate: int = RATE):
    import imageio_ffmpeg
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{w}x{h}", "-r", str(rate), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                             "-crf", "14", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)


def clip_of(source: str, clips: Path) -> tuple[str, Path, dict]:
    """(name, mp4, info) of a source; the mp4 is made if it is not there yet."""
    run = cam = dense = None
    if "+" in source:
        source, dense = source.split("+", 1)
        video, offset, every = dense.split(",")
        cap = cv2.VideoCapture(video)
        native = max(1, int(round((cap.get(cv2.CAP_PROP_FPS) or 30.0) / RATE)))
        cap.release()
        name = f"{Path(source).name}x{native // int(every)}"
    elif ":" in source:
        run, cam = source.rsplit(":", 1)
        run = Path(run)
        name = f"{run.parent.name}_{run.name}_{cam}"
    else:
        name = Path(source).name
    mp4, side = clips / f"{name}.mp4", clips / f"{name}.json"
    if mp4.exists() and side.exists():
        return name, mp4, json.loads(side.read_text())
    clips.mkdir(parents=True, exist_ok=True)
    if dense:
        info = denser(Path(source), video, float(offset), int(every), mp4)
        side.write_text(json.dumps(info))
        return name, mp4, info
    if run is None:
        with zipfile.ZipFile(Path(source) / "frames.zip") as z:
            names = sorted(n for n in z.namelist() if n.endswith(".jpg"))
            enc = None
            for n in names:
                img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
                enc = enc or encoder(mp4, img.shape[1], img.shape[0])
                enc.stdin.write(img.tobytes())
        info = {"frames": len(names)}
    else:
        meta = json.loads((run / f"det_{cam}.json").read_text())["meta"]
        v = Path(json.loads((run / "summary.json").read_text())["inputs"]["videos"][cam])
        cap = cv2.VideoCapture(str(paths.videos() / v.parent.name / v.name))
        stride = max(1, int(round((cap.get(cv2.CAP_PROP_FPS) or 30.0) / meta["rate"])))
        if meta["start"] > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, meta["start"] * 1000)           # as detect.detect_video: frame 0 is here
        end, i, n, enc = meta["start"] + meta["duration"], 0, 0, None
        while cap.grab() and cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 <= end:
            if i % stride == 0:
                ok, img = cap.retrieve()
                if not ok:
                    break
                enc = enc or encoder(mp4, img.shape[1], img.shape[0])
                enc.stdin.write(img.tobytes())
                n += 1
            i += 1
        cap.release()
        info = {"frames": n, "stride": stride, "start": meta["start"]}
    enc.stdin.close()
    assert enc.wait() == 0, "ffmpeg failed"
    side.write_text(json.dumps(info))
    return name, mp4, info


def track(mp4: Path, imgsz: int, kind: str, stem: Path, info: dict):
    import torch
    from ultralytics.models.sam import SAM3VideoSemanticPredictor
    step = info.get("gt_step", 1)
    settings = SETTINGS[kind]
    if not kind:
        settings = {k: v * step if k.endswith("keep_alive") else v for k, v in TEAM.items()}        # the same seconds
    pred = SAM3VideoSemanticPredictor(overrides=dict(model=str(paths.models() / "sam3" / "sam3.pt"), quantize=16, imgsz=imgsz,
                                                     save=False, verbose=False), **settings)
    torch.cuda.reset_peak_memory_stats()
    rows, bits, off, removed_at, t0 = [], [], [0], {}, time.time()
    for i, r in enumerate(pred(source=str(mp4), text=["person"], stream=True)):
        for tid in pred.inference_state["tracker_metadata"]["metadata"]["removed_obj_ids"]:
            removed_at.setdefault(int(tid), i + 1)
        if r.boxes is None or not len(r.boxes):
            continue
        b = r.boxes.data.cpu().numpy()                                       # x1, y1, x2, y2, id, score, class
        m = r.masks.data.cpu().numpy().astype(bool) if r.masks is not None else None
        for j, (x1, y1, x2, y2, tid, sc, _) in enumerate(b):
            xa, ya, xb, yb = int(x1), int(y1), max(int(x2), int(x1) + 1), max(int(y2), int(y1) + 1)
            rows.append((i + 1, int(tid), xa, ya, xb, yb, float(sc)))
            p = np.packbits(m[j, ya:yb, xa:xb]) if m is not None else np.zeros(0, np.uint8)
            bits.append(p)
            off.append(off[-1] + len(p))
        if i % 100 == 0:
            print(f"  {stem.name}: frame {i + 1}, {len(b)} objects, {(i + 1) / (time.time() - t0):.2f} frames/s, "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    dt = time.time() - t0
    rows = np.array(rows, float).reshape(-1, 7)
    # Ultralytics gives every frame at once; SAM 3 itself holds the output back for the hotstart frames, so a track
    # it removes is never shown in the frames just before. The same here: those rows are dropped.
    hold = settings.get("hotstart_delay", 0)
    keep = np.array([fr < removed_at.get(int(tid), 1e9) - hold for fr, tid in rows[:, :2]], bool)
    if not keep.all():
        cut = np.concatenate([np.arange(off[i], off[i + 1]) for i in np.flatnonzero(keep)])
        bits, off = [np.concatenate(bits)[cut]], np.concatenate([[0], np.cumsum(np.diff(off)[keep])]).tolist()
        rows = rows[keep]
    np.savez_compressed(f"{stem}.npz", rows=rows, off=np.array(off), bits=np.concatenate(bits) if bits else np.zeros(0, np.uint8))
    with open(f"{stem}.txt", "w") as f:
        for fr, tid, x1, y1, x2, y2, sc in rows:
            if (int(fr) - 1) % step == 0:
                f.write(f"{(int(fr) - 1) // step + 1},{int(tid)},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{sc:.3f},1,1.0\n")
    out = {**info, "imgsz": imgsz, **settings, "seconds": round(dt, 1), "fps": round(info["frames"] / dt, 2),
           "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1), "boxes": len(rows), "removed_at": removed_at,
           "removed_rows": int((~keep).sum()),
           "ids": len(set(rows[:, 1])) if len(rows) else 0}
    Path(f"{stem}.json").write_text(json.dumps(out))
    print(f"{stem.name}: {out}", flush=True)
    del pred
    torch.cuda.empty_cache()


def main():
    out, size = Path(sys.argv[1]), sys.argv[2]
    out.mkdir(parents=True, exist_ok=True)
    for source in sys.argv[3:]:
        name, mp4, info = clip_of(source, out / "clips")
        track(mp4, int(size.rstrip("mn")), size.lstrip("0123456789"), out / f"{name}_sam3_{size}", info)


if __name__ == "__main__":
    main()
