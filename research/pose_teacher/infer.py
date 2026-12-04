"""Pose teacher candidates (docs/redesign.md, step 0) on the person boxes of an analysis run.

    python research/pose_teacher/infer.py OUT_DIR MODEL RUN_DIR [RUN_DIR ...]
    MODEL: sapiens1b | rtmw-x | yolo-pose | student:<weights of training/pose> (written as student-<training run>)

RUN_DIR: a run of futsal.pipeline.analyze with det_cam1/2.json (boxes at 10 Hz). Every box with conf >= MIN_CONF is
cut out of its video frame and given to the model (top-down); the one-stage yolo-pose sees the whole frame and its
people are matched to the boxes by IoU. Writes OUT_DIR/<match>_<window>_<model>_<cam>.npy: (boxes of the file, 23, 3)
= x, y in video pixels and the model's score, NaN for boxes that were not run. The 23 points are COCO's 17 and the
6 foot points of COCO-WholeBody (NAMES). Needs a GPU; sapiens1b is CC BY-NC 4.0 (labelling only, not shipped).
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from futsal import paths
from futsal.detect import person as detect

NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist",
         "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
         "l_big_toe", "l_small_toe", "l_heel", "r_big_toe", "r_small_toe", "r_heel"]
MIN_CONF = 0.5


def video_of(run: Path, cam: str) -> str:
    v = Path(json.loads((run / "summary.json").read_text())["inputs"]["videos"][cam])
    return str(paths.videos() / v.parent.name / v.name)      # the run may have been made on another machine


class Sapiens:
    """facebook/sapiens-pose-1b (308 Goliath points; the 23 we keep by index), TorchScript, 1024 x 768 crops."""
    IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    W, H, PAD = 768, 1024, 1.25

    def __init__(self, batch: int = int(os.environ.get("SAPIENS_BATCH", "24"))):     # 2 fits an 8 GB card
        import torch
        from huggingface_hub import hf_hub_download
        p = hf_hub_download("facebook/sapiens-pose-1b-torchscript", "sapiens_1b_goliath_best_goliath_AP_639_torchscript.pt2")
        self.torch, self.batch = torch, batch
        self.m = torch.jit.load(p).cuda().eval()
        self.mean = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1).cuda()
        self.std = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1).cuda()

    def __call__(self, frame, boxes):
        torch, W, H = self.torch, self.W, self.H
        crops, S = [], []
        for x1, y1, x2, y2 in boxes:
            cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * self.PAD, (y2 - y1) * self.PAD
            w = max(w, h * W / H)                                  # the crop keeps the model's aspect
            s = W / w
            M = np.array([[s, 0, W / 2 - s * cx], [0, s, H / 2 - s * cy]])
            crops.append(cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR))
            S.append((s, M[0, 2], M[1, 2]))
        out = []
        for i in range(0, len(crops), self.batch):
            x = torch.from_numpy(np.stack(crops[i:i + self.batch])).cuda().permute(0, 3, 1, 2)[:, [2, 1, 0]].float()
            with torch.inference_mode():
                hm = self.m((x - self.mean) / self.std)[:, self.IDX].float()
            n, k, hh, ww = hm.shape
            score, idx = hm.reshape(n, k, -1).max(-1)
            py, px = (idx // ww), (idx % ww)
            # quarter-cell step towards the higher neighbour
            pad = torch.nn.functional.pad(hm, (1, 1, 1, 1), mode="replicate")
            g = lambda dy, dx: pad.reshape(n, k, -1).gather(2, ((py + 1 + dy) * (ww + 2) + (px + 1 + dx)).unsqueeze(-1)).squeeze(-1)
            fx = px.float() + 0.25 * torch.sign(g(0, 1) - g(0, -1))
            fy = py.float() + 0.25 * torch.sign(g(1, 0) - g(-1, 0))
            xin, yin = fx / (ww - 1) * (W - 1), fy / (hh - 1) * (H - 1)
            out.append(torch.stack([xin, yin, score], -1).cpu().numpy())
        kp = np.concatenate(out)
        for j, (s, tx, ty) in enumerate(S):
            kp[j, :, 0] = (kp[j, :, 0] - tx) / s
            kp[j, :, 1] = (kp[j, :, 1] - ty) / s
        return kp


class RTMW:
    """RTMW-x (COCO-WholeBody 133 points, the first 23 are ours), 384 x 288, ONNX through rtmlib. Apache-2.0."""
    URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/"
           "rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip")

    def __init__(self):
        import torch  # noqa: F401  (loads the CUDA libraries onnxruntime needs)
        from rtmlib import RTMPose
        self.m = RTMPose(self.URL, model_input_size=(288, 384), backend="onnxruntime", device="cuda")
        print("  rtmw providers:", self.m.session.get_providers(), flush=True)

    def __call__(self, frame, boxes):
        kp, sc = self.m(frame, bboxes=[list(map(float, b)) for b in boxes])
        return np.concatenate([kp[:, :23], sc[:, :23, None]], 2)


class YoloPose:
    """Ultralytics one-stage pose (COCO 17, no foot points) on the whole frame; its people matched to the boxes."""

    def __init__(self, weights: str = "yolo26x-pose.pt", imgsz: int = 1920):
        from ultralytics import YOLO
        self.m, self.imgsz = YOLO(weights), imgsz

    def __call__(self, frame, boxes):
        r = self.m.predict(frame, imgsz=self.imgsz, conf=0.1, verbose=False)[0]
        out = np.full((len(boxes), 23, 3), np.nan)
        if r.boxes is None or not len(r.boxes):
            return out
        pb, pk = r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()
        b = np.asarray(boxes, float)
        ix1, iy1 = np.maximum(b[:, None, 0], pb[None, :, 0]), np.maximum(b[:, None, 1], pb[None, :, 1])
        ix2, iy2 = np.minimum(b[:, None, 2], pb[None, :, 2]), np.minimum(b[:, None, 3], pb[None, :, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        area = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
        iou = inter / (area(b)[:, None] + area(pb)[None] - inter)
        for i, j in enumerate(iou.argmax(1)):
            if iou[i, j] > 0.5 and iou[:, j].argmax() == i:
                out[i, :17] = pk[j]
        return out


class Student:
    """A student trained by training/pose (one person per picture, 23 joints, the score says "seen")."""

    def __init__(self, weights: str):
        from ultralytics import YOLO
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))          # training/ is not an installed package
        from training.pose import dataset, eval as pose_eval
        self.m, self.d, self.e = YOLO(weights), dataset, pose_eval

    def __call__(self, frame, boxes):
        Ms = [self.d.crop_matrix(b) for b in boxes]
        kp = self.e.predict(self.m, [cv2.warpAffine(frame, M, (self.d.W, self.d.H), flags=cv2.INTER_LINEAR) for M in Ms], self.d.H)
        for k, M in zip(kp, Ms):
            k[:, 0], k[:, 1] = (k[:, 0] - M[0, 2]) / M[0, 0], (k[:, 1] - M[1, 2]) / M[0, 0]
        return kp


MODELS = {"sapiens1b": Sapiens, "rtmw-x": RTMW, "yolo-pose": YoloPose}


def run_camera(model, det_file: Path, video: str) -> np.ndarray:
    dets, meta = detect.load(str(det_file))
    out = np.full((len(dets), 23, 3), np.nan, np.float32)
    by = {}
    for i, d in enumerate(dets):
        if d.conf >= MIN_CONF and d.box is not None:
            by.setdefault(d.frame, []).append(i)
    cap = cv2.VideoCapture(video)
    if meta["start"] > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, meta["start"] * 1000)       # as detect.detect_video: frame 0 is here
    i, last, off = 0, max(by), 0.0
    while i <= last and cap.grab():
        if i in by:
            ok, frame = cap.retrieve()
            if not ok:
                break
            off = max(off, abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - dets[by[i][0]].t))
            out[by[i]] = model(frame, [dets[j].box for j in by[i]])
        i += 1
    cap.release()
    if off > 0.02:
        raise RuntimeError(f"{video}: frames are {off:.3f} s off the detection file's (another decoder?)")
    return out


def main():
    out, name = Path(sys.argv[1]), sys.argv[2]
    out.mkdir(parents=True, exist_ok=True)
    if name.startswith("student:"):                                # student:<weights>, files named "student-<run>"
        weights = Path(name.split(":", 1)[1]).expanduser()
        name = "student-" + (weights.parents[1].name if weights.parent.name == "weights" else weights.stem).replace("_", "-")
        model = Student(str(weights))
    else:
        model = MODELS[name]()
    for run in map(Path, sys.argv[3:]):
        for cam in ("cam1", "cam2"):
            kp = run_camera(model, run / f"det_{cam}.json", video_of(run, cam))
            np.save(out / f"{run.parent.name}_{run.name}_{name}_{cam}.npy", kp)
            done = np.isfinite(kp[:, 0, 0])
            print(f"{run.parent.name}/{run.name} {cam} {name}: {int(done.sum())} of {len(kp)} boxes", flush=True)


if __name__ == "__main__":
    main()
