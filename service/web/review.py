"""Reading a game's result bundle for the review page, with the corrections applied (docs/service-spec.md 2.5).

The bundle is never changed. A correction is a row of the edits table, applied in order when the data is read:

    merge  {"a": A, "b": B}          B is A from now on (refused when they stand in two places at the same time)
    split  {"person": P, "t": T}     P from T on is a new person
    swap   {"a": A, "b": B, "t": T}  from T on, A's rows are B's and B's are A's
    remove {"person": P}             P is not a player (kept, shown apart)
    ball   {"t0": T0, "t1": T1}      the ball's places between T0 and T1 are wrong (dropped)

A person's number after the corrections is a label per original row and grid frame: merge relabels, split and
swap relabel from a frame on. Joints follow the same labels (a joint row has its person and its grid frame k).
The numbers of new people from split are 10000 + the edit's id, so they stay the same on every read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from service.web.bundle import RATE, person_stats

KINDS = ("merge", "split", "swap", "remove", "ball")
SCORE = 0.3                 # joints below this score are sent as -1
_cache: dict = {}


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    key = (str(path), path.stat().st_mtime)
    if key not in _cache:
        for k in [k for k in _cache if k[0] == str(path)]:
            del _cache[k]
        with np.load(path) as z:
            _cache[key] = {k: z[k] for k in z.files}
    return _cache[key]


class Game:
    """One game's bundle with the corrections applied."""

    def __init__(self, folder: Path, edits: list[dict], offset: float):
        self.folder = Path(folder)
        self.offset = offset
        self.manifest = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        p = _load(self.folder / "people.npz")
        self.t = p["t"]
        self.person = p["person"]
        self.x0, self.y0 = p["x"], p["y"]
        self.ball = _load(self.folder / "ball.npz")
        jf = self.manifest["files"].get("joints")
        self.joints_file = self.folder / jf if jf else None
        self.issues = json.loads((self.folder / "issues.json").read_text(encoding="utf-8")) \
            if (self.folder / "issues.json").exists() else []
        self.edits = edits
        self.apply()

    # ---- corrections ----
    def k_of(self, t: float) -> int:
        return int(np.clip(np.searchsorted(self.t, t - 1e-6), 0, len(self.t)))

    def apply(self) -> None:
        lab = np.repeat(self.person[:, None], len(self.t), axis=1).astype(np.int64)
        self.removed: set = set()
        self.ball_cut: list = []
        for e in self.edits:
            p, kind = e["payload"], e["kind"]
            if kind == "merge":
                lab[lab == p["b"]] = p["a"]
                self.removed.discard(p["b"])
            elif kind == "split":
                k = self.k_of(p["t"])
                sub = lab[:, k:]
                sub[sub == p["person"]] = 10000 + e["id"]
            elif kind == "swap":
                k = self.k_of(p["t"])
                sub = lab[:, k:]
                a, b = sub == p["a"], sub == p["b"]
                sub[a], sub[b] = p["b"], p["a"]
            elif kind == "remove":
                self.removed.add(p["person"])
            elif kind == "ball":
                self.ball_cut.append((p["t0"], p["t1"]))
        self.labels = lab
        ids = sorted({int(v) for v in np.unique(lab)})
        self.ids = np.array(ids, np.int64)
        n, T = len(ids), len(self.t)
        self.x = np.full((n, T), np.nan, np.float32)
        self.y = np.full((n, T), np.nan, np.float32)
        row = {v: i for i, v in enumerate(ids)}
        for r in range(len(self.person)):                       # first original row with a place wins
            for v in np.unique(lab[r]):
                m = (lab[r] == v) & np.isfinite(self.x0[r])
                i = row[int(v)]
                free = m & ~np.isfinite(self.x[i])
                self.x[i, free], self.y[i, free] = self.x0[r, free], self.y0[r, free]
        self.row = row

    def conflict(self, a: int, b: int, near: float = 1.5) -> list[float]:
        """Times at which A and B (after the corrections so far) both have a place more than `near` m apart."""
        if a not in self.row or b not in self.row:
            return []
        ia, ib = self.row[a], self.row[b]
        d = np.hypot(self.x[ia] - self.x[ib], self.y[ia] - self.y[ib])
        bad = np.nan_to_num(d, nan=0.0) > near
        return [float(v) for v in self.t[bad]]

    def clock(self, t: float) -> str:
        """t (cam1's clock) as the page shows it: minutes:seconds.tenths from the game's start."""
        s = round(max(t - (float(self.t[0]) if len(self.t) else 0.0), 0.0), 1)
        return f"{int(s // 60)}:{s - 60 * (s // 60):04.1f}"

    # ---- what the page reads ----
    def people(self, names: dict) -> list[dict]:
        out = []
        for v in self.ids.tolist():
            i = self.row[v]
            s = person_stats(self.t, self.x[i], self.y[i])
            info = names.get(v, {})
            out.append({"id": v, **s, "removed": v in self.removed or bool(info.get("not_player")),
                        "player_id": info.get("player_id"), "team": info.get("team"), "new": v >= 10000})
        return out

    def timeline(self) -> dict:
        """Per person the seen stretches (1 s grid), the ball's, and the issues: the whole game at a glance."""
        step = int(RATE)
        out = {}
        for v in self.ids.tolist():
            seen = np.isfinite(self.x[self.row[v]])
            sec = seen[: len(seen) // step * step].reshape(-1, step).any(axis=1)
            out[str(v)] = _runs(sec, float(self.t[0]) if len(self.t) else 0.0)
        ball = []
        if self.ball is not None and len(self.ball["t"]) and len(self.t):
            t0 = float(self.t[0])
            n = int(np.ceil(self.t[-1] - t0)) + 1
            has = np.zeros(n, bool)
            bt, placed = self.ball["t"], np.isfinite(self.ball["xyz"][:, 0])
            ok = placed & ~self._cut(bt)
            has[np.clip(((bt[ok] - t0) // 1).astype(int), 0, n - 1)] = True
            ball = _runs(has, t0)
        return {"start": float(self.t[0]) if len(self.t) else 0.0, "end": float(self.t[-1]) if len(self.t) else 0.0,
                "people": out, "ball": ball, "issues": self.issues}

    def _cut(self, t: np.ndarray) -> np.ndarray:
        m = np.zeros(len(t), bool)
        for a, b in self.ball_cut:
            m |= (t >= a) & (t <= b)
        return m

    def window(self, t0: float, t1: float, joints: bool = True) -> dict:
        """Places, the ball and the skeletons from t0 to t1 (cam1's clock)."""
        k0, k1 = self.k_of(t0), self.k_of(t1)
        r2 = lambda a: [None if not np.isfinite(v) else round(float(v), 2) for v in a]  # noqa: E731
        people = {"t0": float(self.t[k0]) if k0 < len(self.t) else t0, "rate": RATE,
                  "ids": self.ids.tolist(),
                  "x": [r2(self.x[i, k0:k1]) for i in range(len(self.ids))],
                  "y": [r2(self.y[i, k0:k1]) for i in range(len(self.ids))]}
        out = {"from": t0, "to": t1, "people": people, "ball": None, "joints": None}
        if self.ball is not None:
            b = self.ball
            sel = (b["t"] >= t0) & (b["t"] < t1)
            sel &= ~self._cut(b["t"])
            out["ball"] = {"t": [round(float(v), 4) for v in b["t"][sel]],
                           "xyz": [r2(v) for v in b["xyz"][sel]], "how": b["how"][sel].tolist(),
                           "box1": [r2(v) for v in b["box1"][sel]], "box2": [r2(v) for v in b["box2"][sel]]}
        if joints and self.joints_file is not None:
            out["joints"] = self.skeletons(t0, t1)
        return out

    def skeletons(self, t0: float, t1: float) -> dict:
        z = _load(self.joints_file)
        if z is None:
            return {}
        out = {}
        orig = {int(v): i for i, v in enumerate(self.person.tolist())}
        for cam in ("cam1", "cam2"):
            if cam + "_t" not in z:
                continue
            t = z[cam + "_t"] + (self.offset if cam == "cam2" else 0.0)       # onto cam1's clock
            sel = np.flatnonzero((t >= t0) & (t < t1))
            if not len(sel):
                out[cam] = {"t": [], "person": [], "kp": []}
                continue
            person = z[cam + "_person"][sel]
            # the row's grid frame in this game's grid: the joints' k counts from the linker's start
            k = np.clip(np.searchsorted(self.t, float(z["start"]) + z[cam + "_k"][sel] / float(z["rate"]) - 1e-6),
                        0, len(self.t) - 1)
            rows = np.array([orig.get(int(p), -1) for p in person])
            lab = np.where(rows >= 0, self.labels[np.maximum(rows, 0), k], person)
            kp = z[cam + "_kp"][sel]
            xy = np.round(kp[:, :, :2]).astype(np.int32)
            xy[kp[:, :, 2] < SCORE] = -1                                  # a joint the model is not sure of
            out[cam] = {"t": [round(float(v), 3) for v in t[sel]], "person": lab.tolist(),
                        "kp": xy.reshape(len(sel), -1).tolist()}           # x0 y0 x1 y1 ... in the original pixels
        return out


def _runs(mask: np.ndarray, t0: float) -> list[list[float]]:
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append([t0 + i, t0 + j + 1])
            i = j + 1
        else:
            i += 1
    return out


def check_edit(game: Game, kind: str, payload: dict) -> str | None:
    """Why an edit cannot be made, or None."""
    if kind not in KINDS:
        return f"종류: {KINDS}"
    ids = set(game.ids.tolist())
    if kind == "merge":
        a, b = payload.get("a"), payload.get("b")
        if a not in ids or b not in ids or a == b:
            return "합칠 두 사람의 번호가 맞지 않습니다"
        clash = game.conflict(a, b)
        if clash:
            return (f"두 사람이 같은 시각에 다른 곳에 있습니다: {len(clash) / RATE:.1f}초 동안, 처음 {game.clock(clash[0])}"
                    + (f", 마지막 {game.clock(clash[-1])}" if len(clash) > 1 else "") + ". 그 시각에서 먼저 나누십시오")
    elif kind in ("split", "swap"):
        need = ["person"] if kind == "split" else ["a", "b"]
        if any(payload.get(k) not in ids for k in need) or not isinstance(payload.get("t"), (int, float)):
            return "사람 번호와 시각(t)이 필요합니다"
        if kind == "swap" and payload["a"] == payload["b"]:
            return "서로 다른 두 사람이어야 합니다"
    elif kind == "remove":
        if payload.get("person") not in ids:
            return "그런 사람이 없습니다"
    elif kind == "ball":
        if not all(isinstance(payload.get(k), (int, float)) for k in ("t0", "t1")) or payload["t1"] <= payload["t0"]:
            return "t0 < t1 이 필요합니다"
    return None
