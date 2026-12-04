"""Model weights by name.

configs/models.toml lists every model the pipeline uses: its file under futsal.paths.models(), sha256, where it
came from. Code asks for a name ("person", "ball", "reid", "court_seg", "court_keypoint"); a command line may give a
name or a file path.

    resolve("ball")            -> <models>/ball/ball_v3_s/best.pt
    resolve("my/weights.pt")   -> that file, if it exists (else <models>/my/weights.pt)
    resolve("yolo26x.pt")      -> the bare name when nothing matches (Ultralytics downloads its own models)

    python -m futsal.models            what is listed, what is present, whether the checksum matches
"""
from __future__ import annotations

import hashlib
import os
import sys
import tomllib
from pathlib import Path

from futsal import paths


def registry_path() -> Path:
    return Path(os.environ.get("FUTSAL_MODEL_REGISTRY") or paths.repo() / "configs" / "models.toml")


def registry() -> dict[str, dict]:
    p = registry_path()
    if not p.is_file():
        return {}
    with open(p, "rb") as f:
        return tomllib.load(f)


def path(name: str) -> Path:
    """Where the listed model `name` should be (whether or not it is there yet)."""
    reg = registry()
    if name not in reg:
        raise KeyError(f"모델 목록({registry_path()})에 '{name}'이 없습니다. 있는 이름: {', '.join(reg) or '없음'}")
    return paths.models() / reg[name]["file"]


def resolve(name_or_path: str) -> str:
    """A weights file for a model name or a path; see the module docstring."""
    p = Path(name_or_path).expanduser()
    if p.is_file():
        return str(p)
    reg = registry()
    if name_or_path in reg:
        entry = reg[name_or_path]
        f = paths.models() / entry["file"]
        if f.is_file():
            return str(f)
        if entry.get("fallback"):
            return entry["fallback"]
        raise FileNotFoundError(f"모델 '{name_or_path}' 파일이 없습니다: {f} (출처: {entry.get('source', '?')})")
    under = paths.models() / name_or_path
    if under.is_file():
        return str(under)
    return name_or_path


def sha256(file: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(file, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    reg = registry()
    print(f"모델 목록 {registry_path()}\n모델 폴더 {paths.models()}\n")
    bad = 0
    for name, e in reg.items():
        f = paths.models() / e["file"]
        if not f.is_file():
            state = f"없음 → {e['fallback']} 를 씀 (자동으로 받음)" if e.get("fallback") else "없음"
            bad += not e.get("fallback") and not e.get("optional")
        elif e.get("sha256") and sha256(f) != e["sha256"]:
            state, bad = "체크섬 다름", bad + 1
        else:
            state = "있음" + ("" if e.get("sha256") else " (체크섬 없음)")
        print(f"  {name:15s} {state:28s} {e['file']}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
