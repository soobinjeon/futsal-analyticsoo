"""Shared by every model area (person, ball, reid, court): configs, folders, YOLO training and registering a model.

A training config is a TOML file in training/<area>/configs/:

    name = "ball_v3_s"            # the model version; folders and the registry entry use it
    area = "ball"                 # training/<area>
    [dataset] ...                 # what training/<area>/dataset.py builds (FUTSAL_DATA/datasets/<area>/<dataset.name>)
    [train] ...                   # Ultralytics train() arguments (model = the starting weights)
    [eval] ...                    # what training/<area>/eval.py scores

Folders (futsal.paths): datasets under FUTSAL_DATA/datasets, training runs under FUTSAL_RUNS/train/<area>/<name>,
registered models under FUTSAL_MODELS/<area>/<name>/.
"""
from __future__ import annotations

import json
import re
import shutil
import tomllib
from datetime import date
from pathlib import Path

from futsal import models, paths


def load_config(path: str | Path) -> dict:
    p = Path(path)
    with open(p, "rb") as f:
        cfg = tomllib.load(f)
    for key in ("name", "area"):
        if key not in cfg:
            raise ValueError(f"{p}: '{key}' 가 없습니다")
    cfg["_path"] = str(p.resolve())
    return cfg


def dataset_dir(area: str, name: str) -> Path:
    return paths.datasets() / area / name


def source_dir(path: str) -> Path:
    """A dataset source: absolute, or relative to FUTSAL_DATA/datasets."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else paths.datasets() / p


def run_dir(area: str, name: str) -> Path:
    return paths.runs() / "train" / area / name


def train_yolo(cfg: dict, data_yaml: Path, log=print) -> Path:
    """Ultralytics training with cfg["train"] (model = starting weights, a registry name or file); returns best.pt."""
    from ultralytics import YOLO
    args = dict(cfg.get("train", {}))
    start = args.pop("model")
    try:
        start = models.resolve(start)
    except (KeyError, FileNotFoundError):
        pass                                               # an Ultralytics name (yolo26s.pt) it downloads itself
    out = run_dir(cfg["area"], cfg["name"])
    log(f"학습: {start} → {out} ({data_yaml})")
    YOLO(start).train(data=str(data_yaml), project=str(out.parent), name=out.name, exist_ok=True, **args)
    best = out / "weights" / "best.pt"
    if not best.exists():
        raise RuntimeError(f"학습이 끝났는데 {best} 가 없습니다")
    shutil.copy(cfg["_path"], out / "config.toml")
    return best


# ---------------------------------------------------------------- registry (configs/models.toml)

def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    return json.dumps(str(v), ensure_ascii=False)


def write_registry(entries: dict[str, dict], path: Path | None = None) -> None:
    """configs/models.toml again from `entries`, keeping the comment block at the top (entries hold flat values)."""
    path = path or models.registry_path()
    text = path.read_text(encoding="utf-8")
    header = text[:text.index("\n[")] if "\n[" in text else text.rstrip("\n")
    order = ("file", "sha256", "fallback", "optional", "source", "note", "metrics")
    out = [header.rstrip("\n"), ""]
    for name, e in entries.items():
        out.append(f"[{name}]")
        for k in sorted(e, key=lambda k: (order.index(k) if k in order else len(order), k)):
            out.append(f"{k} = {_toml_value(e[k])}")
        out.append("")
    path.write_text("\n".join(out), encoding="utf-8")


def register(entry: str, weights: str | Path, area: str, version: str, source: str, note: str = "",
             metrics: dict | None = None, extra_files: list[Path] = (), log=print) -> Path:
    """Copy `weights` to FUTSAL_MODELS/<area>/<version>/<file name> with `extra_files` (config, results), and point the
    registry entry `entry` at it with its sha256. Other entries are kept; an existing entry's other keys too."""
    src = Path(weights)
    dest_dir = paths.models() / area / version
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)
    for f in extra_files:
        if Path(f).exists():
            shutil.copy2(f, dest_dir / Path(f).name)
    if metrics:
        (dest_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    entries = models.registry()
    e = dict(entries.get(entry, {}))
    e.update(file=dest.relative_to(paths.models()).as_posix(), sha256=models.sha256(dest),
             source=f"{source} ({date.today().isoformat()})")
    if note:
        e["note"] = note
    entries[entry] = e
    write_registry(entries)
    log(f"등록: {entry} → {dest} (sha256 {e['sha256'][:12]}…)")
    return dest


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)
