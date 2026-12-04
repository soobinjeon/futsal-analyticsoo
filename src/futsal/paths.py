"""Where things live. Code and small hand-made match data are in the repository; big files are outside it.

    repo()      the checkout this package runs from (editable install: pip install -e .)
    matches()   per-match calibration and sync, one folder per match: <match>/calib_cam<N>.json, H_cam<N>*.json,
                sync.json. Small JSON made by hand or by futsal.calib, kept in git.
                FUTSAL_MATCHES, default <repo>/data/matches
    data()      big files, outside git                                      FUTSAL_DATA, default ~/dataset/futsal
    videos()    match videos, <match>/<file>.mp4                            FUTSAL_VIDEOS, default <data>/videos
    models()    model weights, as configs/models.toml lists them            FUTSAL_MODELS, default <data>/models
    datasets()  training datasets                                           <data>/datasets
    runs()      analysis results, <match>/<run>/tracks.json ...             FUTSAL_RUNS, default <data>/runs

Each is read from the environment on every call, so a test or a shell can point it elsewhere.
"""
from __future__ import annotations

import os
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]


def _env(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v).expanduser() if v else default


def repo() -> Path:
    return _REPO


def data() -> Path:
    return _env("FUTSAL_DATA", Path("~/dataset/futsal").expanduser())


def matches() -> Path:
    return _env("FUTSAL_MATCHES", _REPO / "data" / "matches")


def videos() -> Path:
    return _env("FUTSAL_VIDEOS", data() / "videos")


def models() -> Path:
    return _env("FUTSAL_MODELS", data() / "models")


def datasets() -> Path:
    return data() / "datasets"


def runs() -> Path:
    return _env("FUTSAL_RUNS", data() / "runs")
