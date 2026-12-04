"""Put a trained model where the pipeline finds it: FUTSAL_MODELS/<area>/<version>/ and the configs/models.toml entry
(file, sha256, source, note). The pipeline asks for models by entry name only (person, ball, reid, court_seg ...), so
registering under an existing name switches the pipeline to the new model; under a new name it is only kept.

    python -m training.register ball runs/train/ball/ball_v4_s/weights/best.pt --version ball_v4_s \
        --metrics runs/train/ball/ball_v4_s/metrics.json [--entry ball_v4] [--note "..."]

Check afterwards: python -m futsal.models
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.common import register


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m training.register", description="학습한 모델을 모델 폴더와 configs/models.toml 에 등록")
    ap.add_argument("area", help="영역: person, ball, reid, court")
    ap.add_argument("weights", help="학습 결과 파일 (best.pt 등)")
    ap.add_argument("--version", required=True, help="모델 버전 이름 (FUTSAL_MODELS/<영역>/<버전>/), 예: ball_v4_s")
    ap.add_argument("--entry", default=None, help="configs/models.toml 의 이름 (기본: 영역 이름. 파이프라인이 이 이름으로 찾음)")
    ap.add_argument("--source", default=None, help="출처 (기본: 학습 폴더)")
    ap.add_argument("--note", default="", help="무엇인가 (데이터, 설정, 점수)")
    ap.add_argument("--metrics", default=None, help="채점 결과 JSON (training.<영역>.eval --out)")
    a = ap.parse_args(argv)
    w = Path(a.weights)
    if not w.is_file():
        ap.error(f"파일이 없습니다: {w}")
    run = w.parent.parent if w.parent.name == "weights" else w.parent     # Ultralytics: <run>/weights/best.pt
    metrics = json.loads(Path(a.metrics).read_text(encoding="utf-8")) if a.metrics else None
    register(a.entry or a.area, w, a.area, a.version, a.source or f"학습 {run}", a.note, metrics,
             extra_files=[run / "config.toml", run / "results.csv", run / "args.yaml"])


if __name__ == "__main__":
    main()
