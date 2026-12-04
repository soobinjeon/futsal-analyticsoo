"""Train a detection model from a config (Ultralytics YOLO): builds the dataset if it is not there yet, trains, and
says how to score and register the result.

    python -m training.train training/ball/configs/v3_s.toml [--rebuild]
"""
from __future__ import annotations

import argparse
import importlib

from training.common import dataset_dir, load_config, run_dir, train_yolo


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m training.train", description="설정 파일대로 데이터셋을 만들고 YOLO 학습")
    ap.add_argument("config", help="training/<영역>/configs/<이름>.toml")
    ap.add_argument("--rebuild", action="store_true", help="데이터셋이 있어도 다시 만듦")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    area = cfg["area"]
    data_yaml = dataset_dir(area, cfg["dataset"]["name"]) / "data.yaml"
    if a.rebuild or not data_yaml.exists():
        data_yaml = importlib.import_module(f"training.{area}.dataset").build(cfg)
    best = train_yolo(cfg, data_yaml)
    print(f"\n학습 끝: {best}")
    print(f"채점:   python -m training.{area}.eval {best} --out {run_dir(area, cfg['name']) / 'metrics.json'}")
    print(f"등록:   python -m training.register {area} {best} --version {cfg['name']} "
          f"--metrics {run_dir(area, cfg['name']) / 'metrics.json'}")


if __name__ == "__main__":
    main()
