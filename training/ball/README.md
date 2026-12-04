# 공 검출 모델

파이프라인 이름 `ball` (`configs/models.toml`). 공 체인(`futsal.ball`: 검출 → 두 해상도 합치기 → 예비공 지우기 → 칼만 추적)의 첫 단계입니다.

```bash
python -m training.train training/ball/configs/v3_s.toml                        # 데이터셋 만들기 + 학습
python -m training.ball.eval FUTSAL_RUNS/train/ball/ball_v3_s/weights/best.pt --out metrics.json
python -m training.register ball <best.pt> --version <이름> --metrics metrics.json
```

## 데이터 원본 (`FUTSAL_DATA/datasets/ball/sources/`)

| 폴더 | 내용 | 형식 |
|---|---|---|
| `ours/` | 우리 영상에서 뽑아 라벨링한 사진 약 150장. **팀 드라이브에 없음** (차재혁 PC `C:\futsal\ball_dataset\yolo`) | `images/{train,val}`, `labels/{train,val}` |
| `roboflow_futsal_ball_v4/` | Roboflow Universe "Futsal Ball detection" v4 (David Carvalho, **CC BY 4.0**: 모델을 내보낼 때 출처 표기). 실내 풋살 2052장 | Roboflow YOLO 내보내기 (`train/`, `valid/`) |

새 라벨링 사진은 `training/ball/v0`(`python -m training.ball.v0 frames …`)로 영상에서 뽑고, 라벨링한 뒤 `ours/`에 더하거나 새 원본 폴더로 만들어 설정의 `[[dataset.sources]]`에 한 줄 더합니다.

## 채점 (`training.ball.eval`)

정답: `FUTSAL_DATA/datasets/ball_gt_1103` — 11/03 경기 18:00~20:00, 두 카메라 0.5초마다 480장, 공 338개 (나머지 142장은 공이 안 보임을 확인). 어느 모델도 이 경기로 학습하지 않았습니다.
신뢰도 0.25 이상 박스를 IoU 0.3 이상이면 맞춤으로 셉니다. 공이 없는 사진의 박스도 오검출이고, 라인 밖에 세워 둔 예비공(`static_clusters.csv`, 22px 안) 박스는 진짜 공이라 세지 않습니다 (파이프라인은 `futsal.ball.static`이 지움). 이렇게 세면 ball_v3_s 점수가 `result_v3s.txt`와 똑같이 나옵니다.

| 모델 | imgsz | 정답 | 맞춤 | 오검출 | P | R | F1 |
|---|---|---|---|---|---|---|---|
| ball_v1_s | 1280 | 338 | 256 | 91 | 0.738 | 0.757 | 0.747 |
| ball_v1_s | 1920 | 338 | 284 | 160 | 0.640 | 0.840 | 0.726 |
| ball_v3_s | 1280 | 338 | 272 | 18 | 0.938 | 0.805 | 0.866 |
| ball_v3_s | 1920 | 338 | 290 | 63 | 0.822 | 0.858 | 0.839 |

(`result_v3s.txt`, 2026-12-02. 공 체인 끝까지 거친 점수는 v3 1920에서 338개 중 300개 = 88.8%.)
검출만 본 점수이고, 파이프라인에서는 cam2의 예비공(라인 밖 공)을 `futsal.ball.static`이 지웁니다.
