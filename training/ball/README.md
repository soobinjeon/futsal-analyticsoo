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

**정답 보강 (2026-12-06): 공 338 → 363개.** 정답은 SAM 3와 그때의 공 모델이 낸 후보를 사람이 확인한 것이라, 둘 다 못 찾은 공(발 밑의 작은 공, 흐려진 공)이 빠져 있었고 새 모델이 그런 공을 찾으면 오검출로 세어졌습니다. `training/ball/gt_more.py`가 새 모델이 찾았는데 정답과 다른 박스를 확인하는 페이지를 만들고(`page`), 확인 결과를 정답에 합칩니다(`merge`). 연속 프레임 모델 v5·v6의 박스 145개를 사람이 확인해 공 25개를 더하고 4개의 박스를 넓혔습니다. 사람이 판단하지 못한 박스 5개는 `gt_left_out.csv`에 있고 예비공처럼 세지 않습니다. 위 표는 보강 전 정답(`gt_1103.before_more.csv`)으로 잰 것입니다. 보강 뒤의 점수는 [docs/ball-3d.md](../../docs/ball-3d.md) 8절 "정답을 보강한 뒤".

**정답 늘리기 (`training/ball/gt_new.py`, 2026-12-08).** 11/03의 2분만으로는 모델 사이의 몇 개 차이를 가를 수 없어서, 다른 구간과 다른 날의 정답을 더 만듭니다. 영상의 몇 구간에서 두 카메라를 0.5초마다 잘라 두고, 경로(`research/ball3d/path.py`)가 찾은 공을 처음 박스로 놓은 페이지에서 사람이 고칩니다. 결과는 `eval.load_gt`가 그대로 읽는 폴더가 됩니다(`gt.csv`, 그리고 사람이 본 장면 목록 `gt_files.txt`). 방법과 구간은 [docs/ball-3d.md](../../docs/ball-3d.md) 18절.

```bash
python -m training.ball.gt_new cut   GT_DIR VIDEO1 VIDEO2 PTS1.npy PTS2.npy SHIFT 2760-2910,3450-3600 --path PATH.npz --cands C1.csv C2.csv
python -m training.ball.gt_new page  GT_DIR                       # gt_label.html을 고친 뒤 페이지만 다시
python -m training.ball.gt_new merge GT_DIR label_*.json [--write]  # 사람이 저장한 파일 → gt.csv, gt_files.txt
```

## 연속 프레임 모델 (`training/ball/seq`, 재설계 3단계)

연속 3프레임을 넣어 공 중심의 히트맵을 내는 작은 망입니다. 사람이 단 라벨 없이, 두 카메라 사슬이 만든 10/8의 사전 라벨(`research/ball3d/labels.py`)로 학습합니다. 방법과 점수는 [docs/ball-3d.md 8절](../../docs/ball-3d.md)에 있습니다.

```bash
python -m training.ball.seq.crops  VIDEO LABELS.npz cam1 CROPS_DIR            # 라벨 → 학습 조각 (카메라마다)
python -m training.ball.seq.train  CROPS_DIR OUT_DIR [--epochs 20]
python -m training.ball.seq.mine   MODEL.pt VIDEO LABELS.npz cam1 CROPS_DIR   # 모델이 화면 전체에서 틀리는 곳을 조각으로 더함
python -m training.ball.seq.score  MODEL.pt GT_DIR CACHE_DIR                  # 11/03 정답의 영상 프레임에서 채점
python -m training.ball.seq.detect MODEL.pt VIDEO OUT.csv                     # 영상 전체의 후보 (futsal.ball.detect와 같은 CSV)
python -m training.ball.seq.halfstep OLD.csv OUT.csv                         # v6까지의 60 fps 영상 후보를 제 프레임으로 (docs/ball-3d.md 12절)
python -m training.ball.seq.more_frames VIDEO CROPS_DIR cam1 [--reach 4]         # 이미 자른 조각에 앞뒤 2~4번째 프레임을 더함 (같은 조각, 같은 라벨)
python -m training.ball.seq.train  CROPS_DIR OUT_DIR --offsets -2,-1,0,1,2    # 모델이 보는 프레임을 바꿔 학습 (기본 -1,0,1)
python -m training.ball.seq.hidden cut VIDEO LABELS.npz cam1 SET_DIR          # 자리는 아는데 후보가 없던 공(가린 공·놓친 공)의 채점 세트
python -m training.ball.seq.hidden MODEL.pt SET_DIR                           # 그 세트에서 모델이 찾는 수
```

- 모델이 보는 프레임은 모델 파일에 `offsets`로 들어 있고(`-1,0,1`이 기본), `detect`·`score`·`hidden`이 그대로 따릅니다. 한 걸음보다 먼 프레임을 보는 모델을 `score`로 채점하려면 정답 프레임을 `score frames ... --reach 4`로 다시 자릅니다.

- 지금 등록된 모델은 11차(`ball_seq` = ball_seq_v11): 10차와 같은 망과 같은 세 촬영(10/8, 12/3, 12/1)에, 10차의 사슬과 고친 규칙으로 다시 만든 라벨. 문턱 0.4. 11/03 정답 2분 한 카메라 맞춤 342 / 오검출 45, 경로 326 / 9, 빼 둔 구간의 사슬 12/3 44 %, 12/1 36 % (docs/ball-3d.md 17절).
- 그 앞의 등록은 10차(ball_seq_v10): 9차 c와 같은 망(`--width 48,96,192,320`)을 10/8, 12/3, 12/1 세 촬영의 라벨로 학습. 문턱 0.4. 11/03 정답 2분 한 카메라 맞춤 340 / 오검출 41, 경로 330 / 5 (docs/ball-3d.md 16절). 여러 촬영의 조각은 한 폴더에 이름 앞머리를 달리한 링크로 모아 `train`에 준다.
- 그보다 앞은 9차 c(ball_seq_v9c): 8차와 같은 10/8 라벨에 망의 폭만 2배. 한 카메라 문턱 0.5에서 340 / 81(6차 327 / 43), 경로 325 / 9 (docs/ball-3d.md 8절 9차).
- 더 앞은 6차(ball_seq_v6): 틀린 곳 더하기(`mine.py`), 놓은 박스를 공으로(`--placed ball`), 한 카메라만 보는 공(`crops.py --followed`)을 넣고, 가만히 있는 후보(예비공·가로등)가 낀 쌍을 뺀 사슬의 라벨로 학습한 것. 11/03 한 카메라, 문턱 0.5에서 P 0.823 / R 0.905(옛 모델 P 0.821 / R 0.817).
- 11/03 정답 2분(영상 프레임 그대로): 문턱 0.5에서 P 0.833 / R 0.873(옛 모델 두 크기 합쳐 P 0.821 / R 0.817), 문턱 0.1에서 공의 96 %가 후보에 들어옴(옛 모델 87 %).
- 두 카메라 사슬에 넣으면 P 0.945 / R 0.666 → P 0.972 / R 0.707(후보 0.4 이상). 라벨은 P 0.942 / R 0.716 → P 0.943 / R 0.831.
- 조각과 모델 파일은 `FUTSAL_DATA/datasets/ball_seq`, `FUTSAL_RUNS/train/ball_seq`에 둡니다(조각은 사람이 찍힌 사진). **11/03은 채점용이므로 `crops.py`·`mine.py`에 주지 않습니다.**
- `configs/models.toml`에는 `ball_seq`로 두었고(없어도 되는 모델), 운영 파이프라인(`futsal.ball`)은 아직 ball_v3_s를 씁니다.
