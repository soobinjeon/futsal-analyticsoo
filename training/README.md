# 모델 개발 (training/)

분석 파이프라인(`src/futsal/`)이 쓰는 모델을 만드는 곳입니다. 설치되는 패키지가 아니고, 저장소 맨 위에서 `python -m training.…`으로 돌립니다.
학습 방법과 모델 구조는 앞으로 바꿀 예정이라, 여기서는 **어느 영역이든 같은 흐름**만 정해 둡니다.

```
데이터 원본 ──dataset──▶ 데이터셋 ──train──▶ 학습 결과 ──eval──▶ 점수 ──register──▶ 모델 폴더 + configs/models.toml
(FUTSAL_DATA/datasets/<영역>/sources)  (datasets/<영역>/<이름>)  (FUTSAL_RUNS/train/<영역>/<이름>)        (FUTSAL_MODELS/<영역>/<이름>)
```

| 단계 | 명령 | 하는 일 |
|---|---|---|
| 데이터셋 | `python -m training.<영역>.dataset <설정>` | 설정의 `[dataset]`대로 원본을 모아 학습 형식(YOLO)으로 만듦 |
| 학습 | `python -m training.train <설정>` | 데이터셋이 없으면 만들고, `[train]`대로 Ultralytics 학습 |
| 채점 | `python -m training.<영역>.eval <모델>` | 학습에 쓰지 않은 경기의 정답으로 점수. 모델은 파일이나 `configs/models.toml` 이름 |
| 등록 | `python -m training.register <영역> <best.pt> --version <이름>` | 모델 폴더로 복사하고 `configs/models.toml`에 파일·체크섬·출처를 적음 |

- 설정은 `training/<영역>/configs/<이름>.toml` 하나가 모델 버전 하나입니다 (`name`, `area`, `[dataset]`, `[train]`, `[eval]`). 공통 코드는 `training/common.py`.
- 파이프라인은 모델을 **이름으로만** 찾습니다 (`person`, `ball`, `reid`, `court_seg`). 같은 이름으로 등록하면 파이프라인이 새 모델을 쓰고, 다른 이름(`--entry ball_v4`)으로 등록하면 보관만 합니다. 등록 뒤 `python -m futsal.models`로 확인합니다.
- 채점 정답은 학습에 넣지 않습니다. 학습 데이터를 만들 때 정답 경기·구간이 섞이지 않았는지 확인합니다.
- 그래픽 메모리 8GB(RTX 4060 Ti)에서는 큰 모델(YOLO26x)을 1280으로 학습하기 어렵습니다 (차재혁: RTX 5060에서 1에폭 3.9시간). `batch`를 줄이거나 작은 모델로 먼저 봅니다.

## 영역

| 영역 | 파이프라인 이름 | 지금 모델 | 채점 정답 | 지금 점수 | 있는 것 |
|---|---|---|---|---|---|
| [ball/](ball/) | `ball` | ball_v3_s (YOLO26s, 우리 사진 + Roboflow) | `datasets/ball_gt_1103` (11/03, 공 338개) | imgsz 1920: P 0.822 R 0.858 | 데이터셋·학습·채점·등록. 학습 원본은 아직 없음 |
| [person/](person/) | `person` | YOLO26x COCO 그대로 | `datasets/person_mot_1008` (10/8 cam1, 선수 ID) | AP50 0.984, R 0.986 | 데이터셋·채점, 학습 설정은 시작점 (학습 클립 없음) |
| [reid/](reid/) | `reid` | OSNet-AIN (MSMT17) 그대로 | 같은 선수 ID 정답 | rank-1 0.90~0.94, 노란 조끼 팀 mAP 0.68~0.75 | 채점만 |
| [pose/](pose/) | (아직 등록 안 함) | 없음. 기준선은 YOLO26s-pose를 한 사람 사진으로 학습 | 사람이 확인한 관절 정답(`service.label.joints`), 두 카메라 광선 | 아직 없음 | 사전 라벨에서 데이터셋 만들기, 학습 설정, 채점 |
| [court/](court/) | `court_seg`, `court_keypoint` | 라인 분할 (윤호근) | `court/eval/` | | 데이터셋 만들기, Colab 노트북 (`datasets/court_seg_auto`) |

`ball/v0/`은 예전 공 도구(라벨링 프레임 뽑기, 조각 데이터셋), `eval/sam3_gt.py`는 SAM 3로 정답 후보를 만드는 도구입니다.
