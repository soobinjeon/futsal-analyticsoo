# 데이터 (저장소 밖)

영상, 모델, 데이터셋, 분석 결과는 git에 넣지 않고 `FUTSAL_DATA`(기본 `~/dataset/futsal`)에 둡니다. 코드는 `futsal.paths`로만 이 폴더를 찾습니다.
모든 영상과 사진에 사람이 나옵니다. **팀 밖으로 공유하지 않습니다.**

```
FUTSAL_DATA/
├── videos/<경기>/            경기 영상                                   FUTSAL_VIDEOS
├── models/<영역>/<버전>/     모델 파일 (configs/models.toml 이 가리킴)   FUTSAL_MODELS
├── datasets/                 학습 데이터셋, 채점 정답
├── runs/<경기>/<구간>/       분석 결과                                   FUTSAL_RUNS
│   └── train/<영역>/<버전>/  학습 결과 (training/)
└── service/                  분석 서버 기록 (service/app)
```

경기별 보정·시간 맞추기(작은 JSON)는 저장소의 `data/matches/<경기>/`에 있습니다 (`FUTSAL_MATCHES`).

## 지금 있는 것 (2026-12-04)

### videos/

| 경기 | 파일 | 내용 |
|---|---|---|
| `1008` | `20261008_170919.mp4` (cam1, 60fps), `20261008_171122.mp4` (cam2, 30fps) | 원본 |
| | `…_sync.mp4` 두 개 | 시작을 맞춘 사본 (스트림 복사). `data/matches/1008/sync.json` |
| `1103` | `20261103_165422_sync.mp4` (cam1), `20261103_165851_sync.mp4` (cam2) | 시작을 맞춘 사본만 (원본은 드라이브에 없음) |
| | `clips_1800-2000/` | 공 정답용 2분 클립 (18:00~20:00, 30fps 고정으로 다시 만듦, README.txt) |
| `1119` | `20261119_171610.mp4` | 한 카메라만. 보정 없음 |
| `1201` | `20261201_193838.mp4`, `20261201_194058.mp4` (둘 다 30fps, 144분·142분) | 원본. 밤(조명), 다른 구장. 시작을 맞춘 사본과 보정 없음 (2026-12-06 받음) |
| `1203` | `20261203_172120.mp4`, `20261203_172344.mp4` (둘 다 30fps, 68분·66분) | 원본. 해질 무렵에서 밤(조명), 10/8·11/03과 같은 구장. 시작을 맞춘 사본과 보정 없음 (2026-12-06 받음) |

### models/

`python -m futsal.models`가 파일과 체크섬을 확인합니다.

| 파일 | 목록 이름 | 출처 |
|---|---|---|
| `person/yolo26x.pt` | `person` | Ultralytics 공식 배포 (COCO) |
| `ball/ball_v3_s/` (`best.pt`, 학습 코드·설정·기록, `result_v3s.txt`, 전달 메모) | `ball` | 차재혁 2026-12-02 |
| `ball/ball_v1_s/best.pt` | `ball_v1` | 차재혁 2026-11-09 |
| `reid/osnet_ain_x1_0_msmt17.pt` | `reid` | boxmot (MSMT17) |
| `court/seg_best.ts` | `court_seg` | 윤호근 |

### datasets/

| 폴더 | 내용 | 쓰는 곳 |
|---|---|---|
| `ball_gt_1103/` | 11/03 18:00~20:00 두 카메라 0.5초마다 480장, 공 338개 (`gt_1103.csv`), 고정 물체 5곳 (`static_clusters.csv`) | 공 채점 (`training.ball.eval`). **학습에 넣지 않음** |
| `person_mot_1008/` | 10/8 cam1 원본 9:00~11:00, 29:00~31:00 두 클립 (각 1200장, 초당 10장). MOT 1.1 (`gt/gt.txt`: player 1~10, nonplayer 11~), 프레임 사진(`frames.zip`), SAM3 원본 라벨 | 선수 검출·추적 채점. **학습에 넣지 않음** |
| `court_seg_auto/` | 11/03·10/08 사진 4,457장의 코트 선 라벨 (보정값으로 자동, `court_seg_dataset.zip`) | 코트 선 분할 학습 (`training/court/`) |
| `ball/sources/` | 공 학습 원본 자리. **비어 있음**: 우리 사진 189장(SAM3 라벨)과 Roboflow v4는 차재혁 PC에 있음 | `training/ball/configs/v3_s.toml` |
| `00_읽어주세요.txt` | 라벨 데이터 전체 안내 (드라이브 원본) | |

주의 (`00_읽어주세요.txt`):
- 공 모델 v1·v3는 10/8 경기 0~35분 사진으로 학습했습니다. 이 구간(선수 추적 클립 둘 다 포함)으로 공 성능을 재면 실제보다 좋게 나옵니다.
- 선수 추적 정답은 SAM3 자동 라벨을 AI가 고친 것이고 사람이 끝까지 확인하지 않았습니다. cam1_0900 9번 선수의 930~1199프레임은 우리 검출기(YOLO26x) 박스로 채웠으니 검출기 학습에 쓰면 안 됩니다.

### runs/

| 폴더 | 내용 |
|---|---|
| `1103/drive_first14min/` | 11/03 처음 14분 추적 확인 영상 3개 (YOLO26s 960·1280, YOLO26x 1280). 예전 결과, 드라이브에서 받음 |
| `1103/phone_test/tracks_1103_12min.json` | 폰 앱 시험용 12분 위치 기록 |
| `1103/600-30/` | 구조 개편 뒤 확인 실행 (10:00부터 30초) |

## 팀 드라이브에서 받은 것의 자리

드라이브 폴더 이름(한글)을 그대로 두지 않고 위 구조로 옮겼습니다. 드라이브에 새 파일이 생기면 같은 규칙으로 둡니다.

| 드라이브 | 여기 |
|---|---|
| 풋살 영상 / 2026.MM.DD. 풋살영상 (싱크) / *.mp4 | `videos/<MMDD>/` (sync.json 은 `data/matches/<MMDD>/` 에 더 자세한 것이 있음) |
| 풋살 영상 / 2026.12.01. 풋살영상, 2026.12.03. 풋살영상 / *.mp4 | `videos/1201/`, `videos/1203/` (원본) |
| 풋살 영상 / 2026.11.03. 공 정답용 클립 | `videos/1103/clips_1800-2000/` |
| 1103 라벨링 + 새로운 학습모델 / ball_model_v3 | `models/ball/ball_v3_s/` |
| 1103 라벨링 + 새로운 학습모델 / gt_1103 | `datasets/ball_gt_1103/` |
| phone_models / ball_best.pt, osnet…pt, seg_best.ts | `models/ball/ball_v1_s/best.pt`, `models/reid/`, `models/court/` |
| 라벨링 데이터셋 / 선수추적_AI가고친정답_1008경기 | `datasets/person_mot_1008/` |
| 라벨링 데이터셋 / 코트선_자동라벨 | `datasets/court_seg_auto/` |
| 결과 / 2026.11.03. 추적 확인영상 (처음 14분) | `runs/1103/drive_first14min/` |
| phone_test | `runs/1103/phone_test/` |
