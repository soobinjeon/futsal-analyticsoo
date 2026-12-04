# futsal-analytics

휴대폰 2대로 찍은 풋살 경기 영상에서 **선수와 공의 위치를 2D 지도에 올리고 이동거리·속도·히트맵을 계산**하는 시스템입니다.
분석은 서버(GPU PC)에서 하고, 결과는 앱 서버로 보냅니다. 폰 안에서 실시간으로 처리하는 것은 나중 일입니다.

![2D 지도 데모](docs/img/demo.png)

## 구조

```
futsal-analytics/
├── src/futsal/          분석 코어 (설치되는 패키지; 서비스와 모델 개발이 같이 씀)
│   ├── geometry/        코트 규격, 카메라 모델, 호모그래피, 보정 타임라인
│   ├── calib/           코트 보정: 카메라마다 두 호모그래피, 흰 선 맞춤, 경기 전체 추적, 자동 보정, 클릭 도구
│   ├── detect/          사람 검출 (person.py), ReID 특징 (reid.py)
│   ├── track/           선수 추적 v2: 카메라별 조각 → 두 카메라 짝 → 팀당 5+1 자리 (MILP)
│   ├── ball/            공: 검출 → 두 해상도 합치기 → 예비공 지우기 → 칼만 추적 → 코트 좌표, 두 카메라 경로 고르기
│   ├── analytics/       tracks.json 형식, 이동거리·속도·히트맵 지표, ID 사건 (events.py)
│   ├── pipeline/        경기 분석: match.py (영상 → 경기·보정·시간 차), analyze.py (영상 2개 → tracks.json, summary.json)
│   ├── viz/             확인용 그림·영상 (추적 확인 영상 trackview.py, 시간 맞추기, 촬영 점검, 공 두 카메라)
│   ├── sim/             배치·화각 시뮬레이터, 합성 경기
│   ├── sync.py          소리로 두 영상 시간 맞추기
│   ├── paths.py         데이터·모델·결과 폴더 (환경변수로 바꿈)
│   └── models.py        모델 이름 → 파일 (configs/models.toml)
├── training/            모델 개발 (설치되지 않음)
│   ├── court/           코트 키포인트·라인 분할: 데이터셋 만들기, 학습 노트북, 자동 보정 평가 (eval/)
│   ├── ball/v0/         예전 공 도구 (라벨링 프레임 뽑기, 조각 데이터셋, 학습)
│   └── eval/            정답 만들기 (SAM 3 자동 라벨 정리)
├── service/             서비스
│   ├── app/             개발용 분석 서버 (FastAPI). 아직 예전 경로를 씀 → 다음 단계에서 새 파이프라인으로
│   ├── app_server/      tracks.json 을 Playbook 앱 서버로 보내기
│   ├── viewer/          2D 지도 뷰어 (재생, 꼬리, 선수 기록, 히트맵, 공)
│   └── view.py          결과 하나를 뷰어로 열기 (python -m service.view)
├── configs/models.toml  모델 목록 (파일, 체크섬, 출처)
├── data/matches/        경기별 보정·시간 맞추기 (작은 JSON, git 으로 관리)
├── research/            연구 스크립트 (53분 전체, 추적기 비교, 정답 채점). 보관용
├── docs/                문서
└── tests/               테스트
```

**저장소 밖 (`FUTSAL_DATA`, 기본 `~/dataset/futsal`):**

| 폴더 | 내용 | 환경변수 |
|---|---|---|
| `videos/<경기>/` | 경기 영상 | `FUTSAL_VIDEOS` |
| `models/` | 모델 파일. 어떤 파일이 어디 있어야 하는지는 `configs/models.toml` | `FUTSAL_MODELS` |
| `datasets/` | 학습 데이터셋 | |
| `runs/<경기>/<구간>/` | 분석 결과 (`tracks.json`, `summary.json`, 확인 영상, 검출 캐시) | `FUTSAL_RUNS` |

경기별 보정 폴더는 `FUTSAL_MATCHES`로 바꿀 수 있습니다 (기본 `data/matches`). 자세한 것은 `src/futsal/paths.py` 맨 위 설명에 있습니다.

## 설치

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # GPU용 torch 먼저
pip install -e ".[vision,reid,calib,service,dev]"
pip install --no-deps "boxmot==12.0.2"                                              # ReID (이유는 pyproject.toml. 26.x 는 모듈 구조가 달라 안 됨)
python -m futsal.models                                                             # 모델 파일이 있는지 확인
```

- Python 3.11 이상.
- 클릭 보정 창(`python -m futsal.calib.calibrate`)은 화면이 있는 OpenCV가 필요해서 따로 만든 가상환경에서 돌립니다 (`pyproject.toml`의 `calib` 설명).
- ROS 같은 다른 환경이 `PYTHONPATH`를 잡고 있으면 pytest 플러그인이 섞입니다. 그때는 `env -u PYTHONPATH pytest`.

## 경기 분석

```bash
python -m futsal.pipeline.analyze --video <cam1.mp4> <cam2.mp4> --start 600 --duration 180 --ball-model ball
```

- 결과는 `FUTSAL_RUNS/<경기>/<시작초>-<길이초>/`에 생깁니다 (`--out`으로 바꿈).
- 모델은 `configs/models.toml`의 이름(`person`, `ball`)이나 파일 경로로 줍니다.
- 영상이 어느 경기의 몇 번 카메라인지, 두 카메라 시간 차, 경기 전체 보정은 `data/matches/<경기>/sync.json`에서 자동으로 찾습니다.

| 결과 파일 | 내용 |
|---|---|
| `tracks.json` | 선수별 위치(초당 10장)와 공. 형식은 `src/futsal/analytics/tracks.py` |
| `summary.json` | 선수별 이동거리·속도·보인 비율, 쓴 모델·보정·시간 차 |
| `events.csv` | ID가 경기장 한가운데서 생기거나 끊긴 순간 (ID가 바뀌었을 가능성이 큰 곳) |
| `trackview.mp4` | 사람이 확인하는 영상 (`--no-video`면 안 만듦, 나중에 `python -m futsal.viz.trackview <결과 폴더>`로 만들 수 있음) |

옵션 전체와 확인 방법은 [추적 결과 영상 만들기](docs/tracking-check.md)에 있습니다.

**2D 지도로 보기:** `python -m service.view <결과 폴더 또는 tracks.json>` → 출력된 주소를 브라우저로 엽니다 (이 PC에서만 열림).

## 새 경기 보정

```bash
python -m futsal.calib.auto_match <cam1.mp4> <cam2.mp4> --match <경기> --yes     # 클릭 없는 자동 보정
```

결과는 `data/matches/<경기>/`에 생깁니다. 자동 보정이 안 되면 클릭 보정(`futsal.calib.calibrate`)을 씁니다 ([보정 문서](docs/calibration.md)).

## 모델 개발

- 모델을 학습하면 `FUTSAL_MODELS` 아래에 두고 `configs/models.toml`에 이름·파일·체크섬·출처를 적습니다. 파이프라인은 이름으로만 찾습니다.
- 사람·공·ReID 학습 코드는 `training/`에 새로 만들 예정입니다. 지금은 코트 모델(`training/court/`)과 예전 공 도구(`training/ball/v0/`)만 있습니다.

## 테스트

```bash
pytest          # 영상·GPU 없이 돕니다
```

## 문서

- [지금까지 확인한 결과](docs/results.md), [예전 비교 기록](docs/validation-history.md)
- [추적 v2: 방법, 결과, 알게 된 것](docs/tracking-v2.md), [선수 ID 추적 조사](docs/tracking-survey.md)
- [코트 보정](docs/calibration.md), [공 검출·추적](docs/ball-tracking.md), [예전 공 도구](docs/ball-detection.md)
- [앱 ↔ 분석 연결](docs/app-connection.md)
- [촬영 가이드](docs/capture-guide.md), [10/8 촬영 기록](docs/capture-2026-10-08.md)
- [시뮬레이션](docs/simulation.md)
- 예전 계획 (폰 안에서 모두 처리): [시스템 구조](docs/architecture.md), [로드맵](docs/roadmap.md), [폰 검출 속도 측정](docs/phone-benchmark.md)
