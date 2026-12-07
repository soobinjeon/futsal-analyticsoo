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
├── training/            모델 개발 (설치되지 않음): 데이터셋 → 학습 → 채점 → 등록
│   ├── ball/            공 검출: 데이터셋, 설정(configs/), 11/03 정답 채점. v0/ 은 예전 도구
│   ├── person/          사람 검출: 데이터셋(MOT 클립), 10/8 선수 정답 채점
│   ├── reid/            선수 외형 특징: 같은 선수 찾기 채점
│   ├── pose/            관절 23점 학생 모델: 사전 라벨에서 데이터셋, 학습 설정, 채점
│   ├── court/           코트 키포인트·라인 분할: 데이터셋 만들기, 학습 노트북, 자동 보정 평가 (eval/)
│   ├── eval/            정답 만들기 (SAM 3 자동 라벨 정리)
│   └── train.py, register.py, common.py   공통: 설정대로 학습, 모델 등록
├── service/             서비스
│   ├── app/             분석 서버 (FastAPI): 영상 올리기·연결 → 보정 → 분석 → 결과. 명령줄과 같은 함수를 부름
│   ├── app_server/      tracks.json 을 Playbook 앱 서버로 보내기
│   ├── viewer/          2D 지도 뷰어 (재생, 꼬리, 선수 기록, 히트맵, 공)
│   ├── label/           라벨 확인 도구: 묶음에 선수 이름 붙이기 (names), 관절 표본 확인 (joints). docs/prelabel.md
│   ├── view.py          결과 하나를 뷰어로 열기 (python -m service.view)
│   └── hub.py           한 화면에서 보기: 작업 상태, 결과, 사람이 확인할 일, 모델·데이터, GPU (python -m service.hub)
├── configs/models.toml  모델 목록 (파일, 체크섬, 출처)
├── data/matches/        경기별 보정·시간 맞추기 (작은 JSON, git 으로 관리)
├── research/            연구 스크립트. 재설계의 것: prelabel/ (사전 라벨), inview/ (새 추적: 연결기, 경기 전체 결과), bev_review/ (코트 위치), ball3d/ (공: 두 카메라 일치), pose_teacher/, sam3_teacher/. 그 밖은 보관용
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

경기별 보정 폴더는 `FUTSAL_MATCHES`로 바꿀 수 있습니다 (기본 `data/matches`). 지금 무엇이 어디 있는지는 [데이터](docs/data.md)에 있습니다.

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

## 한 화면에서 보기 (허브)

```bash
python -m service.hub            # → http://127.0.0.1:8100/  (이 PC에서만 열림)
```

| 칸 | 내용 |
|---|---|
| 사람이 확인할 일 | 묶음에 이름 붙이기, 관절 표본 확인이 얼마나 됐는지. "열기"를 누르면 그 도구가 뜸 |
| 돌고 있는 작업 | 기록 파일마다 대기 / 도는 중 / 끝 / 오류, 마지막으로 기록한 때, 기록 끝부분. 다른 기계의 작업도 봄 |
| 결과 | `tracks.json`이 있는 폴더마다 2D 지도와 확인 영상 |
| GPU | 클러스터 GPU의 전력·온도·사용률·메모리, 한도를 넘으면 빨간색 |
| 모델과 데이터 | 모델 목록의 파일이 있는지, 학습 결과, 데이터셋 폴더 |

무엇을 볼지는 `FUTSAL_DATA/hub/hub.json`에 적습니다(기계 이름이 들어가므로 저장소 밖). `python -m service.hub init`이 빈 파일을 만들고, 형식은 `service/hub.py` 맨 위에 있습니다. 작업은 `python -m service.hub add <이름> <기록 파일> [--on <기계>] [--what <설명>]`으로 올립니다.

## 새 경기 보정

```bash
python -m futsal.calib.auto_match <cam1.mp4> <cam2.mp4> --match <경기> --yes     # 클릭 없는 자동 보정
```

결과는 `data/matches/<경기>/`에 생깁니다. 자동 보정이 안 되면 클릭 보정(`futsal.calib.calibrate`)을 씁니다 ([보정 문서](docs/calibration.md)). 폰이 골대 옆 구석에 있어 코너가 화면 밖이면 흰 직선으로 기준을 잡는 `futsal.calib.line_anchor`, 촬영 중 폰이 돌아갔으면 `futsal.calib.chain`을 씁니다(12/1, 12/3이 이렇게 보정됨).

## 분석 서버

명령줄과 같은 흐름(영상 → 보정 → 분석 → 결과)을 HTTP로 엽니다. 작업은 하나씩 차례로 돌고, 기록은 `FUTSAL_DATA/service/`에 남습니다.

```bash
uvicorn service.app.main:app --host 127.0.0.1 --port 8000          # 뷰어: http://127.0.0.1:8000/viewer/
```

```bash
B=http://127.0.0.1:8000
curl -X POST $B/api/matches -H 'content-type: application/json' -d '{"id": "1103"}'
curl -X POST $B/api/matches/1103/videos/1/link -H 'content-type: application/json' -d '{"path": "/abs/cam1.mp4"}'   # 2도 같이
curl -X POST $B/api/matches/1103/calibrate -H 'content-type: application/json' -d '{"approve": false}'   # 후보만
#   GET $B/api/matches/1103/cameras/1/overlay 로 빨간 선이 흰 선 위에 있는지 보고
curl -X POST $B/api/matches/1103/calibrate -H 'content-type: application/json' -d '{"approve": true}'    # 경기 전체 보정
curl -X POST $B/api/matches/1103/analyze -H 'content-type: application/json' -d '{"start": 600, "duration": 180, "ball": true}'
curl $B/api/matches/1103                                             # 상태, 보정, 결과, 작업
```

- 영상은 올리거나(`PATCH .../videos/{cam}?name=…`, 끊겨도 이어서 올림) 이 PC에 이미 있는 파일을 연결합니다. 올린 영상은 `FUTSAL_VIDEOS/<경기>/`, 보정은 `data/matches/<경기>/`, 결과는 `FUTSAL_RUNS/<경기>/`로 가서 명령줄로 만든 것과 섞여 쓰입니다.
- 보정이 이미 있는 경기(예: 1103)는 영상만 연결하면 바로 분석할 수 있습니다.
- API 전체는 `service/app/main.py` 맨 위에 있습니다. **로그인이 없으므로** 127.0.0.1이나 믿을 수 있는 망에만 엽니다.

## 모델 개발

```bash
python -m training.ball.eval ball                                   # 지금 공 모델을 11/03 정답으로 채점
python -m training.train training/ball/configs/v3_s.toml           # 설정대로 데이터셋 만들기 + 학습
python -m training.register ball <best.pt> --version <이름>         # 모델 폴더로 복사, configs/models.toml 갱신
```

영역마다(공, 사람, ReID, 코트) 같은 흐름이고, 지금 모델의 점수와 데이터 상태는 [training/README.md](training/README.md)에 있습니다. 파이프라인은 모델을 이름으로만 찾으므로, 같은 이름으로 등록하면 바로 새 모델을 씁니다.

## 테스트

```bash
pytest          # 영상·GPU 없이 돕니다
```

## 문서

- **[진행 상황과 파이프라인 정리](docs/overview.md)**: 지금까지 한 것, 확인할 수 있는 것, 파트별 학습·운영, 데이터·모델 관리
- **[학습·추론 파이프라인과 웹 서비스 (계획)](docs/service-plan.md)**: 지금 프로그램으로 도는 것과 손으로 잇는 것, 목표 구조, 처리 시간, 하드웨어, 제작 순서. [요구사항과 기능 명세](docs/service-spec.md), [웹 서비스 첫 판: 띄우기와 지금 되는 것](docs/service-web.md)
- **[선수·공 인식과 추적 재설계 (계획)](docs/redesign.md)**, 0단계 결과: [포즈 선생 모델 비교](docs/pose-teacher.md), [SAM 3 사전 라벨 시험](docs/sam3-teacher.md), 1단계: [사전 라벨 구조](docs/prelabel.md), 2단계: [화면 안 조각 잇기의 기준선과 첫 연결기](docs/inview-linker.md), 3단계: [공: 두 카메라의 후보가 3D에서 만나는가](docs/ball-3d.md), [공 모델 BallNet의 구조](docs/ball-model.md) ([발표 자료](docs/ball-model.pptx))
- [지금까지 확인한 결과](docs/results.md), [예전 비교 기록](docs/validation-history.md)
- [추적 v2: 방법, 결과, 알게 된 것](docs/tracking-v2.md), [선수 ID 추적 조사](docs/tracking-survey.md)
- [코트 보정](docs/calibration.md), [두 카메라 → 한 코트 검토](docs/bev-review.md), [공 검출·추적](docs/ball-tracking.md), [예전 공 도구](docs/ball-detection.md)
- [앱 ↔ 분석 연결](docs/app-connection.md)
- [촬영 가이드](docs/capture-guide.md), [10/8 촬영 기록](docs/capture-2026-10-08.md)
- [시뮬레이션](docs/simulation.md)
- 예전 계획 (폰 안에서 모두 처리): [시스템 구조](docs/architecture.md), [로드맵](docs/roadmap.md), [폰 검출 속도 측정](docs/phone-benchmark.md)
