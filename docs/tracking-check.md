# 추적 결과 영상 만들기 (실제 영상)

실제 촬영 영상 두 개로 **선수 검출 → 두 카메라 병합 → 추적**을 돌리고, 결과를 눈으로 확인하는 영상을 만듭니다. 추적·ID 개선의 출발점입니다.

![추적 결과 영상 예시 (합성 영상)](img/trackview_demo.jpg)

- **위:** 두 카메라 화면. 박스 색과 번호가 같으면 같은 선수(ID)입니다. 회색 얇은 박스는 검출됐지만 추적에 안 쓰인 것이고, 박스 없이 동그라미만 있으면 다른 카메라에서만 보인 선수입니다.
- **아래 왼쪽:** 2D 지도와 최근 2초 이동 경로입니다.
- **아래 오른쪽:** 경기장 한가운데서 ID가 **새로 생기거나(new) 끊긴(lost)** 순간 목록입니다. 사이드라인·골라인 근처가 아닌 곳에서 ID가 생기거나 끊기면 대부분 ID가 바뀐 것입니다. 해당 순간에 지도에 동그라미가 깜빡입니다.

## 코드

| 모듈 | 하는 일 |
|---|---|
| `futsal.pipeline.match` | 영상 이름으로 경기(`data/matches/<경기>/`)를 찾아 보정과 두 카메라 시간 차를 정함 |
| `futsal.pipeline.analyze` | 검출 → ReID → 추적 → 공 → `tracks.json`, `summary.json`, `events.csv`. `analyze()` 함수를 서비스(`service/app`)도 그대로 부름 |
| `futsal.analytics.events` | ID가 경기장 한가운데서 생기거나 끊긴 순간 찾기 |
| `futsal.viz.trackview` | 확인 영상 그리기. 끝난 결과 폴더에서 영상만 다시 만들 수도 있음 |

## 준비

설치는 [README](../README.md#설치)대로 합니다 (GPU용 torch, `.[vision,reid]`, boxmot). 사람 검출 모델은 `configs/models.toml`의 `person`(YOLO26x)이고, `FUTSAL_MODELS/person/yolo26x.pt`가 없으면 Ultralytics가 처음 실행할 때 내려받습니다. 있는지는 `python -m futsal.models`로 봅니다.

보정은 경기 폴더 `data/matches/<경기>/`에 있어야 합니다 (10/8, 11/3은 저장소에 있음). 새 경기는 `python -m futsal.calib.auto_match`로 만듭니다 ([보정 문서](calibration.md)).

**방향 약속:** 위에서 본 코트에서 **cam1은 왼쪽 아래 모서리, cam2는 오른쪽 위 모서리**에 있습니다. `--video`는 cam1 영상, cam2 영상 순서로 줍니다. 순서가 바뀌면 시작 전에 멈춥니다.

## 분석과 확인 영상

```bash
python -m futsal.pipeline.analyze --video ~/dataset/futsal/videos/1103/20261103_165422_sync.mp4 \
    ~/dataset/futsal/videos/1103/20261103_165851_sync.mp4 --start 600 --duration 180
```

| 옵션 | 뜻 |
|---|---|
| `--start 600 --duration 180` | cam1 영상 10:00부터 3분 |
| `--out <폴더>` | 결과 폴더. 기본은 `FUTSAL_RUNS/<경기>/<시작초>-<길이초>` (예: `~/dataset/futsal/runs/1103/600-180`) |
| `--offset 0 124.27` | 카메라별 시간 차 (cam1 = 0, cam2 = `futsal.sync` 결과). 안 주면 보정이 있는 경기는 `data/matches/<경기>/sync.json`에서 읽고(시작을 맞춘 사본은 0, 원본은 잘라 낸 시각의 차), 모르는 영상은 0 |
| `--ball-model ball` | 공 모델 (`configs/models.toml` 이름이나 파일). 주면 `futsal.ball`을 영상마다 한 번 돌려(영상 전체, 오래 걸림) 결과 폴더의 `ball_cam1/` 등에 저장하고, 공 위치를 `tracks.json`에 넣습니다. 이미 만든 공 결과가 있으면 대신 `--ball c1_track.csv c2_track.csv --ball-video <그 CSV를 만든 영상 두 개>` |
| `--team-calib <폴더>` | 보정 폴더를 직접 지정. 기본값은 영상 이름(원본이나 시작을 맞춘 `…_sync.mp4`)이나 프레임 수로 `data/matches/<경기>/sync.json`에서 찾은 그 경기 폴더이고, 모르는 영상이면 `data/matches/1008`입니다. 그 경기 영상이면 경기 전체 보정 `calib_camN.json`(시간 구간별, 코트를 못 찾은 구간은 좌표 없음), 아니면 한 장면 보정 `H_camN_refined.json`, 없으면 `H_camN.json` |
| `--auto-moves` | 카메라가 움직인 순간을 자동으로 찾아 보정 (영상 전체를 훑어서 몇 분 더 걸림). 경기 전체 보정이 있는 영상에는 쓰지 않습니다 (보정이 이미 카메라를 따라감). 한 장면 보정만 있는 영상에서 이 옵션을 안 쓰면 카메라가 안 움직였다고 보고 계산합니다 (화면에 알려 줌) |
| `--rate 10` | 검출·추적에 쓰는 초당 프레임 수 |
| `--no-video` | 확인 영상을 만들지 않음 |
| `--ids v2` | 추적 방식. 기본 `v2`: 카메라별 조각 → 두 카메라 짝짓기 → 팀당 5+1 자리 배정. `v2gta`: 정원 없이 연결 (짧은 구간에서 ID가 덜 바뀌지만 경기 전체에서는 잘게 나뉨). `appearance`는 예전 방식. 비교는 [추적 v2](tracking-v2.md) |
| `--no-reid` | 사람 재식별(ReID) 계산을 건너뛰고 예전 방식으로 추적. ReID가 설치되지 않았으면 자동으로 이렇게 됩니다 |
| `--model person --conf 0.1 --imgsz 1280` | 사람 검출 모델과 신뢰도 하한 (기본값. conf 기본은 `--ids v2`·`v2gta`면 0.1, 그 외 0.3) |

**처리 시간:** 검출이 대부분입니다. 초당 10장이라 3분이면 카메라마다 1,800장입니다. **먼저 `--duration 30`으로 시험**해 보세요. 검출 결과는 `det_cam1.json`에 저장되고, 같은 설정으로 다시 돌리면 검출을 건너뛰고 추적과 영상만 다시 합니다.

**영상만 다시 만들기:** `python -m futsal.viz.trackview <결과 폴더>` (분석에 쓴 영상이 `summary.json`에 적힌 곳에 있어야 함).

결과 폴더:

| 파일 | 내용 |
|---|---|
| `trackview.mp4` | 확인용 영상 (1920×1080, 초당 10장). 사람이 찍혀 있으니 저장소에 올리지 않습니다 |
| `summary.json` | 선수별 이동거리·속도·보인 비율, 쓴 모델·보정 파일·시간 차, 입력 영상 |
| `events.csv` | ID가 경기장 한가운데서 생기거나 끊긴 순간 (엑셀로 열림) |
| `tracks.json` | 선수별 위치. 2D 지도 뷰어로 재생: `python -m service.view <결과 폴더>` |
| `det_cam1.json`, `det_cam2.json` | 검출 결과 (다시 돌릴 때 재사용). ReID 특징은 옆의 `det_cam1.json.reid.npy` |

## 볼 것

1. **위치가 맞는지:** 두 카메라에서 같은 선수에게 같은 번호가 붙는지 봅니다. 번호가 다르면 보정이나 시간 차를 의심합니다.
2. **ID가 바뀌는 순간:** `events.csv`의 시각으로 가서, 그 순간 무슨 일이 있었는지 적습니다. 예: 겹침, 화면 밖, 먼 쪽이라 검출 놓침, 같은 팀끼리 교차.
3. **ID 개수:** 선수가 10명인데 ID가 훨씬 많으면 끊김이 많은 것입니다. 구간 절반 이상 보인 ID 개수도 함께 출력됩니다.

이렇게 모은 "ID가 바뀌는 상황" 목록이 추적·ID 개선의 우선순위가 됩니다. 정확한 점수(IDF1)를 내려면 같은 구간의 정답 ID를 라벨링합니다.

## 예전 방식: 기준점 탭 보정

앱에서 6개 이상 점을 찍어 만든 한 장면 보정(`python -m futsal.calib.calibtool frame/fit`)은 지금 기본 흐름에서 쓰지 않습니다. 함수(`futsal.pipeline.match.load_calibration`)는 남아 있고 테스트가 씁니다.
