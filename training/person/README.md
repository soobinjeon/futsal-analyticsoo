# 사람 검출 모델

파이프라인 이름 `person` (`configs/models.toml`). 지금은 YOLO26x COCO 사전학습을 그대로 씁니다 (conf 0.1, imgsz 1280, 초당 10장).

```bash
python -m training.person.eval person                               # 지금 모델 채점
python -m training.train training/person/configs/yolo26x_ft.toml     # 학습 클립이 생긴 뒤
```

## 채점 (`training.person.eval`)

정답: `FUTSAL_DATA/datasets/person_mot_1008` — 10/8 cam1 2분 클립 2개 (초당 10장, 선수 1~10 + nonplayer). 박스가 선수 정답과 IoU 0.5 이상이면 맞춤, 선수와는 안 맞고 nonplayer(벤치, 코트 밖 사람)와 맞으면 셈에서 뺌, 나머지는 오검출.

YOLO26x COCO (2026-12-04, 5장마다 한 장, imgsz 1280):

| 클립 | 선수 박스 | AP50 | conf 0.1 P / R | conf 0.3 P / R |
|---|---|---|---|---|
| cam1_0900 | 2003 | 0.985 | 0.940 / 0.987 | 0.972 / 0.985 |
| cam1_2900 | 1937 | 0.983 | 0.903 / 0.986 | 0.978 / 0.981 |

cam1(가까운 쪽) 화면에서는 검출이 거의 다 됩니다. 주의: cam1_0900 9번 선수의 930~1199프레임 정답은 YOLO26x 박스로 채운 것이라 이 모델에 조금 유리합니다. cam2 정답은 없습니다.
추적 점수(HOTA, IDF1)는 `training.person.eval.score_mot()`(TrackEval)로 냅니다. 추적기가 카메라 화면 박스와 ID를 MOT 형식으로 내보내는 길은 아직 파이프라인에 없습니다.

## 학습 데이터

아직 없습니다. 채점 클립 두 개는 학습에 넣지 않습니다 (`dataset.py`가 막음, `allow_eval = true`로만 풂).
새 클립은 CVAT에서 라벨을 `player`, `nonplayer` 순서로 만들고 MOT 1.1로 내보낸 뒤, `frames.zip`(00001.jpg…)과 `gt/gt.txt`를 `FUTSAL_DATA/datasets/person/sources/<클립>/`에 두고 설정의 `[[dataset.sources]]`에 적습니다.
SAM 3 자동 라벨로 시작하는 도구는 `training/eval/sam3_gt.py`에 있습니다.
