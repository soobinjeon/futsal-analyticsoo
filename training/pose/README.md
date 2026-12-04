# 관절 모델 (학생)

선수 한 명을 잘라 넣어 관절 23점(COCO 17점 + 양발 엄지발가락·새끼발가락·뒤꿈치)을 내는 모델입니다. [재설계 계획](../../docs/redesign.md)의 선수 인식 단계에서 검출기 뒤에 붙습니다. 라벨은 사람이 그리지 않고 [사전 라벨](../../docs/prelabel.md)(RTMW-x의 관절 + SAM 3 마스크로 정한 보임/가려짐)에서 옵니다.

```bash
python -m training.train training/pose/configs/crop_s.toml                     # 데이터셋이 없으면 만들고 학습
python -m training.pose.eval <best.pt> --data pose_1008_game1                  # 학습에 안 쓴 클립에서 선생과 비교
python -m training.pose.eval <best.pt> --check check.json                      # 사람이 확인한 관절 정답으로 채점
python research/pose_teacher/infer.py OUT student:<best.pt> RUN_DIR             # 두 카메라 광선 비교용 (pose_teacher/compare.py)
```

## 데이터셋 (`training.pose.dataset`)

클립 파일의 사람 한 줄이 사진 한 장입니다: 박스를 1.25배 키우고 3:4로 맞춰 영상에서 잘라 288×384로 줄이거나 늘립니다(40픽셀짜리 선수는 8배쯤 확대됨).

- 쓰는 줄: 검출 박스에 SAM 3 사람과 관절이 있고, 확인 목록에 없고, 키가 40픽셀 이상인 사람. 코트 밖 사람도 넣습니다.
- **가려진 관절은 "라벨 없음"으로 씁니다.** 선생이 마스크 밖에 찍은 관절은 짐작한 위치라 위치를 가르치지 않고, 모델의 관절 점수가 "보인다"를 배우게 합니다. 선생(RTMW-x)의 점수로는 가려짐이 구분되지 않던 것을 학생에서 고치려는 것입니다.
- 사람이 확인한 관절 정답(`service.label.joints`의 `check.json`)의 프레임은 `[dataset] exclude`로 뺍니다. 추적 정답 구간(10/8 6~10분)은 설정에서 `val`로 둡니다.
- 사진에 사람이 나오므로 `FUTSAL_DATA/datasets/pose/` 밖으로 내보내지 않습니다.

## 채점 (`training.pose.eval`)

기준 관절(선생 라벨 또는 사람이 확인한 정답)에서 "보임"인 관절만, 관절 묶음별로 거리를 박스 높이로 나눠 봅니다(중앙값, 90 %, 0.05·0.10 안에 든 비율). `seen AUC`는 모델의 관절 점수가 보이는 관절과 가려진 관절을 가르는 정도입니다(0.5면 전혀 못 가름).

선생 라벨로 잰 점수는 "학생이 선생을 얼마나 따라 하는가"일 뿐입니다. 선생이 틀린 곳을 학생이 맞히면 오히려 점수가 깎입니다. 모델끼리 견줄 때는 정답이 필요 없는 두 카메라 광선 어긋남([포즈 선생 비교](../../docs/pose-teacher.md))과 사람이 확인한 정답을 함께 봅니다.

## 모델

기준선은 Ultralytics YOLO26s-pose를 사진 한 장에 한 사람이 있는 자료로 학습한 것입니다(`configs/crop_s.toml`). 지금 학습 틀(`training.train`)을 그대로 쓰려고 고른 것이고, 구조를 정한 것은 아닙니다. 사진 가운데 사람 하나만 라벨이 있으므로 모자이크 증강은 끕니다. 추론할 때는 사진 가운데에 가장 가까운 사람을 씁니다.

아직 점수가 없습니다. 10/8 첫 경기 사전 라벨로 처음 학습한 뒤 여기에 적습니다.
