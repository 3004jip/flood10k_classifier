# Flood10k Classifier

사진을 **정상(normal)** / **침수(flood)** 두 가지로 분류하는 이미지 분류 모델입니다.
[Flood10k 데이터셋](https://data.mendeley.com/datasets/4sgcd7zdsp/1)으로 YOLO11 분류 모델(`yolo11n-cls`)을 전이 학습했습니다.

## 결과 (test 셋, 942장)

| 지표 | 값 |
|---|---|
| 정확도 | **94.5%** (890 / 942) |
| 침수 재현율 (침수를 침수로 맞힌 비율) | 96.2% |
| 침수 정밀도 (침수라고 한 것 중 진짜 침수) | 93.6% |
| 침수를 정상으로 놓친 수 | 19장 |
| 정상을 침수로 잘못 경고한 수 | 33장 |

- val 정확도(top-1): 95.3%
- 모델 크기: 3.2MB, 파라미터 약 153만 개
- 추론 속도: 장당 약 0.3ms (Tesla T4)

침수 사진을 정상으로 놓치는 쪽이 더 위험하므로, 정확도와 함께 **침수 재현율**과 **놓친 수**를 따로 확인합니다.

## 데이터

| | 원본 | 중복 제거 후 | train (70%) | val (20%) | test (10%) |
|---|---|---|---|---|---|
| normal | 5,227 | 4,394 | 3,075 | 878 | 441 |
| flood | 5,093 | 5,006 | 3,504 | 1,001 | 501 |

- 깨진 이미지는 없었고, MD5 해시가 같은 이미지는 중복으로 보고 제거했습니다 (normal 833장, flood 87장).
  중복이 train과 test에 동시에 들어가면 점수가 실제보다 높게 나오기 때문입니다.
- 정상과 침수 양쪽에 동시에 들어 있는 이미지는 없었습니다.
- 분할은 `seed=42`로 고정했습니다.

데이터셋은 저장소에 포함되어 있지 않습니다. [Mendeley Data의 Flood10k](https://data.mendeley.com/datasets/4sgcd7zdsp/1)에서 받아 사용하세요.

## 학습 방법

ImageNet으로 사전 학습된 `yolo11n-cls.pt`에서 시작해 마지막 분류층만 2개 클래스로 바꾸어 학습했습니다.

```python
from ultralytics import YOLO

model = YOLO("yolo11n-cls.pt")
model.train(data="dataset", epochs=30, imgsz=224, batch=64, name="flood_cls")
```

YOLO 분류는 폴더 이름이 곧 라벨이므로, 데이터는 아래 구조로 정리합니다.

```
dataset/
  train/ normal/ flood/
  val/   normal/ flood/
  test/  normal/ flood/
```

## 실행 방법

노트북 [`flood10k_classifier-2.ipynb`](flood10k_classifier-2.ipynb)는 Google Colab(T4 GPU) 기준으로 작성되었습니다.

1. Colab에서 노트북을 열고 `런타임 → 런타임 유형 변경 → T4 GPU`를 선택합니다.
2. `Flood10k.zip`을 업로드하고 `ZIP_PATH`를 맞춥니다.
3. 위에서부터 차례로 실행합니다: 설치 → 데이터 정리·분할 → 학습 → 평가 → 예측 → 모델 저장

## 학습된 모델로 예측하기

```python
from ultralytics import YOLO

model = YOLO("flood_cls_best.pt")

def predict(path, threshold=0.6):
    r = model(path, verbose=False)[0]
    label = r.names[r.probs.top1]
    conf = float(r.probs.top1conf)
    if label == "normal" and conf < threshold:
        label = "caution"   # 확신이 낮은 '정상'은 '주의'로 올림
    return {"label": label, "confidence": round(conf, 3)}

print(predict("photo.jpg"))  # {'label': 'flood', 'confidence': 0.999}
```

확신도가 0.6 미만인 "정상" 판정은 위험을 놓칠 수 있으므로 `caution`으로 한 단계 올려서 반환합니다.

## 환경

- Python 3, PyTorch, [Ultralytics](https://github.com/ultralytics/ultralytics) 8.4
- Google Colab, Tesla T4 GPU
