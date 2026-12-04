# 4장 실행 가이드

`chapter04_classification-and-regression.ipynb`를 실행하기 전에 준비할 것을 정리한 문서입니다.
설정 파일(`.env`)을 쓰는 방식은 2장과 같습니다. 자세한 설명은 [2장 실행 가이드](chapter02_guide.md)를 참고하세요.

## 이 실습에서 하는 것

4장은 신경망으로 가장 자주 푸는 세 가지 문제를 하나씩 끝까지 풀어 봅니다. 세 실습 모두 데이터 준비, 모델 만들기, 훈련과 검증, 새 데이터 예측 순서로 진행합니다.

| 실습 | 문제 유형 | 데이터셋 | 입력과 출력 | 마지막 층과 손실 함수 |
|---|---|---|---|---|
| 영화 리뷰 분류 | 이진 분류 | IMDb | 리뷰 텍스트 → 긍정/부정 | `sigmoid` 1개, `binary_crossentropy` |
| 뉴스 기사 분류 | 다중 분류 | 로이터 | 기사 텍스트 → 46개 토픽 중 하나 | `softmax` 46개, `categorical_crossentropy` |
| 주택 가격 예측 | 회귀 | 캘리포니아 주택 가격 | 지역 특성 8개 → 주택 가격 중간값 | 활성화 함수 없는 1개, `mean_squared_error` |

- **영화 리뷰 분류**: 리뷰를 단어 인덱스 목록으로 받아 멀티-핫 벡터로 바꾼 뒤 `Dense` 층 모델로 학습합니다. 검증 손실이 다시 올라가는 지점을 그래프로 확인해 과대적합을 관찰하고, 적절한 에포크 수로 다시 학습합니다.
- **뉴스 기사 분류**: 같은 방식으로 46개 클래스를 분류합니다. 레이블을 원-핫으로 바꾸는 방법과 정수 그대로 쓰는 방법(`sparse_categorical_crossentropy`)을 비교하고, 중간층이 출력 클래스 수보다 작으면 정보가 빠져나가 정확도가 떨어지는 것을 확인합니다.
- **주택 가격 예측**: 특성마다 범위가 달라 먼저 표준화합니다. 데이터가 적어서 K-겹 교차 검증으로 모델을 평가하고, 에포크별 검증 MAE를 보고 학습 길이를 정합니다.

## 1. 설정 파일 준비

`.env.example`을 `.env`로 복사한 뒤 값을 환경에 맞게 고칩니다. 2장에서 만든 `.env`가 있으면 그대로 씁니다.

| 변수 | 설명 | 4장에서의 값 |
|---|---|---|
| `KERAS_BACKEND` | 케라스 백엔드 (`tensorflow` / `jax` / `torch`) | 셋 중 아무거나 |
| `DATASET_DIR` | 데이터셋 파일을 모아 둔 디렉터리. 노트북이 여기서 파일을 직접 읽습니다 | 환경에 맞는 절대 경로 |

`.env`는 **노트북 커널이 실행되는 디렉터리**(또는 그 상위)에 있어야 합니다. 원격에서 실행한다면 원격 쪽 작업 디렉터리에 둡니다.

## 2. 데이터셋 준비

4장에서 쓰는 파일은 다섯 개입니다.

| 데이터셋 | 노트북에서의 호출 | 파일 위치 |
|---|---|---|
| IMDb | `load_imdb(num_words=10000)` | `$DATASET_DIR/imdb.npz` |
| IMDb 단어 인덱스 | `load_word_index("imdb")` | `$DATASET_DIR/imdb_word_index.json` |
| 로이터 | `load_reuters(num_words=10000)` | `$DATASET_DIR/reuters.npz` |
| 로이터 단어 인덱스 | `load_word_index("reuters")` | `$DATASET_DIR/reuters_word_index.json` |
| 캘리포니아 주택 가격 | `load_california_housing(version="small")` | `$DATASET_DIR/california_housing.npz` |

노트북은 데이터를 인터넷에서 내려받지 않고, `DATASET_DIR`에 넣어 둔 파일을 직접 읽습니다.
설정 셀이 위 함수들을 정의하고, 원래 예제의 `imdb.load_data()`, `imdb.get_word_index()`, `reuters.load_data()`, `reuters.get_word_index()`, `california_housing.load_data()` 자리에 이 함수들을 씁니다. 섞는 순서(시드 113)와 단어 인덱스 변환이 케라스와 같아서 반환값도 같습니다.

### 파일 넣는 방법

1. 인터넷이 되는 PC에서 내려받습니다.

   ```bash
   for f in imdb.npz imdb_word_index.json reuters.npz reuters_word_index.json california_housing.npz; do
     curl -fLO "https://storage.googleapis.com/tensorflow/tf-keras-datasets/$f"
   done
   ```

2. 파일이 온전한지 확인합니다.

   ```bash
   shasum -a 256 imdb.npz imdb_word_index.json reuters.npz reuters_word_index.json california_housing.npz
   # 69664113be75683a8fe16e3ed0ab59fda8886cb3cd7ada244f7d9544e4676b9f  imdb.npz
   # 027313fe9a320280f3bf0fac5baf58c4a683cf39a7ed9c3d3d3912bde4284cf6  imdb_word_index.json
   # d6586e694ee56d7a4e65172e12b3e987c03096cb01eab99753921ef915959916  reuters.npz
   # 9b56000edc4b34a32e89fd5a23b2605594682c74efcf7d8f4e2a5514b771e633  reuters_word_index.json
   # 1a2e3a52e0398de6463aebe6f4a8da34fb21fbb6b934cf88c3425e766f2a1a6f  california_housing.npz
   ```

3. 실행 환경의 `DATASET_DIR`로 복사합니다.

   ```bash
   scp -i <키 파일> -P <포트> imdb.npz imdb_word_index.json reuters.npz reuters_word_index.json california_housing.npz \
     <사용자>@<호스트>:<DATASET_DIR>/
   ```

## 3. 메모리

4장은 메모리를 많이 씁니다. 실행 환경의 메모리를 12GB 이상으로 잡습니다.

IMDb 리뷰를 멀티-핫 벡터로 바꾸면 25,000 × 10,000 크기의 `float64` 배열이 훈련용과 테스트용으로 하나씩 생깁니다. 배열 하나가 2GB라서 이 셀만으로 4GB를 씁니다. 여기에 `model.fit()`이 데이터를 텐서로 복사하는 양이 더해집니다.

| 실행한 곳까지 | 사용 메모리 |
|---|---|
| 케라스 임포트 | 약 0.8GB |
| IMDb 읽기 | 약 1.3GB |
| 멀티-핫 인코딩 (`x_train`, `x_test`) | 약 5.1GB |
| 첫 번째 `model.fit()` | 약 7.0GB |

컨테이너에서 메모리 한도를 넘으면 커널만 죽지 않고 컨테이너 전체가 재시작될 수 있습니다. 4GB 한도에서는 멀티-핫 인코딩 셀에서, 9GB 한도에서는 `validation_split=0.2`를 쓰는 두 번째 `model.fit()` 셀에서 재시작됐습니다.

## 4. 노트북 실행

1. 맨 위 설정 셀을 가장 먼저 실행합니다. 다섯 파일 모두 `있음: True`로 출력되는지 확인합니다.
2. 나머지 셀을 위에서부터 차례로 실행합니다.

"훈련 및 검증"에는 `model.fit()` 셀이 연달아 두 개 있습니다. 첫 번째는 검증 데이터를 `validation_data`로 직접 넘기고, 두 번째는 `validation_split=0.2`로 케라스가 떼어 내게 합니다. 같은 학습을 두 가지 방법으로 보여 주는 것이라, 둘 다 실행하면 두 번째는 이미 학습한 모델을 이어서 학습합니다.

## 문제 해결

| 증상 | 원인과 조치 |
|---|---|
| `.env 파일이 없습니다` | 커널이 실행되는 디렉터리(또는 그 상위)에 `.env`가 없습니다. 1번을 확인합니다 |
| `… 있음: False` 또는 `FileNotFoundError: … .npz` | `DATASET_DIR`에 해당 파일이 없습니다. 2번을 확인합니다 |
| `NameError: name 'load_imdb' is not defined` | 설정 셀을 실행하지 않았습니다. 맨 위 셀부터 실행합니다 |
| 실행 중 커널이 끊기거나 환경이 재시작됨 | 메모리가 부족합니다. 3번을 확인합니다 |
