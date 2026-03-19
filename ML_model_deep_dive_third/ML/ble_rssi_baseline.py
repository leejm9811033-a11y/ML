import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# 1) 로컬 CSV 경로
data_path = Path("data/raw_rssi.csv")

if not data_path.exists():
    raise FileNotFoundError(f"파일을 찾을 수 없습니다: {data_path.resolve()}")

# 2) 데이터 읽기
df = pd.read_csv(data_path)

print("=== 처음 5행 ===")
print(df.head())

print("\n=== 컬럼명 ===")
print(df.columns.tolist())

print("\n=== 클래스 분포 ===")
print(df["locationStatus"].value_counts())

# 3) 첫 베이스라인: RSSI 두 개만 사용
X = df[["rssiOne", "rssiTwo"]].copy()
X["rssi_mean"] = (X["rssiOne"] + X["rssiTwo"]) / 2
X["rssi_diff"] = X["rssiOne"] - X["rssiTwo"]

y = df["locationStatus"]

# 4) 학습 / 테스트 분리
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5) 모델
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000, random_state=42))
])

# 6) 학습
model.fit(X_train, y_train)

# 7) 평가
y_pred = model.predict(X_test)

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, digits=4))

print("\n=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))