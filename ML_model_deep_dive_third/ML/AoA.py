import pandas as pd

from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# 1) 데이터 읽기
df = pd.read_csv("aoa_outlier_dataset.csv")

# 2) 사용할 특징 선택
feature_cols = [
    "rssi",
    "snr_est",
    "cfo_est",
    "phase_diff_mean",
    "phase_diff_std",
    "iq_power_mean",
    "cte_phase_stability",
    "antenna_pair_consistency",
    "aoa_raw",
]

X = df[feature_cols]
y = df["label"]

# 3) train / test 분리
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4) 파이프라인 구성
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000, random_state=42))
])

# 5) 학습
model.fit(X_train, y_train)

# 6) 테스트 예측
y_pred = model.predict(X_test)

print("=== Classification Report ===")
print(classification_report(y_test, y_pred, digits=4))

print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))

# 7) 교차검증
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_result = cross_validate(
    model,
    X, y,
    cv=cv,
    scoring=["accuracy", "precision", "recall", "f1"],
    return_train_score=False
)

print("=== Cross Validation Mean Scores ===")
for key, value in cv_result.items():
    if key.startswith("test_"):
        print(f"{key}: {value.mean():.4f}")
        