import pandas as pd
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("data/raw_gnss_windows.csv")

feature_cols = [
    "visible_sat_count", "used_sat_count",
    "strongest4_cn0_mean", "cn0_mean", "cn0_std",
    "valid_measurements", "pos_jump_mean_m"
]
X = df[feature_cols]
y = df["quality_label"]   # stable / unstable

models = {
    "logreg": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=3000))
    ]),
    "svc": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf"))
    ]),
    "rf": RandomForestClassifier(n_estimators=300, random_state=42)
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    scores = cross_validate(
        model, X, y, cv=cv,
        scoring=["accuracy", "f1_macro"]
    )
    print(name, scores["test_accuracy"].mean(), scores["test_f1_macro"].mean())

    