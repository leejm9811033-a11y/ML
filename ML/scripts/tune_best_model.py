from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df[["rssiOne", "rssiTwo"]].copy()
    x["rssi_mean"] = (x["rssiOne"] + x["rssiTwo"]) / 2
    x["rssi_diff"] = x["rssiOne"] - x["rssiTwo"]
    x["rssi_abs_diff"] = (x["rssiOne"] - x["rssiTwo"]).abs()
    return x


def main() -> None:
    csv_path = DATA_DIR / "filtered_rssi.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"파일이 없습니다: {csv_path}")

    df = pd.read_csv(csv_path)
    x = make_features(df)
    y = df["locationStatus"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", probability=False, random_state=RANDOM_STATE)),
    ])

    param_grid = {
        "clf__C": [0.1, 1, 3, 10, 30, 100],
        "clf__gamma": ["scale", 0.01, 0.03, 0.1, 0.3, 1.0],
        "clf__class_weight": [None, "balanced"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=1,
        verbose=1,
        refit=True,
        return_train_score=True,
    )

    search.fit(x_train, y_train)

    cv_df = pd.DataFrame(search.cv_results_)
    keep_cols = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "mean_train_score",
        "std_train_score",
        "param_clf__C",
        "param_clf__gamma",
        "param_clf__class_weight",
    ]
    cv_df = cv_df[keep_cols].sort_values(by=["rank_test_score", "mean_test_score"], ascending=[True, False])
    cv_df = cv_df.rename(columns={
        "mean_test_score": "cv_macro_f1_mean",
        "std_test_score": "cv_macro_f1_std",
        "mean_train_score": "train_macro_f1_mean",
        "std_train_score": "train_macro_f1_std",
        "param_clf__C": "C",
        "param_clf__gamma": "gamma",
        "param_clf__class_weight": "class_weight",
    })
    for col in ["cv_macro_f1_mean", "cv_macro_f1_std", "train_macro_f1_mean", "train_macro_f1_std"]:
        cv_df[col] = cv_df[col].round(4)

    cv_out = RESULT_DIR / "best_model_cv.csv"
    cv_df.to_csv(cv_out, index=False, encoding="utf-8-sig")

    best_model = search.best_estimator_
    y_pred = best_model.predict(x_test)

    report_text = classification_report(y_test, y_pred, digits=4)
    labels = sorted(y.unique().tolist())
    cm_df = pd.DataFrame(confusion_matrix(y_test, y_pred, labels=labels), index=labels, columns=labels)
    cm_out = RESULT_DIR / "best_model_test_confusion.csv"
    cm_df.to_csv(cm_out, encoding="utf-8-sig")

    summary_lines = [
        "=== Best SVC Grid Search Summary ===",
        f"dataset: {csv_path.name}",
        f"best_params: {search.best_params_}",
        f"best_cv_macro_f1: {search.best_score_:.4f}",
        "",
        "=== Hold-out Test Classification Report ===",
        report_text,
    ]
    summary_text = "\n".join(summary_lines)

    summary_out = RESULT_DIR / "best_model_summary.txt"
    summary_out.write_text(summary_text, encoding="utf-8")

    print(summary_text)
    print(f"저장 완료: {cv_out}")
    print(f"저장 완료: {cm_out}")
    print(f"저장 완료: {summary_out}")


if __name__ == "__main__":
    main()
