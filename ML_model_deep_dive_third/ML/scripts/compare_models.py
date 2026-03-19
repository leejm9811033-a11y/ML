from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SCORING = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
}


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df[["rssiOne", "rssiTwo"]].copy()
    x["rssi_mean"] = (x["rssiOne"] + x["rssiTwo"]) / 2
    x["rssi_diff"] = x["rssiOne"] - x["rssiTwo"]
    x["rssi_abs_diff"] = (x["rssiOne"] - x["rssiTwo"]).abs()
    return x


def build_models() -> dict[str, object]:
    return {
        "logreg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)),
        ]),
        "svc_rbf": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "knn": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=7)),
        ]),
    }


def evaluate_one_dataset(csv_path: Path) -> list[dict]:
    df = pd.read_csv(csv_path)
    x = make_features(df)
    y = df["locationStatus"]

    rows: list[dict] = []
    models = build_models()

    print("=" * 80)
    print(f"Dataset: {csv_path.name}")
    print(f"Samples: {len(df)}")
    print(y.value_counts().sort_index())
    print()

    for model_name, model in models.items():
        cv_result = cross_validate(
            estimator=model,
            X=x,
            y=y,
            cv=CV,
            scoring=SCORING,
            n_jobs=1,
            return_train_score=False,
        )

        row = {
            "dataset": csv_path.stem,
            "model": model_name,
            "n_samples": len(df),
            "n_features": x.shape[1],
            "cv_folds": CV.get_n_splits(),
            "accuracy_mean": cv_result["test_accuracy"].mean(),
            "accuracy_std": cv_result["test_accuracy"].std(),
            "f1_macro_mean": cv_result["test_f1_macro"].mean(),
            "f1_macro_std": cv_result["test_f1_macro"].std(),
            "precision_macro_mean": cv_result["test_precision_macro"].mean(),
            "recall_macro_mean": cv_result["test_recall_macro"].mean(),
        }
        rows.append(row)

        print(
            f"{model_name:15s} | "
            f"acc={row['accuracy_mean']:.4f} ± {row['accuracy_std']:.4f} | "
            f"macro_f1={row['f1_macro_mean']:.4f} ± {row['f1_macro_std']:.4f}"
        )

    print()
    return rows


def main() -> None:
    target_files = [
        DATA_DIR / "raw_rssi.csv",
        DATA_DIR / "filtered_rssi.csv",
    ]

    all_rows: list[dict] = []
    for csv_path in target_files:
        if not csv_path.exists():
            print(f"파일이 없습니다: {csv_path}")
            continue
        all_rows.extend(evaluate_one_dataset(csv_path))

    if not all_rows:
        raise FileNotFoundError("비교할 CSV 파일을 찾지 못했습니다.")

    result_df = pd.DataFrame(all_rows)
    result_df = result_df.sort_values(
        by=["dataset", "f1_macro_mean", "accuracy_mean"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    for col in [
        "accuracy_mean",
        "accuracy_std",
        "f1_macro_mean",
        "f1_macro_std",
        "precision_macro_mean",
        "recall_macro_mean",
    ]:
        result_df[col] = result_df[col].round(4)

    out_path = RESULT_DIR / "model_comparison.csv"
    result_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("저장 완료:", out_path)
    print("\n=== 모델 비교 결과 ===")
    print(result_df.to_string(index=False))


if __name__ == "__main__":
    main()
