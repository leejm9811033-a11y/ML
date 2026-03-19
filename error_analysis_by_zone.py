import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df[["rssiOne", "rssiTwo"]].copy()
    x["rssi_mean"] = (x["rssiOne"] + x["rssiTwo"]) / 2
    x["rssi_diff"] = x["rssiOne"] - x["rssiTwo"]
    x["rssi_abs_diff"] = (x["rssiOne"] - x["rssiTwo"]).abs()
    return x


def build_model() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, random_state=42)),
    ])


def make_zone_summary(y_true: pd.Series, y_pred: pd.Series, labels: list[str]) -> pd.DataFrame:
    rows = []

    for label in labels:
        mask = (y_true == label)
        total = int(mask.sum())
        correct = int((y_pred[mask] == label).sum())
        incorrect = total - correct
        recall = correct / total if total > 0 else 0.0

        predicted_as_other = y_pred[mask].value_counts()
        top_wrong_label = None
        top_wrong_count = 0

        for pred_label, count in predicted_as_other.items():
            if pred_label != label and count > top_wrong_count:
                top_wrong_label = pred_label
                top_wrong_count = int(count)

        rows.append({
            "zone": label,
            "support": total,
            "correct": correct,
            "incorrect": incorrect,
            "zone_recall": round(recall, 4),
            "most_confused_with": top_wrong_label,
            "most_confused_count": top_wrong_count,
        })

    summary_df = pd.DataFrame(rows).sort_values(by="zone_recall", ascending=True)
    return summary_df


def make_confusion_tables(y_true: pd.Series, y_pred: pd.Series, labels: list[str]):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    cm_normalized = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    cm_normalized_df = pd.DataFrame(cm_normalized, index=labels, columns=labels)

    return cm_df, cm_normalized_df


def run_single_analysis(csv_path: Path):
    print("=" * 70)
    print(f"데이터셋: {csv_path.name}")

    df = pd.read_csv(csv_path)

    print(f"샘플 수: {len(df)}")
    print("클래스 분포:")
    print(df["locationStatus"].value_counts())
    print()

    x = make_features(df)
    y = df["locationStatus"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = build_model()
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"전체 정확도: {acc:.4f}")
    print()

    print("=== Classification Report ===")
    print(classification_report(y_test, y_pred, digits=4))

    labels = sorted(y.unique().tolist())

    zone_summary_df = make_zone_summary(
        y_true=y_test.reset_index(drop=True),
        y_pred=pd.Series(y_pred).reset_index(drop=True),
        labels=labels,
    )

    cm_df, cm_norm_df = make_confusion_tables(
        y_true=y_test,
        y_pred=y_pred,
        labels=labels,
    )

    print("=== 위치 구간별 성능 요약 ===")
    print(zone_summary_df.to_string(index=False))
    print()

    print("=== Confusion Matrix (count) ===")
    print(cm_df)
    print()

    print("=== Confusion Matrix (row-normalized) ===")
    print(cm_norm_df.round(4))
    print()

    base_name = csv_path.stem
    zone_summary_df.to_csv(RESULT_DIR / f"{base_name}_zone_summary.csv", index=False, encoding="utf-8-sig")
    cm_df.to_csv(RESULT_DIR / f"{base_name}_confusion_count.csv", encoding="utf-8-sig")
    cm_norm_df.to_csv(RESULT_DIR / f"{base_name}_confusion_normalized.csv", encoding="utf-8-sig")

    error_detail_df = pd.DataFrame({
        "true_label": y_test.reset_index(drop=True),
        "pred_label": pd.Series(y_pred).reset_index(drop=True),
    })
    error_detail_df["is_correct"] = error_detail_df["true_label"] == error_detail_df["pred_label"]
    error_detail_df.to_csv(RESULT_DIR / f"{base_name}_prediction_detail.csv", index=False, encoding="utf-8-sig")

    print(f"저장 완료: results/{base_name}_*.csv")
    print()


def main():
    target_files = [
        DATA_DIR / "raw_rssi.csv",
        DATA_DIR / "filtered_rssi.csv",
    ]

    for csv_path in target_files:
        if not csv_path.exists():
            print(f"파일이 없습니다: {csv_path}")
            continue
        run_single_analysis(csv_path)


if __name__ == "__main__":
    main()



    