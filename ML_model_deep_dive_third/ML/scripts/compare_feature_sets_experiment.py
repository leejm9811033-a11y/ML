from __future__ import annotations

"""
compare_feature_sets_experiment.py

목적
-----
이번 실험의 핵심은 "모델을 더 늘리는 것"이 아니라,
같은 데이터에서 "특징(feature)을 어떻게 구성했을 때 성능이 더 좋아지는지"
체계적으로 비교하는 것이다.

이 스크립트는 다음 3개의 feature set을 고정해 두고 비교한다.

1) basic
   - rssiOne, rssiTwo
   - 가장 기본이 되는 원본 입력값만 사용

2) project
   - basic + rssi_mean + rssi_diff + rssi_abs_diff
   - 현재 프로젝트에서 이미 쓰고 있는 핵심 파생 특징들

3) extended
   - project + stronger_rssi + weaker_rssi + stronger_signal + both_strong + both_weak
   - "혹시 더 나아질까?"를 확인하기 위한 확장 feature set

왜 이렇게 하냐?
---------------
feature engineering은 많이 만드는 것이 중요한 것이 아니라,
"실제로 성능을 올려주는 feature만 남기는 것"이 중요하다.

그래서 실험할 때는 다음 원칙을 지키는 것이 좋다.

- feature set을 미리 고정한다.
- 같은 검증 방식으로 비교한다.
- 평균 점수뿐 아니라 표준편차도 같이 본다.
- 좋아진 경우만 유지한다.

실행 결과
---------
이 스크립트는 결과를 CSV와 TXT로 저장한다.

- results/feature_set_comparison.csv
- results/feature_set_comparison.txt

이 두 파일을 보면,
"어떤 모델 + 어떤 feature set" 조합이 가장 좋은지 정리할 수 있다.
"""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# -----------------------------------------------------------------------------
# 1. 기본 경로 설정
# -----------------------------------------------------------------------------
# 현재 파일이 scripts 폴더에 들어간다고 가정하고,
# 프로젝트 루트(ML/)를 기준으로 data/, results/ 폴더를 찾는다.
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

# -----------------------------------------------------------------------------
# 2. 검증 방식 설정
# -----------------------------------------------------------------------------
# RepeatedStratifiedKFold를 쓰는 이유:
# - class 비율을 유지하면서(Stratified)
# - 한 번만 나누는 것이 아니라 여러 번 반복해서(Repeated)
# - 점수의 평균과 흔들림(표준편차)을 같이 보기 위해서
#
# 여기서는 5-fold를 3번 반복한다.
# 즉, 총 15번의 평가 결과가 생긴다.
CV = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=RANDOM_STATE,
)

SCORING = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
}


# -----------------------------------------------------------------------------
# 3. feature set 생성 함수들
# -----------------------------------------------------------------------------
# 이 부분이 이번 실험의 핵심이다.
# 같은 원본 데이터프레임(df)에서,
# feature set 이름에 따라 다른 입력 X를 만든다.
#
# target(label)은 locationStatus이고,
# 여기서는 X만 만드는 역할을 한다.
# -----------------------------------------------------------------------------
def make_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    가장 기본이 되는 feature set.

    왜 필요한가?
    - 어떤 파생 feature도 넣지 않았을 때의 기준점(baseline)이 된다.
    - 이후 project, extended가 이 baseline보다 좋아졌는지 비교할 수 있다.
    """
    x = df[["rssiOne", "rssiTwo"]].copy()
    return x



def make_project_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    현재 프로젝트의 핵심 파생 feature를 포함한 feature set.

    포함 feature
    - rssi_mean: 두 RSSI의 평균 세기
    - rssi_diff: 두 RSSI의 차이(방향성이 있음)
    - rssi_abs_diff: 차이의 절대값(얼마나 차이 나는지 크기만 반영)

    왜 의미가 있을까?
    - 단순히 값 2개만 보는 것보다,
      평균 세기와 차이 정보가 위치 구분에 도움이 될 수 있다.
    """
    x = make_basic_features(df)
    x["rssi_mean"] = (x["rssiOne"] + x["rssiTwo"]) / 2
    x["rssi_diff"] = x["rssiOne"] - x["rssiTwo"]
    x["rssi_abs_diff"] = (x["rssiOne"] - x["rssiTwo"]).abs()
    return x



def make_extended_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    project feature set을 바탕으로 조금 더 확장한 실험용 feature set.

    포함 feature
    - stronger_rssi: 두 RSSI 중 더 강한 값
    - weaker_rssi: 두 RSSI 중 더 약한 값
    - stronger_signal: rssiOne이 rssiTwo보다 큰지(0/1)
    - both_strong: 두 값이 모두 비교적 강한 영역인지(0/1)
    - both_weak: 두 값이 모두 약한 영역인지(0/1)

    왜 넣어보는가?
    - 경계 구간에서 평균보다 "강/약 패턴"이 더 잘 먹힐 수도 있기 때문이다.
    - 다만 좋아질지 여부는 미리 단정하면 안 된다.
      반드시 반복 검증으로 확인해야 한다.
    """
    x = make_project_features(df)

    x["stronger_rssi"] = x[["rssiOne", "rssiTwo"]].max(axis=1)
    x["weaker_rssi"] = x[["rssiOne", "rssiTwo"]].min(axis=1)
    x["stronger_signal"] = (x["rssiOne"] > x["rssiTwo"]).astype(int)

    # threshold feature는 도메인 지식 기반의 단순 규칙이다.
    # -80, -90 같은 값은 절대 정답이 아니라 "실험용 기준선"이다.
    # 나중에 validation curve처럼 threshold를 바꿔가며 실험할 수도 있다.
    x["both_strong"] = ((x["rssiOne"] > -80) & (x["rssiTwo"] > -80)).astype(int)
    x["both_weak"] = ((x["rssiOne"] < -90) & (x["rssiTwo"] < -90)).astype(int)
    return x


FEATURE_BUILDERS = {
    "basic": make_basic_features,
    "project": make_project_features,
    "extended": make_extended_features,
}


# -----------------------------------------------------------------------------
# 4. 비교할 모델 정의
# -----------------------------------------------------------------------------
# 지금 단계에서는 모델을 너무 많이 늘리지 않는 것이 좋다.
# 이유는 이번 실험의 주제가 모델 비교가 아니라 feature set 비교이기 때문이다.
#
# 그래서 기존 프로젝트에서 이미 사용한 대표 모델 4개만 유지한다.
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# 5. 단일 feature set 평가 함수
# -----------------------------------------------------------------------------
def evaluate_feature_set(
    df: pd.DataFrame,
    feature_set_name: str,
    feature_builder,
) -> list[dict]:
    """
    하나의 feature set에 대해 여러 모델을 같은 CV 방식으로 평가한다.

    반환값은 dict들의 리스트이며,
    나중에 DataFrame으로 합쳐서 CSV로 저장할 수 있게 만든다.
    """
    x = feature_builder(df)
    y = df["locationStatus"]

    rows: list[dict] = []
    models = build_models()

    print("=" * 80)
    print(f"Feature set: {feature_set_name}")
    print(f"사용 feature: {list(x.columns)}")
    print(f"샘플 수: {len(df)} | feature 수: {x.shape[1]}")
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
            "dataset": "filtered_rssi",
            "feature_set": feature_set_name,
            "model": model_name,
            "n_samples": len(df),
            "n_features": x.shape[1],
            "cv_total_runs": len(cv_result["test_accuracy"]),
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


# -----------------------------------------------------------------------------
# 6. 전체 실행 함수
# -----------------------------------------------------------------------------
def main() -> None:
    """
    전체 실험 흐름
    1) filtered_rssi.csv 로드
    2) basic / project / extended feature set 생성
    3) 각 feature set마다 4개 모델 평가
    4) 결과를 정렬해 CSV, TXT로 저장
    """
    csv_path = DATA_DIR / "filtered_rssi.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"파일이 없습니다: {csv_path}")

    df = pd.read_csv(csv_path)

    # 클래스 분포를 먼저 확인하는 습관은 매우 중요하다.
    # 이유: 클래스 불균형이 심하면 accuracy만으로 판단하면 안 되기 때문이다.
    print("=" * 80)
    print("Dataset:", csv_path.name)
    print("Class distribution:")
    print(df["locationStatus"].value_counts().sort_index())
    print()

    all_rows: list[dict] = []
    for feature_set_name, feature_builder in FEATURE_BUILDERS.items():
        all_rows.extend(evaluate_feature_set(df, feature_set_name, feature_builder))

    result_df = pd.DataFrame(all_rows)

    # 정렬 기준:
    # 1) feature set
    # 2) macro F1 평균 (높을수록 좋음)
    # 3) accuracy 평균
    result_df = result_df.sort_values(
        by=["feature_set", "f1_macro_mean", "accuracy_mean"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    # 보기 좋게 소수점 정리
    round_cols = [
        "accuracy_mean",
        "accuracy_std",
        "f1_macro_mean",
        "f1_macro_std",
        "precision_macro_mean",
        "recall_macro_mean",
    ]
    for col in round_cols:
        result_df[col] = result_df[col].round(4)

    csv_out = RESULT_DIR / "feature_set_comparison.csv"
    txt_out = RESULT_DIR / "feature_set_comparison.txt"

    result_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

    summary_lines: list[str] = []
    summary_lines.append("=== Feature Set Comparison Summary ===")
    summary_lines.append(f"dataset: {csv_path.name}")
    summary_lines.append("validation: RepeatedStratifiedKFold (5 folds x 3 repeats)")
    summary_lines.append("")

    for feature_set_name in FEATURE_BUILDERS.keys():
        part = result_df[result_df["feature_set"] == feature_set_name].copy()
        if part.empty:
            continue

        best_row = part.iloc[0]
        summary_lines.append(f"[Feature set: {feature_set_name}]")
        summary_lines.append(f"best_model: {best_row['model']}")
        summary_lines.append(f"best_macro_f1: {best_row['f1_macro_mean']:.4f} ± {best_row['f1_macro_std']:.4f}")
        summary_lines.append(f"best_accuracy: {best_row['accuracy_mean']:.4f} ± {best_row['accuracy_std']:.4f}")
        summary_lines.append(f"n_features: {best_row['n_features']}")
        summary_lines.append("")

    txt_out.write_text("\n".join(summary_lines), encoding="utf-8")

    print("저장 완료:", csv_out)
    print("저장 완료:", txt_out)
    print("\n=== 전체 결과 ===")
    print(result_df.to_string(index=False))
    print("\n=== 요약 ===")
    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()
