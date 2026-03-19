
from __future__ import annotations

"""
feature_ablation_experiment_explained.py

이 스크립트의 목표
------------------
이전 실험에서는 basic / project / extended 처럼
feature를 여러 개 묶어서 비교했다.

그런데 그렇게 하면 이런 질문에 답하기가 어렵다.

- rssi_diff 하나가 도움이 된 걸까?
- rssi_mean은 실제로 기여했을까?
- both_strong / both_weak 같은 threshold feature는 noise일까, 도움이 될까?

그래서 이번 단계에서는 "feature ablation"을 한다.

feature ablation 이란?
----------------------
기준이 되는 feature set을 하나 정해 두고,
거기에 feature를 "하나씩" 또는 "작은 묶음으로" 추가해 보면서
성능이 어떻게 바뀌는지 확인하는 실험이다.

이번 스크립트의 설계 원칙
------------------------
1) 모델을 고정한다.
   - 이번 목적은 "모델 비교"가 아니라 "feature의 기여도 비교"이기 때문이다.
   - 이전 실험에서 가장 안정적으로 좋았던 SVC(RBF)를 기본 모델로 사용한다.

2) 검증도 고정한다.
   - RepeatedStratifiedKFold(5-fold x 3 repeats)를 사용한다.
   - 평균과 표준편차를 함께 저장한다.

3) hard split도 별도로 본다.
   - 데이터에 name 컬럼이 있으면 GroupKFold를 추가로 수행한다.
   - 이 점수는 "처음 보는 그룹"에 얼마나 일반화되는지 보는 강한 스트레스 테스트다.

4) 결과를 표 + 텍스트 + HTML + 그림으로 남긴다.
   - CSV: 수치 분석용
   - TXT: 빠른 요약용
   - HTML: 공부 / 발표 / 복습용
   - PNG: 시각화용

실행 후 생성 파일
----------------
results/feature_ablation/
├─ ablation_repeated_cv.csv
├─ ablation_group_cv.csv
├─ ablation_summary.txt
├─ ablation_report.html
├─ ablation_macro_f1.png
└─ ablation_stability.png
"""

from pathlib import Path
from typing import Callable

import html
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    GroupKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score, accuracy_score


# -----------------------------------------------------------------------------
# 1. 경로와 공통 설정
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results" / "feature_ablation"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# 이번 실험에서는 모델을 고정한다.
# 이유:
# - feature 비교가 목적일 때 모델까지 동시에 바꾸면
#   "feature 때문인지", "모델 때문인지" 해석이 어려워지기 때문이다.
MODEL_NAME = "logreg_fixed"
MODEL = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)),
])

# 첫 번째 ablation에서는 GroupKFold를 꺼 두는 것이 좋다.
# 이유:
# - 우선은 feature의 "기본 기여도"를 빠르게 비교하는 것이 목표이기 때문이다.
# - best 후보가 정해지면, 그때 GroupKFold나 SVC로 재검증하면 된다.
RUN_GROUP_CV = False

# 반복 검증 설정
REPEATED_CV = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=RANDOM_STATE,
)

# hard split 설정
GROUP_CV = GroupKFold(n_splits=5)

SCORING = {
    "accuracy": make_scorer(accuracy_score),
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
    "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
}


# -----------------------------------------------------------------------------
# 2. feature 생성 함수들
# -----------------------------------------------------------------------------
# 핵심 아이디어:
# basic을 기준으로,
# "하나의 아이디어"를 하나씩 추가해서 비교한다.
# -----------------------------------------------------------------------------
def basic(df: pd.DataFrame) -> pd.DataFrame:
    """가장 기본 feature set: 원본 RSSI 2개만 사용."""
    return df[["rssiOne", "rssiTwo"]].copy()


def add_rssi_diff(df: pd.DataFrame) -> pd.DataFrame:
    """
    basic + rssi_diff

    rssi_diff = rssiOne - rssiTwo

    이 feature는 방향성이 있다.
    즉, "어느 쪽 RSSI가 더 강한가?"까지 반영한다.
    """
    x = basic(df)
    x["rssi_diff"] = x["rssiOne"] - x["rssiTwo"]
    return x


def add_rssi_abs_diff(df: pd.DataFrame) -> pd.DataFrame:
    """
    basic + rssi_abs_diff

    두 RSSI가 얼마나 차이 나는지만 보고,
    어느 쪽이 더 큰지는 보지 않는다.
    """
    x = basic(df)
    x["rssi_abs_diff"] = (x["rssiOne"] - x["rssiTwo"]).abs()
    return x


def add_rssi_mean(df: pd.DataFrame) -> pd.DataFrame:
    """
    basic + rssi_mean

    평균 신호 세기.
    전체적으로 강한 위치인지 / 약한 위치인지에 도움이 될 수 있다.
    """
    x = basic(df)
    x["rssi_mean"] = (x["rssiOne"] + x["rssiTwo"]) / 2
    return x


def add_stronger_signal(df: pd.DataFrame) -> pd.DataFrame:
    """
    basic + stronger_signal

    stronger_signal = (rssiOne > rssiTwo) ? 1 : 0

    극단적으로 단순한 도메인 feature다.
    값의 크기보다 "방향"만 반영한다.
    """
    x = basic(df)
    x["stronger_signal"] = (x["rssiOne"] > x["rssiTwo"]).astype(int)
    return x


def add_both_strong_weak(df: pd.DataFrame) -> pd.DataFrame:
    """
    basic + both_strong + both_weak

    threshold 기반 실험용 feature.
    - both_strong: 두 RSSI가 모두 비교적 강한 구간인가?
    - both_weak: 두 RSSI가 모두 약한 구간인가?

    주의:
    이 threshold(-80, -90)는 '정답'이 아니라
    실험을 위한 출발점이다.
    """
    x = basic(df)
    x["both_strong"] = ((x["rssiOne"] > -80) & (x["rssiTwo"] > -80)).astype(int)
    x["both_weak"] = ((x["rssiOne"] < -90) & (x["rssiTwo"] < -90)).astype(int)
    return x


def add_stronger_weaker(df: pd.DataFrame) -> pd.DataFrame:
    """
    basic + stronger_rssi + weaker_rssi

    둘 중 큰 값 / 작은 값을 따로 분리하면,
    평균보다 더 직접적으로 '상하 경계'를 표현할 수 있을지 본다.
    """
    x = basic(df)
    x["stronger_rssi"] = x[["rssiOne", "rssiTwo"]].max(axis=1)
    x["weaker_rssi"] = x[["rssiOne", "rssiTwo"]].min(axis=1)
    return x


def project_full(df: pd.DataFrame) -> pd.DataFrame:
    """
    이전 프로젝트에서 사용했던 5개 feature set.

    비교용 reference로 같이 남긴다.
    """
    x = basic(df)
    x["rssi_mean"] = (x["rssiOne"] + x["rssiTwo"]) / 2
    x["rssi_diff"] = x["rssiOne"] - x["rssiTwo"]
    x["rssi_abs_diff"] = (x["rssiOne"] - x["rssiTwo"]).abs()
    return x


FEATURE_BUILDERS: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "basic": basic,
    "basic_plus_rssi_diff": add_rssi_diff,
    "basic_plus_rssi_abs_diff": add_rssi_abs_diff,
    "basic_plus_rssi_mean": add_rssi_mean,
    "basic_plus_stronger_signal": add_stronger_signal,
    "basic_plus_both_strong_weak": add_both_strong_weak,
    "basic_plus_stronger_weaker": add_stronger_weaker,
    "project_full_reference": project_full,
}


# -----------------------------------------------------------------------------
# 3. 평가 함수
# -----------------------------------------------------------------------------
def evaluate_repeated_cv(
    df: pd.DataFrame,
    feature_name: str,
    builder: Callable[[pd.DataFrame], pd.DataFrame],
) -> dict:
    """
    RepeatedStratifiedKFold로 평가한다.

    이 값은 '일반적인 랜덤 분할'에서의 평균 성능 / 안정성을 보는 데 적합하다.
    """
    x = builder(df)
    y = df["locationStatus"]

    cv_result = cross_validate(
        estimator=MODEL,
        X=x,
        y=y,
        cv=REPEATED_CV,
        scoring=SCORING,
        n_jobs=1,
        return_train_score=False,
    )

    return {
        "feature_set": feature_name,
        "model": MODEL_NAME,
        "n_samples": len(df),
        "n_features": x.shape[1],
        "feature_list": ", ".join(x.columns.tolist()),
        "cv_total_runs": len(cv_result["test_accuracy"]),
        "accuracy_mean": float(np.mean(cv_result["test_accuracy"])),
        "accuracy_std": float(np.std(cv_result["test_accuracy"])),
        "f1_macro_mean": float(np.mean(cv_result["test_f1_macro"])),
        "f1_macro_std": float(np.std(cv_result["test_f1_macro"])),
        "precision_macro_mean": float(np.mean(cv_result["test_precision_macro"])),
        "recall_macro_mean": float(np.mean(cv_result["test_recall_macro"])),
    }


def evaluate_group_cv(
    df: pd.DataFrame,
    feature_name: str,
    builder: Callable[[pd.DataFrame], pd.DataFrame],
) -> dict | None:
    """
    GroupKFold 평가.

    왜 하냐?
    - 랜덤 split에서는 비슷한 패턴이 train/test에 함께 들어갈 수 있다.
    - 그룹 기반 분할은 더 어려운 일반화 테스트다.

    주의:
    이 점수는 랜덤 CV보다 낮게 나오는 것이 자연스럽다.
    """
    if (not RUN_GROUP_CV) or ("name" not in df.columns):
        return None

    x = builder(df)
    y = df["locationStatus"]
    groups = df["name"]

    cv_result = cross_validate(
        estimator=MODEL,
        X=x,
        y=y,
        groups=groups,
        cv=GROUP_CV,
        scoring=SCORING,
        n_jobs=1,
        return_train_score=False,
    )

    return {
        "feature_set": feature_name,
        "model": MODEL_NAME,
        "group_column": "name",
        "n_groups": int(pd.Series(groups).nunique()),
        "accuracy_mean": float(np.mean(cv_result["test_accuracy"])),
        "accuracy_std": float(np.std(cv_result["test_accuracy"])),
        "f1_macro_mean": float(np.mean(cv_result["test_f1_macro"])),
        "f1_macro_std": float(np.std(cv_result["test_f1_macro"])),
        "precision_macro_mean": float(np.mean(cv_result["test_precision_macro"])),
        "recall_macro_mean": float(np.mean(cv_result["test_recall_macro"])),
    }


# -----------------------------------------------------------------------------
# 4. 시각화 함수
# -----------------------------------------------------------------------------
def save_bar_charts(repeated_df: pd.DataFrame) -> tuple[Path, Path]:
    """
    두 개의 막대그래프를 저장한다.
    1) macro F1 평균
    2) macro F1 표준편차
    """
    order = repeated_df.sort_values("f1_macro_mean", ascending=False)["feature_set"].tolist()

    # macro F1 평균
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    sub = repeated_df.set_index("feature_set").loc[order].reset_index()
    ax1.bar(sub["feature_set"], sub["f1_macro_mean"])
    ax1.set_title("Feature Ablation - Repeated CV Macro F1 Mean")
    ax1.set_ylabel("Macro F1")
    ax1.set_xlabel("Feature Set")
    ax1.tick_params(axis="x", rotation=35)
    ax1.grid(axis="y", alpha=0.3)
    fig1.tight_layout()
    macro_path = RESULT_DIR / "ablation_macro_f1.png"
    fig1.savefig(macro_path, dpi=150)
    plt.close(fig1)

    # 표준편차
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    sub2 = repeated_df.set_index("feature_set").loc[order].reset_index()
    ax2.bar(sub2["feature_set"], sub2["f1_macro_std"])
    ax2.set_title("Feature Ablation - Repeated CV Macro F1 Std")
    ax2.set_ylabel("Macro F1 Std")
    ax2.set_xlabel("Feature Set")
    ax2.tick_params(axis="x", rotation=35)
    ax2.grid(axis="y", alpha=0.3)
    fig2.tight_layout()
    stability_path = RESULT_DIR / "ablation_stability.png"
    fig2.savefig(stability_path, dpi=150)
    plt.close(fig2)

    return macro_path, stability_path


# -----------------------------------------------------------------------------
# 5. HTML 보고서 생성
# -----------------------------------------------------------------------------
def dataframe_to_html_table(df: pd.DataFrame, round_cols: list[str]) -> str:
    view = df.copy()
    for col in round_cols:
        if col in view.columns:
            view[col] = view[col].map(lambda v: f"{v:.4f}" if pd.notnull(v) else "")
    return view.to_html(index=False, escape=False, classes="tbl")


def build_html_report(
    repeated_df: pd.DataFrame,
    group_df: pd.DataFrame | None,
    macro_chart: Path,
    stability_chart: Path,
    summary_lines: list[str],
) -> str:
    rel_macro = macro_chart.name
    rel_stability = stability_chart.name

    repeated_table = dataframe_to_html_table(
        repeated_df,
        round_cols=[
            "accuracy_mean", "accuracy_std",
            "f1_macro_mean", "f1_macro_std",
            "precision_macro_mean", "recall_macro_mean",
        ],
    )

    group_table = ""
    if group_df is not None and not group_df.empty:
        group_table = dataframe_to_html_table(
            group_df,
            round_cols=[
                "accuracy_mean", "accuracy_std",
                "f1_macro_mean", "f1_macro_std",
                "precision_macro_mean", "recall_macro_mean",
            ],
        )

    summary_html = "<br>".join(html.escape(line) for line in summary_lines)

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>Feature Ablation Report</title>
<style>
body {{
  font-family: Arial, sans-serif;
  margin: 28px;
  line-height: 1.6;
  color: #222;
}}
h1, h2, h3 {{
  color: #1f2937;
}}
.card {{
  border: 1px solid #ddd;
  border-radius: 14px;
  padding: 18px;
  margin-bottom: 20px;
  background: #fff;
}}
.tbl {{
  border-collapse: collapse;
  width: 100%;
  margin-top: 10px;
  font-size: 14px;
}}
.tbl th, .tbl td {{
  border: 1px solid #ddd;
  padding: 8px 10px;
  text-align: center;
}}
.tbl th {{
  background: #f3f4f6;
}}
img {{
  max-width: 100%;
  border: 1px solid #ddd;
  border-radius: 10px;
  background: #fff;
}}
.code {{
  background: #f9fafb;
  border: 1px solid #e5e7eb;
  border-radius: 8px;
  padding: 12px;
  white-space: pre-wrap;
}}
em.note {{
  color: #4b5563;
}}
</style>
</head>
<body>
<h1>Feature Ablation Report</h1>

<div class="card">
  <h2>이번 실험의 질문</h2>
  <p>
    기본 RSSI 2개만 쓰는 <strong>basic</strong>을 기준으로,
    어떤 파생 feature를 하나씩 추가했을 때 성능이 실제로 올라가는지 확인한다.
  </p>
  <p>
    이번 실험에서는 모델을 바꾸지 않고 <strong>Logistic Regression</strong>으로 고정했다.
    첫 번째 ablation은 빠르게 여러 feature를 비교하는 것이 중요하므로, 속도와 해석이 쉬운 모델을 먼저 사용한다.
  </p>
</div>

<div class="card">
  <h2>결과 해석 방법</h2>
  <p><strong>macro F1 mean</strong>: 전체 클래스 성능의 평균 수준이다. 높을수록 좋다.</p>
  <p><strong>macro F1 std</strong>: split이 바뀌어도 성능이 얼마나 흔들리는지 보여준다. 낮을수록 안정적이다.</p>
  <p>
    따라서 가장 좋은 후보는 보통
    <strong>평균이 높고</strong> 동시에 <strong>표준편차가 너무 크지 않은</strong> feature set이다.
  </p>
  <p class="note"><em class="note">group split 결과는 더 어려운 평가라서 repeated CV보다 낮게 나오는 것이 자연스럽다.</em></p>
</div>

<div class="card">
  <h2>요약</h2>
  <div class="code">{summary_html}</div>
</div>

<div class="card">
  <h2>Repeated CV 결과</h2>
  {repeated_table}
</div>

{"<div class='card'><h2>GroupKFold 결과</h2>" + group_table + "</div>" if group_table else ""}

<div class="card">
  <h2>Macro F1 평균 비교</h2>
  <img src="{rel_macro}" alt="ablation macro f1">
</div>

<div class="card">
  <h2>Macro F1 표준편차 비교</h2>
  <img src="{rel_stability}" alt="ablation stability">
</div>

<div class="card">
  <h2>실험 후 다음 질문</h2>
  <p>1. basic보다 확실히 좋아지는 단일 feature가 있는가?</p>
  <p>2. 평균은 좋아지지만 표준편차가 너무 커지는 feature는 없는가?</p>
  <p>3. repeated CV에서는 좋아 보이는데 group split에서는 무너지는 feature는 없는가?</p>
  <p>4. 효과가 있는 feature만 모아서 다음 단계의 '작은 조합 실험'으로 넘어갈 수 있는가?</p>
</div>

</body>
</html>
"""


# -----------------------------------------------------------------------------
# 6. 실행 메인
# -----------------------------------------------------------------------------
def main() -> None:
    csv_path = DATA_DIR / "filtered_rssi.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"파일이 없습니다: {csv_path}")

    df = pd.read_csv(csv_path)

    if "locationStatus" not in df.columns:
        raise ValueError("타깃 컬럼 'locationStatus'가 없습니다.")

    print("=" * 80)
    print("Feature Ablation Experiment")
    print("dataset:", csv_path)
    print("model:", MODEL_NAME)
    print("class distribution:")
    print(df["locationStatus"].value_counts().sort_index())
    print("=" * 80)

    repeated_rows: list[dict] = []
    group_rows: list[dict] = []

    for feature_name, builder in FEATURE_BUILDERS.items():
        x_preview = builder(df)
        print(f"\n[Feature set] {feature_name}")
        print("features:", list(x_preview.columns))

        repeated = evaluate_repeated_cv(df, feature_name, builder)
        repeated_rows.append(repeated)

        print(
            "Repeated CV  | "
            f"macro_f1={repeated['f1_macro_mean']:.4f} ± {repeated['f1_macro_std']:.4f} | "
            f"acc={repeated['accuracy_mean']:.4f} ± {repeated['accuracy_std']:.4f}"
        )

        group_result = evaluate_group_cv(df, feature_name, builder)
        if group_result is not None:
            group_rows.append(group_result)
            print(
                "Group CV     | "
                f"macro_f1={group_result['f1_macro_mean']:.4f} ± {group_result['f1_macro_std']:.4f} | "
                f"acc={group_result['accuracy_mean']:.4f} ± {group_result['accuracy_std']:.4f}"
            )

    repeated_df = pd.DataFrame(repeated_rows).sort_values(
        by=["f1_macro_mean", "f1_macro_std"],
        ascending=[False, True],
    ).reset_index(drop=True)

    group_df = None
    if group_rows:
        group_df = pd.DataFrame(group_rows).sort_values(
            by=["f1_macro_mean", "f1_macro_std"],
            ascending=[False, True],
        ).reset_index(drop=True)

    # 출력용 반올림
    repeated_csv = RESULT_DIR / "ablation_repeated_cv.csv"
    repeated_df_round = repeated_df.copy()
    for col in ["accuracy_mean", "accuracy_std", "f1_macro_mean", "f1_macro_std", "precision_macro_mean", "recall_macro_mean"]:
        repeated_df_round[col] = repeated_df_round[col].round(4)
    repeated_df_round.to_csv(repeated_csv, index=False, encoding="utf-8-sig")

    group_csv = RESULT_DIR / "ablation_group_cv.csv"
    if group_df is not None:
        group_df_round = group_df.copy()
        for col in ["accuracy_mean", "accuracy_std", "f1_macro_mean", "f1_macro_std", "precision_macro_mean", "recall_macro_mean"]:
            group_df_round[col] = group_df_round[col].round(4)
        group_df_round.to_csv(group_csv, index=False, encoding="utf-8-sig")

    macro_chart, stability_chart = save_bar_charts(repeated_df)

    summary_lines: list[str] = []
    summary_lines.append("=== Feature Ablation Summary ===")
    summary_lines.append(f"dataset: {csv_path.name}")
    summary_lines.append(f"model_fixed: {MODEL_NAME}")
    summary_lines.append("repeated_cv: RepeatedStratifiedKFold (5 folds x 3 repeats)")
    summary_lines.append("")

    if not repeated_df.empty:
        best = repeated_df.iloc[0]
        summary_lines.append("[Best by repeated CV]")
        summary_lines.append(f"feature_set: {best['feature_set']}")
        summary_lines.append(f"feature_list: {best['feature_list']}")
        summary_lines.append(f"macro_f1: {best['f1_macro_mean']:.4f} ± {best['f1_macro_std']:.4f}")
        summary_lines.append(f"accuracy: {best['accuracy_mean']:.4f} ± {best['accuracy_std']:.4f}")
        summary_lines.append("")

        basic_row = repeated_df[repeated_df["feature_set"] == "basic"]
        if not basic_row.empty:
            base = basic_row.iloc[0]
            summary_lines.append("[Delta vs basic - repeated CV]")
            for _, row in repeated_df.iterrows():
                delta = row["f1_macro_mean"] - base["f1_macro_mean"]
                std_delta = row["f1_macro_std"] - base["f1_macro_std"]
                summary_lines.append(
                    f"{row['feature_set']}: "
                    f"delta_macro_f1={delta:+.4f}, "
                    f"delta_std={std_delta:+.4f}"
                )
            summary_lines.append("")

    if group_df is not None and not group_df.empty:
        best_group = group_df.iloc[0]
        summary_lines.append("[Best by group CV]")
        summary_lines.append(f"feature_set: {best_group['feature_set']}")
        summary_lines.append(f"macro_f1: {best_group['f1_macro_mean']:.4f} ± {best_group['f1_macro_std']:.4f}")
        summary_lines.append(f"accuracy: {best_group['accuracy_mean']:.4f} ± {best_group['accuracy_std']:.4f}")
        summary_lines.append("")

    summary_lines.append("[Interpretation Guide]")
    summary_lines.append("- basic보다 mean이 올라가고 std가 비슷하거나 낮아지면 채택 후보")
    summary_lines.append("- mean이 비슷한데 std만 줄어도 안정성 관점에서 후보")
    summary_lines.append("- mean이 내려가고 std도 커지면 제거 후보")
    summary_lines.append("- 첫 번째 실험에서는 repeated CV에서 살아남는 후보를 고른다")
    summary_lines.append("- 다음 단계에서 그 후보만 SVC와 GroupKFold로 재검증한다")

    summary_path = RESULT_DIR / "ablation_summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    html_path = RESULT_DIR / "ablation_report.html"
    html_text = build_html_report(repeated_df_round, group_df_round if group_df is not None else None, macro_chart, stability_chart, summary_lines)
    html_path.write_text(html_text, encoding="utf-8")

    print("\n저장 완료:", repeated_csv)
    if group_df is not None:
        print("저장 완료:", group_csv)
    print("저장 완료:", summary_path)
    print("저장 완료:", html_path)
    print("저장 완료:", macro_chart)
    print("저장 완료:", stability_chart)

    print("\n=== repeated CV result ===")
    print(repeated_df_round.to_string(index=False))

    if group_df is not None:
        print("\n=== group CV result ===")
        print(group_df_round.to_string(index=False))

    print("\n=== summary ===")
    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()
