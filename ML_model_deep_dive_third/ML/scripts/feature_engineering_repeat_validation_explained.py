from __future__ import annotations

"""
이 스크립트는 "성능 숫자만 뽑는 코드"가 아니라,
왜 그런 숫자가 나왔는지 공부하기 위한 학습용 코드입니다.

무엇을 하냐면:
1) feature engineering 비교
2) 반복 교차검증(RepeatedStratifiedKFold)
3) hard split(GroupKFold by name)
4) 최종 Tuned SVC hold-out 평가
5) learning curve
6) validation curve
7) permutation importance
8) HTML 리포트 생성

중요:
- 이 코드는 주석을 아주 자세하게 넣어 두었습니다.
- "왜 이렇게 하는지"를 같이 읽으면서 공부하는 용도입니다.
"""

from pathlib import Path
import base64
import html
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import (
    GroupKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
    learning_curve,
    train_test_split,
    validation_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# -----------------------------------------------------------------------------
# 0. 경로 설정
# -----------------------------------------------------------------------------
# Path(__file__).resolve()는 "현재 이 파이썬 파일"의 절대경로를 의미합니다.
# parents[1]은 이 파일이 scripts/ 안에 있다고 가정했을 때, 프로젝트 루트(ML/)를 가리킵니다.
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results"
STUDY_DIR = RESULT_DIR / "ml_learning_pack"
STUDY_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# -----------------------------------------------------------------------------
# 1. feature engineering 함수
# -----------------------------------------------------------------------------
# 머신러닝에서는 원래 데이터를 그대로 쓰는 것만이 정답이 아닙니다.
# 모델이 더 잘 배울 수 있게, 의미 있는 새 컬럼(feature)을 만들어 줄 수 있습니다.
# 이 과정을 feature engineering이라고 부릅니다.
def make_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    가장 기본 feature만 사용하는 버전입니다.
    원래 있는 rssiOne, rssiTwo만 그대로 씁니다.
    """
    x = df[["rssiOne", "rssiTwo"]].copy()
    return x


def make_project_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    현재 프로젝트에서 사용한 핵심 feature set입니다.

    왜 이런 feature를 추가하나?
    - rssi_mean:
      두 RSSI의 평균입니다.
      전체 신호 세기의 대략적인 수준을 알려 줍니다.

    - rssi_diff:
      두 RSSI의 차이입니다.
      두 수신값의 상대적 불균형을 보여 줍니다.

    - rssi_abs_diff:
      차이의 절대값입니다.
      방향(+, -)은 버리고 "얼마나 많이 차이나는가"만 남깁니다.
    """
    x = df[["rssiOne", "rssiTwo"]].copy()
    x["rssi_mean"] = (x["rssiOne"] + x["rssiTwo"]) / 2
    x["rssi_diff"] = x["rssiOne"] - x["rssiTwo"]
    x["rssi_abs_diff"] = (x["rssiOne"] - x["rssiTwo"]).abs()
    return x


def make_extended_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    project feature set보다 조금 더 확장한 버전입니다.
    여기서는 "많이 추가하면 항상 좋아지는가?"를 확인해 보기 위해 넣었습니다.

    - rssi_max:
      둘 중 더 강한 신호
    - rssi_min:
      둘 중 더 약한 신호
    - strong_signal_flag:
      더 강한 신호가 -80 dBm 이상인지 여부를 0/1로 표시
    """
    x = make_project_features(df)
    x["rssi_max"] = x[["rssiOne", "rssiTwo"]].max(axis=1)
    x["rssi_min"] = x[["rssiOne", "rssiTwo"]].min(axis=1)
    x["strong_signal_flag"] = (x["rssi_max"] >= -80).astype(int)
    return x


# -----------------------------------------------------------------------------
# 2. 모델 생성
# -----------------------------------------------------------------------------
# 현재 프로젝트의 최종 후보는 Tuned SVC입니다.
# 따라서 해석용 학습 코드도 SVC를 중심으로 작성합니다.
def build_tuned_svc() -> Pipeline:
    """
    파이프라인(Pipeline)을 쓰는 이유:
    - 스케일링(StandardScaler)과 모델 학습(SVC)을 한 덩어리로 묶기 위해서
    - 교차검증 각 fold 안에서 스케일링이 따로 학습되게 해서
      데이터 누수(data leakage)를 막기 위해서
    """
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                SVC(
                    kernel="rbf",
                    C=100,
                    gamma=0.3,
                    cache_size=800,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


# -----------------------------------------------------------------------------
# 3. 시각화 유틸리티
# -----------------------------------------------------------------------------
def fig_to_base64(fig) -> str:
    """
    matplotlib 그림을 base64 문자열로 바꿉니다.

    왜 이렇게 하냐면?
    - HTML 안에 이미지를 파일 경로로 연결하는 대신
      이미지 자체를 박아 넣을 수 있기 때문입니다.
    - 그러면 HTML 파일 하나만 열어도 그림이 같이 보입니다.
    """
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


# -----------------------------------------------------------------------------
# 4. 메인 로직
# -----------------------------------------------------------------------------
def main() -> None:
    # -------------------------------------------------------------------------
    # 4-1. 데이터 불러오기
    # -------------------------------------------------------------------------
    csv_path = DATA_DIR / "filtered_rssi.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"파일이 없습니다: {csv_path}")

    df = pd.read_csv(csv_path)

    # y는 정답(label)입니다.
    y = df["locationStatus"]

    # groups는 hard split에서 사용할 그룹 정보입니다.
    # 여기서는 같은 name이 train/test에 같이 섞이지 않도록 볼 때 사용합니다.
    groups = df["name"]

    # feature set 3종 준비
    x_basic = make_basic_features(df)
    x_project = make_project_features(df)
    x_extended = make_extended_features(df)

    # -------------------------------------------------------------------------
    # 4-2. 반복 교차검증
    # -------------------------------------------------------------------------
    # RepeatedStratifiedKFold(5, 3)은
    # "계층적 5-fold를 3번 반복"한다는 뜻입니다.
    # 한 번의 split 운에 너무 크게 흔들리지 않도록 도와 줍니다.
    repeated_cv = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=3,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
    }

    repeated_rows: list[dict] = []
    svc = build_tuned_svc()

    for feature_name, x in [
        ("basic", x_basic),
        ("project", x_project),
        ("extended", x_extended),
    ]:
        result = cross_validate(
            estimator=svc,
            X=x,
            y=y,
            cv=repeated_cv,
            scoring=scoring,
            n_jobs=1,   # 안정성을 위해 1로 둠
            return_train_score=False,
        )

        repeated_rows.append(
            {
                "feature_set": feature_name,
                "accuracy_mean": float(result["test_accuracy"].mean()),
                "accuracy_std": float(result["test_accuracy"].std()),
                "f1_macro_mean": float(result["test_f1_macro"].mean()),
                "f1_macro_std": float(result["test_f1_macro"].std()),
            }
        )

    repeated_df = pd.DataFrame(repeated_rows).sort_values(
        "f1_macro_mean", ascending=False
    )

    # -------------------------------------------------------------------------
    # 4-3. hard split: GroupKFold
    # -------------------------------------------------------------------------
    # 랜덤 분할은 train/test에 비슷한 패턴이 같이 섞일 수 있습니다.
    # 그래서 "같은 name은 같은 fold 안에만 들어가게" 하는 harder split을 따로 봅니다.
    group_cv = GroupKFold(n_splits=4)
    group_result = cross_validate(
        estimator=svc,
        X=x_project,
        y=y,
        cv=group_cv,
        groups=groups,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
    )

    group_summary = {
        "feature_set": "project",
        "accuracy_mean": float(group_result["test_accuracy"].mean()),
        "accuracy_std": float(group_result["test_accuracy"].std()),
        "f1_macro_mean": float(group_result["test_f1_macro"].mean()),
        "f1_macro_std": float(group_result["test_f1_macro"].std()),
    }

    # -------------------------------------------------------------------------
    # 4-4. hold-out test
    # -------------------------------------------------------------------------
    # 이 부분은 "최종 평가용 test set" 개념을 보여 주기 위한 단계입니다.
    # 교차검증으로 모델과 방향을 정한 뒤,
    # 마지막에 한 번만 test set을 보는 것이 원칙에 가깝습니다.
    x_train, x_test, y_train, y_test = train_test_split(
        x_project,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    svc.fit(x_train, y_train)
    y_pred = svc.predict(x_test)

    holdout_accuracy = accuracy_score(y_test, y_pred)
    holdout_macro_f1 = f1_score(y_test, y_pred, average="macro")
    holdout_report = classification_report(y_test, y_pred, digits=4)

    labels = sorted(y.unique().tolist())
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    # -------------------------------------------------------------------------
    # 4-5. permutation importance
    # -------------------------------------------------------------------------
    # feature 하나를 무작위로 섞었을 때 점수가 얼마나 떨어지는지 봅니다.
    # 많이 떨어질수록 그 feature에 모델이 더 의존하고 있다는 뜻입니다.
    importance = permutation_importance(
        estimator=svc,
        X=x_test,
        y=y_test,
        n_repeats=8,
        scoring="f1_macro",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    importance_df = pd.DataFrame(
        {
            "feature": x_project.columns,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    # -------------------------------------------------------------------------
    # 4-6. learning curve / validation curve
    # -------------------------------------------------------------------------
    # 학습 곡선은 "데이터가 더 많아지면 좋아질 여지가 있는가?"를 보는 도구입니다.
    # 계산량이 커질 수 있으므로, 시각화용으로 일부 subset을 사용합니다.
    subset_df = (
        df.groupby("locationStatus", group_keys=False)[df.columns]
        .apply(lambda g: g.sample(n=min(len(g), 1200), random_state=RANDOM_STATE))
        .reset_index(drop=True)
    )

    x_subset = make_project_features(subset_df)
    y_subset = subset_df["locationStatus"]

    curve_cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)

    train_sizes, train_scores, valid_scores = learning_curve(
        estimator=svc,
        X=x_subset,
        y=y_subset,
        cv=curve_cv,
        scoring="f1_macro",
        train_sizes=np.linspace(0.2, 1.0, 5),
        shuffle=True,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    # validation curve는 특정 하이퍼파라미터 하나를 바꿔가며
    # train / validation 점수가 어떻게 변하는지 확인하는 용도입니다.
    c_range = [0.1, 1, 3, 10, 30, 100]
    validation_train, validation_valid = validation_curve(
        estimator=Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        gamma=0.3,
                        cache_size=800,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        X=x_subset,
        y=y_subset,
        param_name="clf__C",
        param_range=c_range,
        cv=curve_cv,
        scoring="f1_macro",
        n_jobs=1,
    )

    # -------------------------------------------------------------------------
    # 4-7. 그림 생성
    # -------------------------------------------------------------------------
    # Feature set 비교
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(repeated_df["feature_set"], repeated_df["f1_macro_mean"])
    ax.set_title("Repeated CV(5x3) macro F1 by feature set")
    ax.set_ylabel("macro F1")
    ax.set_ylim(0.70, 0.78)
    for i, value in enumerate(repeated_df["f1_macro_mean"]):
        ax.text(i, value + 0.001, f"{value:.4f}", ha="center", va="bottom", fontsize=9)
    feature_chart_b64 = fig_to_base64(fig)

    # hard split 비교
    project_random = repeated_df.loc[
        repeated_df["feature_set"] == "project", "f1_macro_mean"
    ].iloc[0]
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    compare_labels = ["random split\n(repeated 5x3)", "hard split\n(GroupKFold by name)"]
    compare_values = [project_random, group_summary["f1_macro_mean"]]
    ax.bar(compare_labels, compare_values)
    ax.set_title("Same feature set, easier split vs harder split")
    ax.set_ylabel("macro F1")
    ax.set_ylim(0.45, 0.80)
    for i, value in enumerate(compare_values):
        ax.text(i, value + 0.008, f"{value:.4f}", ha="center", va="bottom", fontsize=9)
    hard_split_chart_b64 = fig_to_base64(fig)

    # learning curve
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(train_sizes, train_scores.mean(axis=1), marker="o", label="train")
    ax.plot(train_sizes, valid_scores.mean(axis=1), marker="o", label="validation")
    ax.set_title("Learning curve of tuned SVC (subset for visualization)")
    ax.set_xlabel("number of training samples")
    ax.set_ylabel("macro F1")
    ax.legend()
    learning_curve_b64 = fig_to_base64(fig)

    # validation curve
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(c_range, validation_train.mean(axis=1), marker="o", label="train")
    ax.plot(c_range, validation_valid.mean(axis=1), marker="o", label="validation")
    ax.set_xscale("log")
    ax.set_title("Validation curve for SVC C (gamma=0.3)")
    ax.set_xlabel("C")
    ax.set_ylabel("macro F1")
    ax.legend()
    validation_curve_b64 = fig_to_base64(fig)

    # permutation importance
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    sorted_importance = importance_df.sort_values("importance_mean")
    ax.barh(sorted_importance["feature"], sorted_importance["importance_mean"])
    ax.set_title("Permutation importance on hold-out test")
    ax.set_xlabel("drop in macro F1 after shuffling")
    permutation_b64 = fig_to_base64(fig)

    # confusion matrix
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    image = ax.imshow(cm, interpolation="nearest")
    ax.set_title("Tuned SVC confusion matrix")
    ax.set_xticks(range(len(labels)), labels=labels, rotation=20)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    confusion_b64 = fig_to_base64(fig)

    # -------------------------------------------------------------------------
    # 4-8. HTML 작성
    # -------------------------------------------------------------------------
    # HTML은 "결과를 예쁘게 보여주는 것"도 중요하지만,
    # 이번 버전에서는 "왜 이 과정을 하는지 설명하는 것"이 더 중요합니다.
    repeated_table_rows = "".join(
        f"""
        <tr>
          <td>{row['feature_set']}</td>
          <td>{row['accuracy_mean']:.4f}</td>
          <td>{row['accuracy_std']:.4f}</td>
          <td>{row['f1_macro_mean']:.4f}</td>
          <td>{row['f1_macro_std']:.4f}</td>
        </tr>
        """
        for _, row in repeated_df.iterrows()
    )

    importance_rows = "".join(
        f"<tr><td>{row['feature']}</td><td>{row['importance_mean']:.4f}</td><td>{row['importance_std']:.4f}</td></tr>"
        for _, row in importance_df.iterrows()
    )

    html_text = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>머신러닝 학습용 상세 리포트</title>
<style>
body {{ font-family: Arial, sans-serif; margin:0; background:#f5f7fb; color:#1f2937; line-height:1.7; }}
.wrap {{ max-width:1100px; margin:0 auto; padding:28px 18px 60px; }}
.card {{ background:#fff; border:1px solid #dbe2ea; border-radius:18px; padding:24px; margin-bottom:18px; box-shadow:0 8px 24px rgba(0,0,0,.05); }}
h1,h2,h3 {{ margin-top:0; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin-top:18px; }}
.kpi {{ background:#f7faff; border:1px solid #d7e5ff; border-radius:14px; padding:14px; }}
.kpi .label {{ font-size:12px; color:#6b7280; text-transform:uppercase; margin-bottom:6px; }}
.kpi .value {{ font-size:24px; font-weight:700; color:#1d4ed8; }}
.grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
img {{ max-width:100%; border:1px solid #dbe2ea; border-radius:12px; background:#fff; }}
table {{ width:100%; border-collapse:collapse; }}
th, td {{ padding:10px 8px; border-bottom:1px solid #e5e7eb; text-align:left; vertical-align:top; }}
th {{ background:#f9fafb; }}
code {{ background:#eef2ff; padding:2px 6px; border-radius:6px; }}
.note {{ background:#f8fafc; border:1px solid #e5e7eb; border-radius:12px; padding:14px; }}
pre {{ white-space:pre-wrap; }}
@media (max-width: 900px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <section class="card">
    <h1>머신러닝을 더 깊이 이해하기 위한 학습용 리포트</h1>
    <p>이 리포트는 이 프로젝트를 그냥 “돌아가는 결과 페이지”로 끝내지 않고, <strong>왜 feature engineering을 하는지</strong>, <strong>왜 반복 검증이 필요한지</strong>, <strong>왜 hard split에서 점수가 떨어지는지</strong>를 이해하기 위해 만든 설명형 페이지입니다.</p>
    <div class="kpis">
      <div class="kpi"><div class="label">Final model</div><div class="value">Tuned SVC</div></div>
      <div class="kpi"><div class="label">Hold-out accuracy</div><div class="value">{holdout_accuracy:.4f}</div></div>
      <div class="kpi"><div class="label">Hold-out macro F1</div><div class="value">{holdout_macro_f1:.4f}</div></div>
      <div class="kpi"><div class="label">Current best feature set</div><div class="value">project</div></div>
    </div>
  </section>

  <section class="card">
    <h2>1. Feature engineering 비교</h2>
    <p>RSSI 원본값만 쓰는 basic, 현재 프로젝트 feature인 project, 조금 더 많이 넣은 extended를 비교했습니다. 핵심은 “새 feature를 많이 넣는 것”이 아니라 “검증을 통과한 feature만 남기는 것”입니다.</p>
    <div class="grid2">
      <div><img src="data:image/png;base64,{feature_chart_b64}" alt="feature engineering chart"></div>
      <div>
        <table>
          <thead><tr><th>feature_set</th><th>acc_mean</th><th>acc_std</th><th>f1_mean</th><th>f1_std</th></tr></thead>
          <tbody>{repeated_table_rows}</tbody>
        </table>
        <div class="note">
          <strong>읽는 포인트:</strong>
          project가 basic보다 조금 좋고, extended는 반드시 더 좋아지지 않았습니다.
          즉, feature engineering은 “많이 넣기”가 아니라 “유의미한 정보를 추가하는지 검증하기”입니다.
        </div>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>2. Hard split(GroupKFold by name)</h2>
    <p>랜덤 분할에서는 비슷한 패턴이 train과 test에 같이 들어갈 수 있습니다. 그래서 같은 <code>name</code>이 다른 fold로 섞이지 않게 막아 보는 harder split도 필요합니다.</p>
    <div class="grid2">
      <div><img src="data:image/png;base64,{hard_split_chart_b64}" alt="hard split chart"></div>
      <div>
        <p>random repeated CV에서의 project macro F1은 <strong>{project_random:.4f}</strong>였지만, hard split에서는 <strong>{group_summary['f1_macro_mean']:.4f}</strong>였습니다.</p>
        <p>이 차이는 “새로운 그룹으로 일반화하는 문제”가 더 어렵다는 뜻입니다.</p>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>3. Learning curve</h2>
    <div class="grid2">
      <div><img src="data:image/png;base64,{learning_curve_b64}" alt="learning curve"></div>
      <div>
        <p>learning curve는 데이터를 더 넣었을 때 train / validation 점수가 어떻게 변하는지 보여 줍니다.</p>
        <p>현재 그림은 시각화를 빠르게 보기 위한 subset 기준입니다. validation 곡선이 완전히 평평하지 않다면, 데이터가 더 늘어났을 때 약간 더 좋아질 여지가 있을 수 있습니다.</p>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>4. Validation curve</h2>
    <div class="grid2">
      <div><img src="data:image/png;base64,{validation_curve_b64}" alt="validation curve"></div>
      <div>
        <p>validation curve는 특정 하이퍼파라미터를 바꿨을 때 검증 성능이 어떻게 달라지는지 보여 줍니다.</p>
        <p>여기서는 <code>C</code>를 바꾸어 보았습니다. 큰 값이 항상 좋은 것이 아니라, validation 점수가 가장 좋은 지점을 찾는 것이 핵심입니다.</p>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>5. Permutation importance</h2>
    <div class="grid2">
      <div><img src="data:image/png;base64,{permutation_b64}" alt="permutation importance"></div>
      <div>
        <table>
          <thead><tr><th>feature</th><th>importance_mean</th><th>importance_std</th></tr></thead>
          <tbody>{importance_rows}</tbody>
        </table>
        <p>이 결과에서는 <strong>rssi_diff</strong>가 가장 중요한 축으로 보입니다. 즉, 두 RSSI 값의 차이가 이 문제에서 꽤 중요한 단서라는 뜻입니다.</p>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>6. Confusion matrix와 classification report</h2>
    <div class="grid2">
      <div><img src="data:image/png;base64,{confusion_b64}" alt="confusion matrix"></div>
      <div>
        <p>Accuracy 하나만 보면 놓치는 정보가 많습니다. confusion matrix를 보면 어떤 클래스를 어떤 클래스로 착각했는지 읽을 수 있습니다.</p>
        <pre class="note">{html.escape(holdout_report)}</pre>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>7. 이제 무엇을 공부하면 좋은가</h2>
    <ol>
      <li>같은 데이터로 split만 바꿔 가며 결과가 어떻게 변하는지 보기</li>
      <li>feature를 하나씩 넣고 빼면서 검증 점수가 어떻게 달라지는지 보기</li>
      <li>오분류 샘플을 직접 CSV로 뽑아 패턴 찾기</li>
      <li>learning curve와 validation curve를 직접 해석해 보기</li>
      <li>모델 성능을 말할 때 반드시 "어떤 검증 방식의 어떤 metric인지" 같이 말하기</li>
    </ol>
  </section>
</div>
</body>
</html>
"""

    html_out = STUDY_DIR / "ml_learning_explained_report.html"
    html_out.write_text(html_text, encoding="utf-8")

    repeated_out = STUDY_DIR / "repeated_cv_summary.csv"
    repeated_df.round(4).to_csv(repeated_out, index=False, encoding="utf-8-sig")

    importance_out = STUDY_DIR / "permutation_importance_summary.csv"
    importance_df.round(4).to_csv(importance_out, index=False, encoding="utf-8-sig")

    summary_out = STUDY_DIR / "study_summary.txt"
    summary_out.write_text(
        "\n".join(
            [
                "=== ML Study Summary ===",
                f"holdout_accuracy: {holdout_accuracy:.4f}",
                f"holdout_macro_f1: {holdout_macro_f1:.4f}",
                f"best_repeated_cv_feature: {repeated_df.iloc[0]['feature_set']}",
                f"best_repeated_cv_macro_f1: {repeated_df.iloc[0]['f1_macro_mean']:.4f}",
                f"group_kfold_project_macro_f1: {group_summary['f1_macro_mean']:.4f}",
            ]
        ),
        encoding="utf-8",
    )

    print(f"저장 완료: {html_out}")
    print(f"저장 완료: {repeated_out}")
    print(f"저장 완료: {importance_out}")
    print(f"저장 완료: {summary_out}")


if __name__ == "__main__":
    main()
