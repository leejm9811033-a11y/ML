from __future__ import annotations

"""
tune_final_svc_rssi_abs_diff_explained.py

이 스크립트의 목적
-------------------
이전 단계에서 feature set 후보를 여러 번 비교한 뒤,
최종적으로 다음 feature set을 채택했다고 가정한다.

- rssiOne
- rssiTwo
- rssi_abs_diff

왜 이 feature set을 최종 채택했는가?
-------------------------------------
1) basic보다 해석이 조금 더 풍부하다.
2) feature 수가 적어서 단순하다.
3) ablation 단계에서 소폭 개선 + 안정성 개선이 있었다.
4) SVC confirm 단계에서 hard split(GroupKFold)에서 상대적으로 강했다.

이제 해야 할 일은 무엇인가?
---------------------------
같은 feature set을 고정한 상태에서,
SVC 모델의 하이퍼파라미터(C, gamma, class_weight)를 튜닝해서
최종 모델을 만드는 것이다.

머신러닝 초보자용 핵심 개념
--------------------------
1) feature selection 단계
   - 어떤 입력값을 모델에 줄지 고르는 단계

2) hyperparameter tuning 단계
   - 같은 입력값을 쓴 상태에서,
     모델의 성격을 더 보수적으로 할지 / 더 복잡하게 할지 조정하는 단계

즉,
이번 단계는 '입력 바꾸기'가 아니라
'모델 성격 조절하기' 단계다.

실험 원칙
---------
- test set은 마지막에 한 번만 본다.
- train set 안에서만 GridSearchCV를 수행한다.
- 성능 평가는 macro F1 중심으로 본다.
- 결과를 CSV, TXT, HTML로 저장한다.
"""

from pathlib import Path
import html

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results" / "final_tuned_svc_absdiff"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    최종 채택 feature set 생성 함수.

    왜 이 함수를 따로 만드나?
    - feature를 만드는 로직을 한 곳에 모아야 실수가 줄어든다.
    - train / test / 추후 재사용 시 같은 방식으로 feature를 만들 수 있다.
    """
    x = df[["rssiOne", "rssiTwo"]].copy()
    x["rssi_abs_diff"] = (x["rssiOne"] - x["rssiTwo"]).abs()
    return x


def build_html(summary_lines: list[str], cv_df: pd.DataFrame, cm_df: pd.DataFrame, report_text: str) -> str:
    cv_view = cv_df.copy()
    for c in ["cv_macro_f1_mean", "cv_macro_f1_std", "train_macro_f1_mean", "train_macro_f1_std"]:
        if c in cv_view.columns:
            cv_view[c] = cv_view[c].map(lambda v: f"{v:.4f}")

    summary_html = "<br>".join(html.escape(x) for x in summary_lines)
    cv_html = cv_view.to_html(index=False, classes="tbl", escape=False)
    cm_html = cm_df.to_html(classes="tbl")
    report_html = html.escape(report_text).replace("\n", "<br>")

    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <title>Final Tuned SVC Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 28px; line-height: 1.6; color: #222; }}
    .card {{ border: 1px solid #ddd; border-radius: 14px; padding: 18px; margin-bottom: 20px; }}
    .tbl {{ border-collapse: collapse; width: 100%; }}
    .tbl th, .tbl td {{ border: 1px solid #ddd; padding: 8px 10px; text-align: center; }}
    .tbl th {{ background: #f3f4f6; }}
    .code {{ white-space: pre-wrap; background: #f9fafb; border: 1px solid #e5e7eb; padding: 12px; border-radius: 8px; }}
  </style>
</head>
<body>
  <h1>Final Tuned SVC Report</h1>

  <div class="card">
    <h2>이번 단계의 목적</h2>
    <p>이미 feature set은 선택을 마쳤다고 보고, 이제는 같은 feature set 위에서 SVC의 하이퍼파라미터를 조정한다.</p>
    <p>즉, 이번 단계는 feature engineering이 아니라 model tuning 단계다.</p>
  </div>

  <div class="card">
    <h2>요약</h2>
    <div class="code">{summary_html}</div>
  </div>

  <div class="card">
    <h2>GridSearchCV 결과 상위 조합</h2>
    {cv_html}
  </div>

  <div class="card">
    <h2>Hold-out Test Confusion Matrix</h2>
    {cm_html}
  </div>

  <div class="card">
    <h2>Hold-out Test Classification Report</h2>
    <div class="code">{report_html}</div>
  </div>
</body>
</html>
"""


def main() -> None:
    csv_path = DATA_DIR / "filtered_rssi.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"파일이 없습니다: {csv_path}")

    df = pd.read_csv(csv_path)
    x = make_features(df)
    y = df["locationStatus"]

    # -------------------------------------------------------------------------
    # 1. train / test 분리
    # -------------------------------------------------------------------------
    # 왜 먼저 나누나?
    # - test set은 최종 평가 전용으로 남겨 두기 위해서다.
    # - GridSearchCV는 train 내부에서만 수행해야 test 데이터 누수를 막을 수 있다.
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # -------------------------------------------------------------------------
    # 2. Pipeline 정의
    # -------------------------------------------------------------------------
    # StandardScaler를 Pipeline 안에 넣는 이유:
    # - SVC는 feature scale에 민감하다.
    # - scaling을 train/test 바깥에서 따로 하면 데이터 누수 위험이 생긴다.
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", probability=False, random_state=RANDOM_STATE)),
    ])

    # -------------------------------------------------------------------------
    # 3. 탐색할 하이퍼파라미터 범위
    # -------------------------------------------------------------------------
    # C: 결정 경계를 얼마나 빡세게 맞출지
    # gamma: RBF 커널이 한 샘플 주변을 얼마나 촘촘히 볼지
    # class_weight: 클래스 불균형 보정 여부
    param_grid = {
        "clf__C": [0.1, 0.3, 1, 3, 10, 30, 100],
        "clf__gamma": ["scale", 0.01, 0.03, 0.1, 0.3, 1.0],
        "clf__class_weight": [None, "balanced"],
    }

    # -------------------------------------------------------------------------
    # 4. GridSearchCV 설정
    # -------------------------------------------------------------------------
    # 반복 검증을 쓰는 이유:
    # - 점수 하나만 보는 것이 아니라,
    #   여러 번 나눴을 때 평균적으로 좋은 조합을 고르기 위해서다.
    cv = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=3,
        random_state=RANDOM_STATE,
    )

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

    # -------------------------------------------------------------------------
    # 5. CV 결과 저장
    # -------------------------------------------------------------------------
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
    cv_out = RESULT_DIR / "tuned_svc_cv_results.csv"
    cv_df.round(4).to_csv(cv_out, index=False, encoding="utf-8-sig")

    # -------------------------------------------------------------------------
    # 6. 최적 모델로 test 평가
    # -------------------------------------------------------------------------
    best_model = search.best_estimator_
    y_pred = best_model.predict(x_test)

    report_text = classification_report(y_test, y_pred, digits=4)
    labels = sorted(y.unique().tolist())
    cm_df = pd.DataFrame(confusion_matrix(y_test, y_pred, labels=labels), index=labels, columns=labels)
    cm_out = RESULT_DIR / "tuned_svc_test_confusion.csv"
    cm_df.to_csv(cm_out, encoding="utf-8-sig")

    summary_lines = [
        "=== Final Tuned SVC Summary ===",
        f"dataset: {csv_path.name}",
        "feature_set: basic_plus_rssi_abs_diff",
        "feature_list: rssiOne, rssiTwo, rssi_abs_diff",
        f"best_params: {search.best_params_}",
        f"best_cv_macro_f1: {search.best_score_:.4f}",
        "",
        "=== Hold-out Test Classification Report ===",
        report_text,
    ]
    summary_text = "\n".join(summary_lines)
    summary_out = RESULT_DIR / "tuned_svc_summary.txt"
    summary_out.write_text(summary_text, encoding="utf-8")

    html_out = RESULT_DIR / "tuned_svc_report.html"
    html_out.write_text(
        build_html(summary_lines, cv_df.head(20).round(4), cm_df, report_text),
        encoding="utf-8",
    )

    print(summary_text)
    print(f"저장 완료: {cv_out}")
    print(f"저장 완료: {cm_out}")
    print(f"저장 완료: {summary_out}")
    print(f"저장 완료: {html_out}")


if __name__ == "__main__":
    main()
