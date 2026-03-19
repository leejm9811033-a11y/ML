
from __future__ import annotations

"""
confirm_top_ablation_with_svc.py

목적
----
이 스크립트는 첫 번째 ablation 결과에서 살아남은 후보만 모아서,
이전 실험의 강한 모델이었던 SVC(RBF)로 다시 확인하는 용도다.

왜 이렇게 두 단계로 하냐?
------------------------
1) 1차 ablation
   - 빠른 모델(Logistic Regression)로 feature 후보를 좁힌다.
   - 전체 후보를 가볍고 해석 가능하게 비교한다.

2) 2차 confirm
   - 살아남은 feature set만 SVC(RBF)로 다시 검증한다.
   - "빠른 모델에서만 우연히 좋아 보인 것인지",
     아니면 "강한 비선형 모델에서도 의미가 있는지"를 확인한다.

이번 스크립트의 후보
-------------------
- basic
- basic_plus_rssi_abs_diff
- basic_plus_stronger_weaker
- project_full_reference

첫 번째 ablation에서 도움 가능성이 보였던 후보만 남겨두었다.
"""

from pathlib import Path
from typing import Callable
import html

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import RepeatedStratifiedKFold, GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score, accuracy_score

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results" / "feature_ablation_confirm"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

MODEL_NAME = "svc_rbf_confirm"
MODEL = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE)),
])

REPEATED_CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
GROUP_CV = GroupKFold(n_splits=5)

SCORING = {
    "accuracy": make_scorer(accuracy_score),
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
    "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
}


def basic(df: pd.DataFrame) -> pd.DataFrame:
    return df[["rssiOne", "rssiTwo"]].copy()


def basic_plus_rssi_abs_diff(df: pd.DataFrame) -> pd.DataFrame:
    x = basic(df)
    x["rssi_abs_diff"] = (x["rssiOne"] - x["rssiTwo"]).abs()
    return x


def basic_plus_stronger_weaker(df: pd.DataFrame) -> pd.DataFrame:
    x = basic(df)
    x["stronger_rssi"] = x[["rssiOne", "rssiTwo"]].max(axis=1)
    x["weaker_rssi"] = x[["rssiOne", "rssiTwo"]].min(axis=1)
    return x


def project_full_reference(df: pd.DataFrame) -> pd.DataFrame:
    x = basic(df)
    x["rssi_mean"] = (x["rssiOne"] + x["rssiTwo"]) / 2
    x["rssi_diff"] = x["rssiOne"] - x["rssiTwo"]
    x["rssi_abs_diff"] = (x["rssiOne"] - x["rssiTwo"]).abs()
    return x


FEATURE_BUILDERS: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "basic": basic,
    "basic_plus_rssi_abs_diff": basic_plus_rssi_abs_diff,
    "basic_plus_stronger_weaker": basic_plus_stronger_weaker,
    "project_full_reference": project_full_reference,
}


def eval_cv(df: pd.DataFrame, name: str, builder: Callable[[pd.DataFrame], pd.DataFrame], use_groups: bool) -> dict:
    x = builder(df)
    y = df["locationStatus"]
    kwargs = {}
    if use_groups and "name" in df.columns:
        kwargs["groups"] = df["name"]
        cv = GROUP_CV
    else:
        cv = REPEATED_CV

    res = cross_validate(
        estimator=MODEL,
        X=x,
        y=y,
        cv=cv,
        scoring=SCORING,
        n_jobs=1,
        return_train_score=False,
        **kwargs,
    )
    return {
        "feature_set": name,
        "model": MODEL_NAME,
        "n_features": x.shape[1],
        "feature_list": ", ".join(x.columns.tolist()),
        "accuracy_mean": res["test_accuracy"].mean(),
        "accuracy_std": res["test_accuracy"].std(),
        "f1_macro_mean": res["test_f1_macro"].mean(),
        "f1_macro_std": res["test_f1_macro"].std(),
        "precision_macro_mean": res["test_precision_macro"].mean(),
        "recall_macro_mean": res["test_recall_macro"].mean(),
    }


def table_html(df: pd.DataFrame) -> str:
    view = df.copy()
    for c in ["accuracy_mean","accuracy_std","f1_macro_mean","f1_macro_std","precision_macro_mean","recall_macro_mean"]:
        if c in view:
            view[c] = view[c].map(lambda v: f"{v:.4f}")
    return view.to_html(index=False, classes="tbl", escape=False)


def build_html(repeated_df: pd.DataFrame, group_df: pd.DataFrame | None, summary_lines: list[str]) -> str:
    summary_html = "<br>".join(html.escape(x) for x in summary_lines)
    group_block = ""
    if group_df is not None and not group_df.empty:
        group_block = f"""
        <div class="card">
          <h2>GroupKFold 결과</h2>
          {table_html(group_df)}
        </div>
        """
    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>SVC Confirm Report</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 28px; line-height: 1.6; color:#222; }}
.card {{ border:1px solid #ddd; border-radius:14px; padding:18px; margin-bottom:20px; }}
.tbl {{ border-collapse: collapse; width: 100%; }}
.tbl th, .tbl td {{ border:1px solid #ddd; padding:8px 10px; text-align:center; }}
.tbl th {{ background:#f3f4f6; }}
.code {{ white-space:pre-wrap; background:#f9fafb; border:1px solid #e5e7eb; padding:12px; border-radius:8px; }}
</style></head><body>
<h1>SVC Confirm Report</h1>
<div class="card">
  <h2>왜 이 단계가 필요한가</h2>
  <p>1차 ablation에서는 빠른 모델로 후보를 고르고, 2차에서는 SVC(RBF)로 같은 후보를 다시 확인한다.</p>
  <p>이 단계에서 살아남는 feature set이 최종 채택 후보가 된다.</p>
</div>
<div class="card">
  <h2>요약</h2>
  <div class="code">{summary_html}</div>
</div>
<div class="card">
  <h2>Repeated CV 결과</h2>
  {table_html(repeated_df)}
</div>
{group_block}
</body></html>"""


def main() -> None:
    csv_path = DATA_DIR / "filtered_rssi.csv"
    df = pd.read_csv(csv_path)

    repeated_rows = []
    group_rows = []
    for name, builder in FEATURE_BUILDERS.items():
        print(f"[Confirm] {name}")
        repeated_rows.append(eval_cv(df, name, builder, use_groups=False))
        if "name" in df.columns:
            group_rows.append(eval_cv(df, name, builder, use_groups=True))

    repeated_df = pd.DataFrame(repeated_rows).sort_values(by=["f1_macro_mean", "f1_macro_std"], ascending=[False, True]).reset_index(drop=True)
    group_df = pd.DataFrame(group_rows).sort_values(by=["f1_macro_mean", "f1_macro_std"], ascending=[False, True]).reset_index(drop=True) if group_rows else None

    repeated_out = RESULT_DIR / "confirm_svc_repeated_cv.csv"
    group_out = RESULT_DIR / "confirm_svc_group_cv.csv"
    repeated_df.round(4).to_csv(repeated_out, index=False, encoding="utf-8-sig")
    if group_df is not None:
        group_df.round(4).to_csv(group_out, index=False, encoding="utf-8-sig")

    summary_lines = [
        "=== SVC Confirm Summary ===",
        f"dataset: {csv_path.name}",
        f"model_fixed: {MODEL_NAME}",
        "",
    ]
    best = repeated_df.iloc[0]
    summary_lines.extend([
        "[Best by repeated CV]",
        f"feature_set: {best['feature_set']}",
        f"feature_list: {best['feature_list']}",
        f"macro_f1: {best['f1_macro_mean']:.4f} ± {best['f1_macro_std']:.4f}",
        ""
    ])
    if group_df is not None and not group_df.empty:
        best_g = group_df.iloc[0]
        summary_lines.extend([
            "[Best by group CV]",
            f"feature_set: {best_g['feature_set']}",
            f"macro_f1: {best_g['f1_macro_mean']:.4f} ± {best_g['f1_macro_std']:.4f}",
            ""
        ])
    summary_lines.extend([
        "[Interpretation]",
        "- repeated CV가 좋으면 일반적인 랜덤 분할에서는 강하다",
        "- group CV까지 좋으면 더 강한 일반화 후보다",
        "- 두 결과를 같이 보고 최종 feature set을 고른다",
    ])

    summary_out = RESULT_DIR / "confirm_summary.txt"
    summary_out.write_text("\n".join(summary_lines), encoding="utf-8")

    html_out = RESULT_DIR / "confirm_report.html"
    html_out.write_text(build_html(repeated_df.round(4), group_df.round(4) if group_df is not None else None, summary_lines), encoding="utf-8")

    print("저장 완료:", repeated_out)
    if group_df is not None:
        print("저장 완료:", group_out)
    print("저장 완료:", summary_out)
    print("저장 완료:", html_out)


if __name__ == "__main__":
    main()
